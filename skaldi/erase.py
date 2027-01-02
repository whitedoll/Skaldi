"""원문 글자 지우기.

말풍선 안 글자: 사각형을 통째로 칠하지 않고 글자 획 픽셀만 찾아 주변 배경색으로 메운다.
  → 말풍선 테두리가 보존되고, 회색·톤 배경 말풍선도 배경이 그대로 남는다.
그림 위 글자: LaMa 인페인팅.
말풍선 넓히기(옵션): 번역문이 자연스럽게 들어가지 않는 좁은 말풍선은 내부를 가로로 늘리고 테두리를 다시 그린다.
"""
from __future__ import annotations

import math
import re
from contextlib import contextmanager

import cv2
import numpy as np
from PIL import Image

from .columns import dominant_colors, find_columns, glyph_size, ink_glyph_mask, is_vertical_block, light_rows_on_dark
from .config import Config
from .handwriting import is_handwritten
from .inkplate import blot, inner_box, wipe
from .veil import Veiled, look as veil_look, write_box
from .layout import BUBBLE_NOTE, bubble_for, bubble_masks, closed_strokes, limit_to_text, paint_flat, stroke_grow, text_mask
from .order import _SOLID_MARKS, pixel_style_check
from .page import Page, Region
from .rows import fill_flat
from .placement import free_false_bubbles
from .skew import TiltedLines, line_room, page_tilts, rotated_body, rotated_extent, text_angle
from .textfit import fit_polygon, fit_text, natural_width, source_font_size


def _clip(box: list[int], w: int, h: int, pad: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)


def _lum(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def glyph_mask(crop: np.ndarray, tbox: tuple[int, int, int, int], diff: int = 40,
               restored_out: list | None = None) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """크롭(말풍선 전체) 안에서 글자 상자 tbox(크롭 좌표) 의 글자 획 마스크를 구한다.
    1) 배경 밝기 = 글자 상자 바로 바깥 띠(말풍선 안쪽)의 중앙값.
    2) 배경과 diff 이상 다른 픽셀(검은 획, 흰 외곽선)이 글자 후보. 주변의 옅은 잔상도 포함.
    3) '글자에 인접한 배경색 연결 성분'을 말풍선 내부로 보고 구멍(글자)을 메운 뒤, 그 안의 글자만 남긴다.
       크롭이 말풍선 전체라 글자가 크롭 가장자리에 닿지 않고, 테두리 선(어두움)과 그 바깥은
       배경 성분에 끼지 못하므로 지워지지 않는다.
    돌려주는 값: (글자 마스크 0/255, 배경 마스크 0/255, 배경 밝기)"""
    lum = _lum(crop)
    h, w = lum.shape
    tx1, ty1, tx2, ty2 = tbox
    # 배경 밝기: 글자 상자의 안쪽 가장자리 띠(2~10px 안쪽)에서 잰다. 제목 상자처럼 글자 상자와
    # 말풍선 테두리가 붙어 있어도 바깥 여백을 재지 않는다. 글자가 띠에 조금 걸쳐도 중앙값이라 견딘다.
    ring = np.zeros((h, w), bool)
    ix1, iy1, ix2, iy2 = max(0, tx1 + 2), max(0, ty1 + 2), min(w, tx2 - 2), min(h, ty2 - 2)
    ring[iy1:iy2, ix1:ix2] = True
    ring[max(0, ty1 + 10):max(0, ty2 - 10), max(0, tx1 + 10):max(0, tx2 - 10)] = False
    if ring.sum() < 50:
        ring[max(0, ty1):min(h, ty2), max(0, tx1):min(w, tx2)] = True
    ring_vals = lum[ring]
    bg_lum = float(np.median(ring_vals))
    q1, q3 = np.percentile(ring_vals, [25, 75])
    # 사선·들쭉날쭉한 말풍선은 축 정렬 글자 상자가 말풍선 밖까지 걸쳐서, 배경을 한 값으로 잡을 수 없다.
    # (띠의 사분위 범위가 넓다 = 밝기가 두 가지 이상 섞여 있다) 그때는 국소 배경(중앙값 흐리기)과 비교한다.
    mixed = (q3 - q1) > 35
    if mixed:
        k = int(np.clip(min(tx2 - tx1, ty2 - ty1) * 0.5, 21, 81)) | 1
        local = cv2.medianBlur(np.clip(lum, 0, 255).astype(np.uint8), k).astype(np.float32)
        strict = (np.abs(lum - local) > diff).astype(np.uint8) * 255
        strict = _drop_line_parts(strict)   # 말풍선 테두리처럼 가늘고 긴 선은 글자가 아니다
    else:
        strict = (np.abs(lum - bg_lum) > diff).astype(np.uint8) * 255
    glyph = cv2.dilate(strict, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    near = cv2.dilate(glyph, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    loose = ((np.abs(lum - bg_lum) > 12).astype(np.uint8) * 255) & near
    # 반투명 말풍선(바탕이 옅은 회색)에서 글자에 두른 순백 외곽선은 바탕과 차이가 12 안팎이라 위 기준에
    # 걸리지 않아, 글자 모양의 흰 잔상으로 남았다(test04 23쪽 'な…ッ！？': 바탕 243, 외곽선 255).
    # 글자 바로 둘레에서 바탕보다 뚜렷이 밝은(순백에 가까운) 픽셀도 외곽선으로 본다
    if bg_lum < 248:
        halo_near = cv2.dilate(glyph, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        whiter = (lum >= max(bg_lum + 6, 248)).astype(np.uint8) * 255
        loose = cv2.bitwise_or(loose, whiter & halo_near)
    glyph = cv2.bitwise_or(glyph, loose)

    # 글자 상자(+여백) 안만 지운다. 같은 말풍선의 다른 글자(효과음 등)는 건드리지 않는다.
    limit = np.zeros((h, w), np.uint8)
    limit[max(0, ty1 - 6):min(h, ty2 + 6), max(0, tx1 - 6):min(w, tx2 + 6)] = 255
    glyph = cv2.bitwise_and(glyph, limit)

    if mixed:
        # 배경 연결 영역을 못 믿으므로 글자 상자로만 제한하고,
        # 채울 색은 글자 바로 둘레에서만 뽑는다 (말풍선 밖 색이 섞여 얼룩지지 않게).
        inside = limit
        halo = cv2.dilate(glyph, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        glyph = cv2.bitwise_and(glyph, inside)
        bg = cv2.bitwise_and(halo, cv2.bitwise_not(glyph))
    else:
        inside = _bubble_region(lum, bg_lum, glyph, min(diff, 30), tbox)
        kept = cv2.bitwise_and(glyph, inside)
        # 말풍선 안쪽 판정이 글자를 통째로 빼먹는 경우가 있다. 가장자리를 빗금(집중선)으로 채운 말풍선에서
        # 흰 외곽선을 두른 글자 덩어리가 빗금을 타고 말풍선 밖까지 이어지면, 글자가 '갇힌 구멍'이 아니게
        # 되어 안쪽에서 빠진다(Kamaboko 23쪽: 글자 픽셀의 1~2% 만 지우고 원문이 그대로 남았다).
        # 글자 상자 안쪽 글자 픽셀이 절반 넘게 빠지면 이 판정을 버리고 배경이 섞인 말풍선처럼 다룬다.
        core = np.zeros((h, w), bool)
        core[max(0, ty1 + 3):max(0, ty2 - 3), max(0, tx1 + 3):max(0, tx2 - 3)] = True
        want = int(((strict > 0) & core).sum())
        if want >= 50 and int(((kept > 0) & (strict > 0) & core).sum()) < 0.5 * want:
            mixed = True
            halo = cv2.dilate(glyph, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
            bg = cv2.bitwise_and(halo, cv2.bitwise_not(glyph))
        else:
            # 일부 열만 빠진 경우(가시·옅어지는 테두리)는 빠진 글자 덩어리만 되살려 LaMa 몫으로 넘긴다
            restored = _restore_dropped(kept, glyph, strict, limit, tbox)
            if restored_out is not None:
                restored_out.append(restored)
            glyph = kept
            bg = cv2.bitwise_and(cv2.bitwise_not(cv2.bitwise_or(glyph, restored)), inside)
    if not bg.any():
        bg = cv2.bitwise_not(glyph)
    return glyph, bg, bg_lum, mixed


def _free_columns(img: np.ndarray, r: Region, cfg: Config) -> tuple[str, int | None, tuple | None]:
    """말풍선 밖 긴 세로 글(나레이션·대사)을 가려 (쓰기 방식 hcols, 원문 글자 크기, 색)을 돌려준다. 아니면 auto.

    hcols 는 원문 자리 근처를 조금만 넓혀 가로로 쓴다. 상자를 높이의 0.6 배까지 넓히면 페이지 높이만 한 세로 나레이션
    (196x1266)은 폭이 760px 이 되어 번역문이 그림을 덮었다(test02 316·319쪽).

    세 번째 값은 (글자 채움 색, 둘레 색, 열 수). 두꺼운 흰 외곽선을 두른 글씨는 measure_text_style 이 흰 외곽선을
    글자 색으로 잡는다(test02: 분홍 글씨가 흰색·외곽선 없음으로 측정됐다). 열 찾기는 흰색이 아닌 조각만
    글자로 보므로 채움 색을 바로 잰다."""
    # 말풍선 글자로 분류됐어도 감싸는 말풍선을 못 찾았으면 그림 위 글자다. 이런 영역은 가로쓰기용으로
    # 옆으로 넓혀져 그림을 덮었다(316쪽 오른쪽 열: 120px 열이 322px 로). 말풍선이 있으면 그 안에 갇히므로
    # 원래대로 둔다 — 글자에 딱 붙은 네모 나레이션 상자(Hayashi 39곳)는 지금처럼 가로쓰기가 깔끔하다
    on_art = r.kind == "free_text" or (r.kind == "bubble_text" and not r.bubble_box)
    if not (on_art and r.render
            and r.category in ("dialogue", "narration") and is_vertical_block(r.box)):
        return "auto", None, None
    x1, y1, x2, y2 = r.box
    cols, g = find_columns(img[max(0, y1):y2, max(0, x1):x2])
    if not cols:
        return "auto", None, None
    # 열이 짧으면 높이의 0.6 배까지 넓혀도 조금만 넓어지고 글자가 크다(Sevengar: 열 평균 11자). 긴 열만(test02 평균 25자) 따로 다룬다
    # 글자 수는 열 폭으로 잰 글자 크기로 센다. 조각 크기(g)는 보통 검은 글씨에서 획 하나라 작게 잡혀
    # 열이 실제보다 길게 세어진다(흰 외곽선 글씨는 조각이 글자 하나라 차이가 없다)
    size = glyph_size(cols, g)
    if max(c.y2 - c.y1 for c in cols) / size < cfg.render.free_vertical_min_len:
        return "auto", None, None
    return "hcols", size, (*dominant_colors(cols), len(cols))


def _tinted(fill, halo) -> bool:
    """흰 외곽선을 두른 유채색 글자인가. 획 측정은 외곽선을 글자로 봐 이런 글을 흰색으로 잰다(Takeda SS 2편 024·025쪽)."""
    return bool(halo) and min(halo) > 200 and max(fill) - min(fill) > 60


def _is_white(c) -> bool:
    return bool(c) and 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2] > 200


def _fill_in_halo(img: np.ndarray, r: Region, halo) -> bool:
    """글자마다 흰 외곽선을 두른 글씨는 외곽선은 남기고 글자 채움만 외곽선 색으로 덮는다. 했으면 True.

    LaMa 로 외곽선까지 지우면 둘레의 검은 바깥선을 따라 검게 메워져, 흰 띠였던 자리가 검은 띠가 됐다
    (test02 316쪽). 흰 띠를 남기면 원문과 같은 모양 위에 번역문을 쓸 수 있다."""
    if not _is_white(halo):
        return False
    h, w = img.shape[:2]
    pad = 24
    x1, y1, x2, y2 = max(0, r.box[0] - pad), max(0, r.box[1] - pad), min(w, r.box[2] + pad), min(h, r.box[3] + pad)
    inner = (r.box[0] - x1, r.box[1] - y1, r.box[2] - x1, r.box[3] - y1)
    m = ink_glyph_mask(img[y1:y2, x1:x2], inner)
    if not m.any():
        return False
    m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0
    img[y1:y2, x1:x2][m] = halo
    return True


def _halo_color(img: np.ndarray, r: Region) -> list[int] | None:
    """글자 채움 조각 바로 둘레(2px 띠)의 중앙값 색. 흰 외곽선을 두른 글씨면 흰색이 나온다."""
    h, w = img.shape[:2]
    pad = 6
    x1, y1, x2, y2 = max(0, r.box[0] - pad), max(0, r.box[1] - pad), min(w, r.box[2] + pad), min(h, r.box[3] + pad)
    crop = img[y1:y2, x1:x2]
    glyph = ink_glyph_mask(crop, (r.box[0] - x1, r.box[1] - y1, r.box[2] - x1, r.box[3] - y1))
    if glyph.sum() < 30:
        return None
    ring = cv2.dilate(glyph.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~glyph
    if not ring.any():
        return None
    return [int(v) for v in np.median(crop[ring], axis=0)]


def _halo_mask(img: np.ndarray, r: Region, halo, dilate: int, check_bg: bool = True) -> np.ndarray | None:
    """흰 외곽선을 두른 글씨를 외곽선 띠까지 통째로 지울 LaMa 마스크(페이지 크기, 0/255). 못 만들면 None.

    _fill_in_halo 처럼 띠를 남기면 원문 세로 열 모양의 흰 얼룩이 남는다. 세로로 다시 쓸 때는 그 띠가
    번역문 바탕이 되지만, 가로로 쓰면 글자와 상관없는 세로 얼룩이 된다. 글자 채움 조각에서 글자 크기의
    0.45 배 안에 있는 밝은 픽셀을 외곽선으로 보고, 바깥의 안티앨리어싱·가는 테두리까지 조금 넓힌다."""
    if not _is_white(halo):
        return None
    h, w = img.shape[:2]
    bw, bh = r.box[2] - r.box[0], r.box[3] - r.box[1]
    g = float(r.glyph_px or source_font_size(r.text_ja, bw, bh) or min(bw, bh))
    reach = max(4.0, 0.45 * g)
    pad = int(reach + dilate + 8)
    x1, y1, x2, y2 = max(0, r.box[0] - pad), max(0, r.box[1] - pad), min(w, r.box[2] + pad), min(h, r.box[3] + pad)
    crop = img[y1:y2, x1:x2]
    glyph = ink_glyph_mask(crop, (r.box[0] - x1, r.box[1] - y1, r.box[2] - x1, r.box[3] - y1))
    if not glyph.any():
        return None
    dist = cv2.distanceTransform((~glyph).astype(np.uint8), cv2.DIST_L2, 3)
    lum = _lum(crop)
    # 외곽선 바깥까지 밝으면 흰 외곽선이 아니라 밝은 바탕이다. 그때 '밝은 픽셀'을 다 지우면 글자 둘레 바탕이
    # 넓게 지워져 LaMa 가 하얗게 뭉갠다(Hayashi 0043쪽 베이지 물방울 바탕)
    # 가로로 다시 쓰는 긴 세로 글(check_bg=False)은 예외다. 띠를 남기면(_fill_in_halo) 화이트보드 같은 밝은 바탕
    # 위에 세로 열 모양 흰 얼룩이 그대로 남는다(test 011·012쪽)
    outer = (dist > reach + 4) & (dist <= reach + 12)
    pale, where = lum > 200, None
    if check_bg:
        if not outer.any():
            return None
        if float(np.median(lum[outer])) > 190:
            # 바탕이 밝아도 희지는 않으면(옅은 하늘색 그라데이션) 글자에 바짝 붙은 흰 띠는 외곽선이다. 남기면 LaMa 가 그 흰색을
            # 번지게 해 큰 얼룩이 되고, 번역문이 얼룩을 피해 밀려났다(Takeda SS 081쪽). 흰 픽셀만 지워 밝은 바탕은 둔다
            # 글이 흰 바탕과 색 있는 옷에 걸쳐 있기도 하므로(080쪽) 글자 두 칸 길이의 구역마다 따로 본다
            low = crop.min(2)
            inner = (dist > 1.5) & (dist <= 4)

            def outlined(near: np.ndarray, far: np.ndarray) -> bool:
                return bool(len(near) and len(far) and (near >= 235).mean() >= 0.9 and (far >= 235).mean() <= 0.35)

            where = np.full(glyph.shape, outlined(low[inner], low[outer]))      # 글 전체가 외곽선이면 쪼개지 않는다
            tall = bh >= bw
            n = max(1, round(max(bw, bh) / (2 * g)))
            edges = np.linspace(0, glyph.shape[0 if tall else 1], n + 1).astype(int)
            for p, q in zip(edges, edges[1:]):
                part = np.s_[p:q, :] if tall else np.s_[:, p:q]
                if outlined(low[part][inner[part]], low[part][outer[part]]):
                    where[part] = True
            if not where.any():
                return None
            pale = low >= 225
    m = glyph | (pale & (dist <= reach))
    m = (m if where is None else m & where).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    k = max(3, dilate // 2)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    out = np.zeros((h, w), np.uint8)
    out[y1:y2, x1:x2] = m
    return out


def _outline_limit(img: np.ndarray, r: Region, tmask: np.ndarray, reach: float = 0.5) -> np.ndarray | None:
    """글자와 그 흰 외곽선까지만 담은 자리(페이지 크기 bool). 외곽선 폭을 잴 수 없으면 None.

    지우기 마스크는 글자 크기의 0.45 배 안에 있는 밝은 픽셀을 모두 외곽선으로 봐서, 망점·밝은 그림 위에서는 글자 둘레가
    덩어리째 지워지고 메운 자리가 뭉개졌다(nashio 3권 10·17쪽). 글자에서 1px 씩 멀어지며 흰 픽셀의 비율이 뚝
    떨어지는 곳을 외곽선의 끝으로 본다. 끝이 안 보이면(바탕도 희다) 외곽선이 아니므로 재지 않는다."""
    h, w = img.shape[:2]
    char = float(r.glyph_px or source_font_size(r.text_ja, r.w(), r.h()) or min(r.w(), r.h()))
    far = max(6, int(reach * char))
    x1, y1, x2, y2 = _clip(r.box, w, h, far + 12)
    c = np.s_[y1:y2, x1:x2]
    own = np.zeros((y2 - y1, x2 - x1), bool)
    own[max(0, r.box[1] - y1 - 4):r.box[3] - y1 + 4, max(0, r.box[0] - x1 - 4):r.box[2] - x1 + 4] = True
    seed = (tmask[c] > 0) & own
    if seed.sum() < 30:
        return None
    dist = cv2.distanceTransform((~seed).astype(np.uint8), cv2.DIST_L2, 5)
    white = img[c].min(2) >= 225
    share = []
    for d in range(1, far + 1):
        ring = (dist > d - 1) & (dist <= d)
        share.append(float(white[ring].mean()) if ring.any() else 0.0)
    peak = int(np.argmax(share))
    if share[peak] < 0.6:
        return None
    end = next((d for d in range(peak, far) if share[d] < 0.6 * share[peak]), None)
    if end is None:
        return None
    # 분할 모델이 놓친 획·기호(♡, 후리가나)와 그 외곽선도 넣는다
    seed |= ink_glyph_mask(img[c], (r.box[0] - x1, r.box[1] - y1, r.box[2] - x1, r.box[3] - y1))
    dist = cv2.distanceTransform((~seed).astype(np.uint8), cv2.DIST_L2, 5)
    near = dist <= end + max(4, 0.08 * char)
    # 외곽선이 1~2px 만 남아도 LaMa 가 그 흰색을 안쪽까지 번지게 한다(Takeda SS 082쪽). 바깥 바탕이 고른 자리에서는 끝에서
    # 넉넉히 더 간다. 망점 위에서 넓히면 거뭇하게 뭉개지므로 거기는 바짝 자른다(nashio 3권 17쪽)
    lum = _lum(img[c]).astype(np.float32)
    rough = np.abs(lum - cv2.GaussianBlur(lum, (0, 0), 2))
    beyond = (dist > end + 8).astype(np.float32)
    seen = cv2.blur(beyond, (31, 31))
    flat = (seen > 0.02) & (cv2.blur(rough * beyond, (31, 31)) < 10 * seen)
    near |= flat & (dist <= end + max(8, 0.16 * char))
    out = np.zeros((h, w), bool)
    out[c] = near
    return out


def _art_text_mask(gray: np.ndarray, box: list[int], dilate: int,
                   clip: tuple[int, int, int, int]) -> np.ndarray:
    """그림 위 글자를 LaMa 로 지울 마스크(clip 범위 크기). 상자 전체가 아니라 글자 획 둘레만.

    상자를 통째로 지우면 큰 글자(세로 제목 238×988)에서 메울 면적이 너무 커져 LaMa 가 회색으로
    뭉갠다(실측: 196쪽 제목 자리에 코트·몸을 덮는 얼룩). 획(검은 글씨와 흰 외곽선 모두)을 찾아
    글자 크기의 1/4 정도로 닫아 획 속과 글자 안 틈을 메우고, 조금 넓힌다. 획을 거의 못 찾거나
    마스크가 상자 대부분을 덮으면 예전처럼 상자 전체를 쓴다."""
    from .skew import stroke_mask
    x1, y1, x2, y2 = clip
    full = np.full((y2 - y1, x2 - x1), 255, np.uint8)
    bx1, by1, bx2, by2 = box
    pad = bx1 - x1 if bx1 - x1 == by1 - y1 else dilate
    m = stroke_mask(gray, box, pad=pad)
    if m is None or m.shape != full.shape:
        return full
    k = max(9, int(min(bx2 - bx1, by2 - by1) * 0.25)) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1)))
    cover = float((m > 0).mean())
    if cover < 0.05 or cover > 0.85:
        return full
    return m


def _restore_dropped(kept: np.ndarray, glyph: np.ndarray, strict: np.ndarray, limit: np.ndarray,
                     tbox: tuple[int, int, int, int]) -> np.ndarray:
    """말풍선 안쪽 판정에서 빠진 글자 덩어리를 되살린다.

    안쪽 판정은 글자를 '말풍선 바탕 안에 갇힌 구멍'으로 찾는다. 가장자리가 가시·빗금으로 된 말풍선이나
    바탕이 가장자리로 옅어지는 말풍선에서는, 가장자리에 가까운 열이 테두리 쪽으로 이어져 갇힌 구멍이
    아니게 되고 그 열만 통째로 빠진다(test05 055쪽: 4열 중 바깥 두 열의 일부가 남았다).
    글자 상자 안쪽에 대부분 들어 있고, 절반 넘게 빠졌고, 테두리 선처럼 길고 속이 빈 모양이 아니고,
    크롭 가장자리에 닿지 않은 덩어리만 되살린다 — 그래야 말풍선 테두리와 그 바깥은 여전히 안 지운다.
    되살린 조각의 마스크를 돌려준다. 이 조각은 테두리 가까이라 평평하게 메우지 말고 LaMa 로 메운다
    (흐린 바탕색으로 메우면 가시 무늬가 네모나게 잘려 나간다). 나머지 글자는 원래대로 메운다 — 말풍선 전체를
    LaMa 로 넘기면 흰 말풍선이 얼룩진다(Sevengar 005쪽).

    크기·굵기로 글자답지 않은 것은 거르지만 완전히 가를 수는 없다(말풍선 안 그림 선이 글자 굵기면 걸린다).
    그래도 LaMa 로 메우는 작은 조각이라, 잘못 걸려도 그 조각이 주변 무늬로 메워지는 데 그친다."""
    h, w = strict.shape
    tx1, ty1, tx2, ty2 = tbox
    core = np.zeros((h, w), np.uint8)
    core[max(0, ty1 + 3):max(0, ty2 - 3), max(0, tx1 + 3):max(0, tx2 - 3)] = 1
    cand = _drop_line_parts(cv2.bitwise_and(strict, limit))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    # 글자 한 칸의 굵기: 제대로 잡힌 글자 덩어리들의 짧은 변을 면적 가중으로 모은 중앙값. 열이면 열 폭,
    # 줄이면 줄 높이다. 단순 중앙값은 점·탁점 같은 작은 조각에 끌려 작아진다(test05: 62px 열이 상한을 넘었다)
    thick = [(min(int(stats[i, 2]), int(stats[i, 3])), int(stats[i, 4])) for i in range(1, n)
             if stats[i, 4] >= 30 and (kept[labels == i] > 0).mean() >= 0.5]
    if not thick:
        return np.zeros((h, w), np.uint8)
    thick.sort()
    weights = np.cumsum([a for _, a in thick])
    char = float(thick[int(np.searchsorted(weights, weights[-1] / 2))][0])
    add = np.zeros((h, w), np.uint8)
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < 12 or x == 0 or y == 0 or x + bw >= w or y + bh >= h:
            continue
        comp = labels == i
        if (core[comp].sum() < 0.6 * area) or ((kept[comp] > 0).sum() >= 0.5 * area):
            continue
        # 글자답지 않은 것은 되살리지 않는다. 실측(작품 8종)에서 되살린 것 대부분이 글자가 아니었다 —
        # 그림 선·집중선(가늘다), 말풍선 가시 끝 조각(작다), 글자 상자에 걸친 인물 소매(너무 두껍다)
        if not (0.5 * char <= min(bw, bh) <= 1.8 * char and area >= 0.5 * char * char
                and area >= 0.25 * bw * bh):
            continue
        add[comp] = 255
    if not add.any():
        return add
    grown = cv2.dilate(add, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return cv2.bitwise_and(cv2.bitwise_and(glyph, grown), cv2.bitwise_not(kept))


def _see_through(crop: np.ndarray, glyph: np.ndarray, bg: np.ndarray, limit: float = 0.08) -> bool:
    """그림이 비치는 반투명 말풍선인가. 그렇다면 글자 자리를 흐린 바탕색으로 평평하게 메우면 안쪽 그림 선이
    끊기고 글자 덩어리 모양의 흰 조각이 남는다(test04 23쪽 '何これ' '妾の視界'). LaMa 로 메워야 한다.

    말풍선 안쪽을 테두리에서 6px 떨어뜨리고 글자 둘레도 뺀 곳에서, 바탕보다 뚜렷이 어두운(선) 픽셀의
    비율로 가린다. 실측: 반투명 말풍선 0.125~0.214, 평범한 말풍선 0.021 이하. 다른 작품에서 이 기준에
    걸리는 말풍선은 1~12%."""
    inside = (bg > 0) | (glyph > 0)
    inner = cv2.erode(inside.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=6) > 0
    zone = inner & ~(cv2.dilate(glyph, np.ones((3, 3), np.uint8), iterations=3) > 0)
    if zone.sum() < 200:
        return False
    v = _lum(crop)[zone]
    return float((v < np.median(v) - 30).mean()) > limit


def _cover_text(body: list[int], text: list[int], bubble: list[int] | None, need: float = 0.8) -> list[int]:
    """본체가 원문 글자 상자를 need 만큼 덮지 못하면 글자 상자까지 넓힌다(말풍선 상자 밖으로는 안 넓힘).

    원문 글자가 있던 자리는 확실히 말풍선 안이다. 그림 위에 얹힌 반투명 말풍선은 색 채우기가 망점에 막혀
    본체가 일부만 잡히는데(Kamaboko 異世界 24쪽: 글자는 y 282~498, 본체는 391~499), 겹침 검사(50%)는
    통과해 번역문이 말풍선 아래쪽에 몰렸다."""
    ov = max(0, min(body[2], text[2]) - max(body[0], text[0])) * max(0, min(body[3], text[3]) - max(body[1], text[1]))
    if ov >= need * max(1, (text[2] - text[0]) * (text[3] - text[1])):
        return body
    out = [min(body[0], text[0]), min(body[1], text[1]), max(body[2], text[2]), max(body[3], text[3])]
    if bubble:
        out = [max(out[0], bubble[0]), max(out[1], bubble[1]), min(out[2], bubble[2]), min(out[3], bubble[3])]
    return out


def _ellipse_floor(body: list[int], bubble: list[int] | None, keep: float = 0.6) -> list[int]:
    """본체가 말풍선에 내접하는 사각형보다 훨씬 작으면 그 사각형을 쓴다.

    본체는 말풍선 안쪽을 flood fill 해서 재는데, 안쪽에 망점·그림 선이 비치면 채우기가 막혀 본체가 작게
    잡히고 번역문이 그만큼 작아진다(Kamaboko 異世界 05쪽: 257x348 말풍선의 본체가 157x63 띠로 잡혀 18px).
    말풍선 상자에 내접하는 타원의 안쪽 사각형(가로·세로 0.72 배)은 둥근 말풍선이면 늘 말풍선 안이다.
    본체가 그 넓이의 keep 배도 안 되면 믿지 않는다."""
    if not bubble:
        return body
    bw, bh = bubble[2] - bubble[0], bubble[3] - bubble[1]
    ew, eh = 0.72 * bw, 0.72 * bh
    if (body[2] - body[0]) * (body[3] - body[1]) >= keep * ew * eh:
        return body
    cx, cy = (bubble[0] + bubble[2]) / 2, (bubble[1] + bubble[3]) / 2
    return [int(cx - ew / 2), int(cy - eh / 2), int(cx + ew / 2), int(cy + eh / 2)]


def _center_on_text(body: list[int], text: list[int], bubble: list[int] | None,
                    tol: float = 0.08) -> list[int]:
    """본체 상자가 원문 글자 중심에서 크게 어긋나면 원문 중심을 기준으로 대칭이 되게 줄인다.

    본체는 말풍선 안쪽을 flood fill 해서 잰다. 바탕이 가장자리로 옅어져 옆 그림(밝은 피부)과 이어지면
    채우기가 말풍선 밖으로 새어 본체가 한쪽으로 커지고, 번역문이 그쪽으로 밀려 그려졌다(test05 055쪽:
    오른쪽·아래로 약 30px). 작가는 글을 말풍선 가운데 두므로 원문 글자 중심이 더 믿을 만하다.
    탐지기 말풍선 상자 밖으로 나간 부분은 먼저 잘라낸다. 어긋남이 본체 크기의 tol 이하면 그대로 둔다
    (꼬리 쪽으로 조금 치우친 말풍선까지 줄이면 자리만 좁아진다)."""
    x1, y1, x2, y2 = body
    if bubble:
        x1, y1, x2, y2 = max(x1, bubble[0]), max(y1, bubble[1]), min(x2, bubble[2]), min(y2, bubble[3])
    if x2 - x1 < 10 or y2 - y1 < 10:
        return list(body)
    cx, cy = (text[0] + text[2]) / 2, (text[1] + text[3]) / 2
    if not (x1 < cx < x2 and y1 < cy < y2):
        return [x1, y1, x2, y2]
    # 대칭으로 줄이되 원문 글자 상자보다 작게는 줄이지 않는다. 원문이 있던 자리는 확실히 말풍선 안이다.
    # 본체가 한쪽만 잡힌 경우(망점에 막혀 아래 절반만)에 짧은 쪽에 맞추면 178px 이 63px 띠가 됐다(05쪽)
    lo_x, hi_x = (bubble[0], bubble[2]) if bubble else (x1, x2)
    lo_y, hi_y = (bubble[1], bubble[3]) if bubble else (y1, y2)
    if abs((x1 + x2) / 2 - cx) > tol * (x2 - x1):
        half = max(min(cx - x1, x2 - cx), (text[2] - text[0]) / 2)
        x1, x2 = int(round(max(lo_x, cx - half))), int(round(min(hi_x, cx + half)))
    if abs((y1 + y2) / 2 - cy) > tol * (y2 - y1):
        half = max(min(cy - y1, y2 - cy), (text[3] - text[1]) / 2)
        y1, y2 = int(round(max(lo_y, cy - half))), int(round(min(hi_y, cy + half)))
    return [x1, y1, x2, y2]


def _drop_line_parts(mask: np.ndarray, long_ratio: float = 3.0, fill_max: float = 0.22) -> np.ndarray:
    """글자 덩어리 크기의 중앙값보다 훨씬 길면서 속이 빈 성분(테두리 선, 그림 윤곽)을 마스크에서 뺀다."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 2:
        return mask
    dims = [max(stats[i, 2], stats[i, 3]) for i in range(1, n) if stats[i, 4] >= 20]
    if len(dims) < 2:
        return mask
    char = float(np.median(dims))
    out = mask.copy()
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 12:
            continue
        long_side = max(bw, bh)
        fill = area / max(1.0, float(bw * bh))
        if long_side > long_ratio * char and fill < fill_max:
            out[labels == i] = 0
    return out


def _bubble_region(lum: np.ndarray, bg_lum: float, glyph: np.ndarray, diff: int,
                   tbox: tuple[int, int, int, int]) -> np.ndarray:
    """글자에 인접한 배경색 픽셀에서 이어지는 연결 성분들(= 말풍선 내부)을 잡고 구멍을 메운 마스크.
    닫힘 연산을 쓰지 않으므로 얇은 테두리 선을 넘어 바깥으로 번지지 않는다."""
    h, w = lum.shape
    like = (np.abs(lum - bg_lum) <= diff).astype(np.uint8)
    n, labels, _, _ = cv2.connectedComponentsWithStats(like, connectivity=4)
    if n <= 1:
        return np.full(lum.shape, 255, np.uint8)
    halo = cv2.dilate(glyph, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    seed = (halo > 0) & (glyph == 0) & (like > 0)
    ids = np.unique(labels[seed])
    ids = ids[ids != 0]
    if len(ids) == 0:
        ids = np.array([1 + int(np.argmax(np.bincount(labels.ravel())[1:]))])
    region = np.isin(labels, ids).astype(np.uint8) * 255
    inv = cv2.bitwise_not(region)
    ff = inv.copy()
    mask = np.zeros((h + 2, w + 2), np.uint8)
    # '바깥' 시작점은 글자 상자 범위 밖의 가장자리 픽셀만. 글자 상자 범위 안의 가장자리에 닿은 것은
    # 글자(외곽선)일 수 있으므로 바깥으로 보지 않는다.
    tx1, ty1, tx2, ty2 = tbox
    border = [(x, 0) for x in range(w) if not (tx1 - 2 <= x <= tx2 + 2)] +              [(x, h - 1) for x in range(w) if not (tx1 - 2 <= x <= tx2 + 2)] +              [(0, y) for y in range(h) if not (ty1 - 2 <= y <= ty2 + 2)] +              [(w - 1, y) for y in range(h) if not (ty1 - 2 <= y <= ty2 + 2)]
    if not border:
        border = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]
    for sx, sy in border:
        if ff[sy, sx] == 255:
            cv2.floodFill(ff, mask, (sx, sy), 0)
    region = cv2.bitwise_or(region, ff)          # 바깥과 이어지지 않은 구멍(글자)을 채운다
    return cv2.erode(region, np.ones((3, 3), np.uint8))   # 테두리 선 자체는 건드리지 않게 1px 안쪽


def _halo_px(r: Region) -> int:
    """흰 외곽선 두께 어림: 원문 글자 크기의 0.2 배(4~16px)."""
    w, h = r.box[2] - r.box[0], r.box[3] - r.box[1]
    char = source_font_size(r.text_ja, w, h) or min(w, h)
    return int(np.clip(0.2 * char, 4, 16))


def erase_bubble_text(img: np.ndarray, r: Region, pad: int, mask_out: np.ndarray | None = None,
                      lama_mask: np.ndarray | None = None, tmask: np.ndarray | None = None,
                      bmask: np.ndarray | None = None) -> None:
    """img(RGB, 제자리 수정)에서 r.box 안의 글자만 지운다. r.text_color 를 정한다.
    크롭은 말풍선 박스(bubble_box)와 글자 상자를 합친 영역이다."""
    h, w = img.shape[:2]
    if r.bubble_box:
        bb = r.bubble_box
        ux = [min(bb[0], r.box[0]), min(bb[1], r.box[1]), max(bb[2], r.box[2]), max(bb[3], r.box[3])]
        x1, y1, x2, y2 = _clip(ux, w, h, 4)
    else:
        x1, y1, x2, y2 = _clip(r.box, w, h, max(pad, 12))
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return
    tbox = (r.box[0] - x1, r.box[1] - y1, r.box[2] - x1, r.box[3] - y1)
    restored: list = []
    glyph, bg, bg_lum, mixed = glyph_mask(crop, tbox, restored_out=restored)
    flat = not mixed                              # 색 판정이 평평한 바탕으로 본 말풍선
    if not mixed and _see_through(crop, glyph, bg):
        mixed = True
    if tmask is not None:
        halo = _halo_px(r)
        # 지울 픽셀을 모델 글자 근처로 줄이는 건 색 판정이 평평한 바탕으로 본 말풍선에서만 한다. 거기서는
        # 비치는 그림 선·그물 무늬를 살린다(test04 23쪽, Toropucchi 42쪽). 빗금·회색 바탕(LaMa 로 메우는 곳)
        # 에서 줄이면 LaMa 가 남은 빗금 사이를 얼룩으로 메웠다(Toropucchi 04쪽). 모델 글자 근처의 놓친 획을
        # 보충하는 건 늘 하되, 평평한 말풍선이면 말풍선 안쪽(글자+바탕)에서만 한다
        # 색 판정이 놓쳐 되살린 조각도 안쪽으로 친다. 안 그러면 바로 그 조각(가시 테두리 가장자리 열)이 보충에서
        # 빠져 test05 055쪽 'ま、' '気持ちよすぎる！' 가 다시 남았다
        extra_in = restored[0] if restored and restored[0].any() else np.zeros_like(glyph)
        base = cv2.bitwise_or(glyph, extra_in)
        region = (cv2.dilate(cv2.bitwise_or(base, bg), cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * halo + 1, 2 * halo + 1))) if flat else None)
        # 분할 모델이 이 글의 말풍선을 잡았으면 그 윤곽이 더 믿을 만한 경계다. 검은 말풍선은 색 채우기가
        # 이어진 어두운 머리카락으로 새어, 보충이 말풍선 밖을 검게 칠했다(Tsusauto 106쪽)
        if bmask is not None:
            seg = cv2.dilate(bmask[y1:y2, x1:x2], np.ones((5, 5), np.uint8))
            region = seg if region is None else cv2.bitwise_and(region, seg)
        cut = limit_to_text(base, tmask[y1:y2, x1:x2], tbox, halo, _lum(crop), bg_lum,
                            restrict=flat, region=region)
        if cut is not None:
            dropped = cv2.bitwise_and(glyph, cv2.bitwise_not(cut))
            glyph = cut
            bg = cv2.bitwise_and(cv2.bitwise_or(bg, dropped), cv2.bitwise_not(glyph))
            if restored and restored[0].any():
                restored[0] = cv2.bitwise_and(restored[0], cut)
    if restored and restored[0].any():
        glyph = cv2.bitwise_or(glyph, restored[0])
        # 되살린 조각이 있다 = 바탕이 평평하지 않은 말풍선이다(가시 테두리·그라데이션). 이 글자 전체를
        # LaMa 로 메운다. 되살린 조각만 LaMa 로, 나머지는 흐린 바탕색으로 메우면 두 방식의 경계가
        # 세로 띠로 드러났다(test05 055쪽)
        mixed = True
    bg_px = crop[bg > 0]
    if len(bg_px) == 0:
        return
    med = np.median(bg_px, axis=0)
    lum = float(0.299 * med[0] + 0.587 * med[1] + 0.114 * med[2])
    # 밝은 배경: 검은 글자 / 어두운 배경: 흰 글자 / 중간 회색: 원본 관례대로 검은 글자 + 흰 외곽선
    r.text_color = "black" if lum >= 170 else ("white" if lum < 60 else "outline")
    if mask_out is not None:
        mask_out[y1:y2, x1:x2] = np.maximum(mask_out[y1:y2, x1:x2], glyph)
        return
    if mixed and lama_mask is not None:
        # 사선 말풍선처럼 배경이 섞인 경우: 주변 색으로 메우면 얼룩지므로 LaMa 로 넘긴다
        lama_mask[y1:y2, x1:x2] = np.maximum(lama_mask[y1:y2, x1:x2], glyph)
        return
    # 배경 픽셀만으로 정규화 블러를 해서 글자 자리의 배경색을 추정한다.
    bgm = (bg > 0).astype(np.float32)
    sigma = max(6.0, min(r.box[2] - r.box[0], r.box[3] - r.box[1]) / 10)
    num = cv2.GaussianBlur(crop.astype(np.float32) * bgm[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(bgm, (0, 0), sigma)
    est = num / np.maximum(den, 1e-3)[..., None]
    est[den < 0.05] = med
    alpha = cv2.GaussianBlur((glyph > 0).astype(np.float32), (0, 0), 1.5)[..., None]
    alpha = np.maximum(alpha, (glyph > 0)[..., None].astype(np.float32))
    blended = crop.astype(np.float32) * (1 - alpha) + est * alpha
    crop[:] = np.clip(blended, 0, 255).astype(np.uint8)


def measure_text_style(img: np.ndarray, r: Region, bold_ratio: float) -> None:
    """원문 글자의 획 색·외곽선 색·굵기를 측정해 r.text_rgb / r.outline_rgb / r.weight 에 넣는다.
    글자 상자(+6px) 크롭에서 배경(안쪽 가장자리 띠 중앙값)과 다른 픽셀을 글자 후보로 잡고,
    3x3 침식으로 얇은 외곽선을 걷어낸 '획' 픽셀의 중앙값 색을 획 색으로, 나머지를 외곽선 색으로 본다."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = _clip(r.box, w, h, 6)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
        return
    lum = _lum(crop)
    ch, cw = lum.shape
    ring = np.zeros((ch, cw), bool)
    ring[6:ch - 6, 6:cw - 6] = True
    ring[14:max(14, ch - 14), 14:max(14, cw - 14)] = False
    if ring.sum() < 50:
        ring[:] = True
    bg_lum = float(np.median(lum[ring]))
    cand = (np.abs(lum - bg_lum) > 40).astype(np.uint8)
    # 가장자리에 닿은 길고 성긴 성분(테두리 선)은 제외
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches = x == 0 or y == 0 or x + bw >= cw or y + bh >= ch
        if touches and (bw >= 0.85 * cw or bh >= 0.85 * ch) and area < 0.3 * bw * bh:
            cand[labels == i] = 0
    if cand.sum() < 20:
        return
    stroke = cv2.erode(cand, np.ones((3, 3), np.uint8))
    if stroke.sum() < 10:
        stroke = cand
    px = crop[stroke > 0].astype(np.float32)
    col = np.median(px, axis=0)
    r.text_rgb = _snap_color(col)
    # 외곽선: 획 주변에 있으면서 획과 밝기가 크게 다른 후보 픽셀
    around = cv2.bitwise_and(cand, cv2.bitwise_not(cv2.dilate(stroke, np.ones((3, 3), np.uint8))))
    if around.sum() >= 0.15 * cand.sum():
        opx = crop[around > 0].astype(np.float32)
        ocol = np.median(opx, axis=0)
        snapped = _snap_color(ocol)
        # 획 둘레 한 겹은 안티앨리어싱이라 늘 회색으로 나온다. 순백·순흑이나 유채색일 때만
        # 진짜 외곽선으로 인정한다.
        deliberate = snapped in ([255, 255, 255], [0, 0, 0]) or max(snapped) - min(snapped) > 40
        if deliberate and abs(_lum(ocol[None, None, :])[0, 0] - _lum(col[None, None, :])[0, 0]) > 80:
            r.outline_rgb = snapped
    # 굵기: 획 폭 / 글자 크기(성분 크기 중앙값). 획 폭은 '거리변환 능선의 중앙값 × 2' 로 잰다.
    # 예전처럼 거리변환 상위 10% 로 재면 ♥ 같은 속이 찬 모양이나 획이 뭉친 곳 하나에 값이 크게 뛴다
    # (06_04_1 한 페이지에서 5.7 ~ 27.2px 로 흔들려 같은 글꼴인데 굵게/보통이 섞였다). 능선 중앙값은
    # 같은 페이지에서 3.8px 로 일정하다.
    dist = cv2.distanceTransform(stroke, cv2.DIST_L2, 3)
    ridge = (dist > 0) & (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)))
    n2, _, st2, _ = cv2.connectedComponentsWithStats(stroke, connectivity=8)
    sizes = [max(st2[i][2], st2[i][3]) for i in range(1, n2) if st2[i][4] >= 12]
    vals = dist[ridge]
    if sizes and len(vals):
        char = float(np.median(sizes))
        if char > 0:
            r.weight_ratio = round(2.0 * float(np.median(vals)) / char, 3)
            r.weight = "bold" if r.weight_ratio >= bold_ratio else "regular"


def _snap_color(col: np.ndarray) -> list[int]:
    """거의 검정/흰색은 순수 검정/흰색으로 스냅하고, 나머지는 측정값 그대로."""
    c = [int(round(float(v))) for v in col]
    lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
    sat = max(c) - min(c)
    if sat < 40 and lum < 70:
        return [0, 0, 0]
    if sat < 40 and lum > 200:
        return [255, 255, 255]
    return [max(0, min(255, v)) for v in c]


def bubble_interior(gray: np.ndarray, r: Region, tol: int, margin: float = 0.06) -> np.ndarray | None:
    """글자 박스 중심에서 flood-fill 해 말풍선 내부(밝은 영역) 마스크를 구한다.

    fill 범위는 말풍선 박스를 margin 만큼만 넘도록 잘라 둔다. 페이지 전체를 대상으로 하면
    말풍선 둘이 맞붙어 있거나 테두리가 열린 곳이 있을 때 옆 말풍선과 컷 배경까지 한 덩어리로
    번져서(실측: 257×368 말풍선이 447×761 로 번짐) 내부 판정이 통째로 실패한다.
    그러면 body_box 를 못 재고 탐지 박스로 물러나므로 글자가 말풍선 중앙에서 벗어난다.
    말풍선 박스의 1.3배를 넘으면 실패로 본다."""
    H, W = gray.shape
    bb = r.bubble_box or r.box
    bw, bh = bb[2] - bb[0], bb[3] - bb[1]
    mx, my = int(bw * margin) + 4, int(bh * margin) + 4
    x0, y0 = max(0, bb[0] - mx), max(0, bb[1] - my)
    x1, y1 = min(W, bb[2] + mx), min(H, bb[3] + my)
    sub = gray[y0:y1, x0:x1]
    h, w = sub.shape
    if h < 8 or w < 8:
        return None
    # 검은 바탕 말풍선(흰 글씨)은 밝기를 뒤집어 '밝은 내부'로 만든다. 그대로 두면 글자 상자 모서리에
    # 걸친 말풍선 바깥의 흰 종이에서 채우기를 시작해 바깥 여백을 내부로 잡는다(실측: 196쪽 검은
    # 말풍선이 오른쪽 아래 모서리 93×104 조각으로 잡혀 글자가 밖에서 15px 로 그려짐).
    # 지운 뒤라 글자 상자 안은 거의 말풍선 바탕색이다.
    tb = gray[max(0, r.box[1]):r.box[3], max(0, r.box[0]):r.box[2]]
    if tb.size and float(np.median(tb)) < 100:
        sub = 255 - sub
    cx, cy = (r.box[0] + r.box[2]) // 2 - x0, (r.box[1] + r.box[3]) // 2 - y0
    cx, cy = int(np.clip(cx, 0, w - 1)), int(np.clip(cy, 0, h - 1))
    if sub[cy, cx] < 160:  # 글자 위일 수 있으니 박스 안에서 밝은 점을 찾는다
        gx1, gy1 = max(0, r.box[0] - x0), max(0, r.box[1] - y0)
        gx2, gy2 = min(w, r.box[2] - x0), min(h, r.box[3] - y0)
        if gx2 <= gx1 or gy2 <= gy1:
            return None
        ys, xs = np.where(sub[gy1:gy2, gx1:gx2] >= 200)
        if len(xs) == 0:
            return None
        k = len(xs) // 2
        cx, cy = gx1 + int(xs[k]), gy1 + int(ys[k])
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(sub.copy(), mask, (cx, cy), 255, tol, tol,
                  cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8))
    m = mask[1:-1, 1:-1]
    ys, xs = np.where(m > 0)
    if len(xs) == 0:
        return None
    if (xs.max() - xs.min()) > 1.3 * bw or (ys.max() - ys.min()) > 1.3 * bh:
        return None
    out = np.zeros((H, W), np.uint8)
    out[y0:y1, x0:x1] = m
    return out


def _longest_run(flags: np.ndarray) -> tuple[int, int] | None:
    """True 가 가장 길게 이어지는 구간 [시작, 끝](양끝 포함). 하나도 없으면 None."""
    idx = np.flatnonzero(flags)
    if len(idx) == 0:
        return None
    cuts = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([0], cuts + 1))
    ends = np.concatenate((cuts, [len(idx) - 1]))
    k = int(np.argmax(ends - starts))
    return int(idx[starts[k]]), int(idx[ends[k]])


def bubble_body(mask: np.ndarray, ratio: float = 0.4) -> tuple[int, int, int, int] | None:
    """말풍선 내부 마스크에서 뿔·꼬리를 뺀 '본체' 사각형 (x1, y1, x2, y2).

    flood fill 은 폭발형 말풍선의 뾰족한 뿔이나 아래로 뻗은 꼬리를 타고 새어 나간다. 그 마스크의
    bounding box 를 그대로 글자 상자로 쓰면 상자 중심이 본체 중심에서 벗어나(뿔이 위로 뻗으면 위로)
    글자가 한쪽으로 치우쳐 말풍선 밖으로 삐져나온다. 폭이 최대의 ratio 에 못 미치는 줄을 가장자리에서
    잘라 본체만 남긴다. 가운데가 끊긴 마스크를 대비해 '가장 긴 연속 구간'을 쓴다."""
    rows = (mask > 0).sum(axis=1)
    if not rows.any():
        return None
    span = _longest_run(rows >= rows.max() * ratio)
    if span is None:
        return None
    y1, y2 = span
    cols = (mask[y1:y2 + 1] > 0).sum(axis=0)
    if not cols.any():
        return None
    span = _longest_run(cols >= cols.max() * ratio)
    if span is None:
        return None
    x1, x2 = span
    return x1, y1, x2, y2


def inner_rect(mask: np.ndarray, body: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """본체 안에서 글자를 놓아도 말풍선 밖으로 나가지 않는 사각형.

    말풍선은 둥근데 글자 상자는 사각형이라, 본체 사각형에서 여백 비율만 빼면 위·아래 줄의 양 끝이
    말풍선을 뚫고 나간다(폭 84%·높이 84% 는 타원 조건 (w/W)²+(h/H)² ≤ 1 을 크게 어긴다).
    세로 중앙에서 위아래로 똑같이 넓혀 가며 그 띠에 공통으로 들어가는 폭을 잰다. 세로 중앙을
    유지하므로 글자가 말풍선 한쪽으로 쏠리지 않는다."""
    x1, y1, x2, y2 = body
    sub = mask[y1:y2 + 1, x1:x2 + 1] > 0
    h, w = sub.shape
    lefts = np.full(h, w, np.int32)
    rights = np.full(h, -1, np.int32)
    any_row = sub.any(axis=1)
    lefts[any_row] = sub.argmax(axis=1)[any_row]
    rights[any_row] = w - 1 - sub[:, ::-1].argmax(axis=1)[any_row]
    cy = h // 2
    # 고를 기준은 넓이가 아니라 '두 변 중 더 많이 깎인 쪽'이다. 넓이로 고르면 납작한 말풍선
    # (채팅 버블 등)에서 폭을 다 쓰는 대신 높이를 절반까지 깎아 버려 글자가 위아래로 넘친다.
    best_score, best = 0.0, None
    for half in range(1, h // 2 + 1):
        a, b = cy - half, cy + half
        if a < 0 or b >= h:
            break
        # 최댓값/최솟값 대신 퍼센타일을 쓴다. 말풍선에 인물이나 집중선이 걸쳐 한 줄만 안쪽으로
        # 파여도 max/min 을 쓰면 상자 전체가 그만큼 좁아져(실측: 584px 말풍선의 왼쪽 153px 손실)
        # 글자가 반대쪽으로 쏠린다. 그런 줄에서 글자가 살짝 걸치는 것은 bubble_fit 이 감당한다.
        left = int(np.percentile(lefts[a:b + 1], 85))
        right = int(np.percentile(rights[a:b + 1], 15))
        if right - left < 8:
            break                                       # 더 넓히면 폭이 무너진다
        score = min((right - left + 1) / w, (b - a + 1) / h)
        if score > best_score:
            best_score, best = score, (x1 + left, y1 + a, x1 + right, y1 + b)
    return best or body


def _blend(inner: tuple[int, int, int, int], outer: tuple[int, int, int, int],
           fit: float) -> list[int]:
    """내접 사각형과 본체 사각형 사이를 fit 비율로 섞는다.

    완전 내접(fit=1)은 글자가 말풍선을 절대 안 벗어나지만 상자가 좁아 글자도 작아진다.
    말풍선을 늘려 고치기보다 글자가 곡선에 조금 걸치는 편이 원본을 덜 건드린다."""
    f = max(0.0, min(1.0, fit))
    return [int(round(i * f + o * (1 - f))) for i, o in zip(inner, outer)]


def _rect_like(mask: np.ndarray, fill: float = 0.9) -> bool:
    """말풍선이 직사각형에 가까운가 (타원은 0.785 근처, 직사각형은 1에 가깝다).

    반드시 마스크 '전체 범위'를 기준으로 재야 한다. 본체 사각형(bubble_body) 안에서 재면 이미
    좁은 가장자리를 잘라낸 뒤라 둥근 말풍선도 0.93 쯤으로 꽉 차 보여 사각형으로 잘못 판정된다."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return False
    area = (int(xs.max()) - int(xs.min()) + 1) * (int(ys.max()) - int(ys.min()) + 1)
    return len(xs) >= fill * max(1, area)


def _spiky(mask: np.ndarray, body: tuple[int, int, int, int], ratio: float = 0.22) -> bool:
    """뾰족한 뿔이 뻗은 폭발형 말풍선인가. 마스크 전체 범위와 본체 사각형이 어느 한 변에서
    그 축 길이의 ratio 넘게 차이 나면 뿔로 본다 (평범한 말풍선 꼬리는 이보다 짧다)."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return False
    bx1, by1, bx2, by2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    w, h = max(1, bx2 - bx1), max(1, by2 - by1)
    return (max(body[0] - bx1, bx2 - body[2]) > w * ratio
            or max(body[1] - by1, by2 - body[3]) > h * ratio)


def _straight_sides(interior: np.ndarray, ix1: int, ix2: int, iy1: int, iy2: int) -> tuple[bool, bool]:
    """내부 마스크의 왼쪽/오른쪽 경계가 세로 직선(컷 테두리에 잘림)인지. 경계 x가 최솟값/최댓값 2px 안에
    머무는 행이 높이의 45% 이상이면 직선으로 본다."""
    rows = interior[iy1:iy2 + 1]
    if rows.shape[0] < 10:
        return False, False
    left, right = [], []
    for row in rows:
        xs = np.where(row > 0)[0]
        if len(xs):
            left.append(xs[0]); right.append(xs[-1])
    if not left:
        return False, False
    left, right = np.array(left), np.array(right)
    l_straight = (np.abs(left - left.min()) <= 2).mean() >= 0.45
    r_straight = (np.abs(right - right.max()) <= 2).mean() >= 0.45
    return bool(l_straight), bool(r_straight)


def outline_thickness(gray: np.ndarray, interior: np.ndarray, max_t: int = 10) -> int:
    """말풍선 내부 마스크 바깥으로 1px씩 띠를 넓히며 어두운 픽셀 비율이 절반 이상인 동안을
    테두리 두께로 본다."""
    prev = interior
    t = 0
    for k in range(1, max_t + 1):
        cur = cv2.dilate(interior, np.ones((3, 3), np.uint8), iterations=k)
        band = cv2.bitwise_and(cur, cv2.bitwise_not(prev))
        px = gray[band > 0]
        if len(px) == 0 or (px < 128).mean() < 0.5:
            break
        t = k
        prev = cur
    return max(2, t)


def flat_interior(mask: np.ndarray, lum: np.ndarray, boxes: np.ndarray, max_t: int = 25,
                  ring_ok: float = 0.85, flat_tol: float = 20, flat_ok: float = 0.97
                  ) -> tuple[np.ndarray, float] | None:
    """분할 모델 말풍선 마스크에서 테두리 선을 뺀 안쪽(bool)과 바탕 밝기. 바탕이 평평하지 않으면 None.

    가장자리에서 1px 씩 안으로 들어가며, 고리 픽셀의 ring_ok 이상이 바탕색에 가까워지는 첫 깊이를 테두리
    두께로 본다. 손글씨 말풍선처럼 테두리가 굵거나 들쭉날쭉해도 맞춰진다. 글자 상자(boxes)를 뺀 안쪽의
    flat_ok 이상이 바탕색과 flat_tol 안이어야 평평하다고 본다 — 반투명·그라데이션·망점·그림이 비치는
    말풍선은 여기서 빠진다. mask·lum·boxes 는 같은 크롭 크기."""
    dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
    deep = dist > min(max_t + 5, 0.6 * float(dist.max()))
    if deep.sum() < 100:
        return None
    bg = float(np.median(lum[deep]))
    t = None
    for d in range(1, max_t + 1):
        ring = (dist > d - 1) & (dist <= d)
        if ring.sum() < 20:
            continue
        if (np.abs(lum[ring] - bg) < 25).mean() > ring_ok:
            t = d
            break
    if t is None:
        return None
    inner = dist > t + 1
    rest = inner & ~boxes
    if rest.sum() <= 100 or (np.abs(lum[rest] - bg) < flat_tol).mean() <= flat_ok:
        return None
    return inner, bg


DARKENED = 40           # 메운 자리가 말풍선 바탕보다 이만큼 어두워졌으면 다시 메운다


class Eraser:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._lama = None

    def _lama_model(self):
        """지우기 모델. lama_large(만화용, 기본) 또는 big_lama(simple-lama-inpainting, 예전 기본)."""
        if self._lama is None:
            if self.cfg.erase.lama_model == "big_lama":
                from simple_lama_inpainting import SimpleLama

                simple = SimpleLama()
                self._lama = lambda img, mask: np.array(
                    simple(Image.fromarray(img), Image.fromarray(mask)).convert("RGB"))
            else:
                from .lama import LamaLarge, weights_path

                self._lama = LamaLarge(weights_path(self.cfg.abs(self.cfg.paths.models_dir),
                                                    self.cfg.erase.lama_repo))
        return self._lama

    def _run_size(self) -> int:
        """LaMa 를 돌릴 페이지 긴 변(0 이면 원래 크기).

        lama_size(흔히 1024)는 big-lama 가 큰 자리에서 원문 글자를 유령처럼 남겨서 줄여 돌리던 우회책이다.
        lama_large 는 그 문제가 없고 줄이면 흐려지기만 해서, 언제나 lama_large_size(2048) 까지 원래대로 돌린다.
        표지·손글씨 자리처럼 잠깐 lama_size 를 바꾸는 곳도 lama_large 에서는 이 값을 따른다."""
        e = self.cfg.erase
        return e.lama_large_size if e.lama_model != "big_lama" else e.lama_size

    def clean(self, image: Image.Image, page: Page) -> Image.Image:
        """모든 render 대상 영역의 원문을 지운 이미지를 돌려준다."""
        img = np.array(image.convert("RGB"))
        h, w = img.shape[:2]
        lama_mask = np.zeros((h, w), np.uint8)
        e = self.cfg.erase
        src = img.copy()                     # 말풍선 테두리를 원본에서 되살리고, 닫힌 테두리 안의 획을 고를 때 쓴다
        src_lum = _lum(src)

        plates: dict[int, np.ndarray] = {}         # id(r) → 남길 검은 얼룩
        for r in page.regions:
            if r.plate and r.render and not r.lettering:
                m = blot(src_lum, r.box)
                if m is None:
                    r.plate = False
                else:
                    plates[id(r)] = m
        veils: dict[int, Veiled] = {}              # id(r) → 반투명 판 글의 획. 판은 두고 획만 지운다
        for r in page.regions:
            if r.veil and r.render and not r.lettering:
                if v := veil_look(src, r):
                    veils[id(r)] = v
                else:
                    r.veil = False
        own = plates.keys() | veils.keys()         # 자리와 지울 획을 스스로 아는 글
        if self.cfg.render.free_place:
            free_false_bubbles(page, img)

        # 기울기는 지우기 전 원본에서 잰다 (지우는 도중에는 이웃 글자가 이미 사라져 있을 수 있다)
        orig_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        if self.cfg.render.hand_dialogue:
            for r in page.regions:                # 획 굵기로 손글씨 후보를 고르고 인쇄 글꼴과 견줘 확정한다
                if r.render and not r.lettering and id(r) not in own and r.kind == "bubble_text" and (r.style == "hand" or r.erase == "lama"):
                    is_handwritten(orig_gray, r)
        pixel_style_check(orig_gray, page)        # 획이 고른 글자는 모델 판정과 달라도 인쇄체로
        col_colors: dict[int, tuple] = {}          # id(r) → 열로 잰 (채움 색, 둘레 색)
        see_through: dict[int, tuple] = {}         # 비치는 말풍선 글의 (채움 색, 둘레 색). 지우는 방법은 바꾸지 않는다
        tmask = text_mask(page.layout, (h, w)) if self.cfg.layout.erase else None
        seg_bubbles = bubble_masks(page.layout, (h, w)) if tmask is not None else []
        slanted = self._slanted(page, orig_gray)   # id(r) → 기운 가로 글줄(핸드폰 화면의 채팅, 간판, 쪽지)
        for r in page.regions:
            r.angle, r.rot_box = 0.0, None
            if id(r) in own:
                r.writing, r.glyph_px = "auto", None
                continue
            if id(r) in slanted:
                r.writing, r.angle, r.glyph_px = "auto", slanted[id(r)].angle, round(1.1 * slanted[id(r)].glyph)
                continue
            r.writing, r.glyph_px, colors = _free_columns(img, r, self.cfg)
            if colors:
                col_colors[id(r)] = colors
            if r.render and r.kind == "bubble_text" and r.erase in ("lama", "white"):
                # 비치는 말풍선: 획 측정은 흰 외곽선을 글자로 보므로 열로 잰 색을 쓴다
                x1, y1, x2, y2 = _clip(r.box, w, h, 0)
                cols, _ = find_columns(img[y1:y2, x1:x2])
                if cols and (r.erase == "lama" or _tinted(*dominant_colors(cols))):
                    see_through[id(r)] = dominant_colors(cols)
            if r.writing == "hcols":
                continue                            # 똑바로 쓴다 (세로 열은 기울기를 재지 않는다)
            # 기울기는 글줄에서 나온다. 기호를 뺀 글자가 3자 미만이면('ん♡') 글줄이라 할 수 없다
            if (r.render and r.erase != "none" and self.cfg.render.follow_angle
                    and len(re.findall(r"\w", r.text_ja)) >= 3):
                try:
                    r.angle = text_angle(orig_gray, r.box)
                except Exception as ex:  # noqa: BLE001
                    page.warnings.append(f"기울기 측정 실패 (id={r.id}): {ex}")

        for r in page.regions:
            if r.lettering:
                continue                            # 손글씨 식자 영역은 검수가 정한 모양·색을 그대로 둔다
            r.body_box, r.target_box, r.widened = None, None, False
            r.text_rgb, r.outline_rgb, r.weight, r.weight_ratio = None, None, "regular", None
            if not r.render or r.erase == "none":
                continue
            if id(r) in plates:
                r.style, r.handwritten, r.text_color = "hand", True, "black"
                r.target_box = inner_box(plates[id(r)], r.box)
                continue
            if v := veils.get(id(r)):
                r.style, r.handwritten, r.text_color = "hand", True, "outline"
                r.text_rgb, r.outline_rgb, r.target_box = v.fill, v.outline, write_box(v)
                lama_mask[v.mask] = 255
                continue
            if self.cfg.render.match_color or self.cfg.render.match_style:
                try:
                    measure_text_style(img, r, self.cfg.render.bold_stroke_ratio)
                except Exception as ex:  # noqa: BLE001
                    page.warnings.append(f"스타일 측정 실패 (id={r.id}): {ex}")
            if self.cfg.render.match_color and id(r) not in col_colors:
                _columns_color(img, r)
            if id(r) in col_colors:
                fill, halo, ncols = col_colors[id(r)]
                # 여러 열이 일정한 간격으로 늘어선 글, 글자마다 흰 외곽선을 두른 글은 조판한 인쇄체다.
                # 흰 외곽선을 두른 굵은 인쇄체는 획 측정이 외곽선에 흔들려(test02 320쪽: 굵기 비율 1.51)
                # 손글씨로 판정되고, 펜 글씨체로 가늘고 작게 그려졌다
                if r.style == "hand" and (ncols >= 2 or _is_white(halo)):
                    r.style = "gothic"
                    r.notes = (r.notes + " 글꼴:조판 글씨→인쇄체").strip()
            if id(r) in col_colors and self.cfg.render.match_color:
                r.text_rgb = fill
                # 둘레가 글자와 밝기가 크게 다를 때만 외곽선으로 본다(같으면 그냥 배경)
                lum = lambda c: 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]  # noqa: E731
                r.outline_rgb = halo if halo and abs(lum(halo) - lum(fill)) > 80 else None
            if id(r) in see_through and self.cfg.render.match_color:
                r.text_rgb, r.outline_rgb = see_through[id(r)]
            with _only_line(slanted.get(id(r)), img, lama_mask):
                # 닫힌 테두리 안에 든 글은 획만 지운다. 둘레의 흰색은 외곽선이 아니라 말풍선 바탕이다
                # 보탠 말풍선(BUBBLE_NOTE)은 분할 모델이 말풍선도 글자도 못 본 곳이 많아 상자째 지워져 말풍선이 사라졌다
                closed = None
                if tmask is not None and r.kind == "free_text" and r.erase == "lama":
                    closed = closed_strokes(src_lum, r.box, tmask, stroke_grow(src_lum))
                elif tmask is not None and BUBBLE_NOTE in r.notes and bubble_for(r.box, seg_bubbles) is None:
                    from .lettering import closed_inside, erase_mask
                    inside = closed_inside(src, r, page.layout)
                    closed = (erase_mask(src, [r], page.layout) > 0,
                              np.zeros((h, w), bool) if inside is None else inside)
                if closed:
                    spot = closed[0].astype(np.uint8) * 255
                    paint_flat(src, img, spot, closed[1])       # 칠한 자리는 spot 에서 빠진다
                    np.maximum(lama_mask, spot, out=lama_mask)
                    continue
                # 그림 위 글자의 흰 외곽선 띠까지 지운다. 띠를 남기면 원문 모양의 흰 얼룩이 남는다
                # (긴 세로 글뿐 아니라 짧은 세로 글도 마찬가지다)
                halo_m = None
                if e.lama and (r.kind == "free_text" or r.erase == "lama"):
                    halo = col_colors[id(r)][1] if id(r) in col_colors else _halo_color(img, r)
                    halo_m = _halo_mask(img, r, halo, e.lama_dilate, check_bg=r.writing != "hcols")
                tight = None
                if e.lama and tmask is not None and r.kind == "free_text":
                    tight = _outline_limit(src, r, tmask)
                if halo_m is not None:
                    if tight is not None:
                        halo_m = halo_m * tight
                    np.maximum(lama_mask, halo_m, out=lama_mask)
                if halo_m is not None and r.writing == "hcols":
                    pass                                # 열로 찾은 글자 + 외곽선이 전부다
                elif id(r) in col_colors and _fill_in_halo(img, r, col_colors[id(r)][1]):
                    pass                                # 흰 외곽선은 두고 글자만 지웠다
                elif r.erase == "white":
                    erase_bubble_text(img, r, e.bubble_padding,
                                      lama_mask=lama_mask if e.lama else None, tmask=tmask,
                                      bmask=bubble_for(r.box, seg_bubbles) if tmask is not None else None)
                elif r.erase == "lama":
                    x1, y1, x2, y2 = _clip(r.box, w, h, e.lama_dilate)
                    art = _art_text_mask(orig_gray, r.box, e.lama_dilate, (x1, y1, x2, y2))
                    if tmask is not None:
                        tb = (r.box[0] - x1, r.box[1] - y1, r.box[2] - x1, r.box[3] - y1)
                        g = orig_gray[y1:y2, x1:x2].astype(np.float32)
                        ring = np.ones(g.shape, bool); ring[3:-3, 3:-3] = False
                        cut = limit_to_text(art, tmask[y1:y2, x1:x2], tb, _halo_px(r) + e.lama_dilate,
                                            g, float(np.median(g[ring])) if ring.any() else None)
                        art = cut if cut is not None else art
                    if tight is not None:
                        art = art * tight[y1:y2, x1:x2]
                    lama_mask[y1:y2, x1:x2] = np.maximum(lama_mask[y1:y2, x1:x2], art)

        page_weight_check(page, self.cfg.render.bold_stroke_ratio)

        if lama_mask.any() and e.lama:
            try:
                filled = self._inpaint(img, lama_mask)
                self._relight(img, filled, lama_mask, page)
                img = filled
            except Exception as ex:  # noqa: BLE001
                page.warnings.append(f"LaMa 인페인팅 실패, 흰색으로 대체: {ex}")
                img[lama_mask > 0] = 255
        elif lama_mask.any():
            img[lama_mask > 0] = 255

        fill_flat(img, page, lama_mask)
        if e.bubble_wipe and tmask is not None and seg_bubbles:
            try:
                self._wipe_bubbles(img, src, page, seg_bubbles, tmask)
            except Exception as ex:  # noqa: BLE001
                page.warnings.append(f"말풍선 안쪽 칠하기 실패, 글자만 지운 채로 둠: {ex}")

        for m in plates.values():           # 이웃 글을 지우다 깎인 얼룩까지 원본에서 되살리고 글자만 지운다
            img[m] = src[m]
            wipe(img, m)

        # 말풍선 본체를 재서 글자 상자의 기준으로 삼는다. 넓히기를 끄더라도 이건 필요하다
        # (탐지기가 준 bubble_box 는 꼬리·뿔까지 감싸서 중심이 본체와 어긋난다).
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        tilted: dict[int, tuple[float, float, float, float]] = {}     # id(r) → 세운 말풍선 상자
        bubbles = bubble_masks(page.layout, (h, w)) if self.cfg.layout.body else []
        for r in page.regions:
            if id(r) in own or not (r.render and r.erase == "white" and r.kind == "bubble_text"):
                continue
            try:
                # 분할 모델이 잡은 말풍선이 있으면 그 윤곽을 쓴다. 색으로 채워 나가면 망점·반투명·빗금에서
                # 막히거나 샌다. 모델 마스크는 테두리 선까지 덮으므로 조금 깎아 안쪽만 남긴다
                interior = bubble_interior(gray, r, e.flood_tolerance)
                body = self._measure_body(r, interior)
                seg = bubble_for(r.box, bubbles)
                if seg is not None:
                    interior, body = self._pick_body(r, interior, body, seg)
                if body and e.widen_bubbles and r.text_ko.strip() and id(r) not in slanted:
                    self._widen(img, gray, r, page, interior, body)
                if r.angle and interior is not None and r.body_box and not r.widened:
                    center = ((r.box[0] + r.box[2]) / 2, (r.box[1] + r.box[3]) / 2)
                    rb = rotated_body(interior, center, r.angle, self.cfg.render.bubble_fit,
                                      self.cfg.render.bubble_inner_margin / 2)
                    if rb:
                        tilted[id(r)] = rb
            except Exception as ex:  # noqa: BLE001
                page.warnings.append(f"말풍선 넓히기 실패 (id={r.id}): {ex}")
        for r in page.regions:
            if r.render and r.kind == "bubble_text" and r.erase == "lama" and not r.lettering and id(r) not in own:
                r.body_box = list(r.box)            # 비치는 말풍선은 안쪽을 잴 수 없다. 원문 글자가 차지한 자리는 테두리에 닿지 않는다
        # 어두운 판에 가로로 쓴 흰 글은 원문 상자에 그대로 쓴다. 제목과 본문이 한 말풍선 상자에 들면 둘 다 그 가운데로
        # 몰려 겹쳤다(Takeda SS 2편 009쪽: 제목이 356px 아래로)
        for r in page.regions:
            if r.render and r.erase != "none" and not r.lettering and id(r) not in own:
                x1, y1, x2, y2 = _clip(r.box, w, h, 0)
                if light_rows_on_dark(src[y1:y2, x1:x2]):
                    r.target_box, r.body_box, r.text_color = [x1, y1, x2, y2], None, "white"
                    # 노란 글씨처럼 밝고 색이 있는 글은 잰 색을 그대로 둔다
                    if not (r.text_rgb and max(r.text_rgb) - min(r.text_rgb) > 40 and sum(r.text_rgb) > 384):
                        r.text_rgb = [255, 255, 255]
                    r.outline_rgb = None
        assign_target_boxes(page, self.cfg)
        for r in page.regions:                    # 그림 위 이웃 글과 상자가 겹쳐도 판 글은 판을 다 쓴다(C101 016쪽: 절반만 썼다)
            if v := veils.get(id(r)):
                r.target_box = write_box(v)
        try:
            assign_polygons(page, self.cfg, gray)
        except Exception as ex:  # noqa: BLE001
            page.warnings.append(f"폴리곤 배치 실패, 네모로 둠: {ex}")
            for r in page.regions:
                r.poly = None
        self._assign_rot_boxes(page, orig_gray, tilted, slanted, gray)
        return Image.fromarray(img)

    def _slanted(self, page: Page, gray: np.ndarray) -> dict[int, TiltedLines]:
        """그릴 글 가운데 기운 가로 글줄. {id(r): 글줄}"""
        if not self.cfg.render.follow_angle:
            return {}
        todo = {id(r): (r.box, len(re.findall(r"\w", r.text_ja))) for r in page.regions
                if r.render and r.erase != "none" and not r.lettering and not r.says}
        try:
            return page_tilts(gray, todo)
        except Exception as ex:  # noqa: BLE001
            page.warnings.append(f"기운 글줄 측정 실패: {ex}")
            return {}

    def _wipe_bubbles(self, img: np.ndarray, src: np.ndarray, page: Page,
                      bubbles: list[tuple[list[int], np.ndarray]], tmask: np.ndarray) -> int:
        """바탕이 평평한 말풍선은 안쪽을 통째로 바탕색 한 가지로 칠한다(제자리). 칠한 말풍선 수를 돌려준다.

        글자 획만 따라 지우면 획 둘레에 옅은 자국이 남고, 작은 손글씨 말풍선은 테두리 선까지 글자 근처로
        잡혀 지워졌다(Sei Shoujo Gakuen 2). 그래서 말풍선 자리는 원본에서 다시 시작해 테두리를 되살리고,
        테두리 안쪽만 칠한다. 단, 테두리 띠(안쪽 밖)에 있는 모델 글자 근처는 되살리지 않고 지운 결과를
        둔다 — 좁은 꼬리·뾰족한 끝은 안쪽에 들지 못해, 다 되살리면 거기 걸친 글자가 다시 나타났다(057쪽).
        원본으로 두는 글(그리지 않거나 erase=none, 손글씨 식자 자리)의 상자는 건드리지 않는다. 영역이 되지 않은
        분할 모델 글자·효과음(말풍선 가장자리에 걸친 손글씨 효과음 — Haruhisky アオハルトラレ2 'びくっ')도
        지금까지 지우지 않았으므로 그대로 둔다."""
        h, w = img.shape[:2]
        lum = _lum(src)
        keep = np.zeros((h, w), bool)
        boxes = np.zeros((h, w), bool)
        erasing = []
        for r in page.regions:
            x1, y1, x2, y2 = r.box
            boxes[max(0, y1 - 6):y2 + 6, max(0, x1 - 6):x2 + 6] = True
            if not r.render or r.erase == "none":
                keep[max(0, y1 - 4):y2 + 4, max(0, x1 - 4):x2 + 4] = True
            else:
                erasing.append(r.box)
        lone = np.zeros((h, w), np.uint8)       # 어느 지울 영역에도 들지 않은 모델 글자
        for it in page.layout or []:
            if it["cls"] not in ("text", "onomatopoeia"):
                continue
            ix1, iy1, ix2, iy2 = it["box"]
            area = max(1, (ix2 - ix1) * (iy2 - iy1))
            cov = max((max(0, min(ix2, b[2]) - max(ix1, b[0])) * max(0, min(iy2, b[3]) - max(iy1, b[1]))
                       for b in erasing), default=0)
            if cov < 0.3 * area:
                cv2.fillPoly(lone, [np.array(p, np.int32) for p in it["polys"]], 255)
        if lone.any():
            keep |= cv2.dilate(lone, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) > 0
        near_text = cv2.dilate(tmask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
        done: list[np.ndarray] = []
        n = 0
        for r in page.regions:
            if not (r.render and r.kind == "bubble_text" and r.erase == "white"):
                continue
            m = bubble_for(r.box, bubbles)
            if m is None or any(m is d for d in done):
                continue
            done.append(m)
            bx, by, bw, bh = cv2.boundingRect(m)
            x1, y1, x2, y2 = max(0, bx - 8), max(0, by - 8), min(w, bx + bw + 8), min(h, by + bh + 8)
            c = (slice(y1, y2), slice(x1, x2))
            mc = m[c]
            got = flat_interior(mc, lum[c], boxes[c])
            if got is None:
                continue
            inner, bg = got
            k = keep[c]
            inner &= ~k
            bg_px = inner & ~boxes[c]
            col = np.median(src[c][bg_px if bg_px.any() else inner], axis=0).astype(np.uint8)
            zone = cv2.dilate(mc, np.ones((5, 5), np.uint8)) > 0
            nt = near_text[c]
            # 테두리가 군데군데 굵으면(손글씨 말풍선) 굵은 곳이 '안쪽'에 든다. 안쪽 밖 테두리와 이어진 짙은
            # 획은 테두리로 보고 칠하지 않는다. 원본으로 되살리는 것은 글자 근처를 거치지 않고 테두리와 이어진
            # 것뿐이다. 글자를 거쳐 이어진 것(테두리에 닿은 글자, 모델이 놓친 탁점)은 지운 결과를 둔다
            # (Eda 肉園 060쪽 손글씨 말풍선: 다 되살리면 탁점이, 다 칠하면 테두리가 깎였다)
            dark = (np.abs(lum[c] - bg) > 40) & zone
            back = zone & ~inner & ~k & ~nt
            for d in (dark & ~nt, dark):
                n_lab, lab = cv2.connectedComponents(d.astype(np.uint8), connectivity=8)
                if n_lab > 1:
                    touch = np.unique(lab[d & ~inner])
                    edge = np.isin(lab, touch[touch > 0]) & inner
                    if d is not dark:
                        back |= edge & ~k             # 테두리와 바로 이어진 굵은 테두리: 원본대로
                    inner &= ~edge                    # 둘 다 칠하지 않는다
            out = img[c]
            out[back] = src[c][back]            # 테두리 선은 원본대로
            out[inner] = col                    # 안쪽은 통째로 바탕색
            n += 1
        return n

    def _lama_run(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """LaMa 한 번. 모델은 8의 배수로 덧대어 돌리므로 결과를 원래 크기로 잘라 낸다.

        예전에는 덧댄 결과를 cv2.resize 로 원래 크기에 맞췄다. 그러면 페이지 크기가 8의 배수가 아닐 때
        지우지 않은 곳까지 페이지 전체가 몇 px 늘어나 흐려지고 어긋났다."""
        import torch

        h, w = mask.shape
        model = self._lama_model()
        try:
            out = model(img, mask)
        except torch.cuda.OutOfMemoryError:
            # Ollama 가 VRAM 을 쥐고 있으면 큰 페이지에서 모자랄 수 있다. 긴 변 1024 로 줄여 한 번 더 하고
            # (그 호출이 또 모자라면 거기서 CPU 로 넘어간다), 이미 1024 이하면 바로 CPU 로 한다(느리지만 끝은 난다)
            torch.cuda.empty_cache()
            if max(h, w) > 1024:
                s = 1024 / max(h, w)
                sw, sh = max(8, round(w * s)), max(8, round(h * s))
                small_m = (cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8) * 255
                small = self._lama_run(cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA), small_m)
                return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
            if not hasattr(model, "to"):
                raise
            model.to("cpu")
            try:
                out = model(img, mask)
            finally:
                model.to("cuda")
        if out.shape[0] < h or out.shape[1] < w:
            return cv2.resize(out, (w, h))
        return out[:h, :w]

    def _blend(self, dst: np.ndarray, src: np.ndarray, mask: np.ndarray) -> None:
        """src 에서 mask 자리만 dst 로 옮긴다(제자리). lama_feather 만큼 바깥으로 흐리게 섞어 경계를 숨긴다.
        mask 안쪽은 언제나 src 그대로다(원문 글자가 비쳐 나오지 않게)."""
        f = self.cfg.erase.lama_feather
        m = (mask > 0).astype(np.float32)
        if f > 0:
            k = 2 * f + 1
            a = cv2.GaussianBlur(cv2.dilate(m, np.ones((k, k), np.uint8)), (0, 0), f / 2)
            m = np.maximum(m, a)
        m = m[..., None]
        dst[:] = (src.astype(np.float32) * m + dst.astype(np.float32) * (1 - m) + 0.5).astype(np.uint8)

    def _relight(self, before: np.ndarray, after: np.ndarray, mask: np.ndarray, page: Page) -> None:
        """비치는 말풍선이 메운 뒤 검게 변했으면 안쪽만 밝은 바탕으로 다시 메운다(after 를 고친다).

        말풍선을 거의 채운 큰 손글씨를 지우면 남는 바탕이 얼마 없어, 메우는 모델이 말풍선 밖의 어두운 그림을 끌어왔다
        (C100 Blue 13쪽). 글자의 흰 외곽선 사이로 보이던 바탕과 테두리는 원본을 살리고, 말풍선 밖을 바탕색으로 바꿔
        보여 주며 나머지를 다시 메운 뒤, 테두리 안쪽만 옮긴다."""
        h, w = mask.shape
        letters = text_mask(page.layout, (h, w))
        if letters is None:
            return
        boxes: list[list[int]] = []
        tints = [(np.array(r.text_rgb), r.box) for r in page.regions
                 if r.render and r.erase == "lama" and r.text_rgb and max(r.text_rgb) - min(r.text_rgb) > 40
                 and max(r.text_rgb) <= 120]
        clear = [_clip(r.bubble_box, w, h, 0) for r in page.regions
                 if r.render and r.kind == "bubble_text" and r.erase == "lama" and r.bubble_box and not r.lettering]
        for x1, y1, x2, y2 in clear:
            hole, low = mask[y1:y2, x1:x2] > 0, before[y1:y2, x1:x2].min(2)
            pale = (low > 185) & (low < 246)        # 글자의 외곽선은 순백이다
            if hole.mean() < 0.3 or pale.mean() < 0.02:
                continue
            if np.median(after[y1:y2, x1:x2].min(2)[hole]) < np.median(low[pale]) - DARKENED:
                boxes.append([x1, y1, x2, y2])
        # 글자로 꽉 차 제 바탕이 안 남은 말풍선은 맞붙은 말풍선의 바탕을 따른다
        boxes += [list(c) for c in clear if list(c) not in boxes and any(_touch(c, b) for b in boxes)]
        # 겹친 말풍선은 함께 메운다. 따로 메우면 뒤의 것이 앞의 것을 덮는다
        i = 0
        while i < len(boxes):
            j = next((j for j in range(i + 1, len(boxes)) if _touch(boxes[i], boxes[j])), None)
            if j is None:
                i += 1
                continue
            a, b = boxes[i], boxes.pop(j)
            boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
            i = 0
        for b in boxes:
            x1, y1, x2, y2 = _clip(b, w, h, 24)
            crop, erased = before[y1:y2, x1:x2], mask[y1:y2, x1:x2] > 0
            low = crop.min(2)
            ink = crop.max(2) <= 90                 # 검은 테두리 선만. 덜 지워진 색 글자는 선으로 이어 그리지 않게 뺀다
            # 진한 초록 (20,90,33) 글자는 이 밝기에 걸쳐, 지운 획이 점으로 되살아났다. 이 자리 글의 색을 띤 픽셀은 뺀다
            tinted = crop.max(2).astype(int) - crop.min(2) > 40
            for color, box in tints:
                if _touch(list(box), list(b)):
                    ink &= ~(tinted & (np.abs(crop.astype(int) - color).max(2) <= 30))
            clear_of = cv2.dilate(letters[y1:y2, x1:x2], np.ones((9, 9), np.uint8)) == 0
            # 외곽선 가장자리의 섞인 색까지 살리면 글자 모양 얼룩이 비친다
            off_halo = cv2.dilate((low >= 246).astype(np.uint8), np.ones((11, 11), np.uint8)) == 0
            real = ((low > 185) & off_halo | ink) & clear_of
            hole = erased & (cv2.morphologyEx(real.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) == 0)
            pale = ~hole & (low > 185)
            shown = crop.copy()
            shown[~hole & ~pale & ~ink] = np.median(crop[pale], axis=0)
            res = self._lama_run(shown, hole.astype(np.uint8) * 255)
            # 남은 그림에서 번져 나가 이어 그린 테두리 선에서 만나게 해 안팎을 가른다
            marks = np.zeros(hole.shape, np.int32)
            # 말풍선 안에도 비친 그림이 있으므로 색이 아니라 테두리 선으로 나뉜 덩어리마다 본다
            n, lab = cv2.connectedComponents((~hole & ~ink).astype(np.uint8), connectivity=4)
            size = np.bincount(lab.ravel(), minlength=n)
            share = np.bincount(lab.ravel(), weights=pale.ravel(), minlength=n) / np.maximum(size, 1)
            edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
            for k in range(1, n):
                if share[k] >= 0.3 and size[k] >= 20:
                    marks[lab == k] = 2
                elif k in edge:
                    marks[lab == k] = 1
            cv2.watershed(np.ascontiguousarray(res), marks)
            res[~hole] = crop[~hole]
            inside = (((marks == 2) | ink & ~hole) & erased).astype(np.uint8)
            inside[max(0, b[3] - y1):], inside[:, max(0, b[2] - x1):] = 0, 0
            inside[:b[1] - y1], inside[:, :b[0] - x1] = 0, 0
            self._blend(after[y1:y2, x1:x2], res, inside)

    def _inpaint(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """mask(0/255) 자리를 LaMa 로 메운 이미지. 지우지 않은 픽셀은 원본 그대로 둔다.

        lama_size 를 주면 페이지를 긴 변이 그만큼이 되게 줄여서 메우고, 메운 자리만 원래 크기로 되돌려 붙인다.
        LaMa 는 메울 자리가 몇십 px 폭일 때 잘 메운다. 큰 페이지(1440x1920)를 그대로 넣으면 흰 외곽선 띠처럼 두꺼운
        마스크에서 흰 얼룩·회색 줄이 남았다(Munashimujou 005쪽). 실험한 다섯 방식 중 '페이지 통째로 1024'만 두 쪽 모두
        좋았다 — 지울 자리 주변만 잘라 돌리면 물방울 무늬 바탕에서 반복 무늬 단서를 잃고 하얀 줄무늬로 뭉갰다
        (Hayashi 0043쪽), 잘라도 원래 해상도면 005쪽 얼룩이 그대로였다."""
        e = self.cfg.erase
        h, w = mask.shape
        size = self._run_size()
        scale = size / max(h, w) if size > 0 else 1.0
        if scale < 1.0:
            sw, sh = max(8, round(w * scale)), max(8, round(h * scale))
            # 마스크는 면적 평균 뒤 0 초과를 모두 넣는다 — 줄이면서 가는 획이 빠지지 않게(조금 두꺼워지는 쪽)
            small_m = (cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8) * 255
            res = self._lama_run(cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA), small_m)
            res = cv2.resize(res, (w, h), interpolation=cv2.INTER_CUBIC)
        else:
            res = self._lama_run(img, mask)
        out = img.copy()
        self._blend(out, res, mask)
        return out

    def _assign_rot_boxes(self, page: Page, gray: np.ndarray,
                          tilted: dict[int, tuple[float, float, float, float]],
                          slanted: dict[int, TiltedLines], cleaned: np.ndarray) -> None:
        """기운 글자의 배치 상자(세운 좌표)를 정한다. 못 정하면 각도를 0 으로 돌려 똑바로 그린다.

        말풍선 안: 말풍선을 글자 각도만큼 세워서 잰 본체. 단, 겹침 처리(_stack_overlapping)가
        배치 상자를 잘랐다면 한 말풍선을 여러 영역이 나눠 쓰는 경우라 세운 본체를 통째로 쓸 수 없다.
        기운 가로 글줄(slanted): 원문 글줄이 놓였던 자리 그대로. 글을 지운 그림(cleaned)에서 채팅 말풍선 안쪽이
        잡히면 그 안에서 넓힌다. 이웃을 피해 줄인 target_box 는 쓰지 않는다 — 비스듬한 채팅은 똑바른 상자끼리는
        겹쳐도 글끼리는 떨어져 있어, 그 상자에 맞추면 글이 옆으로 밀리거나 각도를 잃었다.
        말풍선 밖: 기운 글자 덩어리를 세운 크기에, 이웃을 보고 넓혀 준 폭(target_box - box)을 더한다."""
        rc = self.cfg.render
        for r in page.regions:
            if not r.angle:
                continue
            if id(r) in slanted:
                t = slanted[id(r)]
                w, h = line_room(cleaned, r.box, t, rc.bubble_inner_margin) or (t.w, t.h)
                r.rot_box = [round(v, 1) for v in (t.cx, t.cy, w, h)]
                r.poly, r.group = None, None        # 겹친 말풍선 배치는 똑바른 글을 위한 것이다
                continue
            if not r.render or not r.target_box or r.widened:
                r.angle = 0.0
                continue
            if r.kind == "bubble_text" and (r.body_box or r.bubble_box):
                rb = tilted.get(id(r))
                untouched = r.target_box == _bubble_inner_box(r, rc.bubble_inner_margin, page.width, page.height)
                if rb and untouched:
                    r.rot_box = [round(v, 1) for v in rb]
                else:
                    r.angle = 0.0
                continue
            ext = rotated_extent(gray, r.box, r.angle)
            if not ext:
                r.angle = 0.0
                continue
            fit = _rotated_fit(r.target_box, ext[2] + (r.target_box[2] - r.target_box[0]) - (r.box[2] - r.box[0]),
                               ext[3], r.angle)
            if fit is None:
                r.angle = 0.0
                continue
            r.rot_box = [round(v, 1) for v in fit]

    def _pick_body(self, r: Region, flood: np.ndarray | None, flood_body, seg: np.ndarray):
        """색 채우기로 잰 본체와 분할 모델 윤곽으로 잰 본체 중 넓은 쪽을 쓴다. (고른 안쪽 마스크, 본체)

        모델은 망점·반투명·빗금에 막히지 않아, 색 채우기가 막혀 작게 잡힌 말풍선에서 넓은 자리를 준다
        (작품 6종 표본 283개 중 10개가 15% 넘게 커졌고 대부분 나아짐: Kamaboko 09쪽 'イク…ッ' 22 → 32px).
        반대로 모델 마스크는 말풍선 안쪽에 딱 붙어, 모델 쪽이 더 좁을 때 그것을 쓰면 글자만 작아졌다
        (12개가 13% 넘게 작아졌고 대부분 나빠짐: 33쪽 'さて…' 32 → 21px). 그래서 모델은 넓힐 때만 쓴다.
        색 채우기가 새서 커지는 경우는 _center_on_text 가 말풍선 상자 안으로 자른다."""
        flood_box = r.body_box
        k = max(2, int(min(r.box[2] - r.box[0], r.box[3] - r.box[1]) * 0.03))
        seg_in = cv2.erode(seg, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
        seg_body = self._measure_body(r, seg_in, trusted=True)
        seg_box = r.body_box
        # 붙은 말풍선을 한 마스크로 잡으면 본체가 옆 말풍선까지 뻗는다(Sevengar 139쪽: 글이 왼쪽 말풍선으로
        # 넘어가 앞부분이 잘림). 탐지기가 이 글에 붙여 준 말풍선 상자 안으로 자른다
        if seg_box is not None and r.bubble_box:
            bb = r.bubble_box
            seg_box = [max(seg_box[0], bb[0]), max(seg_box[1], bb[1]), min(seg_box[2], bb[2]), min(seg_box[3], bb[3])]
            if seg_box[2] - seg_box[0] < 10 or seg_box[3] - seg_box[1] < 10:
                seg_box = None
            r.body_box = seg_box
        area = lambda b: (b[2] - b[0]) * (b[3] - b[1]) if b else 0  # noqa: E731
        # 붙어 있는 두 말풍선을 모델이 한 마스크로 잡으면 안쪽 사각형이 옆 말풍선에 잡힌다(Toropucchi 28쪽:
        # 'よぉ〜っし' 가 옆 말풍선으로 넘어가 그려짐). 원문 글자 상자 중심을 품지 않으면 쓰지 않는다
        cx, cy = (r.box[0] + r.box[2]) / 2, (r.box[1] + r.box[3]) / 2
        holds = seg_box is not None and seg_box[0] <= cx <= seg_box[2] and seg_box[1] <= cy <= seg_box[3]
        if holds and area(seg_box) > area(flood_box):
            return seg_in, seg_body
        r.body_box = flood_box
        return flood, flood_body

    def _measure_body(self, r: Region, interior: np.ndarray | None, trusted: bool = False
                      ) -> tuple[int, int, int, int] | None:
        """말풍선 내부 마스크에서 본체 사각형을 재어 r.body_box 에 넣는다.

        flood fill 이 글자 획 안에 갇히거나(아주 작은 마스크) 말풍선 밖으로 크게 새면 믿을 수 없으므로
        글자 박스 넓이의 절반은 넘어야 인정한다."""
        r.body_box = None
        if interior is None:
            return None
        area = int((interior > 0).sum())
        box_area = max(1, (r.box[2] - r.box[0]) * (r.box[3] - r.box[1]))
        if area < 0.5 * box_area:
            return None                                # 글자 박스보다 작은 영역이면 말풍선 내부가 아니다
        body = bubble_body(interior)
        if body is None or body[2] - body[0] < 10 or body[3] - body[1] < 10:
            return None
        # 본체는 원문 글자를 품고 있어야 한다. 글자 상자와 거의 안 겹치면 엉뚱한 곳(말풍선 바깥 여백,
        # 옆 칸)을 잰 것이므로 버리고 탐지기의 말풍선 상자로 물러난다.
        bx1, by1, bx2, by2 = r.box
        ov = max(0, min(bx2, body[2]) - max(bx1, body[0])) * max(0, min(by2, body[3]) - max(by1, body[1]))
        if ov < 0.5 * box_area:
            return None
        inner = _blend(inner_rect(interior, body), body, self.cfg.render.bubble_fit)
        if trusted:
            # 분할 모델 윤곽은 믿는다. 작게 잡혔을 때의 보정(_ellipse_floor)도, 새어 커졌을 때의 가운데
            # 맞춤(_center_on_text)도 하지 않는다 — 가운데 맞춤은 본체가 원문 중심에서 조금만 어긋나도
            # 원문 글자 상자 크기로 좁혀, 글이 말풍선 한쪽에 치우친 세로쓰기 말풍선에서 글자가 작아졌다
            r.body_box = inner
        else:
            r.body_box = _center_on_text(_ellipse_floor(inner, r.bubble_box), r.box, r.bubble_box)
        r.body_box = _cover_text(r.body_box, r.box, r.bubble_box)
        return body

    def _widen(self, img: np.ndarray, gray: np.ndarray, r: Region, page: Page,
               interior: np.ndarray, body: tuple[int, int, int, int]) -> None:
        e, rc = self.cfg.erase, self.cfg.render
        font_path = str(self.cfg.abs(self.cfg.paths.font))
        base = max(8, int(page.height * rc.font_ratio))
        minimum = max(6, int(page.height * rc.min_font_ratio))
        # 지금 상자로도 무리 없이 들어가면(크게 줄이지 않고, 넘치지 않고) 넓히지 않는다.
        # 기준 상자는 방금 잰 body_box 를 반영한 값이라 실제 말풍선 안쪽과 맞다.
        tb = region_target_box(r, self.cfg, page.width, page.height)
        size, lines, overflow = fit_text(r.text_ko, font_path, max(10, tb[2] - tb[0]),
                                         max(10, tb[3] - tb[1]), base, minimum, rc.line_spacing)
        if not overflow and size >= base * e.widen_min_font_ratio and len(lines) <= e.widen_max_lines:
            return
        if r.text_color != "black":
            return                                     # 회색·검은 상자는 넓히지 않는다 (내부 검출이 불안정)
        # 뿔이 뻗은 폭발형 말풍선은 넓히지 않는다. 가로로 늘이면 뿔이 뭉개져 원래 모양을 잃고,
        # 흐림·이진화에서 얇은 뿔이 사라지면 옛 윤곽선만 남아 테두리가 두 겹으로 보인다.
        if _spiky(interior, body):
            return
        # 확대·윤곽선 그리기는 마스크 '전체'를 기준으로 한다. 본체만 늘이면 꼬리가 따로 놀아
        # 모양이 깨진다. 본체는 글자 상자를 정할 때만 쓴다.
        ys, xs = np.where(interior > 0)
        ix1, ix2, iy1, iy2 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        cur_w = ix2 - ix1
        margin = int(cur_w * rc.bubble_inner_margin)
        usable = cur_w - 2 * margin
        need = natural_width(r.text_ko, font_path, base, e.widen_max_lines) + 2 * margin + base // 2
        if need <= usable:
            return
        extra = min(need - usable, int(cur_w * e.widen_max_ratio))
        if extra < 4:
            return
        # 내부 마스크를 가로만 확대(affine)해서 둥근 모양을 유지한다.
        # 컷 테두리에 잘려 한쪽이 직선인 말풍선은 그 쪽을 고정하고 반대쪽으로만 넓힌다.
        clip_l, clip_r = _straight_sides(interior, ix1, ix2, iy1, iy2)
        if clip_l and clip_r:
            return
        sx = (cur_w + extra) / max(1, cur_w)
        anchor = float(ix1) if clip_l else (float(ix2) if clip_r else (ix1 + ix2) / 2)
        # 마스크를 픽셀째로 확대하면 계단이 남아 말풍선이 다각형처럼 각져 보인다(블러로도 덜 지워진다).
        # 대신 윤곽선(점 목록) 자체를 가로로 늘인다. 원래 곡선과 꼬리 모양이 그대로 유지된다.
        contours, _ = cv2.findContours(interior, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return
        pts = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
        pts[:, 0] = np.clip(anchor + (pts[:, 0] - anchor) * sx, 0, img.shape[1] - 1)
        poly = np.round(pts).astype(np.int32)
        new_int = np.zeros_like(interior)
        cv2.fillPoly(new_int, [poly], 255)
        # 측정값은 안티앨리어싱 띠까지 포함해 실제보다 두꺼우므로 조금 줄인다
        t = max(2, min(int(round(outline_thickness(gray, interior) * 0.75)), int(page.height * 0.003)))
        bg = np.median(img[interior > 0], axis=0).astype(np.uint8)
        line = (255, 255, 255) if r.text_color == "white" else (0, 0, 0)
        # 옛 테두리까지 덮도록 '새 내부 ∪ 옛 내부'를 두께만큼 넓힌 영역을 배경색으로 칠한 뒤 다시 그린다.
        # 옛 내부를 빼면 넓히지 않은 쪽(뿔·꼬리)의 옛 윤곽선이 남아 테두리가 두 겹으로 보인다.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * t + 3, 2 * t + 3))
        cover = cv2.dilate(np.maximum(new_int, interior), kernel)
        img[cover > 0] = bg
        cv2.polylines(img, [poly], True, line, thickness=t,
                      lineType=cv2.LINE_8 if _rect_like(interior) else cv2.LINE_AA)
        nbody = bubble_body(new_int)
        if nbody is None:
            return
        r.body_box = _blend(inner_rect(new_int, nbody), nbody, rc.bubble_fit)
        r.target_box = _text_box(r, rc.bubble_inner_margin)
        r.widened = True


def assign_target_boxes(page: Page, cfg: Config, margin: int = 10) -> None:
    """그릴 영역의 글자 배치 상자를 서로 겹치지 않게 정한다.

    말풍선 밖 세로 글자는 가로쓰기로 바꾸려면 상자를 옆으로 넓혀야 하는데, 이웃 글자를 보지 않고
    넓히면 서로 침범해 글자가 겹쳐 보인다. 이웃(모든 영역의 원본 상자)과 페이지 경계까지 남은
    공간만큼만 넓히고, 이웃도 넓어질 영역이면 그 사이 공간을 절반씩 나눠 갖는다."""
    rc = cfg.render
    fixed: list[list[int]] = []          # 이미 확정된 배치 상자 (넓힌 말풍선 등)
    expanding: list[Region] = []
    for r in page.regions:
        if not r.render:
            continue
        if r.target_box:                 # 말풍선 넓히기가 이미 정한 것은 그대로 둔다
            fixed.append(list(r.target_box))
        elif (r.body_box or r.bubble_box) and r.kind == "bubble_text":
            r.target_box = _bubble_inner_box(r, rc.bubble_inner_margin, page.width, page.height)
            fixed.append(list(r.target_box))
        else:
            expanding.append(r)

    grows = {id(r) for r in expanding}
    for r in expanding:
        x1, y1, x2, y2 = r.box
        if r.writing == "hcols" and r.glyph_px:
            # 긴 세로 글을 가로로: 높이 비례(0.6 배)로 넓히면 페이지 높이만 한 나레이션이 그림을 덮는다.
            # 원문 글자 크기로 free_line_chars 자가 한 줄에 들어갈 만큼만 넓힌다
            want = max(0, int(r.glyph_px * rc.free_line_chars) - (x2 - x1)) // 2
        else:
            want = max(0, int((y2 - y1) * 0.6) - (x2 - x1)) // 2
        left = right = want
        for o in page.regions:
            if o is r:
                continue
            ox1, oy1, ox2, oy2 = o.box
            if oy2 <= y1 or oy1 >= y2:          # 세로로 안 겹치면 신경 쓸 필요 없다
                continue
            share = 2 if id(o) in grows else 1  # 이웃도 넓어지면 사이 공간을 반씩
            if ox2 <= x1:
                left = min(left, max(0, (x1 - ox2 - margin) // share))
            elif ox1 >= x2:
                right = min(right, max(0, (ox1 - x2 - margin) // share))
            else:
                left = right = 0                # 이미 가로로 겹쳐 있으면 넓히지 않는다
        for fx1, fy1, fx2, fy2 in fixed:
            if fy2 <= y1 or fy1 >= y2:
                continue
            if fx2 <= x1:
                left = min(left, max(0, x1 - fx2 - margin))
            elif fx1 >= x2:
                right = min(right, max(0, fx1 - x2 - margin))
        left = min(left, max(0, x1 - margin))
        right = min(right, max(0, page.width - x2 - margin))
        r.target_box = [x1 - left, y1, x2 + right, y2]

    drawn = [r for r in page.regions if r.render and r.target_box]
    in_bubble = [r for r in drawn if _in_bubble(r)]
    for r in page.regions:
        r.group = None
    sizer = _make_sizer(page, cfg)
    _avoid_nested(in_bubble, sizer)
    links = _stack_overlapping(in_bubble, sizer=sizer)
    # 탐지기는 합쳐진 구름 말풍선을 갈래마다 따로 잡는다. 말풍선 상자가 맞닿은 영역은 자리를 나누지 않았어도
    # 한 구름이므로 같은 묶음으로 본다(07_05_1 왼쪽 구름의 '자지♥♥ 너무 길어서♥♥' 만 40px 로 따로 놂)
    for i, a in enumerate(in_bubble):
        for b in in_bubble[i + 1:]:
            if a.bubble_box and b.bubble_box and a.bubble_box != b.bubble_box and _touch(a.bubble_box, b.bubble_box):
                links.append((a, b))
    _number_groups(in_bubble, links)
    _separate_leftovers(drawn)


@contextmanager
def _only_line(t: TiltedLines | None, img: np.ndarray, mask: np.ndarray):
    """기운 글줄을 지우는 동안 그 글줄 자리 밖에 생긴 변화를 되돌린다(img·mask 제자리). t 가 None 이면 아무것도 안 한다.

    기운 글을 감싼 똑바른 상자는 모서리가 넓게 비어 옆 글자까지 든다. 상자대로 지우면 번역하지 않는 이웃
    (화면의 시계 '18:54')이 함께 지워졌다."""
    if t is None:
        yield
        return
    img0, mask0 = img.copy(), mask.copy()
    yield
    # 물음표 점·받침까지 들도록 글자의 절반을 더 준다. 줄 높이가 이미 글자보다 넉넉하면 그만큼 덜 준다(간판 테두리가 뭉개졌다)
    mw, mh = 1.4 * t.glyph, 2 * max(0.25 * t.glyph, 0.5 * t.glyph - (t.h / t.lines - t.glyph))
    line = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(line, [cv2.boxPoints(((t.cx, t.cy), (t.w + mw, t.h + mh), -t.angle)).astype(np.int32)], 1)
    img[line == 0], mask[line == 0] = img0[line == 0], mask0[line == 0]


def _rotated_fit(target: list[int], want_w: float, want_h: float, angle: float,
                 keep: float = 0.6) -> tuple[float, float, float, float] | None:
    """angle 만큼 돌린 사각형이 target(이웃을 보고 정한 축 정렬 상자) 안에 들어가는 가장 넓은 크기.

    돌리면 외접 사각형이 커져서, 원하는 크기(세운 글자 덩어리 + 옆으로 넓힌 폭) 그대로 돌리면 이웃 글자와
    붙는다(실측: 095쪽 서류 글씨가 왼쪽 대사에 닿음). 높이를 조금씩 줄여 가며 폭이 가장 넓게 남는 조합을
    고른다. 똑바로 그릴 때 쓸 수 있는 넓이(target 전체)의 keep 배도 못 건지면 None — 좁은 틀 안에서
    돌리면 폭이 크게 줄어 글자가 작아지고 잘게 쪼개지므로(실측: 38px 두 줄 → 31px 네 줄), 원본 각도를
    따르는 것보다 똑바로 크게 그리는 편이 낫다. 돌려주는 값: (중심 x, y, 폭, 높이)."""
    tx1, ty1, tx2, ty2 = target
    W, H = tx2 - tx1, ty2 - ty1
    c, s = abs(math.cos(math.radians(angle))), abs(math.sin(math.radians(angle)))
    best: tuple[float, float] | None = None
    for i in range(20, 4, -1):
        h = want_h * i / 20
        w = min(want_w, (W - h * s) / c, (H - h * c) / s if s > 1e-6 else want_w)
        if w > 0 and (best is None or w * h > best[0] * best[1]):
            best = (w, h)
    if best is None or best[0] * best[1] < keep * W * H:
        return None
    return (tx1 + tx2) / 2, (ty1 + ty2) / 2, best[0], best[1]


_LETTERS = re.compile(r"[가-힣ㄱ-ㅎㅏ-ㅣA-Za-z0-9぀-ヿ一-鿿]")


class _Sizer:
    """번역문을 상자에 넣었을 때의 글자 크기 어림. 렌더러와 같은 기준 크기·최소 크기를 쓰되 글꼴은
    기본 글꼴로 어림한다(겹친 말풍선 둘을 비교하는 용도라 상대값이면 충분하다).

    sizer(r, w, h) 가 글자 크기다(넘치면 절반으로 쳐서 벌점)."""

    def __init__(self, page: Page, cfg: Config):
        rc = cfg.render
        self.spacing = rc.line_spacing
        self.base = max(8, int(page.height * rc.font_ratio))
        self.minimum = max(6, int(page.height * rc.min_font_ratio))
        self.font_path = str(cfg.abs(cfg.paths.font))

    @staticmethod
    def _text(r: Region) -> str:
        return (r.text_ko or "").replace("…", "...").strip()

    def __call__(self, r: Region, w: int, h: int) -> int:
        text = self._text(r)
        if not text:
            return self.base
        s, _, overflow = fit_text(text, self.font_path, max(10, w), max(10, h), self.base, self.minimum,
                                  self.spacing, fallback=self.font_path)
        return s // 2 if overflow else s


def _make_sizer(page: Page, cfg: Config) -> _Sizer:
    return _Sizer(page, cfg)


def _best_cut(up: Region, dn: Region, lo: int, hi: int, gap: int, min_h: int, sizer,
              keep: float = 0.3) -> int | None:
    """겹친 구간 [lo, hi] 안에서 위(up)·아래(dn) 상자를 가를 y. 두 번역문의 글자 크기 중 작은 쪽이
    가장 커지는 곳, 같으면 두 크기 차가 작은 곳, 그래도 같으면 가운데에 가까운 곳.

    각 상자는 나누기 전 높이의 keep 배 이상을 남긴다. 짧은 글은 한두 줄 높이만 있어도 같은 크기로
    들어가서, 말풍선 꼭대기의 얇은 띠에 몰리고 나머지가 텅 비는 일이 있었다(04_02_1: 높이 91px 띠)."""
    ux1, uy1, ux2, uy2 = up.target_box      # type: ignore[misc]
    dx1, dy1, dx2, dy2 = dn.target_box      # type: ignore[misc]
    min_a, min_b = max(min_h, int((uy2 - uy1) * keep)), max(min_h, int((dy2 - dy1) * keep))
    mid = (lo + hi) / 2
    best, best_key = None, None
    step = max(2, (hi - lo) // 20)
    for c in range(lo, hi + 1, step):
        a_h, b_h = c - gap - uy1, dy2 - (c + gap)
        if a_h < min_a or b_h < min_b:
            continue
        sa, sb = sizer(up, ux2 - ux1, a_h), sizer(dn, dx2 - dx1, b_h)
        key = (min(sa, sb), -abs(sa - sb), -abs(c - mid))
        if best_key is None or key > best_key:
            best, best_key = c, key
    return best


def _side_by_side(a: Region, b: Region, min_y: float = 0.3, max_x: float = 0.25) -> bool:
    """서로 다른 말풍선의 원문 글자가 좌우로 나란한가 (붙은 말풍선·여러 갈래 구름 말풍선).

    같은 말풍선(bubble_box 가 같음) 안의 여러 열은 해당하지 않는다 — 그건 한 말풍선을 위아래로 나눠
    쓰는 편이 자연스럽다."""
    if a.bubble_box == b.bubble_box:
        return False
    yo = min(a.box[3], b.box[3]) - max(a.box[1], b.box[1])
    xo = min(a.box[2], b.box[2]) - max(a.box[0], b.box[0])
    return yo >= min_y * max(1, min(a.h(), b.h())) and xo <= max_x * max(1, min(a.w(), b.w()))


def _side_cut(a: Region, b: Region, gap: int, min_w: int) -> dict[int, list[int]] | None:
    """좌우로 나란한 두 영역을 두 원문 글자의 마주 보는 가장자리 사이에서 나눈 배치 상자 {id(r): 상자}.
    나누면 한쪽이 min_w 보다 좁아지면 None."""
    lf, rt = (a, b) if a.box[0] + a.box[2] <= b.box[0] + b.box[2] else (b, a)
    lx1, ly1, lx2, ly2 = lf.target_box      # type: ignore[misc]
    rx1, ry1, rx2, ry2 = rt.target_box      # type: ignore[misc]
    cut = min(max((lf.box[2] + rt.box[0]) // 2, rx1), lx2)   # 배치 상자가 겹치는 구간 안으로 제한
    nlx2, nrx1 = min(lx2, cut - gap), max(rx1, cut + gap)
    if nlx2 - lx1 < min_w or rx2 - nrx1 < min_w:
        return None
    return {id(lf): [lx1, ly1, nlx2, ly2], id(rt): [nrx1, ry1, rx2, ry2]}


def _smaller(boxes: dict[int, list[int]], pair: tuple[Region, Region], fit) -> int:
    """나눈 두 상자에 각 번역문을 넣었을 때 작은 쪽 글자 크기."""
    return min(fit(r, boxes[id(r)][2] - boxes[id(r)][0], boxes[id(r)][3] - boxes[id(r)][1]) for r in pair)


def _avoid_nested(regions: list[Region], sizer=None, gap: int = 8, cover: float = 0.65,
                  max_area: float = 0.6, max_text: float = 0.5) -> None:
    """큰 말풍선 위에 다른 작은 말풍선이 얹힌 경우, 큰 쪽 글자 상자는 작은 말풍선을 피해 남은 자리로 옮긴다.

    서류 그림 위 글(큰 말풍선) 위에 '지난 줄거리' 검은 액자(작은 말풍선)가 얹힌 쪽(Sei Shoujo Gakuen 2
    004쪽)에서 둘을 한 말풍선의 갈래처럼 위아래로 나누면, 큰 쪽 글이 액자 위를 덮었다. 작은 말풍선 상자의
    cover 이상이 큰 말풍선 상자 안에 있으면 얹힌 것으로 본다(액자는 서류 밖으로 조금 삐져나와 70%).
    작은 말풍선 상자를 빼고 남는 위·아래·왼쪽·오른쪽 띠 중 번역문이 가장 크게 들어가는 곳을 고른다. 큰 쪽
    원문이 작은 말풍선과 max_text 이상 겹치면(원문이 실제로 그 자리에 쓰였으면) 손대지 않는다."""
    def area(b) -> int:
        return max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    def inter(a, b) -> int:
        return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])

    for a in regions:
        if not (a.bubble_box and a.target_box):
            continue
        for b in regions:
            if b is a or not b.bubble_box or b.bubble_box == a.bubble_box:
                continue
            nb = b.bubble_box
            if inter(nb, a.bubble_box) < cover * area(nb) or area(nb) > max_area * area(a.bubble_box):
                continue
            if inter(a.box, nb) > max_text * area(a.box) or not inter(a.target_box, nb):
                continue
            x1, y1, x2, y2 = a.target_box
            parts = [[x1, y1, x2, min(y2, nb[1] - gap)], [x1, max(y1, nb[3] + gap), x2, y2],
                     [x1, y1, min(x2, nb[0] - gap), y2], [max(x1, nb[2] + gap), y1, x2, y2]]
            parts = [p for p in parts if p[2] - p[0] >= 40 and p[3] - p[1] >= 28]
            if not parts:
                continue
            score = (lambda p: sizer(a, p[2] - p[0], p[3] - p[1])) if sizer else area
            a.target_box = max(parts, key=lambda p: (score(p), area(p)))


def _stack_overlapping(regions: list[Region], gap: int = 6, min_h: int = 28, min_w: int = 60,
                       min_ratio: float = 0.12, min_v: float = 0.5, rounds: int = 3,
                       sizer=None, side_margin: float = 1.1, side_keep: float = 0.85) -> list[tuple[Region, Region]]:
    """상자가 겹치는 말풍선 안 글자들이 자리를 나눠 갖게 한다.
    돌려주는 값: 자리를 나눈 영역 쌍 목록

    원문이 세로쓰기면 한 말풍선 안의 줄마다 다른 영역으로 탐지되곤 한다(구름 말풍선 하나에
    '준짱' / '오랜만이야' / '다시 만나서 기뻐'). 그 영역들은 같은 말풍선을 가리키므로 똑같은
    상자를 받아 글자가 같은 자리에 겹쳐 그려진다. 가로쓰기로 옮기면 위→아래가 자연스러우니
    세로로 나눈다.

    다만 서로 다른 말풍선이 좌우로 붙어 있으면(탐지기는 합쳐진 구름 말풍선도 갈래마다 따로 잡는다)(여러 갈래 구름 말풍선, 맞붙은 두 말풍선) 원문도 갈래마다
    한 덩어리씩 옆으로 놓여 있다. 이걸 위아래로 나누면 오른쪽 갈래의 글자가 위에, 왼쪽 갈래의 글자가
    아래에 몰려 원문 자리와 어긋나고 읽는 순서도 꼬인다(08_06_1 쪽 오른쪽 구름). 이때는 두 원문 글자
    사이에서 좌우로 나눠 각자 자기 갈래에 남긴다. 단, 좁은 갈래에 긴 문장이 들어가 글자가 확실히
    작아지면(위아래 분할이 side_margin 배 이상 크고 좌우 글자가 기준 크기의 side_keep 배 미만) 위아래로 나눈다.

    위아래로 나누는 위치는 겹친 구간 안에서 두 번역문의 글자 크기가 최대한 같아지는 곳이다(sizer).
    나누는 것은 '겹치는 구간'뿐이다. 그룹 전체 높이를 균등 분할하면 원래 겹치지도 않던 부분까지
    잘려 글자가 말풍선 아래쪽으로 몰린다. 위아래 순서는 상자의 세로 중심을 따르되, 중심이 거의
    같으면(한 말풍선에 나란히 쓰인 경우) 읽기 순서를 따른다."""
    def key(r: Region) -> tuple:
        return (r.order if r.order is not None else 10_000, r.id)

    links: list[tuple[Region, Region]] = []
    for _ in range(rounds):
        moved = False
        for i, a in enumerate(regions):
            for b in regions[i + 1:]:
                ax1, ay1, ax2, ay2 = a.target_box   # type: ignore[misc]
                bx1, by1, bx2, by2 = b.target_box   # type: ignore[misc]
                ow = min(ax2, bx2) - max(ax1, bx1)
                oh = min(ay2, by2) - max(ay1, by1)
                if ow <= 0 or oh <= 0:
                    continue
                # 세로로 나란히 겹칠 때만 나눈다. 대각선으로 인접한 두 말풍선은 사각형 상자의
                # 모서리만 스치는데(세로 겹침 40% 수준), 그걸 나누면 아래쪽 글자의 위가 잘려
                # 말풍선 중앙이 아니라 바닥으로 몰린다.
                if oh < min_v * max(1, min(ay2 - ay1, by2 - by1)):
                    continue
                small = min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1))
                if ow * oh < min_ratio * max(1, small):
                    # 살짝 스치는 정도는 나누지 않는다. 다만 맞붙은 말풍선이라 글자 크기는 맞춘다
                    # (07_05_1 구름: '흥♥흥♥' 56px 옆에 40px 대사)
                    if all(not (a is x and b is y) for x, y in links):
                        links.append((a, b))
                    # 좌우로 나란한 갈래는 스치기만 해도 번역문이 자리 폭을 꽉 채우면 글자가 겹친다
                    # (Kamaboko 異世界 57쪽: 26px 겹친 두 갈래의 글이 서로 덮음). 두 원문 사이에서 자른다
                    side = _side_cut(a, b, gap, min_w) if _side_by_side(a, b) else None
                    if side:
                        a.target_box, b.target_box = side[id(a)], side[id(b)]
                        moved = True
                    continue
                acy, bcy = (ay1 + ay2) / 2, (by1 + by2) / 2
                if abs(acy - bcy) >= 20:
                    up, dn = (a, b) if acy < bcy else (b, a)
                else:
                    up, dn = (a, b) if key(a) <= key(b) else (b, a)
                ux1, uy1, ux2, uy2 = up.target_box  # type: ignore[misc]
                dx1, dy1, dx2, dy2 = dn.target_box  # type: ignore[misc]
                # 겹친 구간의 가운데에서 자르면 긴 문장이 든 쪽이 높이를 잃어 혼자 작아진다
                # (실측: 11쪽 '다 큰 어른이 한심하네~♥' 22px, 옆의 '큭큭♥' 36px). 글자 양을 보고 자른다.
                mid = _best_cut(up, dn, min(dy1, uy2), max(dy1, uy2), gap, min_h, sizer) if sizer else None
                if mid is None:
                    mid = (uy2 + dy1) // 2
                nuy2, ndy1 = mid - gap, mid + gap
                stack = None
                if nuy2 - uy1 >= min_h and dy2 - ndy1 >= min_h:   # 나눠도 글자가 들어갈 만큼 높은가
                    stack = {id(up): [ux1, uy1, ux2, nuy2], id(dn): [dx1, ndy1, dx2, dy2]}
                side = _side_cut(a, b, gap, min_w) if _side_by_side(a, b) else None
                # 좌우 분할(자기 갈래에 남김)을 우선한다. 위아래로 나누는 건 위아래가 side_margin 배 이상 크고,
                # 좌우로 나누면 글자가 기준 크기의 side_keep 배 밑으로 작아질 때뿐이다. 크기만으로 고르면
                # 39px 대 35px 같은 작은 차이로 원문 자리를 버린다(04_02_1 합쳐진 구름: 오른쪽 갈래 글이 꼭대기
                # 91px 띠로, 왼쪽 글이 가운데로 감). 비율만으로는 04_02_1(1.11, 좌우가 나음)과 08_06_1 왼쪽
                # 구름(1.14, 좌우면 28px 로 작아져 위아래가 나음)을 못 가르고, 좌우 크기가 기준의 88% 대 70% 로 갈린다.
                if side and sizer is not None and stack is not None:
                    s_side = _smaller(side, (a, b), sizer)
                    s_stack = _smaller(stack, (a, b), sizer)
                    if s_stack >= side_margin * s_side and s_side < side_keep * sizer.base:
                        side = None
                if side:
                    a.target_box, b.target_box = side[id(a)], side[id(b)]
                elif stack:
                    up.target_box, dn.target_box = stack[id(up)], stack[id(dn)]
                else:
                    continue
                if all(not (a is x and b is y) for x, y in links):
                    links.append((a, b))
                moved = True
        if not moved:
            break
    return links


def _touch(p: list[int], q: list[int]) -> bool:
    """두 상자가 겹치는가(넓이 > 0)."""
    return min(p[2], q[2]) > max(p[0], q[0]) and min(p[3], q[3]) > max(p[1], q[1])


def _number_groups(regions: list[Region], links: list[tuple[Region, Region]]) -> None:
    """자리를 나눈 영역끼리 같은 묶음 번호(r.group)를 준다. 렌더러가 묶음 안 글자 크기를 가장 작은 쪽에 맞춘다.
    한 구름 말풍선을 나눠 쓴 글자들이 32·32·40px 처럼 제각각이면 원문(모두 같은 크기)과 달리 어수선하다."""
    parent = {id(r): id(r) for r in regions}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in links:
        parent[find(id(a))] = find(id(b))
    roots: dict[int, int] = {}
    for r in regions:
        if any(r is a or r is b for a, b in links):
            r.group = roots.setdefault(find(id(r)), len(roots))


def _in_bubble(r: Region) -> bool:
    """자기 말풍선 안에 놓이는 글자인가. 그렇다면 상자가 이웃과 겹쳐도 글자는 겹치지 않는다."""
    return r.kind == "bubble_text" and bool(r.body_box or r.bubble_box)


def _separate_leftovers(regions: list[Region], min_w: int = 24) -> None:
    """탐지 상자끼리 이미 조금 겹쳐 있던 경우처럼 남은 겹침은 서로 물러나게 한다.

    말풍선 안 글자는 움직이지 않는다. 말풍선 둘이 맞붙어 있으면 상자는 겹쳐도 글자는 각자의
    말풍선 안에 들어가므로 밀어낼 이유가 없고, 밀면 오히려 상자 중심이 말풍선 중심에서 벗어나
    글자가 한쪽으로 쏠린다. 그림 위 글자끼리, 또는 그림 위 글자와 말풍선 사이의 겹침만 푼다."""
    for i, a in enumerate(regions):
        for b in regions[i + 1:]:
            a_fixed, b_fixed = _in_bubble(a), _in_bubble(b)
            if a_fixed and b_fixed:
                continue
            ax1, ay1, ax2, ay2 = a.target_box  # type: ignore[misc]
            bx1, by1, bx2, by2 = b.target_box  # type: ignore[misc]
            if ay2 <= by1 or by2 <= ay1:
                continue
            ov = min(ax2, bx2) - max(ax1, bx1)
            if ov <= 0:
                continue
            # 위아래로 놓인 두 글이 살짝 스치면 위아래로 물러난다. 좌우로 나누면 5px 겹친 제목과 본문이 폭을 반씩 잃었다
            # (Kouhai Police 003쪽)
            oh = min(ay2, by2) - max(ay1, by1)
            if oh < 0.3 * min(ay2 - ay1, by2 - by1) and oh * min(ax2 - ax1, bx2 - bx1) < ov * min(ay2 - ay1, by2 - by1):
                cut = (oh + 1) if (a_fixed or b_fixed) else (oh // 2 + 1)
                up, dn = (a, b) if ay1 + ay2 <= by1 + by2 else (b, a)
                if not _in_bubble(up):
                    up.target_box = [*up.target_box[:3], up.target_box[3] - cut]
                if not _in_bubble(dn):
                    dn.target_box = [dn.target_box[0], dn.target_box[1] + cut, *dn.target_box[2:]]
                continue
            # 한쪽이 고정이면 다른 쪽이 겹침을 다 물러난다
            cut = (ov + 1) if (a_fixed or b_fixed) else (ov // 2 + 1)
            left, right = (a, b) if (ax1 + ax2) <= (bx1 + bx2) else (b, a)
            lx1, ly1, lx2, ly2 = left.target_box  # type: ignore[misc]
            rx1, ry1, rx2, ry2 = right.target_box  # type: ignore[misc]
            if not _in_bubble(left) and lx2 - lx1 - cut >= min_w:
                left.target_box = [lx1, ly1, lx2 - cut, ly2]
            if not _in_bubble(right) and rx2 - rx1 - cut >= min_w:
                right.target_box = [rx1 + cut, ry1, rx2, ry2]


def _inset(box: list[int] | tuple[int, int, int, int], ratio: float) -> list[int]:
    x1, y1, x2, y2 = box
    mw, mh = int((x2 - x1) * ratio), int((y2 - y1) * ratio)
    return [x1 + mw, y1 + mh, x2 - mw, y2 - mh]


def _text_box(r: Region, ratio: float) -> list[int]:
    """말풍선 안 글자 상자. 잰 body_box 가 있으면 그것을 쓴다.

    body_box 는 이미 말풍선 안쪽에 들어가는 사각형이라 여백을 절반만 뺀다. 탐지기가 준 bubble_box
    는 꼬리·뿔까지 감싼 바깥 상자여서 여백을 다 빼고도 글자가 말풍선을 뚫고 나가곤 한다."""
    if r.body_box:
        return _inset(r.body_box, ratio / 2)
    return _inset(r.bubble_box, ratio)  # type: ignore[arg-type]


def _bubble_inner_box(r: Region, ratio: float, page_w: int, page_h: int) -> list[int]:
    box = _text_box(r, ratio)
    return [max(0, box[0]), max(0, box[1]), min(page_w, box[2]), min(page_h, box[3])]


def columns_say_dark_on_white(img: np.ndarray, box: list[int]) -> bool | None:
    """세로 글자 열로 잰 색이 '검은 글자에 흰 테두리' 인가. 잴 수 없으면 None.

    열 측정은 글자 크기 조각만 골라 색을 재므로, 흰 테두리를 두른 굵은 글씨에서 획 측정(measure_text_style)보다
    믿을 만하다(nashio 3권 27쪽: 획 측정은 흰색·연주황으로 잡았고 열 측정은 검정 글자·흰 둘레)."""
    x1, y1, x2, y2 = (int(v) for v in box)
    cols, _ = find_columns(img[y1:y2, x1:x2]) if is_vertical_block(box) else ([], 0.0)
    if not any(c.n >= 2 for c in cols):
        return _halo_says_dark_on_white(img, box)
    fill, halo = dominant_colors(cols)
    lum = lambda c: 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]  # noqa: E731
    chroma = max(fill) - min(fill)
    if chroma > 40:
        return None                                 # 유채색 글자는 따로 판단하지 않는다
    return lum(fill) < 90 and halo is not None and lum(halo) > 200


def _halo_says_dark_on_white(img: np.ndarray, box: list[int]) -> bool | None:
    """열로 못 재는 짧은 글('くる', 'くるッ')은 픽셀로 본다: 아주 어두운 획을 흰 띠가 둘러싸고 있으면 검은 글자·흰 테두리.
    nashio 27쪽에서 같은 'くるッ' 세 곳 중 열로 잴 수 있던 한 곳만 바로잡히고 나머지 둘은 흰 글자로 그려졌다."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in box)
    pad = max(4, int(0.1 * min(x2 - x1, y2 - y1)))
    crop = img[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
    if crop.size == 0:
        return None
    lum = crop.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    dark = (lum < 70).astype(np.uint8)
    # 글자 획만: 크롭 넓이의 2% 이상인 어두운 덩어리(그림의 가는 선·빗금은 빠진다)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    keep = [i for i in range(1, n) if st[i][4] >= 0.02 * dark.size]
    if not keep:
        return None
    glyph = np.isin(lab, keep).astype(np.uint8)
    frac = glyph.mean()
    if not 0.03 <= frac <= 0.5:
        return None
    # 획 가장자리의 중간 밝기 픽셀을 건너뛰고 조금 바깥 띠를 본다
    k1 = max(3, int(0.015 * min(crop.shape[:2])) | 1)
    k2 = max(k1 + 4, int(0.06 * min(crop.shape[:2])) | 1)
    ring = (cv2.dilate(glyph, np.ones((k2, k2), np.uint8)) > 0) & (cv2.dilate(glyph, np.ones((k1, k1), np.uint8)) == 0)
    if ring.sum() < 30:
        return None
    white = (lum[ring] > 215).mean()
    if white > 0.6:
        return True
    return None


def tinted_on_white(img: np.ndarray, box: list[int]) -> tuple[list[int], list[int]] | None:
    """세로 글자 열로 잰 색이 '유채색 글자에 흰 둘레' 이면 (글자 색, 둘레 색), 아니면 None.

    흰 외곽선이 두꺼운 보라·분홍 손글씨는 획 측정(measure_text_style)이 외곽선을 글자로 봐 흰색이라 한다
    (C100 Blue 8·9쪽: 일곱 곳 중 다섯. 열 측정은 모두 맞았다)."""
    x1, y1, x2, y2 = (max(0, int(v)) for v in box)
    cols, _ = find_columns(img[y1:y2, x1:x2])
    if not cols:
        return None
    fill, halo = dominant_colors(cols)
    lum = lambda c: 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]  # noqa: E731
    if halo is None or lum(halo) < 215 or lum(fill) > 170 or max(fill) - min(fill) <= 40:
        return None
    return fill, _snap_color(np.array(halo))


def tinted_by_mask(img: np.ndarray, box: list[int], items: list[dict] | None) -> tuple[list[int], list[int]] | None:
    """분할 모델의 글자 픽셀로 잰 색이 '유채색 글자에 흰 둘레' 이면 (글자 색, 둘레 색), 아니면 None.

    글자가 두어 자뿐이거나 기울어 세로 열을 못 찾는 손글씨에 쓴다(C100 Blue 11쪽 'ひっ!!' 가 흰 글자로 그려졌다)."""
    m = text_mask(items, img.shape[:2])
    if m is None:
        return None
    x1, y1, x2, y2 = _clip(box, img.shape[1], img.shape[0], 0)
    crop, on = img[y1:y2, x1:x2], (m[y1:y2, x1:x2] > 0).astype(np.uint8)
    core = cv2.erode(on, np.ones((3, 3), np.uint8)) > 0
    ring = (cv2.dilate(on, np.ones((11, 11), np.uint8)) > 0) & (cv2.dilate(on, np.ones((5, 5), np.uint8)) == 0)
    if core.sum() < 50 or ring.sum() < 50:
        return None
    fill, halo = np.median(crop[core], axis=0), np.median(crop[ring], axis=0)
    lum = lambda c: 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]  # noqa: E731
    if lum(halo) < 215 or lum(fill) > 170 or max(fill) - min(fill) <= 40:
        return None
    return _snap_color(fill), _snap_color(halo)


def tinted_short(img: np.ndarray, box: list[int]) -> list[int] | None:
    """열로 못 재는 서너 글자짜리 세로 글이 밝은 바탕의 유채색 글씨면 그 색, 아니면 None.

    진한 보라·파랑은 밝기가 50 안팎이라 밝기만 보는 _halo_says_dark_on_white 가 검은 글자라 했다. 좁은 말풍선에서는
    검은 테두리까지 글자로 재므로, 상자 가장자리에 닿은 조각은 뺀다(Takeda SS 2편 014·015쪽)."""
    x1, y1, x2, y2 = _clip(box, img.shape[1], img.shape[0], 0)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0 or not is_vertical_block(box):
        return None
    cols, _ = find_columns(crop)
    if any(c.n >= 2 for c in cols):
        return None                                 # 열로 잴 수 있으면 그쪽이 정한다
    lum, (h, w) = _lum(crop), crop.shape[:2]
    dark = (lum < 110).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    ids = [i for i in range(1, n) if st[i][4] >= 0.005 * dark.size and st[i][0] > 0 and st[i][1] > 0
           and st[i][0] + st[i][2] < w and st[i][1] + st[i][3] < h]
    if not ids:
        return None
    tint = [i for i in ids if np.ptp(np.median(crop[lab == i], axis=0)) > 60]
    area = lambda k: sum(int(st[i][4]) for i in k)  # noqa: E731
    if area(tint) < max(0.03 * dark.size, 0.7 * area(ids)):       # 검은 글자에 색 있는 그림이 조금 섞인 곳은 검정이다
        return None
    glyph = np.isin(lab, tint)
    px = crop[glyph]
    color = np.median(px, axis=0)
    if (np.abs(px.astype(float) - color).max(axis=1) < 50).mean() < 0.7:      # 글씨는 한 색이다. 그림은 여러 색이 섞인다
        return None
    near = cv2.dilate(glyph.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    ring = near & (cv2.dilate(glyph.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)
    if ring.sum() < 30 or (lum[ring] > 200).mean() < 0.6:
        return None
    return _snap_color(color)


def _columns_color(img: np.ndarray, r: Region) -> None:
    """열 측정이 검은 글자·흰 테두리라고 분명히 말하면 획 측정 결과를 그것으로 바로잡는다.
    짧은 글은 밝기만 보고 검다고 한 것이라, 진한 보라·파랑이 아닌지 한 번 더 본다."""
    try:
        if columns_say_dark_on_white(img, r.box):
            r.text_rgb, r.outline_rgb = tinted_short(img, r.box) or [0, 0, 0], [255, 255, 255]
    except Exception:  # noqa: BLE001
        pass


def region_target_box(r: Region, cfg: Config, page_w: int, page_h: int) -> list[int]:
    """글자를 배치할 영역. 넓히기로 정해진 값이 있으면 그것, 말풍선이면 본체(없으면 탐지 박스)에서
    안쪽 여백을 뺀 박스, 그 밖이면 글자 박스를 가로로 넓힌 것."""
    if r.target_box:
        b = r.target_box
        return [max(0, b[0]), max(0, b[1]), min(page_w, b[2]), min(page_h, b[3])]
    if (r.body_box or r.bubble_box) and r.kind == "bubble_text":
        box = _text_box(r, cfg.render.bubble_inner_margin)
    else:
        # 세로쓰기 글자 박스는 좁고 길다. 가로쓰기용으로 가로를 넓히고 세로를 유지한다.
        x1, y1, x2, y2 = r.box
        bw, bh = x2 - x1, y2 - y1
        extra = max(0, int(bh * 0.6) - bw) // 2
        box = [x1 - extra, y1, x2 + extra, y2]
    return [max(0, box[0]), max(0, box[1]), min(page_w, box[2]), min(page_h, box[3])]


# ---- 겹친 말풍선의 폴리곤 배치 ------------------------------------------------

def _group_polygons(rs: list[Region], gray: np.ndarray, margin: int, tol: int) -> dict[int, np.ndarray]:
    """한 구름 묶음의 실제 내부를 영역별 다각형 마스크로 나눈다. {id(r): 페이지 크기 bool 마스크}

    - 내부: 각 영역에서 flood fill 한 말풍선 내부의 합집합
    - 꼬리 제거: 열림(opening) 연산으로 가는 돌출부를 떼어 낸다. 꼬리까지 넣으면 무게중심이 끌려 글이
      아래로 처진다(04_02_1 '그랬었나…?')
    - 나누기: 각 픽셀을 원문 글자 상자까지의 거리 ÷ 글 양 가중치가 가장 작은 영역에 준다. 가까운 쪽으로만
      나누면 글이 긴 쪽이 좁은 조각을 받는다
    - 여백: margin 만큼 깎는다. 안 깎으면 글자가 테두리에 닿는다(Tsusauto 038 '후후♡ 그야')"""
    H, W = gray.shape
    M = np.zeros((H, W), np.uint8)
    for r in rs:
        m = bubble_interior(gray, r, tol)
        if m is not None:
            M |= (m > 0).astype(np.uint8)
    if not M.any():
        return {}
    ys, xs = np.where(M)
    X0, Y0, X1, Y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    sub = M[Y0:Y1, X0:X1]
    t = int(np.clip(min(X1 - X0, Y1 - Y0) * 0.08, 5, 40))
    sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * t + 1, 2 * t + 1)))
    lens = [max(1, len(_LETTERS.findall(r.text_ko or ""))) for r in rs]
    mean = sum(lens) / len(lens)
    dists = []
    for r, n in zip(rs, lens):
        inv = np.ones(sub.shape, np.uint8)
        x1, y1, x2, y2 = r.box
        inv[max(0, y1 - Y0):max(0, y2 - Y0), max(0, x1 - X0):max(0, x2 - X0)] = 0
        dists.append(cv2.distanceTransform(inv, cv2.DIST_L2, 3) / math.sqrt(n / mean))
    lab = np.argmin(np.stack(dists), axis=0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    out: dict[int, np.ndarray] = {}
    for k, r in enumerate(rs):
        m = cv2.erode(((sub > 0) & (lab == k)).astype(np.uint8), kernel)
        n, cc = cv2.connectedComponents(m)
        if n <= 1:
            continue
        # 원문 글자 상자와 가장 많이 겹치는 조각만 남긴다
        x1, y1, x2, y2 = r.box
        win = cc[max(0, y1 - Y0):max(0, y2 - Y0), max(0, x1 - X0):max(0, x2 - X0)]
        counts = np.bincount(win.ravel(), minlength=n)[1:] if win.size else np.zeros(n - 1)
        keep = int(np.argmax(counts)) + 1 if counts.any() else int(np.argmax(np.bincount(cc.ravel())[1:])) + 1
        full = np.zeros((H, W), bool)
        full[Y0:Y1, X0:X1] = cc == keep
        out[id(r)] = full
    return out


def _mask_to_poly(mask: np.ndarray) -> list[list[int]] | None:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.5, True).reshape(-1, 2)
    return [[int(x), int(y)] for x, y in c] if len(c) >= 3 else None


def poly_mask(poly: list[list[int]]) -> tuple[np.ndarray, int, int]:
    """저장된 다각형 → (bool 마스크, 왼쪽 x, 위쪽 y). 마스크는 다각형을 감싸는 사각형 크기."""
    pts = np.array(poly, np.int32)
    x0, y0 = int(pts[:, 0].min()), int(pts[:, 1].min())
    w, h = int(pts[:, 0].max()) - x0 + 1, int(pts[:, 1].max()) - y0 + 1
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [pts - [x0, y0]], 1)
    return m > 0, x0, y0


def assign_polygons(page: Page, cfg: Config, gray: np.ndarray) -> None:
    """겹친 말풍선 묶음마다 네모 배치와 폴리곤 배치 중 나은 것을 고른다. 폴리곤을 고르면 r.poly 에 다각형을 둔다.

    render.overlap_layout: auto(묶음에서 가장 작은 글자가 폴리곤 쪽이 더 크면 폴리곤, 같으면 네모) | rect | poly.
    실측(8쪽 16묶음): 가시형·한쪽이 불룩한 말풍선은 폴리곤이 크게
    낫고(02_00_1 31→40px), 원문 세로 열을 따라 가는 띠로 나뉘는 구름에 긴 가로 글을 넣는 경우는 네모가
    낫다(08_06_1 왼쪽 구름: 네모 32px, 폴리곤 25px)."""
    rc = cfg.render
    for r in page.regions:
        r.poly = None
    if rc.overlap_layout == "rect":
        return
    groups: dict[int, list[Region]] = {}
    for r in page.regions:
        if r.group is not None and r.render and r.text_ko.strip() and _in_bubble(r):
            groups.setdefault(r.group, []).append(r)
    sizer = _make_sizer(page, cfg)
    margin = max(4, int(sizer.base * 0.4))
    for rs in groups.values():
        cands = [r for r in rs if r.writing == "auto" and r.target_box]
        if len(rs) < 2 or not cands:
            continue
        masks = _group_polygons(rs, gray, margin, cfg.erase.flood_tolerance)
        fits = {}
        for r in cands:
            if id(r) not in masks:
                break
            m = masks[id(r)]
            ys, xs = np.where(m)
            text = sizer._text(r)
            f = fit_polygon(text, sizer.font_path, m[ys.min():ys.max() + 1, xs.min():xs.max() + 1],
                            sizer.base, sizer.minimum, sizer.spacing, sizer.font_path)
            if f is None:
                break
            fits[id(r)] = f[0]
        else:
            rect_min = min(sizer(r, r.target_box[2] - r.target_box[0], r.target_box[3] - r.target_box[1])
                           for r in cands)
            poly_min = min(fits.values())
            if rc.overlap_layout == "poly" or poly_min > rect_min:
                for r in cands:
                    r.poly = _mask_to_poly(masks[id(r)])


def page_weight_check(page: Page, threshold: float, keep_high: float = 1.5, keep_low: float = 0.5) -> None:
    """한 페이지 말풍선 대사의 굵기를 페이지 중앙값으로 통일한다.

    한 페이지의 조판 대사는 대개 같은 글꼴·굵기인데, 측정값이 기준선 근처면 영역마다 0.14 / 0.16 처럼
    갈려 가는 글꼴과 굵은 글꼴이 한 페이지에 섞인다(09_07, 06_04_1). 페이지 중앙값으로 한쪽을 정하고,
    중앙값에서 크게 벗어난 영역(keep_high 배 이상 굵거나 keep_low 배 이하로 가는 것)만 자기 측정값을
    따른다 — 정말로 굵게 외치는 말풍선은 그대로 남는다. keep_low 는 0.6 이던 것을 0.5 로 낮췄다: 여러 열의
    작은 글은 획이 가늘게 재져 같은 글꼴인데도 0.59 배가 나와 가는 글꼴로 갈렸다(Kamaboko 異世界 46쪽)."""
    rs = [r for r in page.regions
          if r.kind == "bubble_text" and r.render and r.category == "dialogue" and r.weight_ratio is not None]
    if len(rs) < 3:
        return
    mid = float(np.median([r.weight_ratio for r in rs]))
    side = "bold" if mid >= threshold else "regular"
    for r in rs:
        v = r.weight_ratio or 0.0
        if r.weight == side or v >= keep_high * mid or v <= keep_low * mid:
            continue
        r.weight = side
        r.notes = (r.notes + f" 굵기:페이지 중앙값({v:.2f}/{mid:.2f})→{side}").strip()
