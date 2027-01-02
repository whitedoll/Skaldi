"""세로쓰기 글자 덩어리를 열 단위로 나눈다.

탐지기는 나란한 세로 열 여러 개(나레이션 3열 + 옆의 대사 1열)를 한 상자로 묶어 준다. 그대로 두면
- OCR 은 크롭을 정해진 크기로 줄여 읽는데, 열이 많고 긴 상자는 글자가 뭉개진다
- 비전 모델도 긴 상자에서는 열 몇 개를 빠뜨리고 읽는다(test02 316쪽: 분홍 대사 한 열이 통째로 빠졌다)
- 색이 다른 대사와 나레이션이 한 덩어리로 번역·지우기·렌더링된다

그래서 열을 찾아 열마다 읽고, 색이 다른 열 묶음은 별도 영역으로 떼어 낸다.

열 찾기: 픽셀 투영(열마다 잉크가 있는지)으로는 못 한다. 그림 위 글자의 흰 외곽선이 옆 열과 맞붙어
여러 열이 한 덩어리로 보인다. 대신 '흰색이 아닌 픽셀' 덩어리를 글자 조각으로 보고,
조각의 가로 중심을 면적 가중치로 쌓아 봉우리를 찾는다. 같은 열의 글자는 가로 중심이 한 줄로 늘어서고,
열 사이 흰 테두리 틈으로 보이는 배경 조각은 작아서 봉우리를 만들지 못한다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

INK_LUM = 190           # 이보다 어두우면 잉크(검정·분홍·파랑·초록 글자 모두 걸린다. 흰 외곽선은 빠진다)


def comp_glyph_size(sizes: list[float], areas: list[float]) -> float:
    """글자 조각들의 크기(긴 변)와 넓이로 글자 크기 g 를 어림한다.

    보통은 조각 개수 기준 80 백분위다. 그런데 바탕에 분홍 망점(톤)이 깔리면 점 하나하나가 잉크 조각으로
    잡혀(분홍은 밝기 183 이라 INK_LUM 아래) 개수로는 점이 압도한다 — nashio 3권 10쪽: 63px 글자가 g=18 로
    잡혀 번역문이 16px 로 작게 그려지고, 지우기 마스크(ink_glyph_mask)도 g 의 1.6 배 넘는 진짜 글자를 빼서
    원문이 그대로 남았다. 넓이로 가중한 중앙값이 개수 기준의 2 배를 넘으면 잔조각이 압도한 것이므로 그쪽을 쓴다."""
    g = float(np.percentile(sizes, 80))
    order = np.argsort(sizes)
    sz = np.asarray(sizes, float)[order]
    cum = np.cumsum(np.asarray(areas, float)[order])
    gw = float(sz[int(np.searchsorted(cum, 0.5 * cum[-1]))])
    return gw if gw > 2.0 * g else g
COLOR_SPLIT = 90        # 이웃 열의 글자 색 차이(RGB 거리)가 이보다 크면 다른 글로 본다


@dataclass
class Column:
    x1: int             # 크롭 안 좌표
    x2: int
    y1: int
    y2: int
    peak: int           # 글자 가로 중심
    rgb: tuple[int, int, int]
    n: int              # 글자 크기만 한 조각 수
    halo: tuple[int, int, int] | None = None   # 글자 바로 둘레의 색(흰 외곽선을 두른 글씨면 흰색)


DARK_BG = 0.5           # 크롭에서 아주 어두운 픽셀(밝기 40 미만)이 이만큼 넘고
DARK_BG_MID = 0.15      # 중간 회색(40~215)이 이만큼 안 되면 평평한 검은 바탕으로 보고 반대로도 재 본다
DARK_BG_WIN = 1.5       # 반대로 잰 글자 크기가 이 배를 넘을 때만 그쪽을 믿는다


def find_columns(rgb: np.ndarray) -> tuple[list[Column], float]:
    """세로쓰기 글자 크롭(RGB 배열)의 열 목록(왼쪽→오른쪽)과 글자 크기(px). 못 찾으면 ([], 0).

    기본은 '어두운 픽셀 = 글자'다. 검은 바탕의 흰 글자에서는 바탕이 큰 덩어리로 빠지고 흰 획 사이에 갇힌
    검은 틈(あ·の·口 의 속)만 남아, 그 틈이 열처럼 늘어서 글자 크기가 1/4 로 잡혔다(Sei Shoujo Gakuen 2
    011쪽: 45px 글자가 9px → 번역문 12px). 그래서 크롭이 평평한 검은 바탕이면 '밝은 픽셀 = 글자'로도 재 보고,
    그쪽 글자 크기가 뚜렷이 크면 그것을 쓴다. 이때 열의 rgb 는 흰 글자색, halo 는 검은 바탕색이 된다.

    회색 그림 위에서는 반대로 재면 밝은 그림 조각을 글자로 잡아 틀리므로(옛 결과 52 작품 비교: 그림 위
    효과음·나레이션 수십 곳이 5~13px 로 잡혔다) 평평한 검은 바탕에서만 한다. 검은 말풍선 위의 '흰 외곽선
    두른 검은 글씨'는 원래 방식이 맞게 잰다(Shamidou 12쪽: 37px). 반대로 재면 흰 외곽선이 세로로 이어진
    긴 덩어리가 되므로, 반대쪽은 넓이 가중 없이 개수 기준으로만 글자 크기를 잡고 크롭 폭보다 큰 값은 버린다."""
    h, w = rgb.shape[:2]
    if h < 16 or w < 8:
        return [], 0.0
    a = rgb.astype(np.float32)
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    cols, g = _find_columns(rgb, lum < INK_LUM)
    if (lum < 40).mean() >= DARK_BG and ((lum >= 40) & (lum < 215)).mean() <= DARK_BG_MID:
        cols2, g2 = _find_columns(rgb, lum > 255 - INK_LUM, area_weighted=False)
        if cols2 and g2 <= 0.9 * w and (not cols or g2 > DARK_BG_WIN * g):
            return cols2, g2
    return cols, g


def _find_columns(rgb: np.ndarray, ink: np.ndarray, area_weighted: bool = True) -> tuple[list[Column], float]:
    """ink(글자로 볼 픽셀 bool 마스크) 기준으로 find_columns 를 한다. 바탕은 ink 가 아닌 픽셀이다.
    area_weighted=False 면 글자 크기를 조각 개수 기준 80 백분위로만 잡는다(망점 보정을 하지 않는다)."""
    h, w = rgb.shape[:2]
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    comps = []
    for i in range(1, n):
        x, y, cw, ch, area = (int(v) for v in st[i])
        if area < 8 or max(cw, ch) > 0.3 * max(h, w):
            continue                       # 잡티, 또는 테두리·그림 같은 큰 덩어리
        if x == 0 or y == 0 or x + cw >= w or y + ch >= h:
            continue                       # 크롭 가장자리에 걸친 것은 그림 조각이다
        comps.append((x, y, cw, ch, area, i))
    if len(comps) < 4:
        return [], 0.0
    sizes = [max(c[2], c[3]) for c in comps]
    g = comp_glyph_size(sizes, [c[4] for c in comps]) if area_weighted else float(np.percentile(sizes, 80))
    comps = [c for c in comps if 0.2 * g <= max(c[2], c[3]) <= 1.6 * g]
    if not comps:
        return [], 0.0

    hist = np.zeros(w + 1)
    for c in comps:
        hist[int(c[0] + c[2] / 2)] += c[4]
    sig = max(1.0, 0.15 * g)
    kern = np.exp(-0.5 * (np.arange(-int(3 * sig), int(3 * sig) + 1) / sig) ** 2)
    sm = np.convolve(hist, kern, mode="same")
    peaks: list[int] = []
    for x in np.argsort(-sm):
        if sm[x] < 0.12 * sm.max():
            break
        if all(abs(int(x) - q) >= 0.75 * g for q in peaks):
            peaks.append(int(x))
    peaks.sort()

    members: dict[int, list] = {q: [] for q in peaks}
    for c in comps:
        cx = c[0] + c[2] / 2
        q = min(peaks, key=lambda q: abs(q - cx))
        if abs(q - cx) <= 0.6 * g:
            members[q].append(c)
    cols: list[Column] = []
    for q in peaks:
        big = [c for c in members[q] if max(c[2], c[3]) >= 0.5 * g]
        if len(big) < 2:
            continue                       # 루비(작은 글자)나 떨어진 기호
        glyph = np.isin(lab, [c[5] for c in big])
        px = rgb[glyph]
        ring = cv2.dilate(glyph.astype(np.uint8), np.ones((3, 3), np.uint8),
                          iterations=max(2, int(0.08 * g))).astype(bool) & ~glyph & ~ink
        halo = tuple(int(v) for v in np.median(rgb[ring], axis=0)) if ring.sum() >= 20 else None
        cols.append(Column(
            x1=min(c[0] for c in big), x2=max(c[0] + c[2] for c in big),
            y1=min(c[1] for c in big), y2=max(c[1] + c[3] for c in big),
            peak=q, rgb=tuple(int(v) for v in np.median(px, axis=0)), n=len(big), halo=halo))
    return cols, g


ENCLOSED = 0.25         # 밝은 글자가 가둔 어두운 자리의 상한(글자 넓이 대비). 目·口 가 많은 글은 0.15 를 넘는다


def light_rows_on_dark(rgb: np.ndarray) -> bool:
    """어두운 바탕에 밝은 글자로 가로로 쓴 글(인물 소개 판, 상태 창, 목차)인가. 흰 외곽선을 두른 검은 글씨는 아니다."""
    return light_row_height(rgb) is not None


def light_row_height(rgb: np.ndarray) -> int | None:
    """어두운 바탕에 밝은 글자로 가로로 쓴 글이면 글줄의 높이(px), 아니면 None.

    find_columns 는 세로쓰기를 재는 것이라 이런 글에서는 글자 사이의 어두운 틈을 '흰 둘레를 두른 검은 글자'로 잰다.
    그 값을 믿으면 그림 위 글로 보고 판 밖으로 옮기고(Takeda SS 2편 002·009쪽: 상자 위로 170px) 검정으로 그렸다.
    흰 외곽선은 검은 획을 가두므로, 밝은 조각이 가둔 넓이가 작을 때만 밝은 글자로 본다.

    바탕이 아주 어둡지 않아도(밝기 60~115) 한 가지 색으로 고르면 받는다. 목차의 바탕이 위에서 아래로 어두워져 아래쪽
    줄만 흰 글로 보았고, 위쪽 줄은 같은 65px 글자를 4~95px 로 쟀다(Kouhai Police 002쪽). 줄 밑의 긴 밑줄은 세지 않는다."""
    h, w = rgb.shape[:2]
    if min(h, w) < 16 or w < 0.7 * h:
        return None
    lum = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    light = lum > 190
    if not 0.03 < light.mean() < 0.35:
        return None
    if (lum < 70).mean() < 0.65:
        low, high = np.percentile(lum[~light], [10, 90])
        if high > 150 or high - low > 40:
            return None
    n, lab, st, _ = cv2.connectedComponentsWithStats(light.astype(np.uint8), connectivity=8)
    rules = [i for i in range(1, n) if st[i][2] > 0.3 * max(h, w) and st[i][2] >= 8 * st[i][3]]
    light &= ~np.isin(lab, rules)
    keep = [i for i in range(1, n) if st[i][4] >= 8 and max(st[i][2], st[i][3]) <= 0.3 * max(h, w)]
    if len(keep) < 4:
        return None
    ink = np.isin(lab, keep)
    if ink.sum() < 0.7 * light.sum():               # 밝은 그림이 섞였다
        return None
    n, lab, st, _ = cv2.connectedComponentsWithStats((~ink).astype(np.uint8), connectivity=4)
    edge = set(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]).tolist())
    if sum(st[i][4] for i in range(1, n) if i not in edge) > ENCLOSED * ink.sum():
        return None
    runs = np.diff(np.concatenate([[0], (ink.mean(1) > 0.01).astype(np.int8), [0]]))
    tall = np.where(runs == -1)[0] - np.where(runs == 1)[0]
    if not len(tall):
        return None
    height = int(np.median(tall[tall >= 0.6 * tall.max()]))
    across = np.flatnonzero(ink.any(0))
    if w >= 2.5 * h or len(tall) == 1 and across[-1] - across[0] >= 2 * height:      # 한 줄짜리 제목, 쪽 번호
        return height

    # 높이가 같은 줄이 셋 이상 넉넉히 떨어져 있고 글자가 옆으로 이어지면 가로쓰기다. 줄 끝이 들쭉날쭉한 짧은 글은
    # 아래의 빈틈 비율로는 안 갈렸다. 세로쓰기는 열 사이가 비어 옆으로 이어지지 않는다
    tops, ends = np.where(runs == 1)[0], np.where(runs == -1)[0]
    if len(tall) >= 3 and tall.min() >= 0.85 * tall.max() and (tops[1:] - ends[:-1]).min() >= 0.2 * height:
        side = np.diff(np.concatenate([[0], ink.any(0).astype(np.int8), [0]]))
        if (np.where(side == -1)[0] - np.where(side == 1)[0]).max() >= 3 * height:
            return height

    def gaps(v: np.ndarray) -> float:
        on = np.flatnonzero(v)
        v = v[on[0]:on[-1] + 1]
        return float((v < 0.12 * np.percentile(v, 90)).mean())

    between = gaps(ink.sum(1))                      # 글줄 사이의 빈틈. 가로쓰기는 줄 사이가, 세로쓰기는 열 사이가 빈다
    return height if between >= 0.25 and between >= 1.8 * gaps(ink.sum(0)) else None


def dominant_colors(cols: list[Column]) -> tuple[list[int], list[int] | None]:
    """(글자 채움 색, 둘레 색). 조각이 많은 열의 값을 따른다."""
    main = max(cols, key=lambda c: c.n)
    return list(main.rgb), (list(main.halo) if main.halo else None)


def pitch(cols: list[Column], g: float) -> float:
    """열 간격. 열이 하나면 글자 크기의 1.25 배로 어림한다."""
    if len(cols) < 2:
        return 1.25 * g
    return float(np.median(np.diff([c.peak for c in cols])))


def glyph_size(cols: list[Column], g: float) -> int:
    """원문 글자 크기(px). 열 폭이 곧 전각 글자 폭이다. 쉼표·괄호가 옆으로 삐져나와 폭이 조금 커지므로
    0.9 를 곱하고, 조각 크기로 잰 값(g)과 크게 어긋나지 않게 묶는다."""
    widths = [c.x2 - c.x1 for c in cols if c.n >= 3] or [c.x2 - c.x1 for c in cols]
    return int(np.clip(0.9 * float(np.median(widths)), 0.8 * g, 1.3 * g))


def drop_ghosts(cols: list[Column], g: float) -> list[Column]:
    """열과 열 사이의 잔조각이 열로 잡힌 것을 뺀다.

    글자 폭보다 가까이 붙은 두 열은 있을 수 없으므로 조각이 적은 쪽이 가짜다. 가짜 열의 상자는 양옆 열의 글자를 반씩
    담아, 열마다 읽으면 옆줄이 한 번 더 읽히고 번역에도 그 줄이 두 번 나왔다(Takeda SS 2편 008·011·014·023쪽)."""
    cols = sorted(cols, key=lambda c: c.peak)
    if len(cols) < 3:
        return cols
    glyph = min(g, float(np.median([c.x2 - c.x1 for c in cols])))
    while len(cols) > 2:
        near = [(a, b) for a, b in zip(cols, cols[1:]) if b.peak - a.peak < 0.9 * glyph]
        if not near:
            break
        ghost = min((c for pair in near for c in pair), key=lambda c: c.n)
        cols = [c for c in cols if c is not ghost]
    return cols


def short_edges(rgb: np.ndarray, cols: list[Column], g: float) -> list[Column]:
    """맨 왼쪽·오른쪽 열에서 꼭 한 칸 옆에 있는 짧은 열. 없으면 빈 목록.

    find_columns 는 긴 열에 견줘 잉크가 12% 도 안 되면 열로 보지 않아, 긴 대사 끝에 붙은 두세 글자짜리 대답이 통째로
    빠졌다(Takeda SS 2편 008쪽: 10%). 기준을 낮추면 잡티가 열이 되므로, 열 간격이 맞고 첫 글자 높이가 다른 열과
    나란하며 글자 크기 조각이 이어진 곳만 본다. 그래도 그림일 수 있으니 부르는 쪽이 읽어 보고 정한다."""
    cols = sorted(cols, key=lambda c: c.peak)
    if len(cols) < 3 or g <= 0:
        return []
    step = pitch(cols, g)
    if not 0.9 * g <= step <= 2.5 * g:
        return []
    a = rgb.astype(np.float32)
    ink = a @ np.array([0.299, 0.587, 0.114], np.float32) < INK_LUM
    top, color, H, W = float(np.median([c.y1 for c in cols])), cols[len(cols) // 2].halo, *ink.shape
    out = []
    for peak in (cols[0].peak - step, cols[-1].peak + step):
        x1, x2 = int(peak - 0.5 * step), int(peak + 0.5 * step)
        y1, y2 = max(0, int(top - 0.5 * g)), H
        if peak - 0.4 * g < 0 or peak + 0.4 * g > W:
            continue
        x1, x2 = max(0, x1), min(W, x2)
        n, lab, st, _ = cv2.connectedComponentsWithStats(ink[y1:y2, x1:x2].astype(np.uint8), connectivity=8)
        # 옆 열이나 그림에 걸친 조각은 창 가장자리에 닿는다
        parts = sorted((int(st[i][1]), int(st[i][1] + st[i][3]), i) for i in range(1, n)
                       if st[i][4] >= 8 and 0.15 * g <= max(st[i][2], st[i][3]) <= 1.6 * g
                       and st[i][0] > 0 and st[i][0] + st[i][2] < x2 - x1 and st[i][1] > 0)
        if not parts or parts[0][0] + y1 > top + g:
            continue
        end, run = parts[0][1], []
        for p in parts:                             # 글자 하나 넘게 비면 거기서 끝난 것이다
            if p[0] - end > g:
                break
            run.append(p)
            end = max(end, p[1])
        ids = [i for *_, i in run]
        big = [i for i in ids if max(st[i][2], st[i][3]) >= 0.5 * g]
        if len(big) < 2:
            continue
        glyph = np.isin(lab, ids)
        ring = cv2.dilate(glyph.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(2, int(0.08 * g))).astype(bool)
        ring &= ~glyph & ~ink[y1:y2, x1:x2]
        if ring.sum() < 20:
            continue
        crop = rgb[y1:y2, x1:x2]
        halo = np.median(crop[ring], axis=0)
        if color is None or np.linalg.norm(halo - np.array(color)) > 40:      # 바탕이 다르면 그림이다
            continue
        out.append(Column(x1=x1 + int(min(st[i][0] for i in ids)), x2=x1 + int(max(st[i][0] + st[i][2] for i in ids)),
                          y1=y1 + run[0][0], y2=y1 + end, peak=int(round(peak)),
                          rgb=tuple(int(v) for v in np.median(crop[np.isin(lab, big)], axis=0)), n=len(big),
                          halo=tuple(int(v) for v in halo)))
    return out


def column_boxes(box: list[int], cols: list[Column], g: float, page_w: int, page_h: int) -> list[list[int]]:
    """열마다 읽을 페이지 좌표 상자. 오른쪽 열부터(세로쓰기 읽는 순서)."""
    x0, y0 = box[0], box[1]
    half = pitch(cols, g) / 2
    pad = int(0.3 * g)
    out = []
    for c in sorted(cols, key=lambda c: -c.peak):
        out.append([max(0, int(x0 + c.peak - half)), max(0, y0 + c.y1 - pad),
                    min(page_w, int(x0 + c.peak + half)), min(page_h, y0 + c.y2 + pad)])
    return out


def color_groups(cols: list[Column]) -> list[list[Column]]:
    """이웃 열끼리 글자 색이 비슷하면 한 묶음(왼쪽→오른쪽). 분홍 대사 열과 검정 나레이션 열을 가른다."""
    groups: list[list[Column]] = []
    for c in cols:
        if groups and np.linalg.norm(np.subtract(c.rgb, groups[-1][-1].rgb)) <= COLOR_SPLIT:
            groups[-1].append(c)
        else:
            groups.append([c])
    return groups


def stands_in_columns(rgb: np.ndarray) -> bool:
    """여러 열이 늘어선 세로쓰기가 분명한가. 세로글은 열 사이가 비고, 가로글은 줄 사이가 빈다.

    가로글도 열로 잘라 재면 열이 나오므로, 글자가 있는 범위에서 빈 세로 띠가 빈 가로 띠보다 뚜렷이 많은지 본다
    (Takeda SS 2편 013쪽 16열. 뒤섞여 읽힌 가로글은 거꾸로이거나 비슷했다)."""
    cols, g = find_columns(rgb)
    cols = drop_ghosts(cols, g)
    if len(cols) < 5:
        return False
    zone = np.zeros(rgb.shape[:2], bool)
    for c in cols:
        zone[c.y1:c.y2, c.x1:c.x2] = True
    ink = zone & (rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) < 110)
    ys, xs = np.where(ink)
    if len(ys) < 50:
        return False
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    empty = lambda p: float((p < 0.1 * p.mean()).mean())  # noqa: E731
    return empty(ink.sum(0)) - empty(ink.sum(1)) >= 0.2


def is_vertical_block(box: list[int]) -> bool:
    """세로쓰기 글자 덩어리로 볼 만큼 세로로 긴가."""
    return (box[3] - box[1]) >= 1.3 * (box[2] - box[0])


def measure(image: Image.Image, box: list[int]) -> tuple[list[Column], float]:
    x1, y1, x2, y2 = box
    return find_columns(np.asarray(image.convert("RGB").crop((x1, y1, x2, y2))))


def split_by_color(image: Image.Image, regions: list) -> list:
    """말풍선 밖 세로 글자 덩어리 중 글자 색이 다른 열 묶음이 섞인 것을 묶음마다 별도 영역으로 나눈다.

    test02 316쪽: 나레이션 3열(검정)과 '美咲「あっ…♥タケルっ…♥来てたんだっ…♥」'(분홍) 한 열이 한 상자로
    잡혀, 대사가 나레이션 번역에 섞이거나 통째로 빠졌다. 색이 같은 열끼리는 한 문단으로 둔다
    (세로쓰기 문장은 열을 넘어 이어지므로 열마다 쪼개면 문장이 끊긴다)."""
    from .page import Region

    out = []
    for r in regions:
        if r.kind != "free_text" or not is_vertical_block(r.box):
            out.append(r)
            continue
        cols, g = measure(image, r.box)
        groups = [grp for grp in color_groups(cols) if sum(c.n for c in grp) >= 3]
        if len(groups) < 2:
            out.append(r)
            continue
        x0, y0 = r.box[0], r.box[1]
        pad = int(0.3 * g)
        for grp in groups:
            box = [max(r.box[0], x0 + min(c.x1 for c in grp) - pad), max(r.box[1], y0 + min(c.y1 for c in grp) - pad),
                   min(r.box[2], x0 + max(c.x2 for c in grp) + pad), min(r.box[3], y0 + max(c.y2 for c in grp) + pad)]
            out.append(Region(id=r.id, kind=r.kind, box=box, bubble_box=r.bubble_box, score=r.score,
                              bubble_score=r.bubble_score,
                              split_from=r.id))
    return out


def ink_glyph_mask(rgb: np.ndarray, inner: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """글자 채움 픽셀 마스크(크롭 크기, bool). find_columns 와 같은 기준으로 고른 글자 조각이다.
    흰 외곽선·바깥 테두리·그림은 들어가지 않는다. inner(크롭 좌표)를 주면 그 상자에 걸친 조각만 고른다
    — 탐지 상자가 글자를 가로지르면 글자가 크롭 가장자리에 걸려 빠지므로, 넓게 잘라 보고 이렇게 거른다."""
    h, w = rgb.shape[:2]
    out = np.zeros((h, w), bool)
    a = rgb.astype(np.float32)
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    n, lab, st, _ = cv2.connectedComponentsWithStats((lum < INK_LUM).astype(np.uint8), connectivity=8)
    comps = [i for i in range(1, n) if st[i][4] >= 8 and max(st[i][2], st[i][3]) <= 0.3 * max(h, w)
             and not (st[i][0] == 0 or st[i][1] == 0 or st[i][0] + st[i][2] >= w or st[i][1] + st[i][3] >= h)]
    if not comps:
        return out
    g = comp_glyph_size([max(st[i][2], st[i][3]) for i in comps], [st[i][4] for i in comps])
    # 망점 같은 잔조각은 글자가 아니다. g 를 넓이로 다시 잡았을 때만 아래쪽도 거른다(예전 결과는 그대로)
    lo = 0.2 * g if g > float(np.percentile([max(st[i][2], st[i][3]) for i in comps], 80)) else 0
    keep = [i for i in comps if lo <= max(st[i][2], st[i][3]) <= 1.6 * g]
    if inner:
        ix1, iy1, ix2, iy2 = inner
        keep = [i for i in keep if st[i][0] < ix2 and st[i][0] + st[i][2] > ix1
                and st[i][1] < iy2 and st[i][1] + st[i][3] > iy1]
    return np.isin(lab, keep)


_QUOTE = re.compile(r"^.{0,8}?[「『“\"]")     # '美咲「…' 처럼 앞 몇 글자 안에 여는 따옴표


ASIDE = re.compile(r"^[（(].+[）)]$", re.S)       # 통째로 괄호로 묶은 속마음


def merge_unquoted(page) -> None:
    """색으로 나눈 조각 중 따옴표 대사가 하나도 없으면 한 영역으로 다시 합친다.

    색이 다른 열이 늘 다른 사람의 말은 아니다. test02 313쪽은 한 문장 안에서 이름·구절만 분홍으로
    강조했는데('美咲が一番嫌悪するはずの男…' 분홍 / 'なのに美咲は…' 검정), 색으로 나누니 한 문장이 세
    조각으로 따로 번역·배치됐다. 따로 두어야 하는 건 316쪽처럼 '美咲「あっ…♥」' 식의 대사 줄이다.
    통째로 괄호로 묶은 속마음도 따로 둔다(C100 Blue 13쪽 '(コーフンするぅぅ♥♥)' 에 옆 말풍선 글이 이어 붙었다).
    판독이 확정된 뒤에 본다(헛읽으면 따옴표가 없어진다).
    조각 하나라도 원본 유지(needs_review)면 합치지 않는다. 헛읽은 문장이 멀쩡한 번역에 섞이면 안 된다."""
    groups: dict[int, list] = {}
    for r in page.regions:
        if r.split_from is not None:
            groups.setdefault(r.split_from, []).append(r)
    for parts in groups.values():
        # 멀쩡한 조각들 사이에 끼인 원본 유지 조각은 버린다. 흰 외곽선 글씨에서 열 사이 틈이 딴 색 열로
        # 잡혀 생긴 가짜 조각이다(Kamaboko 異世界 18쪽 '心までワシの / (가짜) / 言いなり♥' 가 합쳐지지 않아
        # '마음까지 내' / '말대로♥' 로 따로 번역됨). 합친 상자가 그 자리를 덮으므로 지우기에서도 빠지지 않는다
        good = [r for r in parts if not r.needs_review]
        if len(good) >= 2:
            ux1, ux2 = min(r.box[0] for r in good), max(r.box[2] for r in good)
            bad = [r for r in parts if r.needs_review]
            if bad and all(r.box[0] >= ux1 and r.box[2] <= ux2 for r in bad):
                drop_ids = {id(r) for r in bad}
                page.regions = [r for r in page.regions if id(r) not in drop_ids]
                parts = good
        if len(parts) < 2:
            continue
        if any(r.needs_review for r in parts) or any(
                _QUOTE.match(r.text_ja.strip()) or ASIDE.match(r.text_ja.strip()) for r in parts):
            continue
        parts.sort(key=lambda r: -r.box[0])            # 세로쓰기: 오른쪽 조각부터 읽는다
        head = max(parts, key=lambda r: (r.box[2] - r.box[0]) * (r.box[3] - r.box[1]))
        keep = parts[0]
        keep.text_ja = "".join(r.text_ja for r in parts)
        keep.ocr_alt = "".join(r.ocr_alt for r in parts)
        keep.box = [min(r.box[0] for r in parts), min(r.box[1] for r in parts),
                    max(r.box[2] for r in parts), max(r.box[3] for r in parts)]
        keep.cols = [c for r in parts for c in (r.cols or [])] or None
        confs = [r.ocr_conf for r in parts if r.ocr_conf is not None]
        keep.ocr_conf = min(confs) if confs else None
        keep.category, keep.render, keep.erase = head.category, head.render, head.erase
        orders = [r.order for r in parts if r.order is not None]
        keep.order = min(orders) if orders else keep.order
        keep.split_from = None
        drop = {id(r) for r in parts[1:]}
        page.regions = [r for r in page.regions if id(r) not in drop]


def tall_column(b: list[int]) -> bool:
    return b[3] - b[1] >= 2 * (b[2] - b[0])


def side_by_side(a: list[int], b: list[int], gap: float = 0.6) -> bool:
    """나란히 붙은 한 글의 두 열인가(상자 기준). 조건은 merge_free_columns 설명 참고."""
    wa, wb = a[2] - a[0], b[2] - b[0]
    if min(wa, wb) < 0.6 * max(wa, wb):
        return False
    if abs(a[1] - b[1]) > max(wa, wb):
        return False
    if min(a[3], b[3]) - max(a[1], b[1]) < 0.5 * min(a[3] - a[1], b[3] - b[1]):
        return False
    return max(a[0], b[0]) - min(a[2], b[2]) <= gap * min(wa, wb)


def merge_free_columns(regions: list) -> list:
    """말풍선 밖 세로 글자 중 탐지기가 열마다 따로 잡은 것을 한 영역으로 합친다.

    Kamaboko 異世界 18쪽 '心までワシの / 言いなり♥' 는 두 열이 따로 잡혀(가운데에 가짜 상자도 하나) 열마다
    따로 번역됐고('마음까지 내' / '말대로♥'), 열 폭이 달라 글자 크기(34·24px)와 글꼴 판정도 갈렸다.
    합치는 조건: 둘 다 한 열 폭의 세로로 긴 상자, 폭이 비슷하고(0.6배 이상), 윗줄이 글자 하나 차이 안에서
    맞고, 세로로 절반 넘게 겹치며, 좌우 틈이 글자 폭의 0.6배 이하(겹쳐도 됨). 색이 다른 열은 뒤이어
    split_by_color 가 다시 나눈다."""
    def column_like(r) -> bool:
        return r.kind == "free_text" and tall_column(r.box)

    out = list(regions)
    merged = True
    while merged:
        merged = False
        for i, a in enumerate(out):
            if not column_like(a):
                continue
            for b in out[i + 1:]:
                if column_like(b) and side_by_side(a.box, b.box):
                    keep = a if a.h() >= b.h() else b
                    keep.box = [min(a.box[0], b.box[0]), min(a.box[1], b.box[1]),
                                max(a.box[2], b.box[2]), max(a.box[3], b.box[3])]
                    out.remove(b if keep is a else a)
                    merged = True
                    break
            if merged:
                break
    return out


def clip_to_panel(regions: list, layout: list | None) -> None:
    """말풍선 밖 글 상자가 위아래 옆 칸의 다른 글 상자까지 걸쳤으면 칸 경계에서 자른다.

    Takeda SS 116쪽: '…お互い頑張ろうね♪」' 상자가 아래 칸 글의 열 끝까지 내려가 'ようにして'·'たんだが' 가 섞여 읽혔다.
    잘라 낸 자리의 글자가 모두 그 다른 상자에 들 때만(가로로 거의 덮일 때만) 자르므로 지우기에서 빠지는 글자는 없다."""
    panels = [it["box"] for it in layout or [] if it["cls"] == "panel"]
    for a in regions:
        if a.kind != "free_text":
            continue
        x1, y1, x2, y2 = a.box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        home = [p for p in panels if p[0] <= cx <= p[2] and p[1] <= cy <= p[3]]
        if len(home) != 1:
            continue
        top, bottom, near = home[0][1], home[0][3], 0.02 * (home[0][3] - home[0][1])
        for b in regions:
            if b is a or min(x2, b.box[2]) - max(x1, b.box[0]) < 0.9 * (x2 - x1):
                continue
            if cy < bottom - near <= b.box[1] < a.box[3] <= b.box[3] + near:
                a.box = [x1, a.box[1], x2, b.box[1]]
            elif cy > top + near >= b.box[3] > a.box[1] >= b.box[1] - near:
                a.box = [x1, b.box[3], x2, a.box[3]]


_DEDUP_CORE = re.compile(r"[぀-ヿ一-鿿A-Za-z0-9]")


def dedupe_overlap(page, min_chars: int = 2) -> None:
    """상자가 겹친 두 영역이 같은 글자를 나눠 읽었으면 앞 영역에서 뺀다.

    갈래가 둘인 말풍선에서 탐지기가 한 갈래 상자에 옆 갈래의 첫 열까지 담으면, 그 열이 양쪽에 읽힌다
    (Kamaboko 異世界 28쪽 '催眠で感度上げてるからなド淫乱' + 'ド淫乱♀エルフ♥' → '이 초음란녀' / '초음란 엘프♥').
    앞 영역 끝과 뒤 영역 첫머리가 같은 글자(min_chars 글자 이상)면 앞 영역에서 지운다. 상자는 줄이지 않는다
    — 줄이면 그 자리의 다른 열('からな')까지 지우기에서 빠진다."""
    rs = [r for r in page.regions if r.render and r.text_ja.strip()]
    for a in rs:
        for b in rs:
            if a is b or not (min(a.box[2], b.box[2]) > max(a.box[0], b.box[0])
                              and min(a.box[3], b.box[3]) > max(a.box[1], b.box[1])):
                continue
            ta, tb = a.text_ja, b.text_ja
            n = next((k for k in range(min(len(ta), len(tb)) - 1, 0, -1) if ta.endswith(tb[:k])), 0)
            if len(_DEDUP_CORE.findall(tb[:n])) < min_chars or n >= len(ta):
                continue
            a.text_ja = ta[:-n].rstrip()
            a.notes = (a.notes + f" 겹친 글자 중복 제거('{tb[:n]}', id={b.id})").strip()


def dash_ends(img: np.ndarray, box: list[int]) -> tuple[int, int] | None:
    """세로 글 위아래에 줄표가 붙어 있으면('――夏コミ会場――') 줄표까지 담은 (윗변, 아랫변).

    글 상자에는 줄표가 빠져 있어 지워지지 않고, 지운 자리를 채울 때 두 줄표가 하나로 이어지기까지 했다(Takeda SS 115쪽).
    칸 선이나 그림 선을 줄표로 보지 않도록, 위아래 모두 같은 자리에 비슷한 길이와 굵기로 있을 때만 받는다."""
    x1, y1, x2, y2 = box
    w, H = x2 - x1, img.shape[0]
    if w < 12 or y2 - y1 < 1.5 * w:
        return None
    cx, half = (x1 + x2) // 2, max(4, int(0.25 * w))
    band = img[:, max(0, cx - half):cx + half].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)

    def run(start: int, step: int):
        """start 에서 step 방향으로 이어지는 가는 획: (끝 줄, 길이, 가운데, 굵기)"""
        rows, y, skipped = [], start, 0
        while 0 <= y < H and len(rows) < 8 * w:
            dark = np.flatnonzero(band[y] < 90)
            thin = 2 <= len(dark) <= 0.25 * w and dark[-1] - dark[0] < 0.3 * w and band[y].max() > 170
            if thin and (not rows or abs(dark.mean() - rows[-1][1]) < 2.5):
                rows.append((y, float(dark.mean()), len(dark)))
            elif rows:
                break
            else:
                skipped += 1
                if skipped > 0.6 * w:
                    return None
            y += step
        if len(rows) < 0.8 * w or len(rows) >= 8 * w:
            return None
        c = [r[1] for r in rows]
        return (rows[-1][0], len(rows), float(np.median(c)), float(np.median([r[2] for r in rows]))) \
            if max(c) - min(c) < 0.08 * w + 2 else None

    up, down = run(y1 + int(0.1 * w), -1), run(y2 - int(0.1 * w), 1)
    if (up is None or down is None or abs(up[2] - down[2]) > 0.08 * w + 2 or max(up[3], down[3]) > 1.6 * min(up[3], down[3])
            or max(up[1], down[1]) > 1.5 * min(up[1], down[1])):
        return None
    return up[0], down[0] + 1
