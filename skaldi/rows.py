"""여백에 가로로 쓴 여러 줄 글을 판독 때부터 줄 단위로 다룬다(ocr.free_rows).

그림 옆 검은 여백에 여러 사람의 말과 나레이션을 색만 바꿔 줄줄이 적는 작품이 있다(Takeda SS 140쪽). 통째로 읽으면 판독이
깨져 원문이 남거나 없는 말을 지어냈고, 색도 상자마다 하나만 재어 모두 검정이 됐다. 여기서는

1. 상자를 줄로 나누고 줄마다 글자 색을 잰다(find_rows). 세로쓰기·그림 위 글·말풍선 글은 None
2. 줄마다 읽은 글을 색·따옴표·줄 간격을 보고 말로 묶는다(group_says). 말마다 번역 번호를 따로 준다(translate._call)
3. 원문 자리에 왼쪽을 맞춰, 말마다 원문 색과 원문 두께의 흰 외곽선으로 쓴다(lay_out, 그리기는 pillow_renderer)
"""
from __future__ import annotations

import colorsys
from dataclasses import dataclass

import cv2
import numpy as np

from .columns import light_rows_on_dark
from .page import Page, Region, Say
from .textfit import text_width, wrap

INK = 140               # 이보다 어두우면 글자 후보
GAP = 0.45              # 줄 사이 빈틈이 보통 줄 간격보다 이만큼(글자 크기 배) 넓으면 문단이 바뀐 것
SMALLEST = 0.6          # 원문 글자 크기의 이 배까지 줄인다


@dataclass
class Row:
    box: list[int]                  # 페이지 좌표
    rgb: list[int]


@dataclass
class Rows:
    rows: list[Row]
    glyph: float                    # 글자 크기(px)
    halo: int                       # 흰 외곽선 두께(px). 바탕이 희어 못 재면 0
    on_white: bool                  # 바탕이 흰가


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], flags.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def _main_color(px: np.ndarray) -> list[int]:
    """가장 많은 색. 한 줄 안에서 색이 바뀌면 중앙값은 두 색 사이의 없는 색이 된다."""
    q = (px // 48).astype(np.int32)
    key = q[:, 0] * 36 + q[:, 1] * 6 + q[:, 2]
    top = np.median(px[key == np.bincount(key).argmax()], axis=0)
    near = px[np.linalg.norm(px.astype(np.float32) - top, axis=1) < 45]
    c = [int(v) for v in np.median(near if len(near) else px, axis=0)]
    return [0, 0, 0] if max(c) < 60 and max(c) - min(c) < 30 else c


def find_rows(img: np.ndarray, box: list[int]) -> Rows | None:
    """box(페이지 좌표) 안의 글이 고른 바탕에 가로로 쓴 어두운 글이면 줄 목록(위→아래), 아니면 None."""
    H, W = img.shape[:2]
    if light_rows_on_dark(img[max(0, box[1]):box[3], max(0, box[0]):box[2]]):
        return None                                 # 흰 글자다. 글자 사이의 회색 바탕을 줄로 재 앞 글자가 잘렸다
    x0, y0 = max(0, box[0] - 24), max(0, box[1] - 12)
    crop = img[y0:min(H, box[3] + 12), x0:min(W, box[2] + 24)]
    h, w = crop.shape[:2]
    if h < 20 or w < 60:
        return None
    lum = crop.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    n, lab, st, cen = cv2.connectedComponentsWithStats((lum < INK).astype(np.uint8), connectivity=8)
    x, y, cw, ch, area = st.T
    big = np.maximum(cw, ch)
    ok = (area >= 8) & (big <= 0.06 * max(H, W)) & (x > 0) & (y > 0) & (x + cw < w) & (y + ch < h)
    ok[0] = False
    if ok.sum() < 6:
        return None
    # 글자 크기: 큰 획 덩어리들의 크기. 작은 점·탁점에 끌려 내려가지 않게 넓이로 무게를 준다
    ids = np.where(ok)[0]
    order = ids[np.argsort(big[ids])]
    g = float(big[order][np.searchsorted(np.cumsum(area[order]), 0.6 * area[order].sum())])
    if g < 12:
        return None
    ink = ok[lab]
    bands = [(a, b) for a, b in _runs(ink.sum(1) > 0) if b - a >= 0.5 * g]
    if not bands:
        return None
    single = [b - a for a, b in bands if b - a < 1.6 * g]
    tall = float(np.median(single)) if single else 1.1 * g      # 한 줄의 높이
    # 괄호나 하트가 옆 줄에 닿으면 두 줄이 한 띠가 된다. 가장 성긴 데서 자른다
    pieces: list[tuple[int, int]] = []
    prof = ink.sum(1).astype(np.float32)
    for a, b in bands:
        k = 1 + int(round(max(0.0, (b - a) - tall) / (1.15 * tall)))
        cuts = [a]
        for i in range(1, k):
            mid, r = a + (b - a) * i / k, 0.25 * tall
            lo, hi = int(mid - r), int(mid + r) + 1
            cuts.append(lo + int(np.argmin(prof[lo:hi])))
        cuts.append(b)
        pieces += list(zip(cuts, cuts[1:]))
    rows, widths = [], []
    for a, b in pieces:
        mine = [i for i in ids if a <= cen[i][1] < b]
        if not mine:
            continue
        x1, x2 = int(min(x[i] for i in mine)), int(max(x[i] + cw[i] for i in mine))
        y1, y2 = int(min(y[i] for i in mine)), int(max(y[i] + ch[i] for i in mine))
        m = np.isin(lab[y1:y2, x1:x2], mine)
        core = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        px = crop[y1:y2, x1:x2][core if core.sum() >= 20 else m]
        rows.append(Row([x0 + x1, y0 + y1, x0 + x2, y0 + y2], _main_color(px)))
        widths.append(x2 - x1)
    if not rows or max(widths) < 3.0 * g:
        return None
    if len(rows) > 1:
        # 세로쓰기는 열마다 빈틈이 있어 글자 하나 폭마다 끊긴다. 가로쓰기는 줄들이 겹쳐 길게 이어진다
        y1, y2 = rows[0].box[1] - y0, rows[-1].box[3] - y0
        if max(widths) < 3 * (y2 - y1) and max(b - a for a, b in _runs(ink[y1:y2].any(0))) < 2.2 * tall:
            return None
        if y2 - y1 >= 1.3 * max(widths):            # 세로로 긴 덩어리는 글자가 나란히 선 세로쓰기다
            return None
    # 글자 바로 둘레는 희고, 떨어진 자리는 한 가지 색이어야 한다
    dist = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5)
    ring = (dist > 0.06 * g) & (dist < 0.12 * g) & (lum > INK)
    if ring.sum() < 50 or np.median(lum[ring]) < 215:
        return None
    far = crop[dist > 0.6 * g].astype(np.float32)
    if len(far) < 200:
        return None
    bg = np.median(far, axis=0)
    if (np.abs(far - bg).max(1) < 24).mean() < 0.75:
        return None
    on_white, halo = bool(bg.min() > 215), 0
    if on_white and len(rows) < 3:                  # 흰 바탕의 짧은 제목·라벨은 예전 방식으로도 잘 나온다
        return None
    if not on_white:
        # 둘레의 흰 픽셀 비율이 절반으로 떨어지는 거리. 옅은 회색 바탕까지 외곽선으로 재지 않게 바탕과 흰색의 가운데서 가른다
        white = max(200.0, (255 + float(bg @ np.array([0.299, 0.587, 0.114]))) / 2)
        while halo + 1 < 0.6 * g:
            at = (dist > halo) & (dist <= halo + 1)
            if halo > 1 and (lum[at] > white).mean() < 0.5:
                break
            halo += 1
    return Rows(rows, tall, halo, on_white)


# ---- 줄을 말로 묶기 ------------------------------------------------------------

def same_voice(a: list[int], b: list[int]) -> bool:
    """같은 사람의 글자 색인가. 밝기만 다른 자주·분홍은 같고(신음은 밝게 쓴다), 검정과 초록은 다르다."""
    ca, cb = max(a) - min(a), max(b) - min(b)
    if min(ca, cb) < 30:
        return max(ca, cb) < 45
    ha, hb = (colorsys.rgb_to_hsv(*(v / 255 for v in c))[0] for c in (a, b))
    return min(abs(ha - hb), 1 - abs(ha - hb)) < 0.12


_BULLET = "■□◆◇●○★☆※"
_OPEN, _CLOSE = "「『（(【", "」』）)】"


def group_says(found: Rows, texts: list[str]) -> list[Say]:
    """줄들을 말로 묶는다. 닫히지 않은 따옴표 안은 이어지는 말이고, 색(사람)이나 문단이 바뀌면 끊는다."""
    from .translate import split_quotes

    kept = [(r, t.strip()) for r, t in zip(found.rows, texts) if t.strip()]
    pitch = [b[0].box[1] - a[0].box[3] for a, b in zip(kept, kept[1:])]
    usual = float(np.percentile(pitch, 30)) if pitch else 0.0
    says: list[Say] = []
    depth = 0
    for i, (r, t) in enumerate(kept):
        new = True
        if says and same_voice(says[-1].rgb, r.rgb):
            para = pitch[i - 1] > usual + GAP * found.glyph
            ended = says[-1].ja.rstrip()[-1:] in _CLOSE
            new = t[0] in _OPEN + _BULLET or (depth <= 0 and (ended or para))
        if new:
            depth = 0
            says.append(Say(ja=t, box=list(r.box), rgb=r.rgb, glyph=r.box[3] - r.box[1]))
        else:
            s = says[-1]
            s.ja += (" " if s.ja[-1].isascii() and t[0].isascii() else "") + t
            s.box = [min(s.box[0], r.box[0]), s.box[1], max(s.box[2], r.box[2]), r.box[3]]
            s.glyph = min(s.glyph, r.box[3] - r.box[1])
        depth = max(0, depth + sum(c in _OPEN for c in t) - sum(c in _CLOSE for c in t))
    # 한 줄에 두 사람의 말이 있으면 나눈다. 줄 하나짜리 말만 자리를 알 수 있어 같은 자리를 나눠 갖는다
    out: list[Say] = []
    for s in says:
        parts = split_quotes(s.ja)
        out += [s.model_copy(update={"ja": p}) for p in parts] if len(parts) > 1 else [s]
    return out


def keep_printed(page: Page) -> None:
    """줄로 읽은 글은 조판한 글이다. 효과음·신음으로 분류됐어도 원본으로 남기지 않고 옮긴다."""
    for r in page.regions:
        if r.says and r.category in ("sfx", "filler") and not r.needs_review:
            r.category, r.render, r.erase, r.notes = "narration", True, "lama", ""


# ---- 원문 자리에 쓰기 ----------------------------------------------------------

@dataclass
class Placed:
    text: str
    x: int
    y: int
    size: int
    rgb: list[int]


def left_edge(r: Region) -> int:
    """글줄이 시작하는 x. 옆 그림 조각이 붙어 왼쪽으로 삐져나온 줄이 있어 중앙값을 쓴다."""
    return int(np.median([s.box[0] for s in r.says or []]))


def fill_flat(img: np.ndarray, page: Page, erased: np.ndarray) -> None:
    """고른 바탕 위의 글을 지운 자리는 바탕색으로 칠한다. 그림을 메우는 모델은 흰 바탕에 옅은 얼룩을 남긴다."""
    for r in page.regions:
        if not (r.says and r.render and r.erase == "lama"):
            continue
        pad = r.halo_px + 4
        x1, y1 = max(0, left_edge(r) - pad), max(0, min(s.box[1] for s in r.says) - pad)
        x2, y2 = max(s.box[2] for s in r.says) + pad, max(s.box[3] for s in r.says) + pad
        area = img[y1:y2, x1:x2]
        # 지우기 마스크가 놓친 점·획 끝도 글자에 붙어 있다. 조금 넓혀 함께 칠한다
        k = 2 * int(0.15 * r.says[0].glyph) + 1
        area[cv2.dilate(erased[y1:y2, x1:x2], np.ones((k, k), np.uint8)) > 0] = np.median(area.reshape(-1, 3), axis=0).astype(np.uint8)


def _room(clean: np.ndarray, page: Page, r: Region, x: int, margin: int) -> tuple[int, int]:
    """(오른쪽 끝, 아래 끝). 바탕색이 이어지고 다른 글이 없는 데까지 넓힌다."""
    x1, y1, x2, y2 = r.box
    others = [o.box for o in page.regions if o is not r]
    right, bottom = page.width - margin, page.height - margin
    for b in others:
        if b[0] >= x2 - 10 and min(b[3], y2) > max(b[1], y1):
            right = min(right, b[0] - margin)
        if b[1] >= y1 + 0.5 * (y2 - y1) and b[1] > y1 and min(b[2], right) > max(b[0], x1):
            bottom = min(bottom, b[1] - margin // 2)
    strip = clean[y1:y2, x1:x2].reshape(-1, 3)
    bg = np.median(strip, axis=0)
    flat = (np.abs(clean.astype(np.int16) - bg).max(2) < 40)
    cols = flat[y1:y2, x2:max(x2, right)].mean(0) if right > x2 else np.zeros(0)
    stop = np.where(cols < 0.98)[0]
    right = max(x2, x2 + int(stop[0]) - margin) if len(stop) else max(x2, right)
    lines = flat[y2:max(y2, bottom), x1:x2].mean(1) if bottom > y2 else np.zeros(0)
    stop = np.where(lines < 0.98)[0]
    bottom = y2 + int(stop[0]) - margin if len(stop) else bottom
    return right, max(bottom, y1 + int(0.8 * (y2 - y1)))


def lay_out(clean: np.ndarray, page: Page, r: Region, parts: list[tuple[str, Say]], font: str,
            fallback: str | None, line: float) -> list[Placed]:
    """말마다 줄을 나눠 원문 자리에 왼쪽을 맞춰 놓는다. 넘치면 문단 사이를 좁히고, 그래도 넘치면 글자를 줄인다."""
    if not parts:
        return []
    x = left_edge(r)
    med = float(np.median([s.glyph for _, s in parts]))
    # 하트·괄호 때문에 조금 흔들린 크기는 맞추고, 크게 쓴 외침만 크게 둔다
    glyph = [s.glyph if s.glyph > 1.25 * med else med for _, s in parts]
    right, bottom = _room(clean, page, r, x, int(0.5 * med))
    top = parts[0][1].box[1]
    best: list[Placed] = []
    for m in np.arange(1.0, SMALLEST - 0.01, -0.04):
        blocks = []
        for (text, s), g in zip(parts, glyph):
            size = max(8, int(g * m))
            width = max(20, int(right - x - 0.9 * size))        # 줄 끝에 매다는 문장부호 자리를 뺀다
            lines = wrap(text, font, size, width, False, fallback)
            if lines is None:
                lines = wrap(text, font, size, width, True, fallback) or [text]
            blocks.append((size, lines, s))
        for squeeze in (1.0, 0.5, 0.0):
            out, y, prev = [], float(top), None
            for size, lines, s in blocks:
                if prev is not None:
                    gap = max(0.0, s.box[1] - prev.box[3] - 0.45 * med) if s.box[1] > prev.box[1] else 0.0
                    y += squeeze * gap
                for t in lines:
                    out.append(Placed(t, x, int(y), size, s.rgb))
                    y += size * line
                prev = s
            best = out
            if y - (line - 1) * out[-1].size <= bottom:
                return out
    return best


def widest(placed: list[Placed], font: str, fallback: str | None) -> int:
    return int(max(p.x + text_width(p.text, font, p.size, fallback) for p in placed))
