"""검은 붓 얼룩을 바탕에 깐 손글씨 대사(Kuramari)와, 검은 테두리를 두른 흰 글씨를 픽셀로 가려낸다.

얼룩 글은 '검은 글자 → 흰 외곽선 → 다시 검은 얼룩' 이라 말풍선도 그림 위 글도 아니다. 그림 위 글로 보고 지우면 얼룩까지
메워져, 말풍선 노릇을 하던 바탕이 사라지고 번역문이 엉뚱한 빈자리로 옮겨졌다. 얼룩은 남기고 글자만 바꾼다."""
from __future__ import annotations

import re

import cv2
import numpy as np

REACH = 0.0021          # 흰 외곽선 두께의 절반쯤(페이지 긴 변 대비)
GAP_MIN = 0.27          # 검은 조각 둘레 가운데 건너편도 검은 흰 틈의 비율. 얼룩 글 21곳 0.31 이상, 다른 검은 글 41곳 0.22 이하
# 아래 여섯은 93개 작품 8164쪽에서 GAP_MIN 만으로 잘못 걸린 활자·어두운 바탕 위 글을 뺀다(괄호는 진짜 얼룩 글 19곳의 값)
GAP_SURE = 0.305        # 얼룩이라고 확정할 때의 흰 틈(0.31 이상)
FILL_MIN = 0.45         # 메운 덩어리 안 검은 비율(0.46 이상). 활자는 글자 사이가 비어 낮다
REST_MAX = 0.42         # 상자 안 검정 가운데 덩어리에 안 든 것(0.41 이하). 어두운 바탕은 상자 밖까지 이어져 덩어리에서 빠진다
AROUND_MAX = 0.65       # 흰 테두리 바로 바깥의 어두운 비율(0.56 이하)
PRINT_MAX = 0.74        # 인쇄 글꼴 일치도(0.72 이하). 얼룩은 손글씨에만 깐다
PIECES_MIN = 12         # 검은 조각 수(18 이상). 글자 사이로 비친 얼룩이 잘게 갈려 많다. 흰 말풍선 안 활자·흰 글씨는 8 이하
SOLID_MAX = 0.70        # 덩어리 안 검은 비율. 얼룩 글 0.65 이하, 검은 테두리를 두른 흰 글씨 0.74 이상
DARK, WHITE = 80, 215


def _el(k: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))


def reach(shape: tuple[int, ...]) -> int:
    return max(3, round(REACH * max(shape[:2])))


def _window(lum: np.ndarray, box: list[int], pad: int) -> tuple[int, int, int, int]:
    h, w = lum.shape
    return max(0, box[0] - pad), max(0, box[1] - pad), min(w, box[2] + pad), min(h, box[3] + pad)


def _close(m: np.ndarray, k: int) -> np.ndarray:
    p = 2 * k + 2
    return cv2.morphologyEx(cv2.copyMakeBorder(m, p, p, p, p, cv2.BORDER_CONSTANT, value=0), cv2.MORPH_CLOSE,
                            _el(k))[p:-p, p:-p]


def blot(lum: np.ndarray, box: list[int], alone: bool = False) -> np.ndarray | None:
    """상자의 글이 얼룩을 깐 글이면 얼룩과 바깥 흰 테두리까지의 페이지 크기 마스크(bool), 아니면 None.
    alone 이면 옆에 붙은 얼룩 없는 글(ビクッ)을 뺀다."""
    t = reach(lum.shape)
    x1, y1, x2, y2 = _window(lum, box, 4 * t)
    if x2 - x1 < 8 * t or y2 - y1 < 8 * t:
        return None
    g = lum[y1:y2, x1:x2]
    n, lab, st, _ = cv2.connectedComponentsWithStats((g < DARK).astype(np.uint8), connectivity=8)
    inside = np.bincount(lab[box[1] - y1:box[3] - y1, box[0] - x1:box[2] - x1].ravel(), minlength=n)
    # 망점은 작고, 그림 선은 상자 밖으로 이어진다
    keep = (st[:, 4] >= 1.2 * t * t) & (inside >= 0.8 * st[:, 4])
    keep[0] = False
    dark = keep[lab].astype(np.uint8)
    if dark.sum() < 0.08 * g.size:
        return None
    white = g > WHITE
    hull = _close(dark, t)
    ring = (cv2.dilate(dark, _el(t)) > 0) & (dark == 0)
    gap = (hull > 0) & (dark == 0) & white
    if gap.sum() < GAP_MIN * max(1, ring.sum()) or dark.sum() > SOLID_MAX * hull.sum():
        return None
    # 작은 활자는 글자 사이가 저절로 좁다. 획이 외곽선보다 굵어야 한다(활자 0.8배 이하, 얼룩 글 1.1배 이상)
    if cv2.distanceTransform(dark, cv2.DIST_L2, 5).max() < t or _white_share(lum, box)[0]:
        return None
    if not alone and not _surely_blot(g, dark, gap, ring, [box[0] - x1, box[1] - y1, box[2] - x1, box[3] - y1], t):
        return None
    if alone:
        # 덩어리마다 같은 기준(흰 틈 / 둘레)을 다시 본다. 얼룩 없는 글은 흰 틈이 거의 없다
        _, lab = cv2.connectedComponents(hull, connectivity=8)
        k = lab.max() + 1
        tight = np.bincount(lab[gap], minlength=k) >= GAP_MIN * np.maximum(1, np.bincount(lab[ring], minlength=k))
        size = np.bincount(lab.ravel(), minlength=k)
        tight &= size >= 0.2 * hull.sum()        # 옆에 붙은 작은 글(ビクッ)도 흰 외곽선이라 흰 틈은 비슷하다
        tight[0] = False
        if not tight.any():
            return None
        dark = dark & tight[lab]
    # 글자 사이 흰 틈까지 메운 한 덩어리 + 바깥 흰 테두리
    hull = _close(dark, 2 * t)
    n, lab, st, _ = cv2.connectedComponentsWithStats(hull, connectivity=8)
    big = st[:, 4] >= 0.05 * hull.sum()
    big[0] = False
    hull = big[lab].astype(np.uint8)
    cs, _ = cv2.findContours(hull, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(hull, cs, -1, 1, cv2.FILLED)
    rim = (cv2.dilate(hull, _el(2 * t)) > 0) & (white | (hull > 0))
    out = np.zeros(lum.shape, bool)
    out[y1:y2, x1:x2] = rim
    return out


def _surely_blot(g: np.ndarray, dark: np.ndarray, gap: np.ndarray, ring: np.ndarray, b: list[int], t: int) -> bool:
    """활자나 어두운 바탕 위의 흰 테두리 글이 아닌가. 옆 글까지 잡힌 상자(alone)에는 맞지 않는 기준이다."""
    if gap.sum() < GAP_SURE * max(1, ring.sum()):
        return False
    if cv2.connectedComponents(dark, connectivity=8)[0] - 1 < PIECES_MIN:
        return False
    hull = _close(dark, 2 * t)
    if dark.sum() < FILL_MIN * hull.sum():
        return False
    s = (slice(b[1], b[3]), slice(b[0], b[2]))
    if dark[s].sum() < (1 - REST_MAX) * (g[s] < DARK).sum():
        return False
    cs, _ = cv2.findContours(hull, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(hull, cs, -1, 1, cv2.FILLED)
    around = (cv2.dilate(hull, _el(4 * t)) > 0) & (cv2.dilate(hull, _el(2 * t)) == 0)
    if around.any() and (g[around] < 128).mean() > AROUND_MAX:
        return False
    # 어두운 바탕에서는 글자를 두른 흰 외곽선이 한 덩어리로 검정에 싸인다(얼룩 글 0.06 이하, 다른 글 0.31 이상)
    _, st, ok = _ringed(g, t)
    return st[ok, 4].sum() < 0.2 * (b[2] - b[0]) * (b[3] - b[1])


def wipe(img: np.ndarray, plate: np.ndarray) -> None:
    """얼룩 위의 글자를 지운다(제자리). 바깥 흰 테두리와 거친 가장자리는 두고 안쪽만 검게 칠한다."""
    t = reach(img.shape)
    pad = cv2.copyMakeBorder(plate.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)   # 페이지 끝은 가장자리가 아니다
    depth = cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1]
    img[depth > 1.6 * t] = 8


def inner_box(plate: np.ndarray, box: list[int]) -> list[int]:
    """얼룩 안에 글을 놓을 상자. 거친 가장자리만큼만 들인다."""
    ys, xs = np.nonzero(plate)
    t = reach(plate.shape)
    return [int(xs.min()) + 2 * t, int(ys.min()) + 3 * t, int(xs.max()) + 1 - 2 * t, int(ys.max()) + 1 - 3 * t]


def _ringed(g: np.ndarray, t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(번호표, 통계, 검은 테두리에 싸인 흰 조각인가). 창 가장자리에 닿은 조각은 뺀다."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((g > WHITE).astype(np.uint8), connectivity=4)
    h, w = g.shape
    ok = np.zeros(n, bool)
    dark = g < DARK
    for c in range(1, n):
        x, y, cw, ch, a = st[c]
        if a < 4 * t * t or x == 0 or y == 0 or x + cw == w or y + ch == h:
            continue
        p = t + 1
        s = (slice(max(0, y - p), y + ch + p), slice(max(0, x - p), x + cw + p))
        m = (lab[s] == c).astype(np.uint8)
        band = (cv2.dilate(m, _el(t)) > 0) & (cv2.dilate(m, _el(2)) == 0)
        ok[c] = band.any() and dark[s][band].mean() > 0.85
    return lab, st, ok


HOLE_MAX = 0.47         # 흰 조각이 감싼 구멍 / 흰 조각. 넘으면 검은 글자에 두른 흰 외곽선이다(eda 14쪽 はあああ 0.88)
STROKE_MIN = 2.6        # 흰 조각의 길쭉함(둘레² / 4π넓이, 원이 1). 검은 あ·お 의 속은 뭉툭하다(Arima 33쪽 2.5)


FAR_MAX = 0.3           # 흰 조각을 싼 검정 가운데 흰 조각에서 먼 것의 비율. 검은 글자는 고리 밖으로 뻗은 획이 멀다
BLOCK_MIN = 0.5         # 검정과 흰 조각이 상자를 이만큼 채우면 검은 판 위의 흰 글씨라 FAR_MAX 를 보지 않는다
# 속이 막힌 고리가 있는 글자. 이 글자가 없으면 싸인 흰 조각은 글자 속 구멍일 수 없다
LOOPED = re.compile(r"[ぁあおぉなぬねのはばぱほぼぽまみむめもやゃゆゅよょるすずぷぴぺロパピプペポ0-9０-９A-Za-z一-龥]")


def _white_share(lum: np.ndarray, box: list[int]) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
    """(검은 띠에 싸인 흰 조각이 넉넉한가, 번호표, 통계, 싸인 조각인가)"""
    t = reach(lum.shape)
    x1, y1, x2, y2 = _window(lum, box, 3 * t)
    lab, st, ok = _ringed(lum[y1:y2, x1:x2], t)
    # 상자 넓이에 대한 비율: 흰 글씨 12곳 0.064 이상, 나머지 62곳 0.009 이하
    return bool(ok.sum() >= 3 and st[ok, 4].sum() >= 0.05 * (box[2] - box[0]) * (box[3] - box[1])), lab, st, ok


def white_letters(lum: np.ndarray, box: list[int], text: str = "") -> bool:
    """검은 테두리를 두른 흰 글씨인가. 흰 조각이 대부분 검은 띠에 싸여 있고, 그 조각이 글자 획이어야 한다.
    text(원문)를 주면 고리 없는 글자뿐일 때 '검은 글자의 속 구멍인가' 는 묻지 않는다."""
    enough, lab, st, ok = _white_share(lum, box)
    if not enough:
        return False
    area = hole = long = 0.0
    for c in np.flatnonzero(ok):
        x, y, w, h, a = (int(v) for v in st[c])
        m = np.pad((lab[y:y + h, x:x + w] == c).astype(np.uint8), 2)
        cs, tree = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        full = np.zeros_like(m)
        cv2.drawContours(full, [q for q, (*_, up) in zip(cs, tree[0]) if up < 0], -1, 1, cv2.FILLED)
        area, hole = area + a, hole + int(full.sum()) - a
        long += sum(cv2.arcLength(q, True) for q in cs) ** 2 / (4 * np.pi)      # 넓이로 가중한 길쭉함의 합
    if hole > HOLE_MAX * area:
        return False
    if text and not LOOPED.search(text):
        return True
    return long >= STROKE_MIN * area and not _counters(lum, box, ok[lab])


def _counters(lum: np.ndarray, box: list[int], white: np.ndarray) -> bool:
    """싸인 흰 조각(white)이 검은 글자의 속 구멍인가. 검은 획이 흰 조각에서 멀리까지 뻗어 있으면 그렇다."""
    t = reach(lum.shape)
    x1, y1, x2, y2 = _window(lum, box, 3 * t)
    n, lab, st, _ = cv2.connectedComponentsWithStats((lum[y1:y2, x1:x2] < DARK).astype(np.uint8), connectivity=8)
    s = (slice(box[1] - y1, box[3] - y1), slice(box[0] - x1, box[2] - x1))
    touch = np.bincount(lab[cv2.dilate(white.astype(np.uint8), _el(t + 1)) > 0], minlength=n) > 0
    keep = touch & (np.bincount(lab[s].ravel(), minlength=n) >= 0.6 * st[:, 4])     # 말풍선 테두리·그림 선은 뺀다
    keep[0] = False
    black = keep[lab]
    if not black.any() or (black | white)[s].mean() >= BLOCK_MIN:
        return False
    return (cv2.distanceTransform((~white).astype(np.uint8), cv2.DIST_L2, 5)[black] > 3 * t).mean() > FAR_MAX


def white_groups(lum: np.ndarray, boxes: list[list[int]], min_area: float = 0.015) -> list[list[int]]:
    """어느 상자에도 안 든, 검은 테두리를 두른 큰 흰 글씨 덩어리의 상자들.

    그림을 가로지르는 큰 글씨는 탐지기도 분할 모델도 놓친다(Kuramari 1쪽 아래). 그림의 흰 무늬도 섞이므로 부른 쪽이
    판독으로 거른다."""
    t = reach(lum.shape)
    h, w = lum.shape
    lab, st, ok = _ringed(lum, t)
    # 글자 조각만: 머리카락·옷의 흰 면은 크거나 한 덩어리로 꽉 차 있다
    ok &= (st[:, 2] < 0.3 * w) & (st[:, 3] < 0.15 * h) & (st[:, 4] >= 8 * t * t)
    # 이미 영역인 글의 조각은 뺀다. 남기면 옆 말풍선 대사까지 한 덩어리로 묶여 읽혔다(Kuramari 4쪽)
    for c in np.flatnonzero(ok):
        cx, cy = st[c][0] + st[c][2] / 2, st[c][1] + st[c][3] / 2
        if any(o[0] - t <= cx <= o[2] + t and o[1] - t <= cy <= o[3] + t for o in boxes):
            ok[c] = False
    ids = [int(c) for c in np.flatnonzero(ok)]
    b = [(int(st[c][0]), int(st[c][1]), int(st[c][0] + st[c][2]), int(st[c][1] + st[c][3])) for c in ids]
    out: list[list[int]] = []
    left = list(range(len(b)))
    gap = 7 * t
    while left:
        group, todo = [], [left.pop(0)]
        while todo:
            i = todo.pop()
            group.append(i)
            near = [j for j in left if b[i][0] - gap < b[j][2] and b[j][0] - gap < b[i][2]
                    and b[i][1] - gap < b[j][3] and b[j][1] - gap < b[i][3]]
            left = [j for j in left if j not in near]
            todo += near
        a = np.array([b[i] for i in group])
        g = [int(v) for v in (*(a[:, :2].min(0) - 2 * t), *(a[:, 2:].max(0) + 2 * t))]
        g = [max(0, g[0]), max(0, g[1]), min(w, g[2]), min(h, g[3])]
        size = (g[2] - g[0]) * (g[3] - g[1])
        used = sum(max(0, min(g[2], o[2]) - max(g[0], o[0])) * max(0, min(g[3], o[3]) - max(g[1], o[1])) for o in boxes)
        ink = sum(int(st[ids[i]][4]) for i in group)
        if len(group) >= 5 and size >= min_area * w * h and used < 0.2 * size and 0.05 * size <= ink:
            out.append(g)
    return out


def white_mask(lum: np.ndarray, box: list[int]) -> np.ndarray:
    """흰 글씨와 그 검은 테두리(0/255, 페이지 크기). 지울 자리로 쓴다."""
    t = reach(lum.shape)
    x1, y1, x2, y2 = _window(lum, box, 5 * t)
    g = lum[y1:y2, x1:x2]
    lab, _, ok = _ringed(g, t)
    near = cv2.dilate(ok[lab].astype(np.uint8), _el(4 * t))
    m = _close(((near > 0) & ((g < DARK) | ok[lab])).astype(np.uint8), t)
    out = np.zeros(lum.shape, np.uint8)
    out[y1:y2, x1:x2] = cv2.dilate(m, _el(2)) * 255
    return out


def mark_plates(page, rgb: np.ndarray) -> int:
    """얼룩 글에 표시한다. 얼룩은 말풍선 노릇을 하므로 소리로 분류됐어도 번역문이 있으면 그 안에 쓴다. 표시한 수를 돌려준다."""
    from .layout import bubble_for, bubble_masks
    from .handwriting import print_score
    from .normalize import leftover_cjk

    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bubbles = bubble_masks(page.layout, lum.shape)
    n = 0
    for r in page.regions:
        r.plate = False
        if r.says or not r.text_ko.strip() or r.needs_review or leftover_cjk(r.text_ko):
            continue
        if not r.render and r.category not in ("sfx", "filler") or bubble_for(r.box, bubbles) is not None:
            continue
        if r.text_ja.lstrip()[:1] in tuple("「『(（【") or blot(lum, r.box) is None:
            continue
        score = print_score(lum, r)
        if score is None or score > PRINT_MAX:
            continue
        r.plate, r.render, r.lettering = True, True, None
        r.erase = "lama" if r.erase == "none" else r.erase
        n += 1
    return n


def only_plate(rgb: np.ndarray, plate: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """얼룩 밖을 희게 가린 그림 조각과 그 상자. 옆에 붙은 다른 글이 섞여 읽히지 않게 한다."""
    ys, xs = np.nonzero(plate)
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    crop = rgb[y1:y2, x1:x2].copy()
    crop[~plate[y1:y2, x1:x2]] = 255
    return crop, [x1, y1, x2, y2]
