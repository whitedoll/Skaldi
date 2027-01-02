"""반투명한 판에 쓴 외곽선 글씨를 획과 외곽선의 색으로 찾아낸다.

takeda hiromitsu C101: 검은 반투명 판에 검은 테두리를 두른 분홍 글씨를 쓴다. 판독·지우기·색 재기가 모두 '밝은 바탕의 어두운
글자' 를 기준으로 해서, 분할 모델은 글자를 못 보고, 지울 자리는 비고, 색은 테두리를 재서 검정이 됐다. 밝은 반투명 말풍선에
흰 외곽선을 두른 유채색 글씨도 획이 테두리를 넘으면 지울 수 없는 곳으로 보고 버렸다. 여기서는 획을 직접 잡으므로 판은
남기고 글자만 지울 수 있다."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

VEIL_NOTE = "반투명 판 글 보충"
# 이 책 32쪽의 후보 173곳: 검은 판 글 9곳은 획 넓이 0.078 이상·판 밝기 48~104, 나머지는 0.008 이하이거나 판 밝기가 2(검은 테두리만
# 두른 큰 효과음) 또는 125(흰 말풍선)였다
AREA_MIN = 0.05             # 외곽선에 싸인 획 / 글 상자
VEIL_LUM = (20, 112)        # 외곽선 너머 판의 밝기(채널 최댓값)
RINGED = 0.6                # 획 둘레에서 외곽선 색인 비율
COLORED = 40                # 획 색의 채널 차이. 흰 것은 대개 검은 글자의 속이나 글자 사이 바탕이다(다른 책 539쪽에서 흰색만 100곳 넘게 걸렸다)
# 판이면 글에서 조금만 벗어나도 밝은 바탕이 나온다. 어두운 그림 위의 효과음은 둘레가 모두 어두웠다
# (Kouhai Police 013쪽: 글에서 18t 까지의 0.94, 이 책의 판 글은 0.32 이하)
DARK_ALL = 0.9
LIGHT_VEIL = 170            # 밝은 판의 최저 밝기


@dataclass
class Veiled:
    mask: np.ndarray        # 지울 자리: 획과 외곽선 (페이지 크기 bool)
    box: list[int]          # 획과 외곽선을 담는 상자
    fill: list[int]
    outline: list[int]
    edged: bool = True      # 판의 가장자리가 보이나. 아니면 둘레가 온통 어두운 그림이다


def _ell(k: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))


def veiled(rgb: np.ndarray, box: list[int], light: bool = False) -> Veiled | None:
    """상자의 글이 검은 반투명 판 위의 밝은 글씨(검은 외곽선)면 그 획, 아니면 None.
    light 면 밝은 판 위의 유채색 글씨(흰 외곽선)를 찾는다."""
    H, W = rgb.shape[:2]
    t = max(3, round(0.0021 * max(H, W)))
    pad = 20 * t                            # 상자 밖으로 삐져나온 획까지 통째로 들어오는 폭
    ox, oy = max(0, box[0] - pad), max(0, box[1] - pad)
    c = rgb[oy:min(H, box[3] + pad), ox:min(W, box[2] + pad)].astype(np.int16)
    h, w = c.shape[:2]
    area = (box[2] - box[0]) * (box[3] - box[1])
    if area < 100 * t * t or min(h, w) < 4 * t:
        return None
    top, low = c.max(2), c.min(2)
    if light:
        ink, rim = (top - low > 60) & (low < 150), low > 225
    else:
        ink, rim = top > 185, top < 60
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=4)
    inside = np.bincount(lab[box[1] - oy:box[3] - oy, box[0] - ox:box[2] - ox].ravel(), minlength=n)
    ringed = np.zeros(n, bool)
    for i in range(1, n):
        x, y, cw, ch, a = (int(v) for v in st[i])
        # 창에 잘린 조각은 전체 모양을 모른다. 쪽 끝에 닿은 것은 잘린 것이 아니다
        if a < t * t or (x == 0 and ox) or (y == 0 and oy) or (x + cw == w and ox + w < W) or (y + ch == h and oy + h < H):
            continue
        s = np.s_[max(0, y - t):y + ch + t, max(0, x - t):x + cw + t]
        m = (lab[s] == i).astype(np.uint8)
        ring = (cv2.dilate(m, _ell(t - 1)) > 0) & (cv2.dilate(m, _ell(1)) == 0)
        ringed[i] = ring.any() and rim[s][ring].mean() > RINGED
    keep = ringed & (inside >= 0.6 * st[:, 4])
    strokes = keep[lab]
    if keep.sum() < 2 or strokes.sum() < AREA_MIN * area:
        return None
    px = c[strokes]
    fill = np.median(px, axis=0)
    if np.ptp(fill) <= (60 if light else COLORED):
        return None
    # 상자 밖으로 삐져나온 끝의 ♥ 같은 것: 바로 곁에 있고 이 글의 획과 색이 같으면 함께 지운다. 밝은 판은 같은 색을 쓰는
    # 옆 말풍선이 붙어 있는 일이 있어 넣지 않는다
    tone = [np.median(c[lab == i], axis=0) for i in np.flatnonzero(keep)]
    close = cv2.dilate(strokes.astype(np.uint8), _ell(6 * t)) > 0
    for i in () if light else np.flatnonzero(ringed & ~keep):
        m = lab == i
        own = np.median(c[m], axis=0)
        if close[m].any() and np.ptp(own) > COLORED and min(np.abs(own - q).max() for q in tone) < 30:
            keep[i] = True
    strokes = keep[lab]
    # 외곽선 두께: 획에서 멀어지며 외곽선 색이 절반 밑으로 떨어지는 곳
    far = cv2.distanceTransform((~strokes).astype(np.uint8), cv2.DIST_L2, 5)
    core = (low > 235) if light else (top < 42)
    wide = 2
    while wide < 4 * t and core[(far > wide) & (far <= wide + 1)].mean() >= 0.5:
        wide += 1
    beyond = top[(far > wide + 2) & (far <= wide + 2 + 2 * t)]
    level = float(np.median(beyond)) if beyond.size else 0.0
    if level < LIGHT_VEIL if light else not VEIL_LUM[0] <= level <= VEIL_LUM[1]:
        return None
    around = top[(far > wide + 2) & (far <= wide + 2 + 18 * t)]
    edged = light or ((around >= VEIL_LUM[0]) & (around <= VEIL_LUM[1])).mean() < DARK_ALL
    # 가장자리의 흐린 픽셀까지 덮는다
    near = far <= wide + 2
    k, hole, hs, _ = cv2.connectedComponentsWithStats((~near).astype(np.uint8), connectivity=4)
    small = hs[:, 4] < 12 * t * t                   # 획 사이에 낀 점만 한 외곽선 조각
    small[0] = False
    near |= small[hole]
    ys, xs = np.nonzero(near)
    mask = np.zeros((H, W), bool)
    mask[oy:oy + h, ox:ox + w] = near
    return Veiled(mask, [ox + int(xs.min()), oy + int(ys.min()), ox + int(xs.max()) + 1, oy + int(ys.max()) + 1],
                  [int(v) for v in fill], [255, 255, 255] if light else [0, 0, 0], bool(edged))


def missed_veils(rgb: np.ndarray, regions: list, found: list[tuple[list[int], bool]]) -> list[list[int]]:
    """다른 모델이 글자로 본 상자(found: 상자, 말풍선 글로 봤나)들 가운데 어느 영역에도 안 든 반투명 판 글의 상자들.

    검은 판은 효과음으로 본 것도 받고, 밝은 판은 말풍선 글로 본 것만 받는다(그림 위 효과음도 흰 외곽선을 두른다).
    이미 영역이지만 상자가 글의 일부뿐이면 그 영역의 상자를 넓힌다."""
    from .detect import contain_ratio

    out: list[list[int]] = []
    for b, bubble in found:
        taken = [r for r in regions if contain_ratio(b, r.box) > 0.5 or contain_ratio(r.box, b) > 0.5]
        if len(taken) > 1 or any(contain_ratio(b, o) > 0.5 or contain_ratio(o, b) > 0.5 for o in out):
            continue
        if taken and contain_ratio(b, taken[0].box) > 0.95:
            continue
        v = veiled(rgb, b) or (veiled(rgb, b, light=True) if bubble and not taken else None)
        if v is None or not v.edged and not taken:
            continue
        if taken:
            r = taken[0]
            r.box = [min(r.box[0], v.box[0]), min(r.box[1], v.box[1]), max(r.box[2], v.box[2]), max(r.box[3], v.box[3])]
        elif not any(contain_ratio(v.box, r.box) > 0.5 or contain_ratio(r.box, v.box) > 0.5 for r in regions):
            out.append(v.box)
    return out


def look(rgb: np.ndarray, r) -> Veiled | None:
    """영역의 반투명 판 글. 밝은 판은 보충한 글(VEIL_NOTE)만 본다(나머지는 지금 방식이 잘 지운다)."""
    return veiled(rgb, r.box) or (veiled(rgb, r.box, light=True) if VEIL_NOTE in r.notes else None)


def write_box(v: Veiled) -> list[int]:
    """번역문을 쓸 자리. 밝은 말풍선은 원문 획이 테두리를 넘는 일이 많아 양옆을 조금 들인다(C101 023쪽)."""
    x1, y1, x2, y2 = v.box
    cut = round(0.08 * (x2 - x1)) if min(v.outline) > 128 else 0
    return [x1 + cut, y1, x2 - cut, y2]


def _trim(g: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(g < 128)
    return g[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(ys) else g


def _shear(g: np.ndarray, k: float) -> np.ndarray:
    h, w = g.shape
    e = int(abs(k) * h) + 1
    return cv2.warpAffine(g, np.float32([[1, k, e if k < 0 else 0], [0, 1, 0]]), (w + e, h), borderValue=255)


def views(rgb: np.ndarray, v: Veiled) -> tuple[list[Image.Image], list[Image.Image]]:
    """판독기에 보일 그림들: 판과 외곽선을 빼고 획만 흰 바탕에 검게 그린 것. (글 전체를 여러 모양으로, 두 열로 나눈 것)"""
    x1, y1, x2, y2 = v.box
    c, fill = rgb[y1:y2, x1:x2].astype(float), np.array(v.fill, float)
    d = np.array(v.outline, float) - fill
    g = np.where(v.mask[y1:y2, x1:x2], np.clip((c - fill) @ d / (d @ d), 0, 1) * 255, 255).astype(np.uint8)
    g = _trim(g)
    # 비스듬히 쓴 열을 세운다: 밀었을 때 열과 열 사이가 가장 또렷한 기울기
    lean = max(np.arange(-.4, .41, .05), key=lambda k: float(np.var((_shear(g, k) < 128).sum(0))))
    up = _trim(_shear(g, lean))
    h, w = up.shape

    def page(a: np.ndarray, pad: int) -> Image.Image:
        return Image.fromarray(cv2.copyMakeBorder(a, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)).convert("RGB")

    short = cv2.resize(up, (w, max(1, int(h * .7))), interpolation=cv2.INTER_AREA)
    whole = [page(g, 8), page(g, 24), page(up, 12), page(short, 12)]
    lo, hi = int(w * .3), int(w * .7)
    cut = lo + int(np.argmin((up[:, lo:hi] < 128).sum(0))) if hi > lo else 0
    halves = [page(_trim(a), 12) for a in (up[:, cut:], up[:, :cut]) if (a < 128).any()]
    return whole, halves if len(halves) == 2 else []


def read_veil(ocr, rgb: np.ndarray, v: Veiled, first: tuple[str, str]) -> tuple[tuple[str, str], float, list[str]]:
    """흘려 쓴 글을 여러 모양으로 읽어 (고른 두 판독, 일치도, 다르게 읽힌 글들)을 돌려준다.

    한 번만 읽으면 줄을 빠뜨리거나 한 글자로 읽는다(C101 016쪽: ぶひぃぃぃん → ぶ, スキすきん〜 → スキすき). 여러 번 읽은
    것 가운데 나머지와 평균으로 가장 닮은 판독을 쓴다. 다르게 읽힌 글은 번역 모델이 뜻을 보고 고르게 함께 보낸다."""
    from .ocr import _norm, ocr_agreement

    whole, halves = views(rgb, v)
    pairs = [first, *(ocr.read_pair(i) for i in whole)]
    every = [t for p in pairs for t in p]

    def likeness(i: int) -> float:
        return sum(ocr_agreement(every[i], t) for j, t in enumerate(every) if j != i)

    text = every[max(range(0, len(every), 2), key=likeness)]
    alt = max(every[1::2], key=lambda t: ocr_agreement(text, t))
    others = ["".join(ocr.read_pair(i)[0] for i in halves)] if halves else []
    others += sorted(every, key=lambda t: -ocr_agreement(text, t))
    seen, spare = {_norm(text)}, []
    for t in others:
        if (key := _norm(t)) and key not in seen and len(key) * 2 >= len(_norm(text)):
            seen.add(key)
            spare.append(t)
    return (text, alt), ocr_agreement(text, alt), spare[:3]


def mark_veils(page, rgb: np.ndarray) -> int:
    """반투명 판 글에 표시한다. 판이 말풍선 노릇을 하므로 소리로 분류됐어도 번역문이 있으면 그 안에 쓴다. 표시한 수를 돌려준다."""
    from .normalize import leftover_cjk

    n = 0
    for r in page.regions:
        r.veil = False
        if r.plate or r.says or not r.text_ko.strip() or r.needs_review or leftover_cjk(r.text_ko):
            continue
        if (not r.render and r.category not in ("sfx", "filler")) or look(rgb, r) is None:
            continue
        r.veil, r.render, r.lettering, r.color_fix, r.outline_fix = True, True, None, None, None
        r.erase = "lama"
        n += 1
    return n
