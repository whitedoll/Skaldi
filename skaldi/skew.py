"""원문 글자 덩어리의 기울기 측정.

비스듬히 놓인 글자(기운 서류, 대각선으로 배치된 손글씨)는 번역문도 같은 각도로 돌려 그려야
원본 배치를 따른다. 문제는 오탐이다 — 똑바른 글자를 기울었다고 판정하면 멀쩡한 대사를 돌려 그린다.

방식 두 가지를 따로 재서 둘이 같은 각도를 가리킬 때만 믿는다. 두 방식은 실패하는 경우가 서로 다르다.
- 투영(projection profile): 획 픽셀을 돌려 가며 열/행 투영이 가장 날카로운 각도. 글자가 여러 개면
  정확하지만, 글자가 1~2개면 한 글자 안의 대각선 획을 읽어 ±30~40° 로 오판한다
  (실측: 1789개 영역 중 약 100개 오탐, 대부분 'ん♡' 'あっ' 같은 짧은 말풍선).
- 외곽(최소 회전 사각형): 획을 이어 붙인 덩어리의 외곽. 글자 수와 무관하지만, 세로쓰기 열마다 길이가
  다르면 외곽이 계단 모양이라 기울었다고 오판한다(실측: 32개 판정 중 대부분이 똑바른 세로글).
두 방식이 3° 안에서 일치하고, 덩어리가 길쭉하며(글줄 방향이 뚜렷), 투영이 0° 보다 확실히 날카로울 때만
기울기로 인정한다. 이 조건으로 4개 작품 1856개 영역 중 3개만 판정됐고 모두 실제로 기운 글자였다.

각도 규약: PIL Image.rotate 와 같다(화면에서 반시계 방향이 +).
"""
from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image

MIN_ANGLE = 4.0          # 이보다 작은 기울기는 무시 (돌려 그려도 차이가 안 보이고 흐려지기만 한다)
MAX_ANGLE = 35.0         # 이보다 크면 측정을 믿지 않는다 (±40° 근처는 거의 오탐이었다)
AGREE = 3.0              # 두 방식의 허용 차이
MIN_ASPECT = 1.8         # 덩어리 긴 변 / 짧은 변
MIN_GAIN = 1.2           # 투영 날카로움: 최적 각도 / 0°


def stroke_mask(gray: np.ndarray, box: list[int], pad: int = 4) -> np.ndarray | None:
    """글자 상자 안의 획 마스크(0/255). 주변 국소 밝기와 40 이상 다른 픽셀을 획으로 본다.
    검은 글씨·흰 외곽선 모두 잡히고, 말풍선 테두리처럼 가늘고 긴 선은 뺀다."""
    from .erase import _drop_line_parts                          # erase 가 이 모듈을 쓰므로 지연 import
    H, W = gray.shape
    x1, y1, x2, y2 = box
    x1, y1, x2, y2 = max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)
    crop = gray[y1:y2, x1:x2]
    if crop.size == 0 or min(crop.shape) < 8:
        return None
    k = int(np.clip(min(crop.shape) * 0.5, 15, 81)) | 1
    local = cv2.medianBlur(crop, k).astype(np.int16)
    m = (np.abs(crop.astype(np.int16) - local) > 40).astype(np.uint8) * 255
    return _drop_line_parts(m)


def _hull(mask: np.ndarray) -> tuple[float, float]:
    """외곽 방식: (기울기, 길쭉함). 획을 글줄 덩어리로 이은 뒤 최소 회전 사각형의 긴 변 방향."""
    h, w = mask.shape
    k = max(3, int(min(h, w) * 0.12)) | 1
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if n <= 1:
        return 0.0, 0.0
    total = st[1:, 4].sum()
    keep = [i for i in range(1, n) if st[i, 4] >= 0.05 * total]      # 잡티 제외
    pts = np.column_stack(np.nonzero(np.isin(lab, keep)))[:, ::-1].astype(np.float32)
    (_, _), (rw, rh), ang = cv2.minAreaRect(pts)
    if min(rw, rh) < 1:
        return 0.0, 0.0
    long_ang = ang if rw >= rh else ang + 90.0                        # 긴 변의 방향 (이미지 좌표)
    dev = ((long_ang + 45.0) % 90.0) - 45.0                           # 가까운 축에서 벗어난 정도
    return -dev, max(rw, rh) / min(rw, rh)                            # y 가 아래로 → 반시계 + 로 뒤집음


def _profile(mask: np.ndarray, lim: float = 40.0) -> tuple[float, float]:
    """투영 방식: (기울기, 날카로움 비). a° 기운 것을 되돌렸을 때 열·행 투영의 제곱합이 가장 크다."""
    h, w = mask.shape
    d = int(np.hypot(h, w)) + 4
    canvas = np.zeros((d, d), np.uint8)
    oy, ox = (d - h) // 2, (d - w) // 2
    canvas[oy:oy + h, ox:ox + w] = (mask > 0).astype(np.uint8)

    def score(a: float) -> float:
        M = cv2.getRotationMatrix2D((d / 2, d / 2), -a, 1.0)
        r = cv2.warpAffine(canvas, M, (d, d), flags=cv2.INTER_NEAREST)
        c = r.sum(0).astype(np.float64)
        rr = r.sum(1).astype(np.float64)
        return max(float((c * c).sum()), float((rr * rr).sum()))

    angs = np.arange(-lim, lim + 1e-6, 1.0)
    sc = np.array([score(a) for a in angs])
    return float(angs[int(sc.argmax())]), float(sc.max() / max(1.0, score(0.0)))


def text_angle(gray: np.ndarray, box: list[int]) -> float:
    """글자 덩어리의 기울기(도). 확신할 수 없으면 0."""
    mask = stroke_mask(gray, box)
    if mask is None or int((mask > 0).sum()) < 150:
        return 0.0
    hull_a, aspect = _hull(mask)
    if aspect < MIN_ASPECT:
        return 0.0                                                    # 글줄 방향이 없는 덩어리 (글자 1~2개)
    prof_a, gain = _profile(mask)
    if not (MIN_ANGLE <= abs(prof_a) <= MAX_ANGLE) or gain < MIN_GAIN or abs(prof_a - hull_a) > AGREE:
        return 0.0
    return prof_a


def _rotate_about(mask: np.ndarray, center: tuple[float, float], angle: float
                  ) -> tuple[np.ndarray, np.ndarray]:
    """mask 를 center 기준으로 angle 만큼 '되돌린'(-angle) 큰 캔버스와, 되돌린 좌표 → 원래 좌표 행렬."""
    h, w = mask.shape
    cx, cy = float(center[0]), float(center[1])
    # 중심이 가운데가 아니어도 잘리지 않게, 중심에서 가장 먼 모서리까지를 반지름으로 잡는다
    d = int(2 * max(np.hypot(cx - x, cy - y) for x in (0, w) for y in (0, h))) + 4
    # 원래 좌표 → 캔버스 좌표: center 를 캔버스 중심으로 옮긴 뒤 -angle 회전
    M = cv2.getRotationMatrix2D((cx, cy), -angle, 1.0)
    M[0, 2] += d / 2 - cx
    M[1, 2] += d / 2 - cy
    out = cv2.warpAffine(mask, M, (d, d), flags=cv2.INTER_NEAREST)
    inv = cv2.invertAffineTransform(M)
    return out, inv


def rotated_extent(gray: np.ndarray, box: list[int], angle: float) -> tuple[float, float, float, float] | None:
    """기운 글자 덩어리를 똑바로 세웠을 때의 크기와 원래 좌표의 중심: (cx, cy, 폭, 높이)."""
    mask = stroke_mask(gray, box)
    if mask is None or not mask.any():
        return None
    pad = 4
    ox, oy = max(0, box[0] - pad), max(0, box[1] - pad)
    h, w = mask.shape
    rot, inv = _rotate_about(mask, (w / 2, h / 2), angle)
    ys, xs = np.nonzero(rot)
    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    c = inv @ np.array([(x1 + x2) / 2, (y1 + y2) / 2, 1.0])
    return float(c[0] + ox), float(c[1] + oy), float(x2 - x1), float(y2 - y1)


def rotated_body(interior: np.ndarray, center: tuple[float, float], angle: float, fit: float,
                 inset: float) -> tuple[float, float, float, float] | None:
    """말풍선 내부 마스크를 글자 각도만큼 되돌려 세운 뒤 본체·내접 사각형을 잰다.
    기운 타원 말풍선에 축 정렬 사각형을 넣으면 폭이 크게 줄지만, 세워서 재면 제 크기가 나온다.
    돌려주는 값: (원래 좌표 중심 x, y, 세운 좌표의 폭, 높이)."""
    from .erase import _blend, _inset, bubble_body, inner_rect   # 순환 import 방지

    ys, xs = np.nonzero(interior)
    if len(xs) == 0:
        return None
    pad = 4
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    x1, y1 = xs.max() + pad + 1, ys.max() + pad + 1
    sub = interior[y0:y1, x0:x1]
    rot, inv = _rotate_about(sub, (center[0] - x0, center[1] - y0), angle)
    body = bubble_body(rot)
    if body is None or body[2] - body[0] < 10 or body[3] - body[1] < 10:
        return None
    rect = _inset(_blend(inner_rect(rot, body), body, fit), inset)
    rx1, ry1, rx2, ry2 = rect
    if rx2 - rx1 < 10 or ry2 - ry1 < 10:
        return None
    c = inv @ np.array([(rx1 + rx2) / 2, (ry1 + ry2) / 2, 1.0])
    return float(c[0] + x0), float(c[1] + y0), float(rx2 - rx1), float(ry2 - ry1)


# ---- 기운 가로 글줄(핸드폰 화면의 채팅, 비스듬히 놓인 문서) ----------------------------

LINE_MAX = 55            # 가로 글줄은 이 각도까지 잰다 (검산이 따로 있어 MAX_ANGLE 보다 넓게 본다)
LINE_STEEP = 35          # 이보다 가파르면 투영이 뚜렷할 때만 믿는다 (세로로 쓴 손글씨 외침이 45° 로 잡혔다)
LINE_ASPECT = 2.2        # 글줄 길이 / 글자 크기
ROOM_TOL = 24            # 채팅 말풍선 바탕으로 볼 밝기 차이
PEER_NEAR = 10           # 같은 화면의 확실한 이웃과 이만큼 안에서만 짧은 글의 각도를 찾는다


class TiltedLines(NamedTuple):
    """기운 가로 글줄: 기울기와, 원래 좌표의 중심, 세운 좌표의 폭·높이, 글자 크기(줄 높이), 줄 수."""
    angle: float
    cx: float
    cy: float
    w: float
    h: float
    glyph: float
    lines: int
    gain: float
    fit: float


def _glyph_ink(gray: np.ndarray, box: list[int]) -> np.ndarray | None:
    """상자 안의 글자 획(0/1). 채팅 말풍선 테두리처럼 상자를 가로지르는 긴 선과 큰 면은 뺀다."""
    H, W = gray.shape
    x1, y1, x2, y2 = max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3])
    crop = gray[y1:y2, x1:x2]
    if crop.size == 0 or min(crop.shape) < 16:
        return None
    k = int(np.clip(min(crop.shape) * 0.5, 15, 81)) | 1
    m = (np.abs(crop.astype(np.int16) - cv2.medianBlur(crop, k)) > 40).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    h, w = m.shape
    drop = np.zeros(n, bool)
    for i in range(1, n):
        bx, by, bw, bh, area = st[i]
        edge = bx == 0 or by == 0 or bx + bw == w or by + bh == h
        size = float(np.hypot(bw, bh))
        thin = area < 0.12 * size * size
        drop[i] = (bw > 0.75 * w and bh > 0.75 * h) or (thin and edge and size > 0.3 * min(w, h))
    m[drop[lab]] = 0
    return m


def _trusted(t: TiltedLines, chars: int | None) -> bool:
    """잰 글줄을 믿을 만한가. chars 가 None 이면(아직 못 읽은 글) 글자 수 검산은 건너뛴다. 결과 4320쪽 22715곳에서 통과한 31곳을 눈으로 보고 정했다(잘못 잡힌 3곳은 모두 손글씨 세로 외침)."""
    if (chars is not None and chars < 3) or t.w < LINE_ASPECT * t.glyph or t.h > 2.2 * t.lines * t.glyph:
        return False
    per = t.lines * t.w / t.glyph / chars if chars else 1.0      # 한 글자가 차지한 폭. 가로 글줄이면 1 안팎이다
    if t.gain >= 1.9:
        return t.fit >= 0.6 and 0.65 <= per <= 3
    return abs(t.angle) <= LINE_STEEP and t.gain >= 1.4 and t.fit >= 0.72 and 0.65 <= per <= 2


def tilted_lines(gray: np.ndarray, box: list[int], chars: int | None, near: float | None = None) -> TiltedLines | None:
    """기운 가로 글줄을 잰다. 글줄이라 볼 근거가 모자라면 None. chars 는 읽은 글자 수(기호 제외),
    판독을 믿을 수 없으면 None.

    near 를 주면 그 각도 둘레만 찾고 조건을 늦춘다: 'まだ' 처럼 짧아 혼자서는 확신할 수 없는 글을 같은 화면의
    기운 이웃에 기대어 잰다.

    text_angle 은 상자 안의 획을 모두 쓰므로, 기운 채팅 말풍선이 줄지어 있으면 상자 모서리에 걸친 테두리와
    옆줄 글자에 흔들려 0 이 나온다. 여기서는 행 투영이 가장 날카로운 각도로 세운 뒤 줄을 나누고, 그 줄들을 감싸는
    네모가 탐지 상자와 가장 잘 맞는 이어진 줄만 고른다. 맞는 묶음이 없으면 각도를 잘못 잰 것으로 본다."""
    ink = _glyph_ink(gray, box)
    if ink is None or int(ink.sum()) < 80:
        return None
    H0, W0 = ink.shape
    s = min(1.0, 320 / max(H0, W0))
    small = ink if s == 1 else (cv2.resize(ink * 255, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) > 90).astype(np.uint8)
    h, w = small.shape
    ys, xs = np.nonzero(small)
    if len(xs) < 60:
        return None
    x, y = xs - w / 2, ys - h / 2

    def turned(a: float) -> tuple[np.ndarray, np.ndarray]:
        """a° (반시계 +) 기운 점들을 세운 좌표."""
        c, sn = np.cos(np.radians(a)), np.sin(np.radians(a))
        return x * c - y * sn, x * sn + y * c

    def sharp(v: np.ndarray) -> float:
        b = np.bincount((v - v.min() + 0.5).astype(np.int32)).astype(np.float64)
        return float((b * b).sum())

    angs = np.arange(-LINE_MAX, LINE_MAX + 1)
    sc = np.array([sharp(turned(a)[1]) for a in angs])
    if near is not None:
        sc[np.abs(angs - near) > PEER_NEAR] = 0
    a = float(angs[int(sc.argmax())])
    if not MIN_ANGLE <= abs(a) < LINE_MAX:
        return None
    gain = float(sc.max() / max(sharp(x), sharp(y), 1.0))
    if gain < (1.4 if near is None else 1.0):
        return None

    u, v = turned(a)
    v0 = v.min()
    rows = np.bincount((v - v0 + 0.5).astype(np.int32))
    on = np.concatenate([[False], rows > 0.12 * np.percentile(rows, 95), [False]])
    edges = np.flatnonzero(on[1:] != on[:-1]).reshape(-1, 2)
    runs = [(p, q) for p, q in edges if q - p >= 4]
    c, sn = abs(np.cos(np.radians(a))), abs(np.sin(np.radians(a)))
    found = []
    for i in range(len(runs)):
        for j in range(i, len(runs)):
            top, bot = runs[i][0] + v0, runs[j][1] + v0
            uu = u[(v >= top - 0.5) & (v <= bot)]
            if len(uu) < 40:
                continue
            lo, hi = np.percentile(uu, 0.3), np.percentile(uu, 99.7)
            lw, lh = hi - lo, bot - top
            mu, mv = (lo + hi) / 2, (top + bot) / 2
            ca, sa = np.cos(np.radians(a)), np.sin(np.radians(a))
            mx, my = mu * ca + mv * sa, -mu * sa + mv * ca      # 세운 좌표 → 원래 좌표
            bw, bh = lw * c + lh * sn, lw * sn + lh * c
            ix = min(mx + bw / 2, w / 2) - max(mx - bw / 2, -w / 2)
            iy = min(my + bh / 2, h / 2) - max(my - bh / 2, -h / 2)
            inter = max(0.0, ix) * max(0.0, iy)
            fit = inter / (bw * bh + w * h - inter)
            found.append((fit, mx, my, lw, lh, [q - p for p, q in runs[i:j + 1]]))
    if not found:
        return None
    ox, oy = max(0, box[0]), max(0, box[1])

    def lines(f: tuple) -> TiltedLines:
        fit, mx, my, lw, lh, heights = f
        glyph = float(max(heights))
        n = sum(1 for q in heights if q >= 0.5 * glyph)
        return TiltedLines(a, float(mx + w / 2) / s + ox, float(my + h / 2) / s + oy, float(lw) / s, float(lh) / s,
                           glyph / s, n, gain, float(fit))

    top = max(found, key=lambda f: f[0])
    best = lines(top)
    if near is not None:
        return best if best.fit >= 0.6 and best.w >= 1.3 * best.glyph and best.h <= 2.2 * best.lines * best.glyph else None
    # 맞는 정도가 거의 같으면 줄을 더 많이 담은 쪽을 먼저 본다. 짧은 둘째 줄을 빠뜨리면 그 글자가 지워지지 않고 남는다
    more = lines(max((f for f in found if f[0] >= top[0] - 0.04), key=lambda f: f[4]))
    return next((t for t in (more, best) if _trusted(t, chars)), None)


def page_tilts(gray: np.ndarray, boxes: dict[int, tuple[list[int], int | None]]) -> dict[int, TiltedLines]:
    """영역마다 기운 가로 글줄을 잰다. {열쇠: 글줄}. boxes 는 {열쇠: (글자 상자, 글자 수)}.

    혼자서 확실한 글을 먼저 정하고, 나머지는 가까운(상자 긴 변의 1.5 배 안) 확실한 글의 각도에 기대어 다시 잰다."""
    sure = {k: t for k, (b, n) in boxes.items() if (t := tilted_lines(gray, b, n))}
    out = dict(sure)
    for k, (b, n) in boxes.items():
        if k in sure or (n is not None and n < 2):
            continue
        reach = 1.5 * max(b[2] - b[0], b[3] - b[1])
        near = []
        for j, t in sure.items():
            o = boxes[j][0]
            gap = float(np.hypot(max(0, o[0] - b[2], b[0] - o[2]), max(0, o[1] - b[3], b[1] - o[3])))
            if gap <= reach:
                near.append((gap, t.angle))
        if near and (t := tilted_lines(gray, b, n, near=min(near)[1])):
            out[k] = t
    return out


def upright(image: Image.Image, t: TiltedLines, pad: float) -> Image.Image:
    """기운 글줄을 똑바로 세워 그 자리만 잘라낸 그림. pad 는 둘레 여백(px)."""
    w, h = t.w + 2 * pad, t.h + 2 * pad
    m = int(np.ceil(np.hypot(w, h) / 2)) + 2
    x0, y0 = int(round(t.cx)) - m, int(round(t.cy)) - m
    # 쪽 밖으로 나간 자리가 검은 획처럼 보이지 않게 가장자리 색을 늘려 채운다
    arr = np.asarray(image.convert("RGB"))
    ys, xs = (np.clip(np.arange(o, o + 2 * m), 0, n - 1) for o, n in ((y0, arr.shape[0]), (x0, arr.shape[1])))
    c = (t.cx - x0, t.cy - y0)
    turned = Image.fromarray(arr[np.ix_(ys, xs)]).rotate(-t.angle, Image.Resampling.BICUBIC, center=c)
    return turned.crop((round(c[0] - w / 2), round(c[1] - h / 2), round(c[0] + w / 2), round(c[1] + h / 2)))


def line_room(cleaned: np.ndarray, box: list[int], t: TiltedLines, inset: float) -> tuple[float, float] | None:
    """글줄 중심을 그대로 두고 글이 놓인 바탕(채팅 말풍선)에서 쓸 수 있는 (폭, 높이). 닫힌 바탕이 아니면 None.

    글을 지운 그림에서 글줄 한가운데와 비슷한 밝기로 이어진 자리를 바탕으로 본다. 그 자리가 둘레까지 새면
    말풍선이 아니다. 가운데 줄기의 폭과 가운데 토막의 높이를 재고, 중심에서 가까운 쪽의 두 배를 쓴다."""
    H, W = cleaned.shape
    px, py = int(0.4 * (box[2] - box[0])), int(0.4 * (box[3] - box[1]))
    x0, y0, x1, y1 = max(0, box[0] - px), max(0, box[1] - py), min(W, box[2] + px), min(H, box[3] + py)
    sub = cv2.medianBlur(cleaned[y0:y1, x0:x1], 5)
    cx, cy = t.cx - x0, t.cy - y0
    # 글줄 자리(세운 네모)의 가운데값을 바탕 밝기로 본다
    line = np.zeros(sub.shape, np.uint8)
    cv2.fillPoly(line, [cv2.boxPoints(((cx, cy), (t.w, t.h), -t.angle)).astype(np.int32)], 1)
    if not line.any():
        return None
    base = float(np.median(sub[line > 0]))
    same = (np.abs(sub.astype(np.float32) - base) <= ROOM_TOL).astype(np.uint8)
    _, lab = cv2.connectedComponents(same, connectivity=4)
    ids = np.bincount(lab[(line > 0) & (same > 0)])
    if len(ids) < 2:
        return None
    room = (lab == int(ids[1:].argmax()) + 1).astype(np.uint8)
    # 페이지 가장자리에 잘린 말풍선은 새는 것이 아니다
    sides = [(room[0], y0 > 0), (room[-1], y1 < H), (room[:, 0], x0 > 0), (room[:, -1], x1 < W)]
    if any(inner and side.any() for side, inner in sides):
        return None
    rot, _ = _rotate_about(room, (cx, cy), t.angle)
    m = rot.shape[0] // 2

    def reach(free: np.ndarray) -> float:
        """가운데에서 양쪽으로 이어진 칸 가운데 짧은 쪽의 두 배."""
        stop = np.flatnonzero(~free)
        lo, hi = stop[stop < m], stop[stop >= m]
        return 2.0 * min(m - (lo[-1] + 1 if len(lo) else 0), (hi[0] if len(hi) else len(free)) - m)

    hh, hw = max(2, int(t.h * 0.4)), max(2, int(t.w * 0.25))
    w = reach(rot[m - hh:m + hh].mean(0) > 0.9) * (1 - inset)
    h = reach(rot[:, m - hw:m + hw].mean(1) > 0.9) * (1 - inset)
    # 원문보다 지나치게 커지면 화면의 다른 글과 크기가 따로 논다
    return float(max(t.w, min(w, 1.5 * t.w))), float(max(t.h, min(h, t.h + 1.2 * t.glyph)))
