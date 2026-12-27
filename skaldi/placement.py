"""말풍선 밖 대사·나레이션을 사람이 식자한 것처럼 놓는다(render.free_place).

원문 세로 열 자리에 가로로 쓰면 자리가 좁아 글자가 원문의 0.8배로 줄고 '랑하 / 는 / 사람' 처럼 끊긴다. 사람이 식자한 결과
(Takeda SS 8쪽 비교)는 원문의 1.2배쯤 되는 글자를 3~6줄 가로 덩어리로 만들어 근처의 빈 그림 위로 옮기고,
한 상자에 여러 사람의 말이 들었으면 말마다 나눠 원문 색으로 쓴다. 여기서도 그렇게 한다:

1. 상자의 원문 세로 열을 재고, 여러 사람의 말이면 말마다 나눠 어느 열의 말인지 짝짓는다(split_speech, _sources)
2. 말마다 글자 크기와 줄 수를 바꿔 가며 덩어리 모양 후보를 만든다(_shapes)
3. 후보마다 페이지 전체에서 벌점이 가장 작은 자리를 찾는다: 다른 글자·효과음과 겹침, 칸을 벗어남, 복잡한 그림을
   덮음, 원문 자리에서 멀어짐, 읽는 순서가 뒤집힘. 서로 자리를 비켜 가며 몇 차례 되풀이한다(place)
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from .columns import Column, dominant_colors, find_columns, glyph_size
from .layout import bubble_for, bubble_masks, rasterize
from .page import Page, Region
from .textfit import balance_lines, text_width, wrap

LINE = 1.2              # 줄 간격(글자 크기 배)
WORK = 720              # 자리는 긴 변을 이만큼 줄인 지도에서 찾는다(px)
EDGE, STEP = 3, 3        # 줄인 지도에서 페이지 가장자리 여백과 훑는 간격(칸)
SHRINK = (1.0, 0.92, 0.84, 0.76, 0.68)      # 목표 크기의 이 배까지 줄여 본다
FLAT = 0.6              # 글자에서 떨어진 자리의 이만큼이 밝은 무채색이면 진짜 말풍선으로 본다


def _lum(c) -> float:
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


# ---- 말풍선으로 잘못 분류된 그림 위 글 -------------------------------------------

def free_false_bubbles(page: Page, img: np.ndarray) -> int:
    """말풍선 글로 분류됐지만 그림 위에 흰 외곽선을 두르고 쓴 글을 '말풍선 밖 글'로 바로잡는다. 바꾼 수를 돌려준다.

    말풍선으로 알고 지우면 외곽선 띠를 말풍선 바탕으로 보고 희게 칠해, 원문 모양의 흰 얼룩이 남았다. 분할 모델이
    그 자리에서 말풍선을 못 찾았고, 글자 둘레는 흰데 거기서 조금만 떨어지면 희지 않을 때만 바꾼다."""
    if not page.layout:
        return 0
    seg, n = bubble_masks(page.layout, img.shape[:2]), 0
    for r in page.regions:
        if not (r.render and r.kind == "bubble_text" and r.erase == "white" and not r.lettering):
            continue
        if bubble_for(r.box, seg, 0.3) is not None:
            continue
        x1, y1, x2, y2 = r.box
        crop = img[max(0, y1):y2, max(0, x1):x2]
        cols, g = find_columns(crop)
        if not cols or sum(c.n for c in cols) < 4:
            continue
        fill, halo = dominant_colors(cols)
        if halo is None or _lum(halo) < 215 or _lum(fill) > 170:
            continue
        a = crop.astype(np.int16)
        near = np.zeros(a.shape[:2], bool)
        pad = int(0.45 * g)
        for c in cols:
            near[max(0, c.y1 - pad):c.y2 + pad, max(0, c.x1 - pad):c.x2 + pad] = True
        # 상자가 글자에 딱 맞으면 안에는 먼 자리가 없다. 둘레 띠까지 함께 본다
        m = int(g)
        X1, Y1, X2, Y2 = max(0, x1 - m), max(0, y1 - m), min(img.shape[1], x2 + m), min(img.shape[0], y2 + m)
        big = img[Y1:Y2, X1:X2].astype(np.int16)
        far = np.ones(big.shape[:2], bool)
        far[max(0, y1) - Y1:max(0, y1) - Y1 + a.shape[0], max(0, x1) - X1:max(0, x1) - X1 + a.shape[1]] = ~near
        px = big[far]
        if len(px) < 50 or ((px.min(1) > 225) & (px.max(1) - px.min(1) < 20)).mean() >= FLAT:
            continue
        r.kind, r.bubble_box, r.erase = "free_text", None, "lama"
        r.notes = (r.notes + " 말풍선 아님(그림 위 글)").strip()
        n += 1
    return n


# ---- 여러 사람의 말 나누기 --------------------------------------------------------

_JA_NEXT = re.compile(r"[」』)）】]\s*[「『(（【]|[。．.…！!？?♥♡〜～っッ]\s*[「(（【]")
_END = re.compile(r"[.…!?！？~～♥♡♪)\]\"”』」]\s*$")
_OPEN, _CLOSE = "([“「『【", ")]”」』】"


def split_speech(ja: str, ko: str) -> list[str]:
    """번역문을 말마다 나눈다. 원문에서도 따옴표·괄호가 잇달아 나올 때만 나눈다(문장 속 인용은 그대로)."""
    ko = ko.strip()
    if not _JA_NEXT.search(ja):
        return [ko]
    cuts, depth, quoted = {0, len(ko)}, 0, False
    for i, c in enumerate(ko):
        before, after = ko[:i], ko[i + 1:]
        # 큰따옴표는 모양이 같아 앞뒤로 가린다: 뒤에 글이 붙으면 여는 것. 짝이 안 맞는 번역문도 있다('...)" "마...')
        opening = c in _OPEN or (c == '"' and not quoted and bool(after) and not after[0].isspace())
        if c == '"' and not opening and not quoted:
            continue
        if opening:
            if depth == 0 and i and (before[-1].isspace() or before[-1] in _CLOSE + '"') and (
                    _END.search(before) or c in "(["):
                cuts.add(i)
            depth += 1
        elif c in _CLOSE or c == '"':
            depth = max(0, depth - 1)
            if depth == 0 and (not after or after[0].isspace() or after[0] in _OPEN + '"'):
                cuts.add(i + 1)
        if c == '"':
            quoted = not quoted
    cs = sorted(cuts)
    out: list[str] = []
    for a, b in zip(cs, cs[1:]):
        t = ko[a:b].strip()
        if out and not t.strip('"'):
            continue                                # 짝 없는 따옴표만 남은 조각
        if out and not re.search(r"\w", t):
            out[-1] += t
        elif t:
            out.append(t)
    return out or [ko]


def _bare(t: str) -> str:
    """통째로 감싼 큰따옴표를 벗긴다. 말풍선 밖 대사에 따옴표를 남기지 않는 것이 한국어 식자 관행이다."""
    t = " ".join(t.split())
    if t.count('"') % 2 or (t.startswith('"') and t.endswith('"') and t.count('"') == 2):
        t = t.replace('"', "").strip()
    return t


@dataclass
class Piece:
    region: Region
    text: str
    box: list[int]                          # 원문 자리(페이지 좌표)
    glyph: float                            # 원문 글자 크기
    rgb: list[int] | None = None            # 원문 글자 색(흰 외곽선 글씨에서 잰 값)
    size: int = 0
    lines: list[str] = field(default_factory=list)
    at: tuple[int, int, int, int] | None = None     # 놓은 자리
    cost: float = 0.0                       # 그 자리의 벌점(다른 글과의 관계는 빼고)
    shapes: list[tuple] = field(default_factory=list, repr=False)


def _sources(r: Region, img: np.ndarray) -> list[Piece] | None:
    """영역을 말 조각들로. 세로쓰기 원문이 아니거나 열을 못 재면 None(예전 방식으로 그린다)."""
    x0, y0 = max(0, r.box[0]), max(0, r.box[1])
    cols, g = find_columns(img[y0:r.box[3], x0:r.box[2]])
    cols = sorted((c for c in cols if c.n >= 2), key=lambda c: -c.peak)
    if not cols or g <= 0:
        return None
    # 열 사이 틈에 비친 그림이 가짜 열로 잡힌다. 이웃과의 간격이 보통의 0.75배도 안 되면 조각이 적은 쪽을 뺀다
    if len(cols) > 2:
        usual = float(np.median([a.x2 - a.x1 for a in cols])) * 1.2
        for c in sorted(cols, key=lambda c: c.n)[:len(cols) // 3]:
            if any(o is not c and o.n > c.n and abs(o.peak - c.peak) < 0.75 * usual for o in cols):
                cols = [o for o in cols if o is not c]
    tall = max(c.y2 - c.y1 for c in cols)
    if tall < 2.5 * g or r.w() > 2.0 * r.h():       # 가로쓰기 원문, 한두 글자
        return None
    size = float(r.glyph_px or min(glyph_size(cols, g), 1.15 * g))

    def piece(text: str, cs: list[Column]) -> Piece:
        fill, halo = dominant_colors(cs)
        # 흰 외곽선 글씨에서 잰 색만 믿는다. 아니면 지우기 단계가 잰 값(r)으로 그린다
        ok = halo is not None and _lum(halo) > 200 and _lum(fill) < 170
        return Piece(r, _bare(text), [x0 + min(c.x1 for c in cs), y0 + min(c.y1 for c in cs),
                                      x0 + max(c.x2 for c in cs), y0 + max(c.y2 for c in cs)],
                     size, list(fill) if ok else None)

    parts = split_speech(r.text_ja, r.text_ko)
    if len(parts) < 2 or len(cols) < len(parts):
        return [piece(r.text_ko, cols)]
    # 글 길이에 비례해 열을 나누고, 글자 색이 바뀌는 곳이 가까우면 거기로 옮긴다(말하는 사람이 바뀌면 색도 바뀐다)
    ends = np.cumsum([len(p) for p in parts]) / sum(len(p) for p in parts)
    ln = np.cumsum([c.y2 - c.y1 for c in cols], dtype=float)
    ln /= ln[-1]
    change = [i for i in range(1, len(cols)) if np.linalg.norm(np.subtract(cols[i].rgb, cols[i - 1].rgb)) > 60]
    cuts = [0]
    for k in range(len(parts) - 1):
        c = int(np.argmin(np.abs(ln - ends[k]))) + 1
        near = [x for x in change if abs(x - c) <= 2 and x > cuts[-1]]
        c = min(near, key=lambda x: abs(x - c)) if near else c
        cuts.append(int(np.clip(c, cuts[-1] + 1, len(cols) - (len(parts) - 1 - k))))
    cuts.append(len(cols))
    return [piece(t, cols[a:b]) for t, a, b in zip(parts, cuts, cuts[1:])]


# ---- 자리 찾기 ----------------------------------------------------------------

def _shapes(p: Piece, font: str, fallback: str | None, grow: float, page_w: int, page_h: int) -> None:
    """(크기, 줄들, 폭, 높이, 모양 벌점) 후보. 단어를 끊지 않고 들어가는 것만."""
    p.shapes = []
    for m in SHRINK:
        size = max(8, int(p.glyph * grow * m))
        full, seen = text_width(p.text, font, size, fallback), set()
        for want in range(1, 15):
            for slack in (1.05, 1.25):
                width = int(full / want * slack) + 1
                lines = wrap(p.text, font, size, width, False, fallback)
                if lines is None or len(lines) in seen:
                    continue
                seen.add(len(lines))
                lines = balance_lines(p.text, lines, font, size, width, fallback)
                w = int(max(text_width(t, font, size, fallback) for t in lines) + 0.3 * size)
                h = int(size * LINE) * len(lines) + int(0.2 * size)
                if w > 0.45 * page_w or h > 0.6 * page_h:
                    continue
                ratio = w / h
                bad = 0.5 * max(0.0, math.log(1.1 / ratio))                     # 세로로 긴 덩어리
                if len(lines) > 1:
                    bad += 0.35 * max(0.0, math.log(ratio / 2.6))               # 옆으로 긴 덩어리
                elif len(p.text) > 12:
                    bad += 0.3
                p.shapes.append((size, lines, w, h, bad + 2.5 * (1 - m)))


def _integral(m: np.ndarray) -> np.ndarray:
    return cv2.integral(m.astype(np.float32), sdepth=cv2.CV_64F)


def _covered(a, b) -> float:
    """상자 a 가운데 상자 b 에 덮인 비율."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h) / max(1, (a[2] - a[0]) * (a[3] - a[1]))


def _mean(t: np.ndarray, w: int, h: int) -> np.ndarray:
    """폭 w, 높이 h 인 창을 훑을 자리마다 놓았을 때의 평균(t 는 적분 지도)."""
    H, W = t.shape[0] - 1, t.shape[1] - 1
    ys, xs = slice(EDGE, H - h - EDGE, STEP), slice(EDGE, W - w - EDGE, STEP)
    ye, xe = slice(EDGE + h, H - EDGE, STEP), slice(EDGE + w, W - EDGE, STEP)
    return (t[ye, xe] - t[ys, xe] - t[ye, xs] + t[ys, xs]) / (w * h)


class _Maps:
    """줄인 페이지 지도: 못 쓰는 자리, 복잡한 그림, 새로 덮는 그림, 칸."""

    def __init__(self, clean: Image.Image, page: Page, ours: list[Piece]):
        self.W, self.H = page.width, page.height
        self.s = s = max(1.0, max(self.W, self.H) / WORK)
        self.w, self.h = int(self.W / s), int(self.H / s)
        small = cv2.resize(np.asarray(clean.convert("RGB")), (self.w, self.h), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
        grad = sum(np.hypot(cv2.Sobel(lab[..., k], cv2.CV_32F, 1, 0), cv2.Sobel(lab[..., k], cv2.CV_32F, 0, 1))
                   for k in range(3))
        detail = np.clip(grad / 160, 0, 1)
        fresh, hard = np.ones((self.h, self.w), np.float32), np.zeros((self.h, self.w), np.float32)
        mine = {id(p.region) for p in ours}
        for r in page.regions:
            if id(r) in mine:                       # 원문이 이미 덮고 있던 그림이라 다시 덮어도 잃는 게 적다
                self._fill(fresh, r.box, 0, grow=8)
            else:
                b = r.bubble_box or r.target_box or r.box
                self._fill(hard, b if r.render else r.box, 1)
        self.panels: list[tuple[np.ndarray, float]] = []
        for it in page.layout or []:
            if it["cls"] == "onomatopoeia":
                # 크게 쓴 대사는 효과음으로도 잡힌다. 지우고 다시 쓰는 글이므로 그 자리는 비어 있다(막으면 옆 칸으로 밀려났다)
                if not any(_covered(it["box"], p.region.box) > 0.6 for p in ours):
                    self._fill(hard, it["box"], 1)
            elif it["cls"] in ("bubble", "panel"):
                m = cv2.resize(rasterize(it, (self.H, self.W)), (self.w, self.h), interpolation=cv2.INTER_AREA) > 127
                if it["cls"] == "bubble":
                    hard[m] = 1
                else:
                    self.panels.append((m, float(m.sum())))
        self.detail = _integral(np.where(fresh > 0, detail, 0.35 * detail))
        self.fresh, self.hard = _integral(fresh), _integral(hard)
        self.panel_int: dict[int, np.ndarray] = {}

    def _fill(self, m: np.ndarray, box, v: float, grow: int = 0) -> None:
        x1, y1, x2, y2 = (int(b / self.s) for b in (box[0] - grow, box[1] - grow, box[2] + grow, box[3] + grow))
        m[max(0, y1):y2 + 1, max(0, x1):x2 + 1] = v

    def panel_of(self, box: list[int]) -> int | None:
        """원문 자리를 가장 많이 담은 칸. 비슷하면 작은 칸."""
        x1, y1, x2, y2 = (int(b / self.s) for b in box)
        best = None
        for i, (m, area) in enumerate(self.panels):
            sub = m[max(0, y1):y2 + 1, max(0, x1):x2 + 1]
            cov = float(sub.mean()) if sub.size else 0.0
            if cov >= 0.4 and (best is None or (round(cov, 1), -area) > best[0]):
                best = ((round(cov, 1), -area), i)
        return best[1] if best else None

    def panel_bottom(self, i: int) -> float:
        return float(np.where(self.panels[i][0].any(axis=1))[0][-1] + 1) * self.s

    def panel_map(self, i: int) -> np.ndarray:
        if i not in self.panel_int:
            self.panel_int[i] = _integral(self.panels[i][0])
        return self.panel_int[i]


def _order_bad(X, Y, w: float, h: float, other: tuple, after: bool):
    """놓을 자리(X, Y, w, h)가 이웃 글과 읽는 순서를 뒤집는가. after: 이 글이 other 다음에 읽힌다.

    가로로 쓴 한국어는 위에서 아래로 읽는다. 다만 원문이 오른쪽에서 왼쪽으로 흐르므로 왼쪽으로 비켜난 다음 글은
    앞 글과 나란히 시작해도 된다. 뒤집힘: 다음 글의 가운데가 더 위에 있거나(왼쪽이면 윗변이 더 위일 때만),
    나란한데 오른쪽에 있다."""
    ox1, oy1, ox2, oy2 = other
    if after:                                       # 이 글이 다음 글
        nx1, ny1, nx2, ny2, px1, py1, px2, py2 = X, Y, X + w, Y + h, ox1, oy1, ox2, oy2
    else:
        nx1, ny1, nx2, ny2, px1, py1, px2, py2 = ox1, oy1, ox2, oy2, X, Y, X + w, Y + h
    higher = (ny1 + ny2) < (py1 + py2)
    left = nx2 <= px1 + 0.15 * (px2 - px1)
    rows = np.minimum(ny2, py2) - np.maximum(ny1, py1) > 0.3 * np.minimum(ny2 - ny1, py2 - py1)
    right = nx1 + nx2 > px1 + px2
    return (higher & ~left) | (left & (ny1 < py1 - 0.1 * (py2 - py1))) | (rows & right)


def _reading_order(regions: list[Region]) -> list[Region]:
    """읽는 순서. 바짝 붙어 나란히 시작하는 세로 글 둘은 오른쪽이 먼저다(판정이 뒤집힌 곳을 바로잡는다)."""
    rs = sorted(regions, key=lambda r: (r.order if r.order is not None else 10_000, r.id))
    for i in range(len(rs) - 1):
        a, b = rs[i], rs[i + 1]
        near = 0.4 * min(a.w(), b.w())
        if abs(a.box[1] - b.box[1]) < 0.15 * min(a.h(), b.h()) and -near < b.box[0] - a.box[2] < near:
            rs[i], rs[i + 1] = b, a
    return rs


def place(clean: Image.Image, original: Image.Image, page: Page, regions: list[Region], font: str,
          fallback: str | None, grow: float) -> list[Piece]:
    """regions 의 번역문을 놓을 자리. 열을 못 재거나 놓을 곳이 없는 영역은 결과에서 빠진다(예전 방식으로 그린다)."""
    img = np.asarray(original.convert("RGB"))
    pieces: list[Piece] = []
    for r in _reading_order(regions):
        ps = _sources(r, img)
        if ps:
            pieces += ps
    if not pieces:
        return []
    # 원문은 한 페이지 대사가 거의 같은 크기다. 잰 값이 조금씩 흔들리는 것은 중앙값 쪽으로 모으고, 크게 쓴 외침은 둔다
    med = float(np.median([p.glyph for p in pieces]))
    for p in pieces:
        if p.glyph < 1.5 * med:
            p.glyph = min(max(p.glyph, 0.9 * med), 1.1 * med)
        _shapes(p, font, fallback, grow, page.width, page.height)
    lost = {id(p.region) for p in pieces if not p.shapes}       # 한 단어가 너무 길어 못 만든 글
    pieces = [p for p in pieces if id(p.region) not in lost]
    if not pieces:
        return []
    maps = _Maps(clean, page, pieces)
    # 한 상자에서 나온 말들은 같은 칸의 글이다(013쪽: 상자가 두 칸에 걸쳐 마지막 말만 옆 칸 글이 되어 맨 위로 올라갔다)
    panel = [maps.panel_of(p.region.box) for p in pieces]
    s, gap = maps.s, max(6, int(0.3 * med))

    def close(a: Piece, b: Piece) -> bool:
        """원문에서 가까이 있던 글끼리만 순서를 따진다."""
        dx = max(a.box[0], b.box[0]) - min(a.box[2], b.box[2])
        dy = max(a.box[1], b.box[1]) - min(a.box[3], b.box[3])
        return dx < 0.2 * page.width and dy < 0.1 * page.height

    # 칸을 아는 글은 칸 안에서 옮긴다. 칸을 모르면(칸을 담지 않은 옛 분할 저장본, 칸 밖 글) 옆 칸으로 넘어가도 알 수 없으므로
    # 원문 자리 바로 곁에만 둔다(nashio 3권 011쪽: '하지만...' 이 위 칸으로 올라갔다)
    leash = [0.12 if k is not None else 0.035 for k in panel]

    def linked(i: int, j: int) -> float:
        """순서를 따질 이웃이면 그 무게, 아니면 0."""
        if not 0 < abs(j - i) <= 2 or panel[j] != panel[i] or not close(pieces[i], pieces[j]):
            return 0.0
        return 3.0 if pieces[i].region is pieces[j].region else 2.0

    cache: dict[int, list[tuple]] = {}

    def grids(i: int) -> list[tuple]:
        """모양 후보마다 놓을 수 있는 자리와, 다른 글과 상관없는 벌점. 되풀이해 쓰므로 한 번만 잰다."""
        if i in cache:
            return cache[i]
        p, k, fit, out = pieces[i], panel[i], [], []
        cx = (p.box[0] + p.box[2]) / 2
        cy = p.box[1] + min(p.box[3] - p.box[1], 0.17 * page.height) / 2     # 세로 열은 위쪽부터 읽는다
        for shape in p.shapes:
            _, _, w, h, bad = shape
            sw, sh = max(1, math.ceil(w / s)), max(1, math.ceil(h / s))
            xs, ys = np.arange(EDGE, maps.w - sw - EDGE, STEP), np.arange(EDGE, maps.h - sh - EDGE, STEP)
            if not len(xs) or not len(ys):
                continue
            px, py = (xs * s)[None, :], (ys * s)[:, None]
            dist = np.hypot((px + w / 2 - cx) / page.width, 0.8 * (py + h / 2 - cy) / page.height)
            cost = bad + 12 * _mean(maps.hard, sw, sh) + 2.4 * _mean(maps.detail, sw, sh)
            cost += 0.45 * _mean(maps.fresh, sw, sh)
            # 원문 자리에서 멀리 가지 않는다
            cost += 2.6 * dist + (14 if k is not None else 40) * np.maximum(0, dist - leash[i])
            if k is not None:
                cost += 6 * (1 - _mean(maps.panel_map(k), sw, sh))
            fit.append(shape)
            out.append((sw, sh, px, py, cost))
        p.shapes, cache[i] = fit, out
        return out

    for i in range(len(pieces)):
        grids(i)

    def best(i: int, reserve: bool = False):
        p = pieces[i]
        occ = np.zeros((maps.h, maps.w), np.float32)
        for j, q in enumerate(pieces):
            if j != i and q.at:
                maps._fill(occ, q.at, 1, grow=gap)
        occ_i = _integral(occ)
        links = [(q.at, j < i, linked(i, j)) for j, q in enumerate(pieces) if q.at and linked(i, j)]
        # 처음 놓을 때 뒤따를 말들이 아래에 들어갈 높이를 남겨 둔다
        need = 0.0
        if reserve and panel[i] is not None:
            j = i + 1
            while j < len(pieces) and linked(j - 1, j) and pieces[j].shapes:
                need += min(pieces[j].shapes, key=lambda t: t[4])[3] + gap
                j += 1
            floor = maps.panel_bottom(panel[i])
        found = None
        for (size, lines, w, h, _), (sw, sh, px, py, alone) in zip(p.shapes, grids(i)):
            cost = alone + 25 * _mean(occ_i, sw, sh)
            if need:
                cost += 4 * np.clip(1 - (floor - py - h) / need, 0, 1)
            for at, after, weight in links:
                cost += weight * _order_bad(px, py, w, h, at, after)
            k = np.unravel_index(int(np.argmin(cost)), cost.shape)
            if found is None or cost[k] < found[0]:
                x, y = int(px[0, k[1]]), int(py[k[0], 0])
                found = (float(cost[k]), size, lines, (x, y, x + w, y + h), float(alone[k]))
        return found

    def settle(i: int, reserve: bool = False) -> bool:
        p = pieces[i]
        f, was = best(i, reserve), p.at
        if f:
            _, p.size, p.lines, p.at, p.cost = f
        return p.at != was

    def flipped(i: int, j: int) -> bool:
        """순서를 따질 두 글(i 가 앞)이 뒤집혀 놓였는가."""
        a, b = pieces[i], pieces[j]
        return bool(a.at and b.at and linked(i, j)
                    and _order_bad(b.at[0], b.at[1], b.at[2] - b.at[0], b.at[3] - b.at[1], a.at, True))

    def total() -> float:
        """페이지 전체의 벌점: 글마다의 벌점 + 뒤집힌 순서 + 서로 겹친 넓이."""
        t = sum(p.cost if p.at else 50.0 for p in pieces)
        for i, a in enumerate(pieces):
            for j in range(i + 1, len(pieces)):
                b = pieces[j]
                if not (a.at and b.at):
                    continue
                t += linked(i, j) * flipped(i, j)
                w = min(a.at[2], b.at[2]) - max(a.at[0], b.at[0])
                h = min(a.at[3], b.at[3]) - max(a.at[1], b.at[1])
                if w > 0 and h > 0:
                    t += 50 * w * h / min((q.at[2] - q.at[0]) * (q.at[3] - q.at[1]) for q in (a, b))
        return t

    n = len(pieces)

    def solve(order: list[int], reserve: bool) -> tuple[float, list[tuple]]:
        for p in pieces:
            p.at = None
        for i in order:
            settle(i, reserve)
        for _ in range(3):
            if not any([settle(i) for i in range(n)]):
                break
        return total(), [(p.size, p.lines, p.at, p.cost) for p in pieces]

    # 하나씩 비켜 놓는 방식은 서로 자리를 막은 채 굳을 수 있다(016쪽: 네 말 중 마지막 말이 맨 위에 놓였다). 순서가 뒤집혔거나
    # 글자가 많이 줄었으면 출발을 달리해(뒷말 자리를 남기고, 뒤에서부터) 다시 풀고 벌점이 가장 적은 것을 쓴다
    done = solve(list(range(n)), False)
    if (any(flipped(i, j) for i in range(n) for j in range(i + 1, min(n, i + 3)))
            or any(p.at and p.size < 0.85 * grow * p.glyph for p in pieces)):
        done = min([done, solve(list(range(n)), True), solve(list(range(n))[::-1], False)], key=lambda d: d[0])
    for p, d in zip(pieces, done[1]):
        p.size, p.lines, p.at, p.cost = d
    lost = {id(p.region) for p in pieces if not p.at}
    return [p for p in pieces if id(p.region) not in lost]
