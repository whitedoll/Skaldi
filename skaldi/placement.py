"""말풍선 밖 대사·나레이션을 사람이 식자한 것처럼 놓는다(render.free_place).

원문 세로 열 자리에 가로로 쓰면 자리가 좁아 글자가 원문의 0.8배로 줄고 '랑하 / 는 / 사람' 처럼 끊긴다. 사람이 식자한 결과
(Takeda SS 8쪽 비교)는 원문의 1.2배쯤 되는 글자를 3~6줄 가로 덩어리로 만들어 근처의 빈 그림 위로 옮기고,
한 상자에 여러 사람의 말이 들었으면 말마다 나눠 원문 색으로 쓴다. 여기서도 그렇게 한다:

1. 상자의 원문 세로 열을 재고, 여러 사람의 말이면 말마다 나눠 어느 열의 말인지 짝짓는다(_spoken, _sources)
2. 말마다 글자 크기와 줄 수를 바꿔 가며 덩어리 모양 후보를 만든다(_shapes)
3. 후보마다 페이지 전체에서 벌점이 가장 작은 자리를 찾는다: 다른 글자·효과음과 겹침, 칸을 벗어남, 복잡한 그림이나
   얼굴을 덮음, 원문 자리에서 멀어짐, 읽는 순서가 뒤집힘. 서로 자리를 비켜 가며 몇 차례 되풀이한다(place)
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import cv2
import numpy as np
from PIL import Image

from .handwriting import unlike_print
from .columns import Column, dominant_colors, find_columns, glyph_size, light_rows_on_dark, short_edges
from .layout import BUBBLE_NOTE, bubble_for, bubble_masks, rasterize
from .page import Page, Region
from .rows import same_voice
from .textfit import balance_lines, text_width, wrap

LINE = 1.2              # 줄 간격(글자 크기 배)
WORK = 720              # 자리는 긴 변을 이만큼 줄인 지도에서 찾는다(px)
EDGE, STEP = 3, 3        # 줄인 지도에서 페이지 가장자리 여백과 훑는 간격(칸)
FACE = 3.0              # 얼굴 하나를 다 덮을 때의 벌점. 원문이 이미 덮고 있던 얼굴이라도 깎아 주지 않는다
COLUMN = 0.7            # 원문에서 왼쪽 옆 열이던 글이 앞 글보다 위에서 시작할 때 뒤집힘 벌점의 이 배만 준다
UNEVEN = 4.0            # 한 상자의 말들끼리 크기가 다를 때의 벌점(원문 글자 크기 배수의 차이마다)
SHRINK = (1.0, 0.92, 0.84, 0.76, 0.68)      # 목표 크기의 이 배까지 줄여 본다
SURE_BUBBLE = 0.87      # 탐지기의 말풍선 점수가 이 이상이면 바탕이 희지 않아도 말풍선으로 둔다(반투명·색 있는 말풍선)
FLAT = 0.6              # 글자에서 떨어진 자리의 이만큼이 밝은 무채색이면 진짜 말풍선으로 본다


def _lum(c) -> float:
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


# ---- 말풍선으로 잘못 분류된 그림 위 글 -------------------------------------------

def free_false_bubbles(page: Page, img: np.ndarray) -> int:
    """말풍선 글로 분류됐지만 그림 위에 흰 외곽선을 두르고 쓴 글을 '말풍선 밖 글'로 바로잡는다. 바꾼 수를 돌려준다.

    말풍선으로 알고 지우면 외곽선 띠를 말풍선 바탕으로 보고 희게 칠해, 원문 모양의 흰 얼룩이 남았다. 분할 모델이
    그 자리에서 말풍선을 못 찾았고, 글자 둘레는 흰데 거기서 조금만 떨어지면 희지 않을 때만 바꾼다.

    바탕이 비치는 말풍선도 똑같이 보인다(C100 Blue 5쪽: 말풍선은 비고 글이 밖으로 나감). 테두리 선으로는 그림의 선과
    갈리지 않았다. 13개 작품 96곳에서 그림 위 글은 모두 조판한 글이었으므로, 손글씨이거나 탐지기가 말풍선이라고 확신한
    글은 말풍선에 두고 지우기만 LaMa 로 한다."""
    if not page.layout:
        return 0
    seg, n = bubble_masks(page.layout, img.shape[:2]), 0
    for r in page.regions:
        if r.plate or r.veil or not (r.render and r.kind == "bubble_text" and r.erase == "white" and not r.lettering):
            continue
        if bubble_for(r.box, seg, 0.3) is not None:
            continue
        if r.bubble_box is None and BUBBLE_NOTE in r.notes:
            continue                                # 다른 탐지 모델(moji)이 말풍선으로 본 글이다
        x1, y1, x2, y2 = r.box
        crop = img[max(0, y1):y2, max(0, x1):x2]
        if light_rows_on_dark(crop):
            continue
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
        if r.bubble_box and (r.bubble_score >= SURE_BUBBLE or unlike_print(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), r)):
            r.erase = "lama"
            r.notes = (r.notes + " 비치는 말풍선").strip()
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


def _spoken(r: Region) -> list[tuple[int, str]]:
    """[(원문 길이, 번역)] 말마다. 번역할 때 나눈 자리(r.said)를 지금 번역문에서 찾는다.

    번역문은 나중에 다듬기·검수로 바뀔 수 있으므로 나눈 자리를 글자 맞대기로 옮기고 가까운 띄어쓰기에 맞춘다.
    나눈 기록이 없거나 글이 많이 달라졌으면 따옴표를 보고 나눈다(split_speech)."""
    ko = r.text_ko.strip()
    if r.said and len(r.said) > 1:
        old = " ".join(k for _, k in r.said)
        sm = SequenceMatcher(None, old, ko, autojunk=False)
        spaces = [i for i, c in enumerate(ko) if c == " "]
        cuts, at = [0], -1
        if sm.ratio() >= 0.6 and spaces:
            ops = sm.get_opcodes()
            for _, k in r.said[:-1]:
                at += len(k) + 1                    # 이 말 뒤의 띄어쓰기 자리
                a1, a2, b1, b2 = next((a1, a2, b1, b2) for _, a1, a2, b1, b2 in ops if a1 <= at < a2)
                here = b1 + (at - a1) * (b2 - b1) / (a2 - a1)
                cut = min(spaces, key=lambda s: abs(s - here))
                if abs(cut - here) <= 4 and cut > cuts[-1]:
                    cuts.append(cut)
        if len(cuts) == len(r.said):
            return [(len(re.sub(r"[．…]+", "…", ja)), ko[a:b].strip())
                    for (ja, _), a, b in zip(r.said, cuts, [*cuts[1:], len(ko)])]
    return [(len(t), t) for t in split_speech(r.text_ja, ko)]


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
    cols: list[Column] = field(default_factory=list, repr=False)     # 이 말의 원문 열(오른쪽부터)


def _sure(fill, halo) -> bool:
    """믿을 만한 글자 색인가. 흰 외곽선 글씨에서 잰 짙은 색만 믿는다."""
    return halo is not None and _lum(halo) > 200 and _lum(fill) < 170


def _sources(r: Region, img: np.ndarray) -> list[Piece] | None:
    """영역을 말 조각들로. 세로쓰기 원문이 아니거나 열을 못 재면 None(예전 방식으로 그린다)."""
    x0, y0 = max(0, r.box[0]), max(0, r.box[1])
    if light_rows_on_dark(img[y0:r.box[3], x0:r.box[2]]):
        return None
    cols, g = find_columns(img[y0:r.box[3], x0:r.box[2]])
    # 양 끝의 짧은 열은 판독이 글로 읽은 것만 센다
    cols += [c for c in short_edges(img[y0:r.box[3], x0:r.box[2]], cols, g)
             if any(b[0] <= x0 + c.peak <= b[2] for b in r.cols or [])]
    cols = sorted((c for c in cols if c.n >= 2), key=lambda c: -c.peak)
    if r.dashed and cols:
        cols = [max(cols, key=lambda c: c.n)]       # 한 줄짜리 제목이다
    if not cols or g <= 0:
        return None
    # 열 사이 틈에 비친 그림이 가짜 열로 잡힌다. 이웃과의 간격이 보통의 0.75배도 안 되면 조각이 적은 쪽을 뺀다
    if len(cols) > 2:
        # 촘촘한 글은 글자 폭으로 어림한 간격이 실제보다 넓어 짧은 진짜 열이 빠졌다(Takeda SS 117쪽). 잰 간격으로도 묶는다
        usual = min(1.2 * float(np.median([a.x2 - a.x1 for a in cols])),
                    1.25 * float(np.median([a.peak - b.peak for a, b in zip(cols, cols[1:])])))
        for c in sorted(cols, key=lambda c: c.n)[:len(cols) // 3]:
            if any(o is not c and o.n > c.n and abs(o.peak - c.peak) < 0.75 * usual for o in cols):
                cols = [o for o in cols if o is not c]
    tall = max(c.y2 - c.y1 for c in cols)
    if tall < 2.5 * g or r.w() > 2.0 * r.h():       # 가로쓰기 원문, 한두 글자
        return None
    size = float(r.glyph_px or min(glyph_size(cols, g), 1.15 * g))

    def piece(text: str, cs: list[Column]) -> Piece:
        fill, halo = dominant_colors(cs)
        ok = _sure(fill, halo)                      # 아니면 지우기 단계가 잰 값(r)으로 그린다
        return Piece(r, _bare(text), [x0 + min(c.x1 for c in cs), y0 + min(c.y1 for c in cs),
                                      x0 + max(c.x2 for c in cs), y0 + max(c.y2 for c in cs)],
                     size, list(fill) if ok else None, cols=cs)

    if r.dashed:
        return [piece(f"― {_bare(r.text_ko)} ―", cols)]
    said = _spoken(r)
    parts = [t for _, t in said]
    if len(parts) < 2 or len(cols) < len(parts):
        return [piece(r.text_ko, cols)]
    # 글 길이에 비례해 열을 나누고, 글자 색이 바뀌는 곳이 가까우면 거기로 옮긴다(말하는 사람이 바뀌면 색도 바뀐다)
    ends = np.cumsum([n for n, _ in said]) / sum(n for n, _ in said)
    ln = np.cumsum([c.y2 - c.y1 for c in cols], dtype=float)
    ln /= ln[-1]
    change = [i for i in range(1, len(cols)) if np.linalg.norm(np.subtract(cols[i].rgb, cols[i - 1].rgb)) > 60]
    raw = [int(np.argmin(np.abs(ln - e))) + 1 for e in ends[:-1]]
    # 색이 바뀌는 곳마다 가장 가까운 경계 하나만 옮긴다. 경계마다 고르게 하면 같은 색인 두 말 사이가 옆 말의 색 경계를
    # 먼저 차지해, 뒷말이 다음 사람의 색이 된다(Takeda SS 117쪽: 검은 독백이 파랗게 나왔다)
    snap: dict[int, int] = {}
    # 색이 바뀌는 곳과 말의 경계가 수까지 같으면 차례대로 짝이다. 하나씩 고르면 한 열짜리 짧은 말의 두 경계가 같은 자리를
    # 다투다 옆 사람 색이 됐다(Takeda SS 2편 003쪽)
    if len(change) == len(raw) and all(abs(a - b) <= 2 for a, b in zip(raw, change)):
        snap, change = dict(enumerate(change)), []
    for x in change:
        k = min(range(len(raw)), key=lambda k: abs(raw[k] - x))
        if abs(raw[k] - x) <= 2 and (k not in snap or abs(raw[k] - x) < abs(raw[k] - snap[k])):
            snap[k] = x
    cuts = [0]
    for k, c in enumerate(raw):
        cuts.append(int(np.clip(snap.get(k, c), cuts[-1] + 1, len(cols) - (len(parts) - 1 - k))))
    cuts.append(len(cols))
    return [piece(t, cols[a:b]) for t, a, b in zip(parts, cuts, cuts[1:])]


VOICE = 60              # 글자 색이 이보다(RGB 거리) 다르면 다른 사람의 말이다


def _far(a, b) -> bool:
    """다른 사람의 글자 색인가. 한 외침 안에서 짙기만 달라지는 보라·분홍은 같은 사람이다."""
    return float(np.linalg.norm(np.subtract(a, b))) > VOICE and not same_voice(list(a), list(b))


def _split_near(text: str, share: float) -> tuple[str, str] | None:
    """번역문을 앞에서 share 만큼 되는 곳 가까이의 문장 끝에서 둘로 나눈다. 가까운 문장 끝이 없으면 None."""
    ends = [m.end() for m in re.finditer(r"[.!?~♥♡♪)\"](?=\s+\S)", text)]
    at = min(ends, key=lambda e: abs(e / len(text) - share), default=None)
    if at is None or abs(at / len(text) - share) > 0.15:
        return None
    return text[:at].strip(), text[at:].strip()


def voices(r: Region, img: np.ndarray) -> list[tuple[str, list[int]]] | None:
    """한 상자에 여러 사람의 말이 색을 달리해 들었으면 [(번역, 원문 글자 색)] 읽는 순서로, 아니면 None.

    바탕이 비치는 큰 말풍선 하나에 여러 사람의 대사를 색만 바꿔 죽 적는 작품이 있다(Takeda SS 2편: 27곳). 말풍선 글이라
    place() 로 옮기지 않으므로 한 색으로 그려졌다. 따옴표를 잘못 읽어 두 사람의 말이 한 조각이 됐으면 열의 색이
    바뀌는 곳에 가까운 문장 끝에서 한 번 더 나눈다."""
    ps = _sources(r, img)
    if not ps or any(p.rgb is None for p in ps):
        return None
    out: list[tuple[str, list[int]]] = []
    for p in ps:
        # 획이 가는 열은 외곽선이 섞여 옅은 회색으로 재진다. 딴 사람 색으로 보면 짧은 외침이 둘로 갈렸다(Takeda SS 106쪽)
        cols = [c for c in p.cols if c.n >= 3 and _sure(c.rgb, c.halo)]
        turns = [i for i in range(1, len(cols)) if _far(cols[i].rgb, cols[i - 1].rgb)]
        if len(turns) == 1:
            i, run = turns[0], [c.y2 - c.y1 for c in cols]
            two = _split_near(p.text, sum(run[:i]) / sum(run))
            if two:
                out += [(t, dominant_colors(cs)[0]) for t, cs in zip(two, (cols[:i], cols[i:]))]
                continue
        out.append((p.text, p.rgb))
    out = [(t, c) for t, c in out if t]
    return out if any(_far(a[1], b[1]) for a, b in zip(out, out[1:])) else None


_CRY = re.compile(r"^(\S{3,}?)((\w)\3+[^\w\s]*)$")       # 끝소리를 길게 끈 한 단어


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
        # 띄어쓰기 없이 길게 끈 외침은 끄는 소리 앞에서만 끊는다('(흥분돼 / 애애♥♥)'). 한 줄로만 두면 멀리 밀려났다
        if cry := _CRY.match(p.text):
            lines = [cry[1], cry[2]]
            w = int(max(text_width(t, font, size, fallback) for t in lines) + 0.3 * size)
            h = int(size * LINE) * 2 + int(0.2 * size)
            if w <= 0.45 * page_w and h <= 0.6 * page_h:
                p.shapes.append((size, lines, w, h, 0.3 + 2.5 * (1 - m)))


def _integral(m: np.ndarray) -> np.ndarray:
    return cv2.integral(m.astype(np.float32), sdepth=cv2.CV_64F)


def _size(b) -> int:
    return max(1, (b[2] - b[0]) * (b[3] - b[1]))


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

    def __init__(self, clean: Image.Image, page: Page, ours: list[Piece], faces=()):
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
        ours_boxes = [p.region.box for p in ours]
        for it in page.layout or []:
            if it["cls"] == "onomatopoeia":
                # 크게 쓴 대사는 효과음으로도 잡힌다. 지우고 다시 쓰는 글이므로 그 자리는 비어 있다(막으면 옆 칸으로 밀려났다)
                # 글 상자가 짧게 잡혀 효과음 쪽이 더 크기도 하다(C100 Blue 13쪽). 훨씬 큰 효과음 위의 작은 글은 그대로 막는다
                if not any(_covered(it["box"], b) > 0.6 or _covered(b, it["box"]) > 0.6 and _size(it["box"]) < 2.5 * _size(b)
                           for b in ours_boxes):
                    self._fill(hard, it["box"], 1)
            elif it["cls"] == "bubble" and any(_covered(b, it["box"]) > 0.6 for b in ours_boxes):
                # 글자 둘레의 흰 외곽선이나 검은 번짐을 말풍선으로 본 것이다. 제 글이 들어갈 자리이므로 막지 않는다
                # (C100 Blue 13쪽: 글 셋이 제자리에서 밀려났다)
                continue
            elif it["cls"] in ("bubble", "panel"):
                m = cv2.resize(rasterize(it, (self.H, self.W)), (self.w, self.h), interpolation=cv2.INTER_AREA) > 127
                if it["cls"] == "bubble":
                    hard[m] = 1
                else:
                    self.panels.append((m, float(m.sum())))
        self.detail = _integral(np.where(fresh > 0, detail, 0.35 * detail))
        self.fresh, self.hard = _integral(fresh), _integral(hard)
        # 창 안의 합이 '얼굴마다 덮은 비율' 의 합이 되게 얼굴 넓이로 나눠 둔다(작은 얼굴도 큰 얼굴만큼 무겁다)
        self.face = None
        if faces:
            m = np.zeros((self.h, self.w), np.float32)
            for x1, y1, x2, y2 in ([int(b / s) for b in f] for f in faces):
                m[y1:y2 + 1, x1:x2 + 1] += 1 / ((x2 + 1 - x1) * (y2 + 1 - y1))
            self.face = _integral(m)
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


def _order_bad(X, Y, w: float, h: float, other: tuple, after: bool, how: str = ""):
    """놓을 자리(X, Y, w, h)가 이웃 글과 읽는 순서를 뒤집는가. after: 이 글이 other 다음에 읽힌다.

    가로로 쓴 한국어는 위에서 아래로 읽는다. 다만 원문이 오른쪽에서 왼쪽으로 흐르므로 왼쪽으로 비켜난 다음 글은
    앞 글과 나란히 시작해도 된다. 뒤집힘: 다음 글의 가운데가 더 위에 있거나(왼쪽이면 윗변이 더 위일 때만),
    나란한데 오른쪽에 있다.

    how: "stack" 이면 한 상자에서 나온 말이라 나란히 놓여도 뒤집힘이다(왼쪽에 놓인 뒷말이 먼저 읽힌다).
    "column" 이면 원문에서 왼쪽 옆 열로 넘어간 글이라, 왼쪽에서 앞 글보다 위에 시작해도
    벌점을 COLUMN 배만 준다. "above" 는 원문에서부터 왼쪽 위에 있던 글이라 그 벌점이 아예 없다. 돌려주는 값은 뒤집힌 정도(0~1)다."""
    ox1, oy1, ox2, oy2 = other
    if after:                                       # 이 글이 다음 글
        nx1, ny1, nx2, ny2, px1, py1, px2, py2 = X, Y, X + w, Y + h, ox1, oy1, ox2, oy2
    else:
        nx1, ny1, nx2, ny2, px1, py1, px2, py2 = ox1, oy1, ox2, oy2, X, Y, X + w, Y + h
    higher = (ny1 + ny2) < (py1 + py2)
    left = nx2 <= px1 + 0.15 * (px2 - px1)
    rows = np.minimum(ny2, py2) - np.maximum(ny1, py1) > 0.3 * np.minimum(ny2 - ny1, py2 - py1)
    right = nx1 + nx2 > px1 + px2
    if how in ("column", "above"):
        return np.maximum(1.0 * ((higher & ~left) | (rows & right)), (COLUMN if how == "column" else 0.0) * (left & (ny1 < py1 - 0.1 * (py2 - py1))))
    bad = (higher & ~left) | (left & (ny1 < py1 - 0.1 * (py2 - py1))) | (rows & right)
    return bad | rows if how == "stack" else bad


def _above(later, earlier) -> bool:
    """뒷말이 앞말 바로 위쪽에 통째로 올라가 있는가."""
    return bool(later and earlier and later[3] <= earlier[1] and min(later[2], earlier[2]) > max(later[0], earlier[0]))


def _reading_order(regions: list[Region]) -> list[Region]:
    """읽는 순서. 바짝 붙어 나란히 시작하는 세로 글 둘은 오른쪽이 먼저다(판정이 뒤집힌 곳을 바로잡는다)."""
    rs = sorted(regions, key=lambda r: (r.order if r.order is not None else 10_000, r.id))
    for i in range(len(rs) - 1):
        a, b = rs[i], rs[i + 1]
        near = 0.4 * min(a.w(), b.w())
        if abs(a.box[1] - b.box[1]) < 0.15 * min(a.h(), b.h()) and -near < b.box[0] - a.box[2] < near:
            rs[i], rs[i + 1] = b, a
    return rs


def _even(ps: list[Piece], most: float = 1.15) -> None:
    """한 덩어리였던 말들의 크기가 조금(most 배까지) 다르면 가장 작은 크기로 맞춘다. 줄은 그대로 두고 놓은 자리 가운데에서 줄인다."""
    ps = [p for p in ps if p.at]
    if len(ps) < 2 or max(p.size for p in ps) > most * min(p.size for p in ps):
        return
    small = min(p.size for p in ps)
    for p in ps:
        if p.size > small:
            x1, y1, x2, y2 = p.at                   # type: ignore[misc]
            w, h = math.ceil((x2 - x1) * small / p.size), int(small * LINE) * len(p.lines) + int(0.2 * small)
            x, y = x1 + (x2 - x1 - w) // 2, y1 + (y2 - y1 - h) // 2
            p.size, p.at = small, (x, y, x + w, y + h)


def place(clean: Image.Image, original: Image.Image, page: Page, regions: list[Region], font: str,
          fallback: str | None, grow: float, faces=()) -> list[Piece]:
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
    maps = _Maps(clean, page, pieces, faces)
    # 한 상자에서 나온 말들은 같은 칸의 글이다(013쪽: 상자가 두 칸에 걸쳐 마지막 말만 옆 칸 글이 되어 맨 위로 올라갔다)
    panel = [maps.panel_of(p.region.box) for p in pieces]
    s, gap = maps.s, max(6, int(0.3 * med))

    def close(a: Piece, b: Piece) -> bool:
        """원문에서 가까이 있던 글끼리만 순서를 따진다."""
        dx = max(a.box[0], b.box[0]) - min(a.box[2], b.box[2])
        dy = max(a.box[1], b.box[1]) - min(a.box[3], b.box[3])
        return dx < 0.25 * page.width and dy < 0.1 * page.height

    # 칸을 아는 글은 칸 안에서 옮긴다. 칸을 모르면(칸을 담지 않은 옛 분할 저장본, 칸 밖 글) 옆 칸으로 넘어가도 알 수 없으므로
    # 원문 자리 바로 곁에만 둔다(nashio 3권 011쪽: '하지만...' 이 위 칸으로 올라갔다)
    leash = [0.12 if k is not None else 0.035 for k in panel]

    def linked(i: int, j: int) -> float:
        """순서를 따질 이웃이면 그 무게, 아니면 0."""
        if not 0 < abs(j - i) <= 2 or panel[j] != panel[i] or not close(pieces[i], pieces[j]):
            return 0.0
        return 3.0 if pieces[i].region is pieces[j].region else 2.0

    def how(i: int, j: int) -> str:
        """두 글(i 가 앞)의 순서를 어떻게 따질지(_order_bad)."""
        a, b = pieces[i].region, pieces[j].region
        if a is b:
            return "stack"
        if b.box[2] > a.box[0] + 0.15 * a.w():
            return ""
        down, near = b.box[1] - a.box[1], 0.15 * min(a.h(), b.h())      # 뒤 글이 원문에서 얼마나 아래에서 시작하나
        return "above" if down <= -near else "column" if down < near else ""

    limit = [1.0] * len(pieces)         # 글마다 쓸 수 있는 가장 큰 크기(목표 크기의 배)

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
            if maps.face is not None:
                cost += FACE * _mean(maps.face, sw, sh) * (sw * sh)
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
        links = [(q.at, j < i, linked(i, j), how(min(i, j), max(i, j))) for j, q in enumerate(pieces) if q.at and linked(i, j)]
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
            if size > limit[i] * grow * p.glyph + 0.5:
                continue
            cost = alone + 25 * _mean(occ_i, sw, sh)
            if need:
                cost += 4 * np.clip(1 - (floor - py - h) / need, 0, 1)
            for at, after, weight, rule in links:
                cost += weight * _order_bad(px, py, w, h, at, after, rule)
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

    def flipped(i: int, j: int) -> float:
        """순서를 따질 두 글(i 가 앞)이 뒤집혀 놓인 정도(0~1)."""
        a, b = pieces[i], pieces[j]
        return float(bool(a.at and b.at and linked(i, j))
                     and _order_bad(b.at[0], b.at[1], b.at[2] - b.at[0], b.at[3] - b.at[1], a.at, True, how(i, j)))

    def total() -> float:
        """페이지 전체의 벌점: 글마다의 벌점 + 뒤집힌 순서 + 서로 겹친 넓이."""
        t = sum(p.cost if p.at else 50.0 for p in pieces)
        for ks in groups:                               # 한 덩어리의 말들은 크기가 같아야 한다
            ms = [pieces[k].size / pieces[k].glyph for k in ks if pieces[k].at]
            t += UNEVEN * (max(ms) - min(ms)) if ms else 0.0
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

    def source(p: Piece) -> tuple:
        """원문에서 한 덩어리였던 글. 말하는 사람마다 영역이 나뉘었어도 원래 상자(split_from)가 같으면 한 덩어리다
        (Kouhai Police 014쪽: 같은 40px 원문 셋이 48·49·32px 로 나왔다)."""
        r = p.region
        return ("split", r.split_from) if r.split_from is not None else ("one", id(r))

    groups = [ks for key in dict.fromkeys(source(p) for p in pieces)
              if len(ks := [k for k in range(n) if source(pieces[k]) == key]) > 1
              # 크게 외친 말이 섞였으면 원문 크기부터 다르다
              and max(pieces[k].glyph for k in ks) <= 1.25 * min(pieces[k].glyph for k in ks)
              or len({id(pieces[k].region) for k in ks}) == 1 and len(ks) > 1]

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
    # 먼저 놓은 말이 자리를 다 쓰면 나머지만 작아지거나 옆으로 밀린다(118쪽). 그런 상자는 말들을 함께 줄여서도 풀어 본다
    for ks in groups:
        got = [done[1][k] for k in ks]
        ms = [g[0] / (grow * pieces[k].glyph) for k, g in zip(ks, got) if g[2]]
        mixed = any(
            a[2] and b[2] and _order_bad(b[2][0], b[2][1], b[2][2] - b[2][0], b[2][3] - b[2][1], a[2], True, how(i, j))
            for a, b, i, j in zip(got, got[1:], ks, ks[1:]))
        if ms and not mixed and min(ms) >= 0.9 and max(ms) - min(ms) <= 0.1:
            continue
        # 크기를 맞추려고 가장 작던 말까지 더 줄이지는 않는다(016쪽). 순서를 바로잡을 때만 허락한다
        least = 0.0 if mixed or not ms else min(ms) - 0.01
        kept = 1.0
        for m in SHRINK[1:]:
            for k in ks:
                limit[k] = m
            for reserve in (False, True):
                d = solve(list(range(n)), reserve)
                small = min((d[1][k][0] / (grow * pieces[k].glyph) for k in ks if d[1][k][2]), default=0.0)
                if d[0] < done[0] and small >= least:
                    done, kept = d, m
        for k in ks:
            limit[k] = kept
    for p, d in zip(pieces, done[1]):
        p.size, p.lines, p.at, p.cost = d
    # 말이 많아 자리가 모자라면 뒷말이 앞말 위로 올라가 거꾸로 읽힌다(Takeda SS 2편 010쪽: 일곱 말 중 셋째가 맨 위로).
    # 그런 상자는 옮기지 않고 원문 상자 안에 차례대로 쌓게 두고(pillow_renderer), 나머지만 그 자리를 비켜 다시 놓는다
    upside = {id(pieces[a].region) for ks in groups for n, a in enumerate(ks) for b in ks[n + 1:]
              if pieces[a].region is pieces[b].region and _above(pieces[b].at, pieces[a].at)}
    if upside:
        rest = [r for r in regions if id(r) not in upside]
        return place(clean, original, page, rest, font, fallback, grow, faces) if rest else []
    for ks in groups:
        _even([pieces[k] for k in ks])
    lost = {id(p.region) for p in pieces if not p.at}
    return [p for p in pieces if id(p.region) not in lost]
