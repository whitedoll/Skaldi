"""손글씨 식자를 로컬 비전 모델(Ollama)로 빠르게 한다(review.letter_backend: local).

모델은 글자마다 크기와 기울기만 숫자로 내고, 줄 나누기·자리·SVG 는 코드가 만든다(fill_box). SVG 전체를 쓰게 하면 느리고
(qwen3.8 27B: 쪽당 72초 → 16초), 글자까지 쓰게 하면 '간다' 를 '가ンだ' 로 틀렸다(bench_lettering_speed.py).
기본 모델은 번역과 같은 gemma4 26B 다(쪽당 8초). 획 굵기·줄 방향·글자 기울기는 모델이 자주 틀려 원문 픽셀로 재서 맞춘다
(source_look). 크고 화려한 글씨는 Claude 가 나아서 파이프라인이 따로 보낸다."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from . import lettering as LT
from .config import Config
from .page import Page, Region
from .textfit import has_glyph

STAGE = "로컬 식자"
GROUP = 6                       # 한 번에 보낼 영역 수. 더 많으면 letter_local_ctx 를 넘는다
# 글자 묶음: ?! !! ... 는 한 자리에 나란히 쓴다(따로 쌓으면 자리를 다 차지해 다른 글자가 작아진다)
_UNIT = re.compile(r"[?!？！]{2,}|[.·…]{2,}|\S")

_RULES = """답 형식: 글자도 SVG 도 쓰지 않는다. 글자마다 크기와 기울기만 JSON 숫자로 답하면 프로그램이 그린다.
- 영역마다 "r번호": {{"bold": 원문 획이 굵으면 true, "outline": 원문 글자에 테두리가 있으면 "#ffffff" 없으면 "", "pos": [[크기, 기울기], ...]}}.
- pos 는 아래 글자 목록과 같은 차례·같은 개수다. 크기는 px(글자끼리의 비율만 쓴다), 기울기는 -25~25.
- 자리와 줄 나누기는 프로그램이 정해 box 를 채운다.
글자 목록:
{chars}"""


def ready(cfg: Config) -> str:
    """로컬 모델을 쓸 수 있으면 빈 문자열, 아니면 이유."""
    import ollama

    want = cfg.review.letter_local_model
    try:
        names = {m.model for m in ollama.Client(host=cfg.llm.ollama_host, timeout=10).list().models}
    except Exception as e:  # noqa: BLE001
        return f"Ollama 에 연결할 수 없음: {e}"[:200]
    return "" if want in names or f"{want}:latest" in names else f"모델이 없음: ollama pull {want}"


def unload(cfg: Config) -> None:
    """그리기 단계(LaMa)가 GPU 를 쓰도록 모델을 내린다."""
    import ollama

    try:
        ollama.Client(host=cfg.llm.ollama_host, timeout=30).generate(model=cfg.review.letter_local_model, keep_alive=0)
    except Exception:  # noqa: BLE001
        pass


def _split(text: str) -> list[tuple[str, bool]]:
    """(글자 묶음, 낱말의 첫 묶음인가)들. 하트 뒤도 새 낱말로 본다. 쉼표는 쌓아 쓰면 글자 사이에 끼므로 뺀다."""
    for t in (re.sub(r"[,，、]", " ", text), text):
        ms = list(_UNIT.finditer(t))
        if ms:
            return [(m.group(), i == 0 or m.start() > ms[i - 1].end() or ms[i - 1].group() in LT.HEARTS) for i, m in enumerate(ms)]
    return []


@lru_cache(maxsize=4096)
def _ink(path: str, u: str) -> tuple[float, float, float, float]:
    """글자 크기 1 일 때 잉크가 차는 범위(왼쪽, 위, 오른쪽, 아래). 원점은 글자 가운데의 기준선이다(text-anchor middle)."""
    from PIL import ImageFont

    x1, y1, x2, y2 = ImageFont.truetype(path, 200).getbbox(u, anchor="ms")
    return (x1 / 200, y1 / 200, x2 / 200, y2 / 200) if x2 > x1 and y2 > y1 else (-0.25, -0.5, 0.25, 0.0)


SIZE_RANGE = (0.8, 1.35)                 # 글자끼리의 크기 차이(가운데 값 대비). 더 작아지면 늘어지는 끝 글자를 못 읽는다
GAP_X, GAP_Y = 0.08, 0.10                # 글자 사이·줄 사이 틈(글자 크기 대비)
MAX_TALL = 1.3                           # 폭이 먼저 차서 높이가 남을 때 글자를 위아래로 늘이는 상한
LONE = 0.8                               # 한 글자뿐이면 자리의 이만큼만 채운다(꽉 채우면 말풍선 모서리를 넘는다)
WORD_BREAK = 0.75                        # 낱말 가운데서 줄을 바꿀 때마다 곱하는 점수


HEART_SIZE = 0.55                        # 원문 하트를 못 쟀을 때 하트의 글꼴 크기(글자 대비). 표본에서 원문 크기에 가장 가까웠다
HEART_RANGE = (0.3, 1.2)                 # 원문 하트에 맞출 때 하트의 글꼴 크기 범위(글자 대비)


@lru_cache(maxsize=2)
def _heart_shape(path: str) -> np.ndarray:
    """견줄 하트 모양(48x48, 0/1)."""
    from PIL import ImageDraw, ImageFont

    font = ImageFont.truetype(path, 200)
    x1, y1, x2, y2 = font.getbbox("♥")
    im = Image.new("L", (x2 - x1, y2 - y1))
    ImageDraw.Draw(im).text((-x1, -y1), "♥", 255, font=font)
    return cv2.resize((np.asarray(im) > 128).astype(np.uint8), (48, 48), interpolation=cv2.INTER_NEAREST)


def source_heart(arr: np.ndarray, box: list[int], path: str) -> float | None:
    """원문 하트의 크기(긴 변 px, 여럿이면 가운데 값). 하트 모양이 또렷한 것만 재고, 붓으로 흘려 쓴 것(✓ 모양)은 None."""
    x1, y1, x2, y2 = box
    lum = arr[y1:y2, x1:x2, :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    n, lab, st, _ = cv2.connectedComponentsWithStats((lum < 150).astype(np.uint8), connectivity=8)
    shape, sizes = _heart_shape(path), []
    for i in range(1, n):
        x, y, w, h = (int(v) for v in st[i, :4])
        if min(w, h) < 9 or not 0.7 < w / h < 1.6:
            continue
        part = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        cnts, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        solid = cv2.resize(cv2.drawContours(np.zeros_like(part), cnts, -1, 1, -1), (48, 48), interpolation=cv2.INTER_NEAREST)
        if (solid & shape).sum() > 0.8 * (solid | shape).sum():
            sizes.append(max(w, h))
    return float(np.median(sizes)) if sizes else None


def _rows(widths: list[float], starts: list[bool], n: int) -> list[tuple[int, int]]:
    """글자들을 차례대로 n 줄로 나눈다. 가장 긴 줄이 짧아지게 하되 낱말 가운데서 바꾸는 것은 피한다."""
    m = len(widths)
    best: list[dict[int, tuple[float, float, int]]] = [{0: (0.0, 0.0, 0)}]     # 줄 수마다 끝 글자 → (긴 줄, 줄 폭 제곱의 합, 앞 줄의 끝)
    for k in range(1, n + 1):
        cur: dict[int, tuple[float, float, int]] = {}
        for end in range(k, m - (n - k) + 1):
            for a, (longest, total, _) in best[-1].items():
                if a >= end:
                    continue
                wide = sum(widths[a:end]) * (1.0 if starts[a] else 1 / WORD_BREAK)
                cand = (max(longest, wide), total + wide * wide, a)
                if end not in cur or cand < cur[end]:
                    cur[end] = cand
        best.append(cur)
    out, end = [], m
    for k in range(n, 0, -1):
        a = best[k][end][2]
        out.append((a, end))
        end = a
    return out[::-1]


def _span(ink: np.ndarray | None, top: float, bottom: float, width: int) -> tuple[float, float]:
    """원문 잉크가 그 높이(0~1)에서 차지한 폭(왼쪽, 오른쪽). 자리 폭의 0.7 배보다 좁게는 보지 않는다."""
    if ink is None:
        return 0.0, float(width)
    h = ink.shape[0]
    xs = np.nonzero(ink[int(top * h):max(int(top * h) + 1, int(bottom * h))])[1]
    if len(xs) < 20:
        return 0.0, float(width)
    a, b = (float(v) for v in np.percentile(xs, [1, 99]))
    half = max(b - a, 0.7 * width) / 2
    mid = max(half, min(width - half, (a + b) / 2))
    return mid - half, mid + half


def fill_box(size: list[float], us: list[str], starts: list[bool], inks: list[tuple[float, float, float, float]],
         box: list[int], lean: float, ink: np.ndarray | None = None, heart: float | None = None) -> tuple[list[tuple[float, float, float]], float]:
    """글자들을 가로 줄로 나눠 원문 자리를 채우는 (x, 기준선 y, 크기)들과 위아래로 늘일 배율. 줄 수는 글자가 가장 커지는 것을 고른다.

    좁고 긴 자리에서는 한 줄에 한 글자가 되어 세로로 쌓은 모양이 되고, 넓은 자리에서는 두세 글자씩 놓인다. 예전에는 글자 수와
    상관없이 한 열로만 쌓아, 원문이 두세 열이던 말풍선이 거의 비었다(Hanamaru 5·12·25쪽: 글자 크기가 원문의 절반 이하).
    잉크가 차는 범위는 글꼴에서 잰다(붓글씨는 글자 크기의 절반만 찬다). lean 은 글줄 기울기(dx/dy)다.
    ink(원문 잉크, box 크기)가 있으면 두 글자 이상인 줄은 그 높이에서 원문이 차지한 폭 안에 놓는다(기운 말풍선의 모서리).
    heart(원문 하트 크기 px)가 있으면 하트는 그 크기로 그리고 글자만 남은 자리를 채운다. 글자와 함께 키우면 あッ♥ 를 앗♥ 으로
    옮길 때처럼 글자 수가 줄수록 하트가 커졌다(135곳 가운데 값 1.4~1.6배)."""
    hearts = [j for j, u in enumerate(us) if u in LT.HEARTS]
    if len(hearts) == len(us):
        hearts = []
    says = [s for j, s in enumerate(size) if j not in hearts]
    med = sorted(says)[len(says) // 2]
    size = [HEART_SIZE if j in hearts else max(SIZE_RANGE[0], min(SIZE_RANGE[1], s / med)) for j, s in enumerate(size)]
    out, tall = _fill(size, us, starts, inks, box, lean, ink)
    for _ in range(4 if heart and hearts else 0):         # 하트를 줄이면 글자가 커지므로 몇 번 되풀이해 맞춘다
        for j in hearts:
            unit = out[j][2] / size[j] * max(inks[j][2] - inks[j][0], inks[j][3] - inks[j][1])
            size[j] = max(HEART_RANGE[0], min(HEART_RANGE[1], heart / unit))
        out, tall = _fill(size, us, starts, inks, box, lean, ink)
    return out, tall


def _fill(size: list[float], us: list[str], starts: list[bool], inks: list[tuple[float, float, float, float]],
          box: list[int], lean: float, ink: np.ndarray | None) -> tuple[list[tuple[float, float, float]], float]:
    """정해진 크기 비율로 줄을 나눠 자리를 채운다(fill_box)."""
    bw, bh, n = max(1, box[2] - box[0]), max(1, box[3] - box[1]), len(us)
    wide = [s * (i[2] - i[0] + MAX_BOLD) + GAP_X for s, i in zip(size, inks)]
    says = [u for u in us if u not in LT.HEARTS]
    tone = len(set(says)) <= max(1, len(says) // 2)                   # 같은 소리의 되풀이(오오오옷)는 어디서 끊어도 된다
    starts = [True] * n if tone else starts
    best = None
    for k in range(1, n + 1):
        rows = _rows(wide, starts, k)
        up = [max(-size[j] * inks[j][1] for j in range(a, b)) + MAX_BOLD / 2 for a, b in rows]
        down = [max(size[j] * inks[j][3] for j in range(a, b)) + MAX_BOLD / 2 for a, b in rows]
        need_h = sum(up) + sum(down) + GAP_Y * (k - 1)
        spans, top = [], 0.0
        for (a, b), u, d in zip(rows, up, down):
            spans.append(_span(ink, top / need_h, (top + u + d) / need_h, bw) if b - a > 1 else (0.0, float(bw)))
            top += u + d + GAP_Y
        scale = min(bh / need_h, *((r - l) / (sum(wide[a:b]) - GAP_X) for (a, b), (l, r) in zip(rows, spans)))
        scale *= LONE if n == 1 else 1.0
        bad = 0 if k == n else sum(not starts[a] for a, _ in rows)    # 한 글자씩 쌓은 것은 끊은 것으로 치지 않는다
        if best is None or scale * WORD_BREAK ** bad > best[0]:
            best = (scale * WORD_BREAK ** bad, scale, rows, up, down, need_h, spans)
    _, k, rows, up, down, need_h, spans = best
    tall = max(1.0, min(MAX_TALL, bh / k / need_h)) if n > 1 else 1.0
    up, down, need_h = [v * tall for v in up], [v * tall for v in down], need_h * tall
    space = min((bh / k - need_h) / max(1, len(rows) - 1), 0.25)      # 남는 높이는 줄 사이에 나누되 너무 벌리지 않는다
    y = (box[1] + box[3]) / 2 - k * (need_h + space * (len(rows) - 1)) / 2
    out = []
    for (a, b), u, d, (left, right) in zip(rows, up, down, spans):
        width = k * (sum(wide[a:b]) - GAP_X)
        room = max(0.0, (right - left - width) / 2)
        gap = min(room / (b - a), 0.25 * k)                           # 짧은 줄은 글자 사이를 조금 벌린다
        base = y + k * u
        flow = lean * (base - (box[1] + box[3]) / 2) if b - a == 1 else 0.0
        mid = box[0] + (left + right) / 2 + max(-room, min(room, flow))
        x = mid - (width + gap * (b - a - 1)) / 2
        for j in range(a, b):
            s = size[j] * k
            out.append((x - inks[j][0] * s + MAX_BOLD * s / 2, base, s))
            x += k * wide[j] + gap
        y += k * (u + d + GAP_Y + space)
    return out, tall


PLAIN_FONT = "NanumSquareRound"
MAX_BOLD, MAX_LEAN = 0.06, 0.25          # 덧댈 획의 상한(더 두꺼우면 ㅇ 안이 메워진다), 글줄 기울기(가로/세로)의 상한
UPRIGHT = (-8.0, 6.0)                    # 곧게 선 글자의 (가로획, 세로획) 각도(도). 인쇄체 あ 를 잰 값이라 여기를 0 으로 본다
MAX_RISE, MAX_SLANT = (-20.0, 10.0), (-12.0, 15.0)      # 가로획을 기울이는 범위(- 가 오른쪽 위로), 세로획을 눕히는 범위(+ 가 '/')
_KANA = re.compile(r"[^\W\d_]|[♡♥❤]")


@lru_cache(maxsize=4)
def _gauge(path: str) -> tuple[float, float]:
    """손글씨 글꼴의 (획 두께, 글자 하나의 잉크 넓이). 글자 크기 1 기준. 원문만큼 굵게 덧댈 획을 정하는 데 쓴다."""
    from PIL import ImageDraw, ImageFont

    font, area, wide = ImageFont.truetype(path, 200), [], []
    for ch in "가나다라마바사아자차카타파하안돼이봐여기오효응으후우버려어니을를했지":
        im = Image.new("L", (400, 400))
        ImageDraw.Draw(im).text((200, 280), ch, 255, font=font, anchor="ms")
        a = (np.asarray(im) > 128).astype(np.uint8)
        d = cv2.distanceTransform(a, cv2.DIST_L2, 5)
        ridge = d[(d >= cv2.dilate(d, np.ones((3, 3)))) & (d > 1)]
        if len(ridge):
            area.append(a.sum() / 200 ** 2)
            wide.append(2 * float(np.median(ridge)) / 200)
    return (float(np.mean(wide)), float(np.mean(area))) if area else (0.06, 0.10)


def _stroke_tilt(ink: np.ndarray) -> tuple[float, float]:
    """(가로획, 세로획)의 평균 각도(도, 시계 방향이 +). 가로획 - 는 오른쪽 위로 올라감, 세로획 + 는 '/' 로 누움."""
    w = ink.shape[1]
    g = cv2.GaussianBlur(ink.astype(np.float32), (0, 0), max(1.0, w / 60))
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    xx, yy, xy = (cv2.GaussianBlur(v, (0, 0), max(1.0, w / 30)) for v in (gx * gx, gy * gy, gx * gy))
    ang = np.degrees(0.5 * np.arctan2(2 * xy, xx - yy)) + 90          # 획 방향 = 밝기가 변하는 방향과 직각
    ang = (ang + 90) % 180 - 90
    even = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2) / (xx + yy + 1e-6)   # 방향이 뚜렷한 정도
    wt, flat = np.hypot(gx, gy) * even, np.abs(ang) < 45
    mean = lambda a, m, base: float((wt * m * a).sum() / (wt * m).sum()) if (wt * m).sum() > 0 else base   # noqa: E731
    return mean(ang, flat, UPRIGHT[0]), mean(np.where(ang > 0, ang - 90, ang + 90), ~flat, UPRIGHT[1])


def _line_lean(ink: np.ndarray, n: int) -> float:
    """글줄이 옆으로 흐르는 정도 dx/dy(+ 는 아래로 갈수록 오른쪽). 글자가 셋 이하이면 큰 획 하나에 끌려가므로
    (あッ: 치켜 올라간 획 때문에 반대로 나왔다) 아래쪽 글자가 위쪽보다 어느 쪽에 있는지와 평균한다."""
    ys, xs = np.nonzero(ink)
    top, h = ys.min(), np.ptp(ys) + 1
    if h < 6:
        return 0.0
    slope = float(np.polyfit(ys, xs, 1)[0])
    if n > 3:
        return slope
    low = ys >= top + 0.7 * h
    if low.sum() < 10 or (~low).sum() < 10:
        return slope
    mid = lambda v: float(np.percentile(v, [3, 97]).mean())   # noqa: E731
    return (slope + (mid(xs[low]) - mid(xs[~low])) / (0.5 * h)) / 2


def source_look(arr: np.ndarray, r: Region, layout: list[dict] | None) -> tuple[float, float, float, float, np.ndarray] | None:
    """원문 글씨를 픽셀로 잰 (잉크 넓이 px², 글줄 기울기 dx/dy, 가로획·세로획을 기울일 각도, 잉크 마스크). 어두운 글씨가 없으면 None.
    모델은 굵은 붓글씨를 가늘다고 하거나, 곧은 글을 비스듬히 늘어놓거나, 글자마다 반대로 기울이는 일이 잦다."""
    x1, y1, x2, y2 = r.box
    crop = arr[y1:y2, x1:x2, :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    light = r.color_fix is not None and min(r.color_fix) > 200 and r.outline_fix is not None and max(r.outline_fix) < 60
    ink = (LT.erase_mask(arr, [r], layout)[y1:y2, x1:x2] > 0) & (crop > 215 if light else crop < 90)
    if ink.mean() < 0.01:
        return None
    lean = _line_lean(ink, len(_KANA.findall(r.text_ja)))
    rise, slant = (max(lo, min(hi, a - base)) for a, base, (lo, hi) in zip(_stroke_tilt(ink), UPRIGHT, (MAX_RISE, MAX_SLANT)))
    return float(ink.sum()), max(-MAX_LEAN, min(MAX_LEAN, lean)), rise, slant, ink


def _turn(u: str, x: float, y: float, r: float, look: tuple | None, tall: float = 1.0) -> str:
    """글자를 기울이는 transform. 통째로 돌리면 치켜 올라간 글씨의 세로획이 원문과 반대로 눕기 때문에
    가로획과 세로획을 따로 기울인다. tall 은 위아래로 늘일 배율. 하트는 찌그러지지 않게 돌리기만 한다."""
    if look is None or u in LT.HEARTS:
        up = f" translate(0 {y * (1 - tall):.1f}) scale(1 {tall:.3f})" if tall > 1 and u not in LT.HEARTS else ""
        r += (look[2] + look[3]) / 2 if look else 0.0
        return f"rotate({r:.0f} {x:.1f} {y:.1f}){up}"
    a, b = np.tan(np.radians([look[2] + r, look[3] + r]))
    return f"translate({x:.1f} {y:.1f}) matrix(1 {a:.3f} {-b * tall:.3f} {tall:.3f} 0 0) translate({-x:.1f} {-y:.1f})"


def region_svg(d: dict[str, Any], us: list[tuple[str, bool]], fonts: dict[str, str], ans: dict[str, Any], outline: str,
               look: tuple[float, float, float, float, np.ndarray] | None = None, heart: float | None = None,
               hand: str = "Nanum Brush Script", least: float = 0.0) -> str:
    """영역 하나의 <text> 들. us 는 _split 의 결과, fonts 는 글꼴 이름 → 파일. hand 는 손글씨 글꼴 이름(그 글꼴에 없는 글자는 고딕),
    least 는 늘 덧댈 획(글자 크기 대비). 테두리는 모든 글자 채움 아래에 먼저 깐다. look(source_look)이 있으면 굵기·줄 방향·글자 기울기를 원문에 맞춘다."""
    plain = d["style"] == "plain"
    chars = [u for u, _ in us]
    names = [LT.HEART_FONT if u in LT.HEARTS else PLAIN_FONT if plain or not all(has_glyph(fonts[hand], c) for c in u) else hand for u in chars]
    tilt = [0.0 if plain else max(-25.0, min(25.0, float(r))) for _, r in ans["pos"]]
    lean = look[1] if look and d["box"][3] - d["box"][1] >= d["box"][2] - d["box"][0] else 0.0
    spots, tall = fill_box([1.0 if plain else max(8.0, float(s)) for s, _ in ans["pos"]], chars, [w for _, w in us],
                 [_ink(fonts[f], u) for f, u in zip(names, chars)], d["box"], lean, look[4] if look else None, heart)
    if look and not plain:                                # 글자마다의 흔들림은 조금만 남긴다(방향이 뒤집히지 않게)
        mean = sum(tilt) / len(tilt)
        tilt = [max(-4.0, min(4.0, 0.3 * (r - mean))) for r in tilt]
    pos = [(*spot, r) for spot, r in zip(spots, tilt)]
    heavy = MAX_BOLD if ans["bold"] or d["style"] == "bold" else MAX_BOLD / 2      # 원문을 잴 수 없을 때
    if look and d["style"] != "bold":                     # 그린 글씨의 잉크 넓이가 원문과 같아지는 만큼 획을 덧댄다
        stroke, full = _gauge(fonts[hand])
        heavy = stroke * (look[0] / max(1.0, full * tall * sum(p[2] ** 2 for p in pos)) - 1)
        heavy = max(MAX_BOLD / 2 if ans["bold"] else 0.0, min(MAX_BOLD, heavy))    # 굵은 원문은 글자를 키워도 가늘어지지 않게
    heavy = max(least, heavy)
    fill = d["fill"] or "#000000"
    under, over = [], []
    for u, font, (x, y, s, r) in zip(chars, names, pos):
        a = (f'x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{s:.1f}" text-anchor="middle" '
             f'stroke-linejoin="round" transform="{_turn(u, x, y, r, None if plain else look, 1.0 if plain else tall)}"')
        bold = 0.0 if plain else s * heavy
        if outline:
            under.append(f'<text {a} fill="{outline}" stroke="{outline}" stroke-width="{s * 0.18 + bold:.1f}">{LT._xml(u)}</text>')
        over.append(f'<text {a} fill="{fill}" stroke="{fill}" stroke-width="{bold:.1f}">{LT._xml(u)}</text>')
    return "".join(under + over)


def _white_outline(arr: np.ndarray, box: list[int]) -> bool:
    """세로 열 측정이 '검은 글자·흰 테두리' 라고 하는가(모델이 흰 테두리를 자주 못 본다)."""
    from .erase import columns_say_dark_on_white

    try:
        return columns_say_dark_on_white(arr, box) is True
    except Exception:  # noqa: BLE001
        return False


def design(cfg: Config, src: Path, original: Image.Image, rs: list[Region], log=print,
           layout: list[dict] | None = None, measured: bool = False) -> tuple[str | None, list[dict[str, Any]], str]:
    """lettering.design 의 로컬 판. layout 은 원문 글씨를 재는 데 쓴다. (SVG 또는 None, 호출별 토큰, 오류).
    measured 면 모델을 부르지 않는다. 굵기·줄 방향·기울기는 어차피 원문을 재서 맞추므로 글자마다의 크기 차이만 없어진다."""
    from .review import _call_ollama, usage_line

    w, h = original.size
    plain = [r for r in rs if LT.is_plain(r)]
    rs = [r for r in rs if not LT.is_plain(r)]
    parts = [LT.plain_svg(cfg, plain, w, h)] if plain else []
    local = cfg.model_copy(deep=True)
    rc = local.review
    rc.local_model, rc.local_ctx, rc.local_predict = rc.letter_local_model, rc.letter_local_ctx, 1500
    rc.local_keep_alive, rc.local_text_only = "5m", False
    files = LT._font_files(cfg)
    path, hand = LT.hand_font(cfg)
    least = 2 * cfg.render.font_bold.get("hand", 0.0)       # 손글씨 대사와 같은 만큼은 굵힌다(양쪽으로 불린다)
    fonts = {hand: path, LT.HEART_FONT: cfg.abs(Path("fonts/sfx/Jua-Regular.ttf")),
             PLAIN_FONT: cfg.abs(Path("fonts/NanumSquareRoundR.ttf"))}
    fonts = {k: str(v) for k, v in fonts.items()}
    arr = np.asarray(original)
    by_id = {r.id: r for r in rs}
    usages: list[dict[str, Any]] = []
    for n in range(0, len(rs), GROUP):
        part = rs[n:n + GROUP]
        listing = LT.listing(part)
        us = {r.id: _split(r.text_ko) for r in part}
        props = {f"r{i}": {"type": "object", "required": ["bold", "outline", "pos"], "properties": {
            "bold": {"type": "boolean"}, "outline": {"type": "string", "enum": ["", "#ffffff"]},
            "pos": {"type": "array", "minItems": len(c), "maxItems": len(c), "items": {
                "type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "integer"}}}}} for i, c in us.items()}
        if measured:
            usage, err = {}, ""
            data = {f"r{i}": {"bold": False, "outline": "", "pos": [[100, 0]] * len(c)} for i, c in us.items()}
        else:
            rules = _RULES.format(chars="\n".join(f"r{i} ({len(c)}개): {' '.join(u for u, _ in c)}" for i, c in us.items()))
            content = LT.request(cfg, original, None, part, files, rules=rules)
            data, usage, err = _call_ollama(local, content, {"type": "object", "required": list(props), "properties": props},
                                            timeout=rc.timeout, page=src.name, stage=STAGE)
        if usage:
            usages.append(usage)
            log(usage_line(usage, STAGE) if "input" in usage else STAGE)
        if err or not data:
            return None, usages, err or "답 없음"
        try:
            for d in listing:
                ans, c = data[f"r{d['id']}"], us[d["id"]]
                if len(ans["pos"]) != len(c):
                    return None, usages, f"글자 수가 다름 (id={d['id']})"
                line = d["outline"] or ans["outline"]
                if not line and (d["fill"] or "#000000") < "#404040" and _white_outline(arr, d["box"]):
                    line = "#ffffff"
                if line and (d["fill"] or "#000000") < "#404040" and (
                        LT.closed_inside(arr, by_id[d["id"]], layout) is not None or LT.closed_strokes(arr, by_id[d["id"]], layout)):
                    line = ""                   # 흰 말풍선 안에서는 보이지 않고 말풍선 테두리만 덮는다
                heart = source_heart(arr, d["box"], fonts[LT.HEART_FONT]) if any(u in LT.HEARTS for u, _ in c) else None
                parts.append(region_svg(d, c, fonts, ans, line, source_look(arr, by_id[d["id"]], layout), heart, hand, least))
        except (KeyError, TypeError, ValueError) as e:
            return None, usages, f"답 형식이 다름: {e!r}"
    svg, moved = LT.fix_hearts(LT._merge(None, "".join(parts), w, h), files, [r.box for r in rs])
    if moved:
        log(f"  붙거나 겹친 하트 {moved}개를 띄웠습니다")
    return svg, usages, ""


def alone(cfg: Config) -> bool:
    """검수가 손글씨로 그릴 글을 골라 주지 않는 실행인가(검수를 껐거나, 글자만 보내 효과음을 안 본다).
    이때는 번역 단계의 분류로 mark 가 고르고 로컬 모델만 그린다. Claude 는 부르지 않는다."""
    from .providers import sends_page

    rc = cfg.review
    return rc.extras and rc.letter_backend == "local" and not (rc.enabled and sends_page(cfg))


def _drawable(page: Page) -> list[Region]:
    """원본으로 남긴 효과음·신음 가운데 번역문이 있어 손글씨로 그릴 수 있는 것.
    판독이나 뜻이 미심쩍은 것(needs_review), 기호뿐인 것, 번역문에 일본어가 남은 것, 사람이 정한 것은 뺀다."""
    from .normalize import leftover_cjk
    from .sounds import KEPT_NOTE

    return [r for r in page.regions
            if r.category in ("sfx", "filler") and (not r.render or r.lettering) and not r.needs_review and not r.plate and not r.veil
            and r.notes not in ("수동 지정", KEPT_NOTE) and re.search(r"\w", r.text_ja) and re.search(r"\w", r.text_ko)
            and not leftover_cjk(r.text_ko)]


_SOUND_SYSTEM = (
    "일본 만화의 짧은 글자가 무엇인지 가린다. sound = 사물·몸의 움직임·접촉·상태를 나타낸 의성어·의태어"
    "(ドン, ズプ, もにゅ, ぐちゅ, ビクッ, ドキドキ, スッ, ちゅっ, ごくっ). voice = 그 밖의 모두: 사람이 입으로 하는 "
    "말·대답·외침·비명·신음(はい, いや, キャッ, イク, うわ, おっ), 뜻이 있는 낱말·설명(生足, セール, イベント). JSON 으로만 답하라."
)


def ask_sounds(cfg: Config, client, pages: list[Page]) -> None:
    """그릴 수 있는 효과음이 동작·사물 소리인지 입으로 내는 소리·낱말인지 번역 모델에 물어 r.sound 에 적는다.

    효과음 분류에는 신음·대답·낱말(おっ, はい, ノーブラ)이 섞여 있어 규칙만으로는 못 가른다. 정답을 아는 75개에서 71개를 맞혔다."""
    from .llm import TOKENS
    from .order import filler_allowed, is_vocal

    todo = []
    for r in (r for p in pages for r in _drawable(p) if r.sound is None):
        if r.category == "filler" or filler_allowed(r.text_ja) or is_vocal(r.text_ja):
            r.sound = False                               # 신음·웃음은 물을 것도 없다
        else:
            todo.append(r)
    model = cfg.llm.text_model
    for n in range(0, len(todo), 20):
        part = todo[n:n + 20]
        keys = [f"id{i}" for i in range(len(part))]
        schema = {"type": "object", "required": keys,
                  "properties": {k: {"type": "string", "enum": ["sound", "voice"]} for k in keys}}
        TOKENS.page = ""
        with TOKENS.scope(stage="효과음 가리기"):
            try:
                got = client.chat_json(model, "\n".join(f"[{i}] {r.text_ja}" for i, r in enumerate(part)), schema=schema,
                                       system=_SOUND_SYSTEM, num_ctx=8192, num_predict=30 + 15 * len(part))
            except Exception:  # noqa: BLE001  못 물었으면 원본을 둔다(mark)
                continue
        for k, r in zip(keys, part):
            if got.get(k) in ("sound", "voice"):
                r.sound = got[k] == "sound"


def mark(cfg: Config, page: Page, original: Image.Image) -> int:
    """그릴 수 있는 효과음·신음을 손글씨로 그리도록 표시하고 그 수를 돌려준다. letter_sounds 가 꺼져 있으면
    동작·사물 소리는 원본을 둔다(글자만 보고 옮기면 장면과 안 맞는다). 말풍선 안의 것은 letter_bubble_sounds 를 따른다.
    예전에 표시한 것도 다시 정한다."""
    from .erase import measure_text_style, tinted_by_mask, tinted_on_white
    from .inkplate import white_letters
    from .layout import bubble_for, bubble_masks
    from .review import _extra_colors

    arr, n = np.asarray(original.convert("RGB")), 0
    lum = np.asarray(original.convert("L"))
    bubbles = bubble_masks(page.layout, lum.shape)
    for r in _drawable(page):
        in_bubble = r.kind == "bubble_text" and cfg.review.letter_bubble_sounds
        if not (cfg.review.letter_sounds or in_bubble) and r.sound is not False:
            r.render, r.erase, r.lettering, r.color_fix, r.outline_fix = False, "none", None, None, None
            continue
        n += 1
        r.style = "hand"                      # 예전 실행의 획 굵기 점검이 인쇄체로 되돌려 놓은 것도 손글씨로
        seg = bubble_for(r.box, bubbles)
        # 흰 말풍선 안의 검은 글자는 글자 사이 흰 틈이 테두리에 싸여 흰 글씨처럼 잰다(Remu 67쪽 んぉっ)
        if (seg is None or np.median(lum[seg > 0]) < 128) and white_letters(lum, r.box, r.text_ja):   # 열로 재면 두꺼운 검은 테두리를 글자로 봐 검게 그렸다(Kuramari 2쪽)
            if r.lettering and r.color_fix != [255, 255, 255]:
                page.lettering = None         # 다른 색으로 그려 둔 것은 다시 그린다
            r.color_fix, r.outline_fix = [255, 255, 255], [0, 0, 0]
            r.render, r.erase, r.lettering = True, "none", "svg"
            continue
        if r.lettering:
            continue
        look = r.model_copy(deep=True)
        try:
            measure_text_style(arr, look, cfg.render.bold_stroke_ratio)
        except Exception:  # noqa: BLE001  색을 못 재면 검은 글자로 그린다
            pass
        # 흰색이라고 쟀으면 두꺼운 흰 외곽선을 글자로 본 것인지 열로 다시 잰다
        if look.text_rgb and min(look.text_rgb) > 200 and (tint := tinted_on_white(arr, r.box)):
            look.text_rgb, look.outline_rgb = tint
        r.color_fix, r.outline_fix = _extra_colors(arr, r.box, look.text_rgb, look.outline_rgb)
        # 그래도 흰색·검정이면 분할 모델이 글자로 본 픽셀에서 다시 잰다(정말 검은 글자면 바뀌지 않는다)
        if (not r.color_fix or max(r.color_fix) - min(r.color_fix) <= 40) and (
                tint := tinted_by_mask(arr, r.box, page.layout)):
            r.color_fix, r.outline_fix = tint
        r.render, r.erase, r.lettering = True, "none", "svg"
    return n


def needs_claude(cfg: Config, rs: list[Region], width: int, height: int) -> bool:
    """크고 화려한 글씨가 있는 장인가(영역 하나가 페이지의 letter_claude_area 이상)."""
    t = cfg.review.letter_claude_area
    return t > 0 and any(r.w() * r.h() >= t * width * height for r in rs if not LT.is_plain(r))
