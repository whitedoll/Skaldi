"""손글씨 식자를 로컬 비전 모델(Ollama)로 빠르게 한다(review.letter_backend: local).

모델은 글자마다 놓을 자리(x, y, 크기, 기울기)만 숫자로 내고, 글자와 SVG 는 코드가 만든다. SVG 전체를 쓰게 하면 느리고
(qwen3.8 27B: 쪽당 72초 → 16초), 글자까지 쓰게 하면 '간다' 를 '가ンだ' 로 틀렸다(bench_lettering_speed.py).
기본 모델은 번역과 같은 gemma4 26B 다(쪽당 8초). 획 굵기·줄 방향·글자 기울기는 모델이 자주 틀려 원문 픽셀로 재서 맞춘다
(source_look). 크고 화려한 글씨는 Claude 가 나아서 파이프라인이 따로 보낸다."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from . import lettering as LT
from .config import Config
from .page import Page, Region

STAGE = "로컬 식자"
GROUP = 6                       # 한 번에 보낼 영역 수. 더 많으면 letter_local_ctx 를 넘는다
# 글자 묶음: ?! !! ... 는 한 자리에 나란히 쓴다(따로 쌓으면 자리를 다 차지해 다른 글자가 작아진다)
_UNIT = re.compile(r"[?!？！]{2,}|[.·…]{2,}|\S")

_RULES = """답 형식: 글자도 SVG 도 쓰지 않는다. 글자마다 놓을 자리만 JSON 숫자로 답하면 프로그램이 그린다.
- 영역마다 "r번호": {{"bold": 원문 획이 굵으면 true, "outline": 원문 글자에 테두리가 있으면 "#ffffff" 없으면 "", "pos": [[x, y, 크기, 기울기], ...]}}.
- pos 는 아래 글자 목록과 같은 차례·같은 개수다. x 는 글자 가운데, y 는 기준선(원래 크기 좌표), 크기는 px, 기울기는 -25~25.
- 세로로 긴 자리는 위에서 아래로 쌓는다. 글자는 box 를 꽉 채우되 밖으로 나가지 않는다.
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


def units(text: str) -> list[str]:
    return _UNIT.findall(re.sub(r"[,，、]", " ", text)) or _UNIT.findall(text)    # 쉼표는 쌓아 쓰면 글자 사이에 낀다


def _width(u: str) -> float:
    """글자 크기 대비 묶음의 폭(어림)."""
    return 0.84 if len(u) == 1 else 0.35 * len(u)


def fit_box(pos: list[list[float]], us: list[str], box: list[int]) -> list[list[float]]:
    """글자 묶음을 통째로 늘리거나 줄이고 옮겨 원문 자리(box) 가운데를 채운다(배치·상대 크기는 그대로)."""
    xs = [v for (x, _, s, _), u in zip(pos, us) for v in (x - s * _width(u) / 2, x + s * _width(u) / 2)]
    ys = [v for _, y, s, _ in pos for v in (y - s * 0.75, y + s * 0.15)]
    k = min((box[2] - box[0]) / max(1, max(xs) - min(xs)), (box[3] - box[1]) / max(1, max(ys) - min(ys)))
    k = max(0.1, min(10.0, k))
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    bx, by = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return [[bx + (x - cx) * k, by + (y - cy) * k, s * k, r] for x, y, s, r in pos]


def _extent(u: str) -> tuple[float, float]:
    """글자 크기 대비 기준선 위·아래로 잉크가 차는 높이(어림)."""
    if u in LT.HEARTS:
        return 0.75, 0.05
    if all(c in ".·…" for c in u):
        return 0.28, 0.05
    if u in "~～-ー":
        return 0.45, -0.1
    return 0.7, 0.27


def stack(pos: list[list[float]], us: list[str], box: list[int]) -> list[list[float]] | None:
    """세로로 쌓은 글자들의 틈을 좁히고 그만큼 키워 자리를 채운다(차례·상대 크기·기울기·좌우 흔들림은 모델 것).
    모델은 글자를 작게, 틈을 넓게 놓는 버릇이 있다. 세로로 쌓은 배치가 아니면 None."""
    bw, bh = box[2] - box[0], box[3] - box[1]
    if len(us) < 2 or bh < 1.3 * bw or any(b[1] - a[1] <= 0.3 * min(a[2], b[2]) for a, b in zip(pos, pos[1:])):
        return None
    med = sorted(p[2] for p in pos)[len(pos) // 2]
    size = [max(0.6 * med, min(1.8 * med, p[2])) for p in pos]
    gap = 0.06 * med
    need = sum(s * sum(_extent(u)) for s, u in zip(size, us)) + gap * (len(us) - 1)
    k = min(bh / need, 1.1 * bw / max(s * _width(u) for s, u in zip(size, us)))
    size = [s * k for s in size]
    space = (bh - sum(s * sum(_extent(u)) for s, u in zip(size, us))) / (len(us) - 1)
    space = min(space, 0.5 * med * k)                     # 글자가 적으면 끝까지 벌리지 않고 가운데로 모은다
    total = sum(s * sum(_extent(u)) for s, u in zip(size, us)) + space * (len(us) - 1)
    cx = (min(p[0] for p in pos) + max(p[0] for p in pos)) / 2
    y, out = (box[1] + box[3] - total) / 2, []
    for (x, _, _, r), s, u in zip(pos, size, us):
        up, down = _extent(u)
        room = max(0.0, (bw - s * _width(u)) / 2)
        out.append([(box[0] + box[2]) / 2 + max(-room, min(room, x - cx)), y + up * s, s, r])
        y += (up + down) * s + space
    return out


BRUSH_W, BRUSH_INK = 0.06, 0.10          # 붓글꼴(Nanum Brush Script)의 획 두께와 글자 하나의 잉크 넓이(글자 크기 1 기준, 잰 값)
MAX_BOLD, MAX_LEAN = 0.06, 0.25          # 덧댈 획의 상한(더 두꺼우면 ㅇ 안이 메워진다), 글줄 기울기(가로/세로)의 상한
UPRIGHT = (-8.0, 6.0)                    # 곧게 선 글자의 (가로획, 세로획) 각도(도). 인쇄체 あ 를 잰 값이라 여기를 0 으로 본다
MAX_RISE, MAX_SLANT = (-20.0, 10.0), (-12.0, 15.0)      # 가로획을 기울이는 범위(- 가 오른쪽 위로), 세로획을 눕히는 범위(+ 가 '/')
_KANA = re.compile(r"[^\W\d_]|[♡♥❤]")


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


def source_look(arr: np.ndarray, r: Region, layout: list[dict] | None) -> tuple[float, float, float, float] | None:
    """원문 글씨를 픽셀로 잰 (잉크 넓이 px², 글줄 기울기 dx/dy, 가로획·세로획을 기울일 각도). 어두운 글씨가 없으면 None.
    모델은 굵은 붓글씨를 가늘다고 하거나, 곧은 글을 비스듬히 늘어놓거나, 글자마다 반대로 기울이는 일이 잦다."""
    x1, y1, x2, y2 = r.box
    crop = arr[y1:y2, x1:x2, :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    ink = (LT.erase_mask(arr, [r], layout)[y1:y2, x1:x2] > 0) & (crop < 90)
    if ink.mean() < 0.01:
        return None
    lean = _line_lean(ink, len(_KANA.findall(r.text_ja)))
    rise, slant = (max(lo, min(hi, a - base)) for a, base, (lo, hi) in zip(_stroke_tilt(ink), UPRIGHT, (MAX_RISE, MAX_SLANT)))
    return float(ink.sum()), max(-MAX_LEAN, min(MAX_LEAN, lean)), rise, slant


def straighten(pos: list[list[float]], box: list[int], lean: float) -> list[list[float]]:
    """세로 글줄의 기울기를 원문의 것(lean)으로 바꾼다. 글자마다의 좌우 흔들림은 남긴다."""
    ys = [p[1] for p in pos]
    if len(pos) < 2 or box[3] - box[1] < box[2] - box[0] or any(b <= a for a, b in zip(ys, ys[1:])):
        return pos
    now, _ = np.polyfit(ys, [p[0] for p in pos], 1)
    mid = sum(ys) / len(ys)
    return [[x + (lean - float(now)) * (y - mid), y, s, r] for x, y, s, r in pos]


def _turn(u: str, x: float, y: float, r: float, look: tuple | None) -> str:
    """글자를 기울이는 transform. 통째로 돌리면 치켜 올라간 글씨의 세로획이 원문과 반대로 눕기 때문에
    가로획과 세로획을 따로 기울인다. 하트는 찌그러지지 않게 돌리기만 한다."""
    if look is None or u in LT.HEARTS:
        r += (look[2] + look[3]) / 2 if look else 0.0
        return f"rotate({r:.0f} {x:.1f} {y:.1f})"
    a, b = np.tan(np.radians([look[2] + r, look[3] + r]))
    return f"translate({x:.1f} {y:.1f}) matrix(1 {a:.3f} {-b:.3f} 1 0 0) translate({-x:.1f} {-y:.1f})"


def untangle(pos: list[list[float]], us: list[str], box: list[int]) -> list[list[float]]:
    """세로로 긴 자리에서 글자끼리 겹쳐 놓은 답은 차례대로 곧게 쌓는다(크기·기울기는 남긴다). gemma4 가 가끔
    둘째 글자를 첫 글자 위에, 하트를 글자 옆에 겹쳐 놓는다. 겹치지 않은 배치는 그대로 둔다."""
    if len(pos) < 2 or box[3] - box[1] < 1.3 * (box[2] - box[0]):
        return pos
    hit = any(abs(a[0] - b[0]) < 0.4 * (a[2] * _width(u) + b[2] * _width(v)) and abs(a[1] - b[1]) < 0.6 * min(a[2], b[2])
              for i, (a, u) in enumerate(zip(pos, us)) for b, v in zip(pos[i + 1:], us[i + 1:]) if u.isalnum() or v.isalnum())
    if not hit:
        return pos
    mid, y, out = sum(p[0] for p in pos) / len(pos), pos[0][1], []
    for _, _, s, r in pos:
        out.append([mid, y, s, r])
        y += s
    return out


def top_down(pos: list[list[float]]) -> list[list[float]]:
    """세로로 쌓으면서 첫 글자를 맨 아래에 둔 답은 자리를 위아래로 뒤집는다('간다아' 가 '아다간' 으로 그려졌다).
    크기·기울기는 글자를 따라간다. 옆으로 흐르며 올라가는 가로 글(dx 가 dy 이상)은 그대로 둔다."""
    if len(pos) < 2 or not all(b[1] < a[1] and abs(b[0] - a[0]) < a[1] - b[1] for a, b in zip(pos, pos[1:])):
        return pos
    return [[x, y, s, r] for (x, y, _, _), (_, _, s, r) in zip(reversed(pos), pos)]


def region_svg(d: dict[str, Any], us: list[str], ans: dict[str, Any], outline: str,
               look: tuple[float, float, float, float] | None = None) -> str:
    """영역 하나의 <text> 들. 테두리는 모든 글자 채움 아래에 먼저 깐다. look(source_look)이 있으면 굵기·줄 방향·글자 기울기를 원문에 맞춘다."""
    plain = d["style"] == "plain"
    pos = [[float(x), float(y), max(8.0, float(s)), 0.0 if plain else max(-25.0, min(25.0, float(r)))]
           for x, y, s, r in ans["pos"]]
    pos = straighten(untangle(top_down(pos), us, d["box"]), d["box"], look[1] if look else 0.0)
    pos = stack(pos, us, d["box"]) or fit_box(pos, us, d["box"])
    if look and not plain:                                # 글자마다의 흔들림은 조금만 남긴다(방향이 뒤집히지 않게)
        mean = sum(p[3] for p in pos) / len(pos)
        pos = [[x, y, s, max(-4.0, min(4.0, 0.3 * (r - mean)))] for x, y, s, r in pos]
    heavy = MAX_BOLD if ans["bold"] or d["style"] == "bold" else MAX_BOLD / 2      # 원문을 잴 수 없을 때
    if look and d["style"] != "bold":                     # 그린 글씨의 잉크 넓이가 원문과 같아지는 만큼 획을 덧댄다
        heavy = max(0.0, min(MAX_BOLD, BRUSH_W * (look[0] / max(1.0, BRUSH_INK * sum(p[2] ** 2 for p in pos)) - 1)))
    fill = d["fill"] or "#000000"
    under, over = [], []
    for u, (x, y, s, r) in zip(us, pos):
        font = LT.HEART_FONT if u in LT.HEARTS else "NanumSquareRound" if plain else "Nanum Brush Script"
        a = (f'x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{s:.1f}" text-anchor="middle" '
             f'stroke-linejoin="round" transform="{_turn(u, x, y, r, None if plain else look)}"')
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
           layout: list[dict] | None = None) -> tuple[str | None, list[dict[str, Any]], str]:
    """lettering.design 의 로컬 판. layout 은 원문 글씨를 재는 데 쓴다. (SVG 또는 None, 호출별 토큰, 오류)."""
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
    arr = np.asarray(original)
    by_id = {r.id: r for r in rs}
    usages: list[dict[str, Any]] = []
    for n in range(0, len(rs), GROUP):
        part = rs[n:n + GROUP]
        listing = LT.listing(part)
        us = {r.id: units(r.text_ko) for r in part}
        props = {f"r{i}": {"type": "object", "required": ["bold", "outline", "pos"], "properties": {
            "bold": {"type": "boolean"}, "outline": {"type": "string", "enum": ["", "#ffffff"]},
            "pos": {"type": "array", "minItems": len(c), "maxItems": len(c), "items": {
                "type": "array", "minItems": 4, "maxItems": 4, "items": {"type": "integer"}}}}} for i, c in us.items()}
        rules = _RULES.format(chars="\n".join(f"r{i} ({len(c)}개): {' '.join(c)}" for i, c in us.items()))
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
                parts.append(region_svg(d, c, ans, line, source_look(arr, by_id[d["id"]], layout)))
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

    return [r for r in page.regions
            if r.category in ("sfx", "filler") and (not r.render or r.lettering) and not r.needs_review
            and r.notes != "수동 지정" and re.search(r"\w", r.text_ja) and re.search(r"\w", r.text_ko)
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
    model = cfg.llm.gemini_model if cfg.llm.backend == "gemini" else cfg.llm.translate_model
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
    from .erase import measure_text_style
    from .review import _extra_colors

    arr, n = np.asarray(original.convert("RGB")), 0
    for r in _drawable(page):
        in_bubble = r.kind == "bubble_text" and cfg.review.letter_bubble_sounds
        if not (cfg.review.letter_sounds or in_bubble) and r.sound is not False:
            r.render, r.erase, r.lettering, r.color_fix, r.outline_fix = False, "none", None, None, None
            continue
        n += 1
        r.style = "hand"                      # 예전 실행의 획 굵기 점검이 인쇄체로 되돌려 놓은 것도 손글씨로
        if r.lettering:
            continue
        look = r.model_copy(deep=True)
        try:
            measure_text_style(arr, look, cfg.render.bold_stroke_ratio)
        except Exception:  # noqa: BLE001  색을 못 재면 검은 글자로 그린다
            pass
        r.color_fix, r.outline_fix = _extra_colors(arr, r.box, look.text_rgb, look.outline_rgb)
        r.render, r.erase, r.lettering = True, "none", "svg"
    return n


def needs_claude(cfg: Config, rs: list[Region], width: int, height: int) -> bool:
    """크고 화려한 글씨가 있는 장인가(영역 하나가 페이지의 letter_claude_area 이상)."""
    t = cfg.review.letter_claude_area
    return t > 0 and any(r.w() * r.h() >= t * width * height for r in rs if not LT.is_plain(r))
