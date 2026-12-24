"""손글씨 식자를 로컬 비전 모델(Ollama)로 빠르게 한다(review.letter_backend: local).

모델은 글자마다 놓을 자리(x, y, 크기, 기울기)만 숫자로 내고, 글자와 SVG 는 코드가 만든다. SVG 전체를 쓰게 하면 느리고
(qwen3.8 27B: 쪽당 72초 → 16초), 글자까지 쓰게 하면 '간다' 를 '가ンだ' 로 틀렸다(bench_lettering_speed.py).
모델은 12GB 카드에 거의 다 올라가는 Q2 판을 쓴다. 크고 화려한 글씨는 Claude 가 나아서 파이프라인이 따로 보낸다."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import lettering as LT
from .config import Config
from .page import Region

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


def region_svg(d: dict[str, Any], us: list[str], ans: dict[str, Any], outline: str) -> str:
    """영역 하나의 <text> 들. 테두리는 모든 글자 채움 아래에 먼저 깐다."""
    plain = d["style"] == "plain"
    pos = [[float(x), float(y), max(8.0, float(s)), 0.0 if plain else max(-25.0, min(25.0, float(r)))]
           for x, y, s, r in ans["pos"]]
    fill = d["fill"] or "#000000"
    under, over = [], []
    for u, (x, y, s, r) in zip(us, stack(pos, us, d["box"]) or fit_box(pos, us, d["box"])):
        font = LT.HEART_FONT if u in LT.HEARTS else "NanumSquareRound" if plain else "Nanum Brush Script"
        a = (f'x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{s:.1f}" text-anchor="middle" '
             f'stroke-linejoin="round" transform="rotate({r:.0f} {x:.1f} {y:.1f})"')
        bold = 0.0 if plain or not (ans["bold"] or d["style"] == "bold") else s * 0.06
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


def design(cfg: Config, src: Path, original: Image.Image, rs: list[Region], log=print) -> tuple[str | None, list[dict[str, Any]], str]:
    """lettering.design 의 로컬 판. (SVG 또는 None, 호출별 토큰, 오류)."""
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
                parts.append(region_svg(d, c, ans, line))
        except (KeyError, TypeError, ValueError) as e:
            return None, usages, f"답 형식이 다름: {e!r}"
    svg, moved = LT.fix_hearts(LT._merge(None, "".join(parts), w, h), files, [r.box for r in rs])
    if moved:
        log(f"  붙거나 겹친 하트 {moved}개를 띄웠습니다")
    return svg, usages, ""


def needs_claude(cfg: Config, rs: list[Region], width: int, height: int) -> bool:
    """크고 화려한 글씨가 있는 장인가(영역 하나가 페이지의 letter_claude_area 이상)."""
    t = cfg.review.letter_claude_area
    return t > 0 and any(r.w() * r.h() >= t * width * height for r in rs if not LT.is_plain(r))
