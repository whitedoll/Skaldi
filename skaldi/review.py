"""Claude CLI(claude -p)로 한 장씩 번역·깔끔함을 검수한다.

원본과 번역해 그린 페이지를 이미지로 함께 실어 보내고(도구 없이 한 턴), 원문·번역 쌍을 주면
고친 번역(fixes)과 눈에 띄는 문제(issues)를 JSON 으로 받는다. 파일을 Read 도구로 열게 하면 턴이
5번 돌아 같은 페이지에 비용이 1.7배 들었다(test 011쪽 sonnet: Read $0.136 / 바로 싣기 $0.079).

판독(OCR)이 틀려 생긴 오역을 원본 이미지를 보고 바로잡는 것이 가장 쓸모 있다(test 011쪽: 股間을 服間으로,
机の를 初の로 읽어 생긴 오역 등 6곳). 덜 지운 자국·얼룩은 고칠 수 없어 경고로만 남긴다.

토큰·비용은 llm.TOKENS 에 'Claude 검수' 단계로 기록한다. total_cost_usd 는 API 정가 기준 값이라 구독으로
쓰면 실제로 빠져나가는 돈이 아니라 사용 한도를 가늠하는 값이다.

글자는 되도록 다 잡아 검수한다(review.extras). 그리는 영역뿐 아니라 원본으로 남긴 영역(효과음·판독 불일치),
분할 모델이 잡았지만 탐지기가 놓친 글자·효과음 덩어리(add_layout_candidates)까지 번호 붙인 상자 그림과 함께 보내
번역할 외침·신음·기합인지, 원본으로 둘 효과음인지 가리게 하고, 상자 밖에 남은 글자도 찾게 한다(review.find_missed).
번역하기로 한 것은 손글씨 느낌을 살려 Claude 가 SVG 로 그린다(lettering.py)."""
from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from PIL import Image

from .config import Config
from .llm import TOKENS, extract_json
from .normalize import normalize_ko
from .ocr import _norm
from .page import Page, Region
from .terms import Term, breaks_terms, find_terms, fix_wrong, terms_prompt
from .providers import NAMES, call_cli, command, provider, sends_page, split_model

STAGE = "Claude 검수"

_SCHEMA = {
    "type": "object",
    "properties": {
        "fixes": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "integer"}, "ko": {"type": "string"}, "why": {"type": "string"}},
            "required": ["id", "ko"]}},
        "issues": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": ["integer", "null"]}, "what": {"type": "string"}, "where": {"type": "string"}},
            "required": ["what"]}},
        "colors": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "integer"}, "fill": {"type": "string"}, "outline": {"type": ["string", "null"]},
            "why": {"type": "string"}}, "required": ["id", "fill"]}},
        "extras": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "integer"}, "action": {"type": "string", "enum": ["translate", "keep", "not_text"]},
            "ja": {"type": "string"}, "ko": {"type": "string"}, "style": {"type": "string", "enum": ["hand", "bold", "plain"]},
            "fill": {"type": "string"}, "outline": {"type": ["string", "null"]}, "why": {"type": "string"}},
            "required": ["id", "action"]}},
        "missed": {"type": "array", "items": {"type": "object", "properties": {
            "box": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
            "ja": {"type": "string"}, "ko": {"type": "string"}, "style": {"type": "string", "enum": ["hand", "bold", "plain"]},
            "fill": {"type": "string"}, "outline": {"type": ["string", "null"]}},
            "required": ["box", "ja", "ko"]}},
    },
    "required": ["fixes", "issues", "colors"],
}

_PROMPT = """일본 만화 한 페이지의 {target} 번역 결과를 검수한다. 첫 이미지는 원본, 둘째는 번역문을 그려 넣은 페이지다.

1) 번역(fixes): 오역, 빠진 뜻, 어색하거나 앞뒤와 안 맞는 말투·호칭만 고친다. 원문(ja)은 판독기가 읽은 것이라
   틀릴 수 있으니 원본 이미지에서 그 자리 글자를 직접 보고 바로잡아 옮긴다. 문제없는 쌍은 넣지 않는다.
   ko 에는 그대로 그릴 번역문만 넣는다(따옴표·설명 금지). 말풍선에 들어가야 하니 원래 번역보다 길게 늘이지 않는다.
2) 깔끔함(issues): 번역 페이지에서 덜 지워진 원문 글자, 얼룩·번짐, 글자 겹침·잘림, 그림(얼굴 등)을 가린 글,
   지나치게 작거나 큰 글자를 짧게 적는다. 해당 쌍이 있으면 id, 없으면 null. where 는 페이지 안 대략 위치.
3) 글자 색(colors): 번역문의 글자 색이나 외곽선 색이 원본 그 자리 글자와 눈에 띄게 다를 때만(예: 원본은 분홍 글자인데
   검정으로 그림, 원본은 흰 글자에 검은 외곽선인데 검정 글자로 그림) 원본 색을 적는다. fill 은 원본 글자 획(속)의 색,
   outline 은 원본 글자를 둘러싼 테두리 색(없으면 null). 둘 다 #RRGGBB. 예: 원본이 검은 글자에 흰 테두리면
   fill #000000, outline #FFFFFF. why 에는 '원본은 ○ 글자에 ○ 테두리' 처럼 쓴다. 비슷하면 넣지 않는다.
문제가 없으면 빈 배열로 답한다.

원문·번역 쌍(id 는 영역 번호, 그리는 영역):
{pairs}
{extra_part}"""

_EXTRA_PART = """
셋째 이미지는 원본에 영역 번호를 붙인 상자를 그린 것이다(빨강: 그리는 영역, 파랑: 지금은 원본으로 남긴 영역·후보).
4) 원본 유지·후보 영역(extras): 아래 영역마다 하나씩 답한다. 원문(ja)이 비었거나 틀렸으면 원본 이미지에서 읽어 ja 에 적는다.
   - translate: 읽는 사람이 뜻을 알아야 하는 글 — 대사·혼잣말·외침(きたッ→왔다, くるッ→온다)·의미 있는 신음·기합·짧은 말.
     효과음 칸으로 분류됐어도 사람이 내는 말이면 translate 다. ko 는 소리를 옮기지 말고 뜻으로, 원문처럼 짧게(♡ 등 기호는 살린다).
   - keep: 그림과 엉킨 큰 의성어·의태어(쿵, 철썩, ずぷ, ドプ 같은 소리), 뜻 없는 숨소리, 지우면 그림이 크게 상하는 글.
   - not_text: 글자가 아닌 것(그림 조각)을 잘못 잡은 상자.
   style 은 원문 글자 모양: hand(손글씨·붓글씨·말랑한 효과음 글씨) | bold(굵은 인쇄체 외침) | plain(보통 인쇄체).
   fill·outline 은 원문 글자 채움·테두리 색(#RRGGBB). 원문 글자에 테두리가 없으면 outline 은 반드시 null 이다.
{extras}
5) 놓친 글자(missed): 번호 상자 어디에도 들지 않은 일본어 글자(대사·외침·짧은 말)가 원본에 보이면 적는다. box 는 원래 크기
   좌표 [x1,y1,x2,y2](이미지는 {scale:.2f} 배로 줄여 보냈다), ja·ko·style·fill·outline 은 위와 같다. 작가 서명·쪽번호·
   그림 속 배경 글씨처럼 번역할 필요 없는 것은 넣지 않는다."""


# 한 권 대사 다듬기(dialogue.py)를 할 때만 붙인다: 그림을 보는 김에 누가 말했는지 적게 한다
_SPEAKERS_SCHEMA = {"type": "array", "items": {"type": "object", "properties": {
    "id": {"type": "integer"}, "who": {"type": "string"}}, "required": ["id", "who"]}}
_SPEAKERS_PART = """
말한 사람(speakers): 위 원문·번역 쌍(과 translate 로 정한 영역)마다 말풍선 꼬리와 그림을 보고 누가 한 말인지 who 에 아주 짧게 적는다.
이름이 나오면 이름, 모르면 겉모습(예: 안경 남자, 긴 머리 여자), 독백이면 '이름(생각)', 나레이션이면 '나레이션', 모르겠으면 '?'."""


@dataclass
class ReviewResult:
    speakers: list[dict[str, Any]] = field(default_factory=list)
    fixes: list[dict[str, Any]] = field(default_factory=list)
    issues: list[dict[str, Any]] = field(default_factory=list)
    colors: list[dict[str, Any]] = field(default_factory=list)
    extras: list[dict[str, Any]] = field(default_factory=list)
    missed: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""
    usage: dict[str, Any] = field(default_factory=dict)


# claude CLI 가 stream-json 으로 알려 주는 구독 사용량(rate_limit_event). 5시간·7일 창의 사용률(0~1)이다.
# 같은 계정을 쓰는 다른 대화(claude.ai·데스크톱 앱 포함)도 같은 창을 쓰므로, 작업 앞뒤 차이는 그 사이 쓴 전부다.
LIMITS: list[dict[str, Any]] = []


def _limits(stdout: str) -> dict[str, Any] | None:
    for line in stdout.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "rate_limit_event":
            info = ev.get("rate_limit_info") or {}
            win = info.get("unifiedWindows") or {}
            out = {"time": time.time(), "status": info.get("status")}
            for k in ("five_hour", "seven_day", "seven_day_opus", "seven_day_sonnet"):
                if k in win and win[k].get("utilization") is not None:
                    out[k] = float(win[k]["utilization"])
                    out[k + "_resets"] = win[k].get("resetsAt")
            return out
    return None


_DARK_WORDS = ("검은 글자", "검정 글자", "검은색 글자", "까만 글자", "검은 글씨", "검정 글씨")
_LIGHT_WORDS = ("흰 글자", "흰색 글자", "하얀 글자", "흰 글씨", "하얀 글씨")


def _check_colors(fill: list[int] | None, outline: list[int] | None, why: str
                  ) -> tuple[list[int] | None, list[int] | None]:
    """fill·outline 이 이유 문장과 거꾸로면 바꾼다. 이유에는 '원본은 검은 글자에 흰 외곽선'이라 써 놓고 fill 에 흰색을
    넣는 일이 있었다(nashio 27쪽 두 번째 검수: 다섯 곳 모두). 이유가 없으면 그대로 둔다."""
    if not fill:
        return fill, outline
    lum = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2]
    dark = any(w in why for w in _DARK_WORDS)
    light = any(w in why for w in _LIGHT_WORDS)
    if dark and not light and lum > 160 and outline:
        return outline, fill
    if light and not dark and lum < 90 and outline:
        return outline, fill
    return fill, outline


def _colors_plausible(img, box: list[int], fill: list[int]) -> bool:
    """Claude 가 낸 글자 색이 세로 열 측정과 맞는가. 열 측정이 '검은 글자·흰 테두리' 라고 분명히 말하는데 밝은 글자를
    내면 버린다(nashio 27쪽 세 번째 검수: 원본 검은 글자를 흰 글자라고 했다). 잴 수 없으면 믿는다."""
    from .erase import columns_say_dark_on_white

    try:
        dark = columns_say_dark_on_white(img, box)
    except Exception:  # noqa: BLE001
        return True
    lum = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2]
    if dark is True and lum > 128:
        return False
    return True


class Budget:
    """구독 사용 한도 관리. claude CLI 가 알려 주는 5시간·주간 사용률(LIMITS)과 지금까지 쓴 금액(API 정가 기준)으로
    앞으로 쓸 양을 어림해, review.max_usage_pct 를 넘을 것 같으면 Claude 단계를 멈춘다. 한도 오류를 한 번 만나면 그 뒤
    호출은 하지 않는다(shuumatsu: 5시간 한도에 걸린 뒤에도 9번을 더 불러 모두 실패했다)."""

    # 회사마다 한도가 따로라 CLI 별로 적는다(Codex 가 막혀도 표지를 그리는 Claude 는 계속한다)
    hits: dict[str, str] = {}               # {CLI: 멈춘 이유}
    resets: dict[str, float | None] = {}    # {CLI: 한도 오류 문구에서 읽은 풀리는 시각(epoch 초)}. 사용률 기록이 없을 때 쓴다

    @classmethod
    def reset(cls) -> None:
        cls.hits, cls.resets = {}, {}

    @classmethod
    def stop(cls, prov: str, text: str) -> None:
        cls.hits[prov] = f"{NAMES[prov]} 사용 한도에 걸림: {text[:120]}"
        cls.resets[prov] = _resets_from_text(text)

    @classmethod
    def reason(cls) -> str:
        return " / ".join(cls.hits.values())


def blocked(cfg: Config, model: str | None = None) -> str:
    """이 모델(기본은 review.model)의 CLI 가 한도에 걸려 멈췄으면 그 이유, 아니면 빈 문자열."""
    return Budget.hits.get(provider(cfg, model), "")


def label(cfg: Config, model: str | None = None) -> str:
    """로그에 쓸 이름: Claude | Codex | Antigravity | 로컬."""
    return NAMES[provider(cfg, model)]


def _usage_pct() -> tuple[float | None, float | None]:
    """마지막으로 알려진 (5시간, 주간) 사용률(%)."""
    if not LIMITS:
        return None, None
    last = max(LIMITS, key=lambda d: d["time"])
    f, w = last.get("five_hour"), last.get("seven_day")
    return (f * 100 if f is not None else None), (w * 100 if w is not None else None)


def usd_per_pct(cfg: Config) -> float:
    """사용률 1%p 에 드는 금액(API 정가 기준). 이번 작업에서 2%p 이상 움직였으면 그 실측을, 아니면 지난 작업들의
    실측 기록(usage_history), 그것도 없으면 설정값."""
    pts = [d for d in LIMITS if d.get("five_hour") is not None and "cost" in d]
    if len(pts) >= 2:
        a, b = min(pts, key=lambda d: d["time"]), max(pts, key=lambda d: d["time"])
        dp = (b["five_hour"] - a["five_hour"]) * 100
        if dp >= 2:
            return max(0.05, (b["cost"] - a["cost"]) / dp)
    from .usage_history import usd_per_pct as hist_usd_per_pct

    return hist_usd_per_pct(cfg.review.usd_per_pct)[0]


def probe(cfg: Config) -> None:
    """사용률을 아직 모르면 아주 작은 호출(haiku, 1원 미만)로 알아 온다."""
    if LIMITS:
        return
    call_claude(cfg, [{"type": "text", "text": "1+1? 숫자만"}], {"type": "object", "properties": {"a": {"type": "string"}},
                "required": ["a"]}, model="haiku", timeout=60, stage="Claude 한도 확인")


def budget_ok(cfg: Config, est_usd: float, model: str | None = None) -> tuple[bool, str]:
    """model(기본은 review.model)로 est_usd 만큼 더 써도 한도(review.max_usage_pct)를 넘지 않을 것 같은가. (가능, 설명).
    Claude 말고는 사용률을 알 수 없어, 한도 오류를 만나기 전까지는 막지 않는다."""
    prov = provider(cfg, model)
    if prov == "ollama":
        return True, "로컬 모델 — 한도 없음"
    if Budget.hits.get(prov):
        return False, Budget.hits[prov]
    if prov != "claude":
        return True, f"{NAMES[prov]} 는 남은 한도를 미리 알 수 없어 그대로 진행"
    limit = cfg.review.max_usage_pct
    if limit <= 0:
        return True, ""
    probe(cfg)
    five, week = _usage_pct()
    if five is None:
        return True, "사용률을 알 수 없어 그대로 진행"
    add = est_usd / usd_per_pct(cfg)
    if five + add > limit:
        return False, f"5시간 사용률 {five:.0f}% + 예상 {add:.0f}%p 가 한도 {limit:.0f}% 를 넘는다"
    if week is not None and week + add * cfg.review.week_ratio > limit:
        return False, f"주간 사용률 {week:.0f}% 가 한도 {limit:.0f}% 에 가깝다"
    return True, f"5시간 {five:.0f}% → 예상 {five + add:.0f}%"


def estimate_usd(cfg: Config, pages: int, cover: bool = False) -> float:
    """pages 장을 검수(·손글씨)하는 데 드는 금액 어림(API 정가 기준). 지난 작업들의 실측(logs/claude_usage.jsonl)에서
    같은 모델·설정의 장당 금액을 쓰고, 기록이 모자라면 shuumatsu 41장 실측으로 맞춘 고정값을 쓴다."""
    from .usage_history import estimate

    return estimate(cfg, pages, cover)


def _epoch(v: Any) -> float | None:
    """resetsAt 값(epoch 초·밀리초 또는 ISO 문자열)을 epoch 초로."""
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        return float(v) / 1000 if v > 1e12 else float(v)
    try:
        f = float(v)
        return f / 1000 if f > 1e12 else f
    except (TypeError, ValueError):
        pass
    try:
        from datetime import datetime

        return datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


_RESETS_RE = re.compile(r"resets\s+(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", re.IGNORECASE)


def _resets_from_text(text: str) -> float | None:
    """'You've hit your limit · resets 3am (Asia/Seoul)' 같은 문구에서 다음 그 시각(로컬 시간)."""
    m = _RESETS_RE.search(text or "")
    if not m:
        return None
    from datetime import datetime, timedelta

    h, mi, ap = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").lower()
    if ap == "pm" and h < 12:
        h += 12
    elif ap == "am" and h == 12:
        h = 0
    if h > 23 or mi > 59:
        return None
    now = datetime.now()
    at = now.replace(hour=h, minute=mi, second=0, microsecond=0)
    if at <= now:
        at += timedelta(days=1)
    return at.timestamp()


def resets_at(cfg: Config) -> float | None:
    """지금 막힌 한도가 풀리는 시각(epoch 초). 주간 사용률이 한도(review.max_usage_pct)에 닿았으면 주간 창,
    아니면 5시간 창의 resetsAt. 사용률 기록이 없으면 한도 오류 문구에서 읽은 시각, 그것도 없으면 None."""
    others = [p for p in Budget.hits if p != "claude"]
    if others and "claude" not in Budget.hits:      # 막힌 것이 다른 CLI 면 Claude 의 창과 상관없다
        known = [t for t in (Budget.resets.get(p) for p in others) if t]
        return max(known) if known else None
    if LIMITS:
        last = max(LIMITS, key=lambda d: d["time"])
        limit = cfg.review.max_usage_pct or 100
        week = last.get("seven_day")
        if week is not None and week * 100 >= limit - 1 and _epoch(last.get("seven_day_resets")):
            return _epoch(last.get("seven_day_resets"))
        if _epoch(last.get("five_hour_resets")):
            return _epoch(last.get("five_hour_resets"))
    return Budget.resets.get("claude")


def _is_limit_error(text: str) -> bool:
    t = (text or "").lower()
    return any(w in t for w in ("hit your", "usage limit", "rate limit", "limit · resets",
                                "resource_exhausted", "quota exceeded", "exceeded your", "quota reached"))


def _hex(s: Any) -> list[int] | None:
    s = str(s or "").strip().lstrip("#")
    if len(s) != 6:
        return None
    try:
        return [int(s[i:i + 2], 16) for i in (0, 2, 4)]
    except ValueError:
        return None


def limits_line() -> str:
    """'Pro 사용량(claude CLI 계정): 5시간 31% → 38% · 주간 5% → 6%'. 기록이 없으면 빈 문자열."""
    if not LIMITS:
        return ""
    first, last = min(LIMITS, key=lambda d: d["time"]), max(LIMITS, key=lambda d: d["time"])
    parts = []
    for k, name in (("five_hour", "5시간"), ("seven_day", "주간"), ("seven_day_sonnet", "주간 Sonnet"),
                    ("seven_day_opus", "주간 Opus")):
        if k in first and k in last:
            parts.append(f"{name} {first[k] * 100:.0f}% → {last[k] * 100:.0f}%")
    return ("구독 사용량(claude CLI 계정, 첫 호출·마지막 호출 기준): " + " · ".join(parts)) if parts else ""


def available(cfg: Config, model: str | None = None) -> bool:
    """이 모델(기본은 review.model)을 부를 CLI 가 있는가."""
    prov = provider(cfg, model)
    if prov == "ollama":
        return bool(cfg.review.local_model or split_model(cfg.review.model if model is None else model)[1])
    return shutil.which(command(cfg, prov)) is not None


def _image_block(path: Path | Image.Image, long_side: int) -> dict[str, Any]:
    im = (path if isinstance(path, Image.Image) else Image.open(path)).convert("RGB").copy()
    im.thumbnail((long_side, long_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.b64encode(buf.getvalue()).decode()}}


def _pairs(page: Page) -> list[dict[str, Any]]:
    return [{"id": r.id, "ja": r.text_ja, "ko": r.text_ko}
            for r in page.ordered() if r.render and r.text_ko.strip() and not r.lettering]


def _extras(page: Page) -> list[dict[str, Any]]:
    """원본으로 남긴 영역·분할 모델 후보·손글씨로 그린 영역. 왜 원본으로 남았는지도 함께 준다."""
    out = []
    for r in page.ordered():
        if r.render and r.text_ko.strip() and not r.lettering:
            continue
        why = ("손글씨로 그림" if r.lettering else r.notes or r.category)
        out.append({"id": r.id, "ja": r.text_ja, "ko": r.text_ko, "now": why[:40]})
    return out


SFX_CLS = ("onomatopoeia", "sfx")              # 분할 모델(koharu)의 효과음 칸 이름은 onomatopoeia


def add_layout_candidates(page: Page, min_area: float = 0.0004, limit: int = 30) -> int:
    """분할 모델이 글자·효과음으로 잡았지만 어느 영역과도 거의 겹치지 않는 덩어리를 원본 유지 후보 영역으로 넣는다.

    탐지기는 손글씨 외침·효과음을 자주 통째로 놓친다(nashio 3권 27쪽 왼쪽 위 「くる」). 후보는 render=False 로만
    넣고, 번역할지는 Claude 가 정한다. 넣은 개수를 돌려준다."""
    from .page import Region

    items = page.layout or []
    area = page.width * page.height
    have = [r.box for r in page.regions]
    nid = max((r.id for r in page.regions), default=-1) + 1
    added = 0
    for it in sorted(items, key=lambda it: -float(it.get("conf", 0))):
        cls = it.get("cls")
        if (cls != "text" and cls not in SFX_CLS) or added >= limit or float(it.get("conf", 0)) < 0.3:
            continue
        x1, y1, x2, y2 = (int(v) for v in it["box"])
        a = max(1, (x2 - x1) * (y2 - y1))
        # 효과음 칸은 여러 효과음을 한데 묶은 큰 상자(페이지 절반)도 낮은 확신도로 내놓는다 — 그런 것은 뺀다
        if a < min_area * area or a > 0.06 * area:
            continue
        cover = max((max(0, min(x2, b[2]) - max(x1, b[0])) * max(0, min(y2, b[3]) - max(y1, b[1])) for b in have),
                    default=0)
        if cover >= 0.3 * a:
            continue
        page.regions.append(Region(id=nid, kind="free_text", box=[x1, y1, x2, y2], render=False, erase="none",
                                   category="sfx" if cls in SFX_CLS else "unknown",
                                   notes=f"분할 모델 후보({'효과음' if cls in SFX_CLS else '글자'})"))
        have.append([x1, y1, x2, y2])
        nid += 1
        added += 1
    return added


def boxes_image(image: Image.Image, page: Page) -> Image.Image:
    """원본에 영역 번호 상자를 그린 그림. 빨강은 그리는 영역, 파랑은 원본 유지·후보 영역."""
    from PIL import ImageDraw, ImageFont

    im = image.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    size = max(18, page.width // 60)
    try:
        f = ImageFont.truetype(str(Path(__file__).resolve().parent.parent / "fonts" / "NanumSquareRoundEB.ttf"), size)
    except Exception:  # noqa: BLE001
        f = ImageFont.load_default()
    for r in page.regions:
        drawn = r.render and r.text_ko.strip() and not r.lettering
        c = (230, 30, 30) if drawn else (30, 90, 240)
        d.rectangle(r.box, outline=c, width=max(3, page.width // 500))
        tx, ty = r.box[0], max(0, r.box[1] - size - 4)
        tw = d.textlength(f"#{r.id}", font=f)
        d.rectangle([tx, ty, tx + tw + 8, ty + size + 4], fill=c)
        d.text((tx + 4, ty + 1), f"#{r.id}", font=f, fill=(255, 255, 255))
    return im


def _result_event(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "result":
            return ev
    return None


def call_model(cfg: Config, content: list[dict[str, Any]], schema: dict[str, Any], *, model: str = "",
               effort: str = "", timeout: int = 300, page: str = "", stage: str = STAGE, crops: bool = False
               ) -> tuple[dict[str, Any] | None, dict[str, Any], str]:
    """모델 이름 앞말(codex: · agy: · ollama:, 없으면 Claude)에 맞는 곳을 부른다. (JSON 답, 토큰·비용, 오류 문구).
    검수·손글씨·표지·앞장·대사 다듬기가 모두 이 함수를 거친다. content 는 Claude 식 블록 목록이다.
    글자만 보내기로 한 모델에는 그림이 든 요청을 막는다. crops 는 잘라 낸 글자 조각이라는 표시다(review_text.py)."""
    prov, name = provider(cfg, model), split_model(model)[1]
    if not crops and not sends_page(cfg, model) and any(c.get("type") == "image" for c in content):
        return None, {}, "글자만 보내기로 해서 그림이 필요한 이 단계는 하지 않음"
    if prov == "ollama":
        if cfg.review.backend != "ollama":           # 'ollama:모델' 로 고른 경우
            cfg = cfg.model_copy(deep=True)
            cfg.review.local_model = name
        return _call_ollama(cfg, content, schema, timeout=timeout, page=page, stage=stage)
    if prov == "claude":
        return call_claude(cfg, content, schema, model=name, effort=effort, timeout=timeout, page=page, stage=stage)
    if Budget.hits.get(prov):
        return None, {}, f"건너뜀 — {Budget.hits[prov]}"
    data, usage, err = call_cli(cfg, prov, content, schema, model=name, effort=effort, timeout=timeout,
                                page=page, stage=stage)
    if err and _is_limit_error(err):
        Budget.stop(prov, err)
    return data, usage, err


def call_claude(cfg: Config, content: list[dict[str, Any]], schema: dict[str, Any], *, model: str = "",
                effort: str = "", timeout: int = 300, page: str = "", stage: str = STAGE
                ) -> tuple[dict[str, Any] | None, dict[str, Any], str]:
    """claude -p 한 번(도구 없이 한 턴, 이미지는 content 에 바로 싣는다). (JSON 답, 토큰·비용, 오류 문구).

    토큰·비용은 TOKENS 에, 구독 사용률은 LIMITS 에 기록한다. 단계마다 직접 부르지 말고 call_model 을 쓴다."""
    if Budget.hits.get("claude"):
        return None, {}, f"건너뜀 — {Budget.hits['claude']}"
    msg = {"type": "user", "message": {"role": "user", "content": content}}
    cmd = [shutil.which(cfg.review.command) or cfg.review.command, "-p", "--input-format", "stream-json",
           "--output-format", "stream-json", "--verbose", "--tools", "", "--no-session-persistence",
           # claude.ai 커넥터(Gmail·캘린더 등)를 막는다. 요청보다 먼저 연결되면 도구 설명 수만 토큰이 붙고 턴이 하나
           # 더 돌았다(같은 호출이 $0.015 → $0.139)
           "--strict-mcp-config",
           "--json-schema", json.dumps(schema)]
    if model:
        cmd += ["--model", model]
    if effort:
        cmd += ["--effort", effort]
    # 구독 계정의 기본은 1시간 캐시라 쓰기 단가가 입력의 2배다. 이미지가 장마다 달라 다시 읽을 일이 없으므로
    # 5분 캐시(1.25배)로 쓴다(장당 약 27% 절감. 캐시를 끄는 것과는 거의 같다)
    env = {**os.environ, "FORCE_PROMPT_CACHING_5M": "1"}
    t0 = time.time()
    try:
        p = subprocess.run(cmd, input=json.dumps(msg, ensure_ascii=False) + "\n", capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return None, {}, f"{timeout}초 안에 끝나지 않음"
    except OSError as e:
        return None, {}, f"claude 를 실행하지 못함: {e}"
    secs = time.time() - t0
    lim = _limits(p.stdout)
    ev = _result_event(p.stdout)
    if ev is None:
        return None, {}, f"결과 없음 (종료 코드 {p.returncode}): {(p.stderr or p.stdout)[-300:].strip()}"

    u = ev.get("usage") or {}
    name = next(iter(ev.get("modelUsage") or {}), model or "claude")
    mu = (ev.get("modelUsage") or {}).get(name, {})
    usage = {
        "model": name,
        "input": int(u.get("input_tokens") or 0),
        "cache_write": int(u.get("cache_creation_input_tokens") or 0),
        "cache_read": int(u.get("cache_read_input_tokens") or 0),
        "output": int(u.get("output_tokens") or 0),
        "thinking": int((u.get("output_tokens_details") or {}).get("thinking_tokens") or mu.get("thinkingTokens") or 0),
        "cost_usd": ev.get("total_cost_usd"),
        "seconds": round(secs, 1),
        "turns": ev.get("num_turns"),
    }
    n_img = sum(1 for c in content if c.get("type") == "image")
    TOKENS.add(name, usage["input"] + usage["cache_write"] + usage["cache_read"], usage["output"], n_img, secs,
               cost_usd=usage["cost_usd"], backend="claude", cache_read=usage["cache_read"],
               cache_write=usage["cache_write"], thinking=usage["thinking"], page=page, stage=stage)
    if lim:
        lim["cost"] = TOKENS.cost("claude")
        LIMITS.append(lim)
    if ev.get("is_error"):
        msg_ = str(ev.get('result') or ev.get('subtype'))[:300]
        if _is_limit_error(msg_):
            Budget.stop("claude", msg_)
        return None, usage, f"claude 오류: {msg_}"
    data = ev.get("structured_output")
    if not isinstance(data, dict):
        try:
            data = extract_json(ev.get("result") or "")
        except Exception:  # noqa: BLE001
            data = None
    if not isinstance(data, dict):
        return None, usage, f"JSON 으로 답하지 않음(거절일 수 있다): {str(ev.get('result'))[:200]}"
    return data, usage, ""


def _ollama_messages(content: list[dict[str, Any]], text_only: bool) -> list[dict[str, Any]]:
    """Claude 식 content(이미지·글 블록이 섞인 목록)를 Ollama 메시지로. Ollama 는 한 메시지 안에서 이미지와 글을
    섞어 놓을 수 없어서, 글 블록마다 그 앞의 이미지들을 붙여 메시지를 끊는다(순서는 그대로)."""
    msgs: list[dict[str, Any]] = []
    imgs: list[bytes] = []
    for c in content:
        if c.get("type") == "image":
            if not text_only:
                imgs.append(base64.b64decode(c["source"]["data"]))
        elif c.get("type") == "text":
            m: dict[str, Any] = {"role": "user", "content": c["text"]}
            if imgs:
                m["images"], imgs = imgs, []
            msgs.append(m)
    if imgs:
        msgs.append({"role": "user", "content": "(이미지)", "images": imgs})
    return msgs


def _call_ollama(cfg: Config, content: list[dict[str, Any]], schema: dict[str, Any], *, timeout: int = 300,
                 page: str = "", stage: str = STAGE) -> tuple[dict[str, Any] | None, dict[str, Any], str]:
    """call_claude 의 로컬 판. 같은 (JSON 답, 사용량, 오류 문구) 를 돌려준다. seconds 는 모델 올리는 시간을 뺀 값."""
    import ollama

    rc = cfg.review
    model = rc.local_model
    if not model:
        return None, {}, "review.local_model 이 비어 있음"
    msgs = _ollama_messages(content, rc.local_text_only)
    n_img = sum(len(m.get("images") or []) for m in msgs)
    client = ollama.Client(host=cfg.llm.ollama_host, timeout=timeout)
    t0 = time.time()
    try:
        resp = client.chat(model=model, messages=msgs, format=schema, think=False, keep_alive=rc.local_keep_alive,
                           options={"temperature": cfg.llm.temperature, "num_ctx": rc.local_ctx,
                                    "num_predict": rc.local_predict})
    except Exception as e:  # noqa: BLE001
        if "think" in str(e).lower():
            try:
                resp = client.chat(model=model, messages=msgs, format=schema, keep_alive=rc.local_keep_alive,
                                   options={"temperature": cfg.llm.temperature, "num_ctx": rc.local_ctx,
                                            "num_predict": rc.local_predict})
            except Exception as e2:  # noqa: BLE001
                return None, {"model": model, "seconds": round(time.time() - t0, 1)}, f"ollama 오류: {e2}"[:300]
        else:
            return None, {"model": model, "seconds": round(time.time() - t0, 1)}, f"ollama 오류: {e}"[:300]
    wall = time.time() - t0
    load = (getattr(resp, "load_duration", 0) or 0) / 1e9
    secs = max(0.0, wall - load)
    usage = {"backend": "ollama", "model": model, "input": int(getattr(resp, "prompt_eval_count", 0) or 0), "cache_write": 0,
             "cache_read": 0, "output": int(getattr(resp, "eval_count", 0) or 0), "thinking": 0, "cost_usd": None,
             "seconds": round(secs, 1), "load_seconds": round(load, 1), "turns": 1,
             "done_reason": getattr(resp, "done_reason", "")}
    TOKENS.add(model, usage["input"], usage["output"], n_img, secs, backend="ollama", page=page, stage=stage)
    text = resp.message.content or ""
    try:
        data = extract_json(text)
    except Exception:  # noqa: BLE001
        data = None
    if not isinstance(data, dict):
        why = "출력 상한에 닿아 잘림" if usage["done_reason"] == "length" else "JSON 아님"
        return None, usage, f"{why}: {text[:200]}"
    return data, usage, ""


def review_page(cfg: Config, page: Page, original: Path, rendered: Path, terms: list[Term] | None = None) -> ReviewResult:
    """한 장을 검수한다. 실패하거나 거절하면 error 에 이유를 담아 돌려준다(번역은 그대로 둔다)."""
    rc = cfg.review
    pairs = _pairs(page)
    extras = _extras(page) if rc.extras else []
    find_missed = rc.extras and rc.find_missed          # 놓친 글자 찾기도 효과음·외침 변환을 켰을 때만
    if not pairs and not extras and not find_missed:
        return ReviewResult()
    orig_img = Image.open(original).convert("RGB")
    scale = min(1.0, rc.image_long_side / max(orig_img.size))
    extra_part = ""
    if rc.extras:
        extra_part = _EXTRA_PART.format(extras=json.dumps(extras, ensure_ascii=False) if extras else "(없음)",
                                        scale=scale)
    text = _PROMPT.format(target=cfg.translate.target_lang, pairs=json.dumps(pairs, ensure_ascii=False),
                          extra_part=extra_part)
    fixed = terms_prompt(find_terms(terms or [], "\n".join(r.text_ja for r in page.regions)))
    if fixed:
        text += "\n" + fixed + "\n"
    schema = _SCHEMA
    if provider(cfg) != "ollama":
        text += "\n" + _SPEAKERS_PART
        schema = {**_SCHEMA, "properties": {**_SCHEMA["properties"], "speakers": _SPEAKERS_SCHEMA}}
    content = [_image_block(orig_img, rc.image_long_side), _image_block(rendered, rc.image_long_side)]
    if extra_part:
        content.append(_image_block(boxes_image(orig_img, page), rc.image_long_side))
    content.append({"type": "text", "text": text})
    data, usage, err = call_model(cfg, content, schema, model=rc.model, effort=rc.effort, timeout=rc.timeout,
                                   page=Path(page.source).name, stage=STAGE)
    if err:
        return ReviewResult(error=err, usage=usage)
    return ReviewResult(speakers=[s for s in data.get("speakers") or [] if isinstance(s, dict)],
                        fixes=[f for f in data.get("fixes") or [] if isinstance(f, dict)],
                        issues=[i for i in data.get("issues") or [] if isinstance(i, dict)],
                        colors=[c for c in data.get("colors") or [] if isinstance(c, dict)],
                        extras=[e for e in data.get("extras") or [] if isinstance(e, dict)],
                        missed=[m for m in data.get("missed") or [] if isinstance(m, dict)], usage=usage)


def misread(ja: str, r: Region) -> bool:
    """검수가 조각 그림에서 다시 읽은 원문이 엉뚱한 글인가.

    긴 글을 줄여 보낸 조각은 글자가 뭉개져 모델이 없는 글을 지어냈고(Takeda SS 2편 008·012쪽: 판독과 일치도 0.05,
    250자가 121자로), 여러 조각을 함께 보내면 다른 조각의 글을 답하기도 한다(Kouhai Police 002쪽: 목차 한 줄이 다른 쪽의
    대사로, PERU 059·060쪽: 두 글이 서로 바뀜). 서로 다른 두 판독기가 비슷하게 읽은 글은 둘 다 통째로 틀렸을 리
    없으므로 그쪽을 믿는다. 몇 글자 안 되는 외침은 우연히 맞기도 해 검수를 따른다."""
    if len(_norm(r.text_ja)) < 10 or r.ocr_conf is None or r.ocr_conf < 0.7:
        return False
    return all(SequenceMatcher(None, ja, t, autojunk=False).ratio() < 0.3 for t in (r.text_ja, r.ocr_alt) if t)


def apply_review(cfg: Config, page: Page, res: ReviewResult, original: Path | None = None,
                 terms: list[Term] | None = None) -> int:
    """검수 결과를 page 에 반영한다. 고친 영역 수를 돌려준다.

    고친 번역은 apply_fixes 일 때만 text_ko 에 넣고, 원래 번역은 page.review 에 남겨 되돌릴 수 있게 한다.
    문제(issues)와 실패 이유는 '검수:' 로 시작하는 경고로 남긴다."""
    by_id = {r.id: r for r in page.regions}
    applied = []
    for f in res.fixes:
        r = by_id.get(f.get("id"))
        new = normalize_ko(str(f.get("ko") or "")).strip()
        if r is None or not r.render or not new:
            continue
        seen = str(f.get("ja") or "").strip() or r.text_ja
        new = fix_wrong(terms or [], seen, new)
        if new == r.text_ko or breaks_terms(terms or [], seen, r.text_ko, new):      # 단어집이 검수를 이긴다
            continue
        rec = {"id": r.id, "before": r.text_ko, "after": new, "why": str(f.get("why") or "")}
        ja = str(f.get("ja") or "").strip()           # 글자 조각을 보고 다시 읽은 원문(review_text.py)
        if ja and misread(ja, r):
            page.warnings.append(f"다시 읽은 원문이 두 판독과 전혀 달라 고침을 버림 (id={r.id})")
            continue
        if ja and ja != r.text_ja:
            rec.update(ja_before=r.text_ja, ja=ja)
        if cfg.review.apply_fixes:
            r.text_ko, r.text_ja = new, rec.get("ja", r.text_ja)
        applied.append(rec)
    colored = []
    orig_arr = None
    if original is not None:
        import numpy as np

        orig_arr = np.asarray(Image.open(original).convert("RGB"))
    if cfg.review.check_colors:
        for c in res.colors:
            r = by_id.get(c.get("id"))
            fill = _hex(c.get("fill"))
            if r is None or not r.render or fill is None:
                continue
            outline = _hex(c.get("outline"))
            fill, outline = _check_colors(fill, outline, str(c.get("why") or ""))
            if r.color_fix and r.color_fix != fill:
                continue                            # 앞 검수에서 정한 색은 다시 검수해도 뒤집지 않는다
            if orig_arr is not None and not _colors_plausible(orig_arr, r.box, fill):
                page.warnings.append(f"검수: 글자 색 제안을 열 측정과 어긋나 버림 (id={r.id})")
                continue
            colored.append({"id": r.id, "fill": fill, "outline": outline, "why": str(c.get("why") or ""),
                            "before": [r.text_rgb, r.outline_rgb, r.text_color]})
            if cfg.review.apply_fixes:
                r.color_fix, r.outline_fix = fill, outline
    lettered, dropped = _apply_extras(cfg, page, res, orig_arr)
    page.warnings = [w for w in page.warnings if not w.startswith("검수")]     # 다시 검수하면 옛 경고는 지운다
    page.review = {"colors": colored, "fixes": applied, "lettered": lettered, "dropped": dropped, "issues": res.issues, "error": res.error, "usage": res.usage,
                   "applied": cfg.review.apply_fixes,
                   "speakers": {str(s.get("id")): str(s.get("who") or "")[:30] for s in res.speakers}}
    if res.error:
        page.warnings.append(f"검수 실패: {res.error}")
    for i in res.issues:
        rid = i.get("id")
        page.warnings.append(f"검수: {i.get('what', '')}" + (f" (id={rid})" if rid is not None else "")
                             + (f" — {i['where']}" if i.get("where") else ""))
    return (len(applied) + len(colored) + len(lettered)) if cfg.review.apply_fixes else 0


_STYLE = {"hand": ("hand", "regular"), "bold": ("gothic", "bold"), "plain": ("gothic", "regular")}


def _extra_colors(orig_arr, box: list[int], fill: list[int] | None, outline: list[int] | None
                  ) -> tuple[list[int] | None, list[int] | None]:
    """손글씨로 그릴 영역의 색도 세로 열 측정과 맞춰 본다. 열 측정이 '검은 글자·흰 테두리' 라는데 밝은 글자를 내면
    검정 글자·흰 테두리로 바로잡는다(nashio 27쪽 くるッ 를 흰 글자·검은 테두리로 냈다)."""
    if orig_arr is None or fill is None:
        return fill, outline
    from .erase import columns_say_dark_on_white

    try:
        dark = columns_say_dark_on_white(orig_arr, box)
    except Exception:  # noqa: BLE001
        return fill, outline
    if dark is True and 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2] > 128:
        return [0, 0, 0], [255, 255, 255]
    return fill, outline


def _apply_extras(cfg: Config, page: Page, res: ReviewResult, orig_arr=None) -> tuple[list[dict], list[int]]:
    """원본 유지·후보 영역 판정과 놓친 글자를 반영한다. (손글씨로 그릴 영역 기록, 버린 후보 id).

    번역하기로 한 것은 lettering='svg' 로 표시해 Pillow 대신 lettering.py 가 지우고 그린다(지우기도 거기서 한다 —
    erase='none' 이라 본 지우기 단계는 건드리지 않는다). 후보 영역 중 번역하지 않는 것은 JSON 을 어지럽히지 않게 뺀다."""
    from .page import Region

    by_id = {r.id: r for r in page.regions}
    lettered: list[dict] = []
    if not cfg.review.apply_fixes:
        return lettered, []
    decided: set[int] = set()
    for e in res.extras:
        r = by_id.get(e.get("id"))
        if r is None:
            continue
        decided.add(r.id)
        ko = normalize_ko(str(e.get("ko") or "")).strip()
        if e.get("ja") and not r.text_ja:
            r.text_ja = str(e["ja"])
        if e.get("action") == "translate" and ko:
            r.text_ko, r.render, r.erase, r.lettering = ko, True, "none", "svg"
            r.needs_review = False
            r.category = "dialogue"
            r.style, r.weight = _STYLE.get(str(e.get("style")), _STYLE["hand"])
            r.color_fix, r.outline_fix = _extra_colors(orig_arr, r.box, *_check_colors(
                _hex(e.get("fill")), _hex(e.get("outline")), str(e.get("why") or "")))
            lettered.append({"id": r.id, "ja": r.text_ja, "ko": ko, "style": r.style, "why": str(e.get("why") or "")})
        # 예전 검수에서 손글씨로 그리기로 한 것은 이번에 keep 이라 해도 그대로 둔다(같은 장을 다시 검수할 때마다
        # 판정이 오락가락했다 — nashio 20쪽). 빼려면 JSON 에서 lettering 을 지운다
    dropped = [r.id for r in page.regions
               if r.notes.startswith("분할 모델 후보") and not r.lettering]
    page.regions = [r for r in page.regions if r.id not in set(dropped)]
    if cfg.review.extras and cfg.review.find_missed:
        sc = 1.0                                   # 좌표는 원래 크기로 받는다
        nid = max((r.id for r in page.regions), default=-1) + 1
        for m in res.missed:
            box = [int(v * sc) for v in (m.get("box") or [])][:4]
            ko = normalize_ko(str(m.get("ko") or "")).strip()
            if len(box) != 4 or not ko or box[2] <= box[0] or box[3] <= box[1]:
                continue
            box = [max(0, box[0]), max(0, box[1]), min(page.width, box[2]), min(page.height, box[3])]
            if box[2] - box[0] < 4 or box[3] - box[1] < 4:
                continue                            # 페이지 밖 좌표: 잘라 내면 빈 상자라 지우기 단계가 죽는다
            st, wt = _STYLE.get(str(m.get("style")), _STYLE["hand"])
            mf, mo = _extra_colors(orig_arr, box, _hex(m.get("fill")), _hex(m.get("outline")))
            page.regions.append(Region(id=nid, kind="free_text", box=box, text_ja=str(m.get("ja") or ""),
                                       text_ko=ko, render=True, erase="none", category="dialogue", style=st, weight=wt,
                                       lettering="svg", color_fix=mf, outline_fix=mo, notes="Claude 가 찾은 글자"))
            lettered.append({"id": nid, "ja": str(m.get("ja") or ""), "ko": ko, "style": st, "why": "놓친 글자"})
            nid += 1
    return lettered, dropped


def usage_line(u: dict[str, Any], label: str = "Claude 검수") -> str:
    """'Claude 검수(sonnet) 입력 10,585(캐시 쓰기 10,583·읽기 0) · 출력 3,693(생각 2,105) · $0.079 · 29s'"""
    if not u:
        return ""
    label = {"Claude 검수": "AI 대사검수", "Claude 글자 검수": "AI 대사검수(글자)"}.get(label, label)
    if u.get("backend") in NAMES:                    # 단계 이름은 'Claude …' 로 정해져 있어 실제로 부른 곳으로 바꿔 보여 준다
        label = label.replace("Claude", NAMES[u["backend"]], 1)
    total_in = u["input"] + u["cache_write"] + u["cache_read"]
    cost = f" · ${u['cost_usd']:.3f}" if u.get("cost_usd") is not None else ""
    return (f"{label}({u['model']}) 입력 {total_in:,}(캐시 쓰기 {u['cache_write']:,}·읽기 {u['cache_read']:,})"
            f" · 출력 {u['output']:,}(생각 {u['thinking']:,}){cost} · {u['seconds']:.0f}s")
