"""Claude CLI(claude -p)로 한 장씩 번역·깔끔함을 검수한다.

원본과 번역해 그린 페이지를 이미지로 함께 실어 보내고(도구 없이 한 턴), 원문·번역 쌍을 주면
고친 번역(fixes)과 눈에 띄는 문제(issues)를 JSON 으로 받는다. 파일을 Read 도구로 열게 하면 턴이
5번 돌아 같은 페이지에 비용이 1.7배 들었다(test 011쪽 sonnet: Read $0.136 / 바로 싣기 $0.079).

판독(OCR)이 틀려 생긴 오역을 원본 이미지를 보고 바로잡는 것이 가장 쓸모 있다(test 011쪽: 股間을 服間으로,
机の를 初の로 읽어 생긴 오역 등 6곳). 덜 지운 자국·얼룩은 고칠 수 없어 경고로만 남긴다.

토큰·비용은 llm.TOKENS 에 'Claude 검수' 단계로 기록한다. total_cost_usd 는 API 정가 기준 값이라 구독으로
쓰면 실제로 빠져나가는 돈이 아니라 사용 한도를 가늠하는 값이다."""
from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from .config import Config
from .llm import TOKENS, extract_json
from .normalize import normalize_ko
from .page import Page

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
   검정으로 그림, 원본은 흰 글자에 검은 외곽선인데 검정 글자로 그림) 원본 색을 적는다. fill 은 글자 채움 색,
   outline 은 외곽선 색(외곽선이 없으면 null). 둘 다 #RRGGBB. 비슷하면 넣지 않는다.
문제가 없으면 빈 배열로 답한다.

원문·번역 쌍(id 는 영역 번호):
{pairs}"""


@dataclass
class ReviewResult:
    fixes: list[dict[str, Any]] = field(default_factory=list)
    issues: list[dict[str, Any]] = field(default_factory=list)
    colors: list[dict[str, Any]] = field(default_factory=list)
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


def available(cfg: Config) -> bool:
    return shutil.which(cfg.review.command) is not None


def _image_block(path: Path | Image.Image, long_side: int) -> dict[str, Any]:
    im = (path if isinstance(path, Image.Image) else Image.open(path)).convert("RGB").copy()
    im.thumbnail((long_side, long_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.b64encode(buf.getvalue()).decode()}}


def _pairs(page: Page) -> list[dict[str, Any]]:
    return [{"id": r.id, "ja": r.text_ja, "ko": r.text_ko}
            for r in page.ordered() if r.render and r.text_ko.strip()]


def _result_event(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "result":
            return ev
    return None


def call_claude(cfg: Config, content: list[dict[str, Any]], schema: dict[str, Any], *, model: str = "",
                effort: str = "", timeout: int = 300, page: str = "", stage: str = STAGE
                ) -> tuple[dict[str, Any] | None, dict[str, Any], str]:
    """claude -p 한 번(도구 없이 한 턴, 이미지는 content 에 바로 싣는다). (JSON 답, 토큰·비용, 오류 문구).

    토큰·비용은 TOKENS 에, 구독 사용률은 LIMITS 에 기록한다. 검수와 표지(cover.py)가 함께 쓴다."""
    msg = {"type": "user", "message": {"role": "user", "content": content}}
    cmd = [shutil.which(cfg.review.command) or cfg.review.command, "-p", "--input-format", "stream-json",
           "--output-format", "stream-json", "--verbose", "--tools", "", "--no-session-persistence",
           "--json-schema", json.dumps(schema)]
    if model:
        cmd += ["--model", model]
    if effort:
        cmd += ["--effort", effort]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, input=json.dumps(msg, ensure_ascii=False) + "\n", capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, {}, f"{timeout}초 안에 끝나지 않음"
    except OSError as e:
        return None, {}, f"claude 를 실행하지 못함: {e}"
    secs = time.time() - t0
    lim = _limits(p.stdout)
    if lim:
        LIMITS.append(lim)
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
    if ev.get("is_error"):
        return None, usage, f"claude 오류: {str(ev.get('result') or ev.get('subtype'))[:300]}"
    data = ev.get("structured_output")
    if not isinstance(data, dict):
        try:
            data = extract_json(ev.get("result") or "")
        except Exception:  # noqa: BLE001
            data = None
    if not isinstance(data, dict):
        return None, usage, f"JSON 으로 답하지 않음(거절일 수 있다): {str(ev.get('result'))[:200]}"
    return data, usage, ""


def review_page(cfg: Config, page: Page, original: Path, rendered: Path) -> ReviewResult:
    """한 장을 검수한다. 실패하거나 거절하면 error 에 이유를 담아 돌려준다(번역은 그대로 둔다)."""
    rc = cfg.review
    pairs = _pairs(page)
    if not pairs:
        return ReviewResult()
    text = _PROMPT.format(target=cfg.translate.target_lang, pairs=json.dumps(pairs, ensure_ascii=False))
    content = [_image_block(original, rc.image_long_side), _image_block(rendered, rc.image_long_side),
               {"type": "text", "text": text}]
    data, usage, err = call_claude(cfg, content, _SCHEMA, model=rc.model, effort=rc.effort, timeout=rc.timeout,
                                   page=Path(page.source).name, stage=STAGE)
    if err:
        return ReviewResult(error=err, usage=usage)
    return ReviewResult(fixes=[f for f in data.get("fixes") or [] if isinstance(f, dict)],
                        issues=[i for i in data.get("issues") or [] if isinstance(i, dict)],
                        colors=[c for c in data.get("colors") or [] if isinstance(c, dict)], usage=usage)


def apply_review(cfg: Config, page: Page, res: ReviewResult) -> int:
    """검수 결과를 page 에 반영한다. 고친 영역 수를 돌려준다.

    고친 번역은 apply_fixes 일 때만 text_ko 에 넣고, 원래 번역은 page.review 에 남겨 되돌릴 수 있게 한다.
    문제(issues)와 실패 이유는 '검수:' 로 시작하는 경고로 남긴다."""
    by_id = {r.id: r for r in page.regions}
    applied = []
    for f in res.fixes:
        r = by_id.get(f.get("id"))
        new = normalize_ko(str(f.get("ko") or "")).strip()
        if r is None or not r.render or not new or new == r.text_ko:
            continue
        rec = {"id": r.id, "before": r.text_ko, "after": new, "why": str(f.get("why") or "")}
        if cfg.review.apply_fixes:
            r.text_ko = new
        applied.append(rec)
    colored = []
    if cfg.review.check_colors:
        for c in res.colors:
            r = by_id.get(c.get("id"))
            fill = _hex(c.get("fill"))
            if r is None or not r.render or fill is None:
                continue
            outline = _hex(c.get("outline"))
            colored.append({"id": r.id, "fill": fill, "outline": outline, "why": str(c.get("why") or ""),
                            "before": [r.text_rgb, r.outline_rgb, r.text_color]})
            if cfg.review.apply_fixes:
                r.color_fix, r.outline_fix = fill, outline
    page.warnings = [w for w in page.warnings if not w.startswith("검수")]     # 다시 검수하면 옛 경고는 지운다
    page.review = {"colors": colored, "fixes": applied, "issues": res.issues, "error": res.error, "usage": res.usage,
                   "applied": cfg.review.apply_fixes}
    if res.error:
        page.warnings.append(f"검수 실패: {res.error}")
    for i in res.issues:
        rid = i.get("id")
        page.warnings.append(f"검수: {i.get('what', '')}" + (f" (id={rid})" if rid is not None else "")
                             + (f" — {i['where']}" if i.get("where") else ""))
    return (len(applied) + len(colored)) if cfg.review.apply_fixes else 0


def usage_line(u: dict[str, Any], label: str = "Claude 검수") -> str:
    """'Claude 검수(sonnet) 입력 10,585(캐시 쓰기 10,583·읽기 0) · 출력 3,693(생각 2,105) · $0.079 · 29s'"""
    if not u:
        return ""
    total_in = u["input"] + u["cache_write"] + u["cache_read"]
    cost = f" · ${u['cost_usd']:.3f}" if u.get("cost_usd") is not None else ""
    return (f"{label}({u['model']}) 입력 {total_in:,}(캐시 쓰기 {u['cache_write']:,}·읽기 {u['cache_read']:,})"
            f" · 출력 {u['output']:,}(생각 {u['thinking']:,}){cost} · {u['seconds']:.0f}s")
