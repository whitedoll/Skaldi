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
    },
    "required": ["fixes", "issues"],
}

_PROMPT = """일본 만화 한 페이지의 {target} 번역 결과를 검수한다. 첫 이미지는 원본, 둘째는 번역문을 그려 넣은 페이지다.

1) 번역(fixes): 오역, 빠진 뜻, 어색하거나 앞뒤와 안 맞는 말투·호칭만 고친다. 원문(ja)은 판독기가 읽은 것이라
   틀릴 수 있으니 원본 이미지에서 그 자리 글자를 직접 보고 바로잡아 옮긴다. 문제없는 쌍은 넣지 않는다.
   ko 에는 그대로 그릴 번역문만 넣는다(따옴표·설명 금지). 말풍선에 들어가야 하니 원래 번역보다 길게 늘이지 않는다.
2) 깔끔함(issues): 번역 페이지에서 덜 지워진 원문 글자, 얼룩·번짐, 글자 겹침·잘림, 그림(얼굴 등)을 가린 글,
   지나치게 작거나 큰 글자를 짧게 적는다. 해당 쌍이 있으면 id, 없으면 null. where 는 페이지 안 대략 위치.
문제가 없으면 빈 배열로 답한다.

원문·번역 쌍(id 는 영역 번호):
{pairs}"""


@dataclass
class ReviewResult:
    fixes: list[dict[str, Any]] = field(default_factory=list)
    issues: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""
    usage: dict[str, Any] = field(default_factory=dict)


def available(cfg: Config) -> bool:
    return shutil.which(cfg.review.command) is not None


def _image_block(path: Path, long_side: int) -> dict[str, Any]:
    im = Image.open(path).convert("RGB")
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


def review_page(cfg: Config, page: Page, original: Path, rendered: Path) -> ReviewResult:
    """한 장을 검수한다. 실패하거나 거절하면 error 에 이유를 담아 돌려준다(번역은 그대로 둔다)."""
    rc = cfg.review
    pairs = _pairs(page)
    if not pairs:
        return ReviewResult()
    text = _PROMPT.format(target=cfg.translate.target_lang, pairs=json.dumps(pairs, ensure_ascii=False))
    msg = {"type": "user", "message": {"role": "user", "content": [
        _image_block(original, rc.image_long_side), _image_block(rendered, rc.image_long_side),
        {"type": "text", "text": text}]}}
    cmd = [shutil.which(rc.command) or rc.command, "-p", "--input-format", "stream-json",
           "--output-format", "stream-json", "--verbose", "--tools", "", "--no-session-persistence",
           "--json-schema", json.dumps(_SCHEMA)]
    if rc.model:
        cmd += ["--model", rc.model]
    if rc.effort:
        cmd += ["--effort", rc.effort]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, input=json.dumps(msg, ensure_ascii=False) + "\n", capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=rc.timeout)
    except subprocess.TimeoutExpired:
        return ReviewResult(error=f"{rc.timeout}초 안에 끝나지 않음")
    except OSError as e:
        return ReviewResult(error=f"claude 를 실행하지 못함: {e}")
    secs = time.time() - t0
    ev = _result_event(p.stdout)
    if ev is None:
        return ReviewResult(error=f"결과 없음 (종료 코드 {p.returncode}): {(p.stderr or p.stdout)[-300:].strip()}")

    u = ev.get("usage") or {}
    model = next(iter(ev.get("modelUsage") or {}), rc.model or "claude")
    mu = (ev.get("modelUsage") or {}).get(model, {})
    usage = {
        "model": model,
        "input": int(u.get("input_tokens") or 0),
        "cache_write": int(u.get("cache_creation_input_tokens") or 0),
        "cache_read": int(u.get("cache_read_input_tokens") or 0),
        "output": int(u.get("output_tokens") or 0),
        "thinking": int((u.get("output_tokens_details") or {}).get("thinking_tokens") or mu.get("thinkingTokens") or 0),
        "cost_usd": ev.get("total_cost_usd"),
        "seconds": round(secs, 1),
        "turns": ev.get("num_turns"),
    }
    TOKENS.add(model, usage["input"] + usage["cache_write"] + usage["cache_read"], usage["output"], 2, secs,
               cost_usd=usage["cost_usd"], backend="claude", cache_read=usage["cache_read"],
               cache_write=usage["cache_write"], thinking=usage["thinking"],
               page=Path(page.source).name, stage=STAGE)
    if ev.get("is_error"):
        return ReviewResult(error=f"claude 오류: {str(ev.get('result') or ev.get('subtype'))[:300]}", usage=usage)
    data = ev.get("structured_output")
    if not isinstance(data, dict):
        try:
            data = extract_json(ev.get("result") or "")
        except Exception:  # noqa: BLE001
            data = None
    if not isinstance(data, dict):
        return ReviewResult(error=f"JSON 으로 답하지 않음(거절일 수 있다): {str(ev.get('result'))[:200]}", usage=usage)
    return ReviewResult(fixes=[f for f in data.get("fixes") or [] if isinstance(f, dict)],
                        issues=[i for i in data.get("issues") or [] if isinstance(i, dict)], usage=usage)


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
    page.warnings = [w for w in page.warnings if not w.startswith("검수")]     # 다시 검수하면 옛 경고는 지운다
    page.review = {"fixes": applied, "issues": res.issues, "error": res.error, "usage": res.usage,
                   "applied": cfg.review.apply_fixes}
    if res.error:
        page.warnings.append(f"검수 실패: {res.error}")
    for i in res.issues:
        rid = i.get("id")
        page.warnings.append(f"검수: {i.get('what', '')}" + (f" (id={rid})" if rid is not None else "")
                             + (f" — {i['where']}" if i.get("where") else ""))
    return len(applied) if cfg.review.apply_fixes else 0


def usage_line(u: dict[str, Any]) -> str:
    """'Claude 검수(sonnet) 입력 10,585(캐시 쓰기 10,583·읽기 0) · 출력 3,693(생각 2,105) · $0.079 · 29s'"""
    if not u:
        return ""
    total_in = u["input"] + u["cache_write"] + u["cache_read"]
    cost = f" · ${u['cost_usd']:.3f}" if u.get("cost_usd") is not None else ""
    return (f"Claude 검수({u['model']}) 입력 {total_in:,}(캐시 쓰기 {u['cache_write']:,}·읽기 {u['cache_read']:,})"
            f" · 출력 {u['output']:,}(생각 {u['thinking']:,}){cost} · {u['seconds']:.0f}s")
