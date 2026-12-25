"""글자만 보내는 검수(review.send). 페이지 그림은 보내지 않는다.

  1) 몇 장의 원문·번역 글을 한 번에 보내 오역·말투·호칭·문맥을 고치고, 원문을 잘못 읽은 것 같은 곳을 짚게 한다.
  2) 짚은 곳과 두 판독기가 다르게 읽은 곳(ocr_conf 가 낮다)만 원본에서 글자 부분을 잘라 보내 다시 읽고 옮기게 한다.
     의심되는 곳이 없으면 2)는 부르지 않는다.

그림을 봐야 하는 일(글자 색, 덜 지운 자국, 놓친 글자, 효과음 번역 여부, 말한 사람)은 하지 않는다."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from .config import Config
from .page import Page, Region
from .review import ReviewResult, _image_block, call_model

STAGE = "Claude 글자 검수"
STAGE_CROP = "Claude 조각 확인"
CROP_PAD = 0.08             # 글자 상자 둘레에 더 담는 비율. 넓히면 그림이 함께 나간다
CROP_SIDE = 640             # 조각의 긴 변(px)

_SCHEMA = {"type": "object", "required": ["fixes", "suspects"], "properties": {
    "fixes": {"type": "array", "items": {"type": "object", "required": ["page", "id", "ko", "why"], "properties": {
        "page": {"type": "string"}, "id": {"type": "integer"}, "ko": {"type": "string"}, "why": {"type": "string"}}}},
    "suspects": {"type": "array", "items": {"type": "object", "required": ["page", "id", "why"], "properties": {
        "page": {"type": "string"}, "id": {"type": "integer"}, "why": {"type": "string"}}}}}}

_PROMPT = """일본 만화의 {target} 번역을 글만 보고 검수한다. 쪽마다 읽는 순서대로 원문(ja)과 번역(ko)을 적었다.
원문은 판독기가 그림에서 읽은 것이라 틀릴 수 있다. alt 는 다른 판독기가 다르게 읽은 글이다.

1) fixes: 오역, 빠진 뜻, 어색한 말투, 앞뒤와 안 맞는 호칭·말투, 문맥에 안 맞는 문장만 고친다. 문제없는 것은 넣지 않는다.
   ko 에는 그대로 그릴 번역문만 넣는다(따옴표·설명 금지). 말풍선에 들어가야 하니 원래 번역보다 길게 늘이지 않는다.
2) suspects: 원문을 잘못 읽은 것 같은 곳(일본어로 말이 안 됨, 앞뒤와 전혀 이어지지 않음, alt 쪽이 더 그럴듯함)을 적는다.
   짐작으로 고치지 말고 여기에만 적으면, 그 글자 부분의 그림을 따로 보여 준다.
page 는 쪽 이름, id 는 영역 번호 그대로 쓴다. 없으면 빈 배열로 답한다.
{glossary}
{lines}"""

_CROP_SCHEMA = {"type": "object", "required": ["items"], "properties": {
    "items": {"type": "array", "items": {"type": "object", "required": ["n", "ja", "ko", "why"], "properties": {
        "n": {"type": "integer"}, "ja": {"type": "string"}, "ko": {"type": "string"}, "why": {"type": "string"}}}}}}

_CROP_PROMPT = """위 그림은 일본 만화에서 글자 부분만 잘라 낸 조각이다. 판독이 의심되는 곳이라 그림의 글자를 직접 읽어 확인한다.
조각마다 하나씩 답한다. ja 에는 그림에서 읽은 원문, ko 에는 그것을 옮긴 {target} 번역문만 넣는다(원래 번역보다 길게 늘이지 않는다).
지금 판독과 번역이 맞으면 그대로 적는다. 글자가 아니거나 읽을 수 없으면 ko 를 빈 문자열로 둔다."""


def pairs(page: Page) -> list[Region]:
    return [r for r in page.ordered() if r.render and r.text_ko.strip() and not r.lettering]


def _row(r: Region) -> dict[str, Any]:
    d: dict[str, Any] = {"id": r.id, "ja": r.text_ja, "ko": r.text_ko}
    if r.ocr_alt and r.ocr_conf is not None and r.ocr_conf < 1:
        d["alt"] = r.ocr_alt
    return d


def crop(image: Image.Image, box: list[int]) -> Image.Image:
    """글자 상자만 자른다(둘레 CROP_PAD)."""
    x1, y1, x2, y2 = box
    px, py = max(4, int((x2 - x1) * CROP_PAD)), max(4, int((y2 - y1) * CROP_PAD))
    return image.crop((max(0, x1 - px), max(0, y1 - py), min(image.width, x2 + px), min(image.height, y2 + py)))


def pick(cfg: Config, pages: list[tuple[Path, Page]], suspects: list[dict[str, Any]]) -> list[tuple[Path, Region, str]]:
    """그림을 확인할 곳. 모델이 짚은 곳 먼저, 다음은 두 판독이 많이 다른 순서. 장당 review.max_crops 곳까지."""
    said = {(str(s.get("page")), s.get("id")): str(s.get("why") or "") for s in suspects}
    out = []
    for src, page in pages:
        found = []
        for r in pairs(page):
            conf = 1.0 if r.ocr_conf is None else r.ocr_conf
            why = said.get((src.stem, r.id))
            if why is not None:
                found.append((0, conf, r, why or "문맥에 안 맞음"))
            elif conf < cfg.ocr.min_confidence:
                found.append((1, conf, r, f"두 판독이 다름({conf:.2f})"))
        found.sort(key=lambda t: t[:2])
        out += [(src, r, why) for _, _, r, why in found[:max(0, cfg.review.max_crops)]]
    return out


def review_pages(cfg: Config, pages: list[tuple[Path, Page]], glossary: str = ""
                 ) -> tuple[dict[Path, ReviewResult], list[tuple[str, dict[str, Any]]], list[str]]:
    """몇 장을 함께 검수한다. (장별 결과, [(단계, 토큰)], 로그 줄). 조각 확인만 실패하면 글자 검수 결과는 살린다."""
    rc = cfg.review
    todo = [(s, p) for s, p in pages if pairs(p)]
    res = {s: ReviewResult() for s, _ in pages}
    if not todo:
        return res, [], []
    tag = todo[0][0].name if len(todo) == 1 else f"{todo[0][0].stem}~{todo[-1][0].stem}"
    lines = "\n".join(f"## {s.stem}\n" + "\n".join(json.dumps(_row(r), ensure_ascii=False) for r in pairs(p)) for s, p in todo)
    g = f"\n작품 용어집(반드시 따른다):\n{glossary}\n" if glossary else ""
    data, usage, err = call_model(cfg, [{"type": "text", "text": _PROMPT.format(
        target=cfg.translate.target_lang, glossary=g, lines=lines)}], _SCHEMA, model=rc.model, effort=rc.effort,
        timeout=rc.timeout, page=tag, stage=STAGE)
    usages, logs = ([(STAGE, usage)] if usage else []), []
    if err or not data:
        for s, _ in todo:
            res[s].error = err or "답 없음"
        return res, usages, logs
    fixes = {(str(f.get("page")), f.get("id")): f for f in data.get("fixes") or [] if isinstance(f, dict)}
    picked = pick(cfg, todo, [x for x in data.get("suspects") or [] if isinstance(x, dict)])
    if picked:
        for s, r, why in picked:
            logs.append(f"? {s.stem} id={r.id} {r.text_ja} — {why}")
        images: dict[Path, Image.Image] = {}
        content: list[dict[str, Any]] = []
        for n, (s, r, _) in enumerate(picked, 1):
            if s not in images:
                images[s] = Image.open(s).convert("RGB")
            now = fixes.get((s.stem, r.id), {}).get("ko") or r.text_ko
            content += [{"type": "text", "text": f"조각 {n}: " + json.dumps({**_row(r), "ko": now}, ensure_ascii=False)},
                        _image_block(crop(images[s], r.box), CROP_SIDE)]
        content.append({"type": "text", "text": _CROP_PROMPT.format(target=cfg.translate.target_lang) + g})
        got, usage, err = call_model(cfg, content, _CROP_SCHEMA, model=rc.model, effort=rc.effort, timeout=rc.timeout,
                                     page=tag, stage=STAGE_CROP, crops=True)
        if usage:
            usages.append((STAGE_CROP, usage))
        if err or not got:
            logs.append(f"! 조각 확인 실패(글자 검수 결과만 반영): {err or '답 없음'}")
        for x in (got or {}).get("items") or []:
            n = x.get("n") if isinstance(x, dict) else None
            if not isinstance(n, int) or not 1 <= n <= len(picked) or not str(x.get("ko") or "").strip():
                continue
            s, r, _ = picked[n - 1]
            fixes[(s.stem, r.id)] = {"id": r.id, "ja": str(x.get("ja") or ""), "ko": x["ko"], "why": str(x.get("why") or "")}
    for s, _ in todo:
        res[s].fixes = [f for (name, _), f in fixes.items() if name == s.stem]
    return res, usages, logs
