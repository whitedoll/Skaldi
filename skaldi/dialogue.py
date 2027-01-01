"""한 권 대사 다듬기. 검수를 켜면 늘 하고, 검수를 꺼도 review.polish_only 면 한다.
책의 모든 장이 끝난 뒤 대사를 읽는 순서대로 모아 review.model 에 한 번 보낸다.

번역과 검수는 한 쪽씩 따로 하므로 쪽이 바뀌면 말투·호칭·이름 표기가 흔들린다. 그림 없이 글만 보내 싸다(67장 835개에 $0.19·68초).
이름은 Claude 가 맞는 표기만 정하고 코드가 모두 바꾼다 — 고칠 곳을 하나씩 적게 하면 빠뜨렸다(10곳 중 2곳).
말한 사람은 검수가 그림을 보며 적어 둔 것(page.review['speakers'])을 함께 준다(검수를 안 했으면 모두 '?')."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .config import Config
from .glossary import glossary_prompt
from .normalize import leftover_cjk, normalize_ko
from .page import Page, Region
from .terms import Term, breaks_terms, fix_wrong

STAGE = "Claude 대사 다듬기"
USD_PER_CHAR = 0.0000065        # 보내는 글자당 금액 어림(29,725자에 $0.187)

_SCHEMA = {"type": "object", "required": ["skip", "names", "characters", "fixes"], "properties": {
    "skip": {"type": "string"},
    "names": {"type": "array", "items": {"type": "object", "required": ["ja", "ko", "wrong"], "properties": {
        "ja": {"type": "string"}, "ko": {"type": "string"}, "wrong": {"type": "array", "items": {"type": "string"}}}}},
    "characters": {"type": "array", "items": {"type": "object", "required": ["name", "speech"], "properties": {
        "name": {"type": "string"}, "speech": {"type": "string"}}}},
    "fixes": {"type": "array", "items": {"type": "object", "required": ["page", "id", "ko", "why"], "properties": {
        "page": {"type": "string"}, "id": {"type": "integer"}, "ko": {"type": "string"}, "why": {"type": "string"}}}}}}

_PROMPT = """일본 만화 한 권의 {target} 번역을 처음부터 끝까지 이어 읽고 대사의 흐름을 다듬는다. {done} 때문에,
쪽이 바뀌면 말투·호칭이 달라지거나 묻고 답하는 말이 어긋난 곳이 있을 수 있다.

skip: 미성년으로 보이는 인물(고등학생 이하, 어린아이)이 성적인 장면에 나오는 작품이면 이유를 한 줄로 적고 나머지는 모두 빈 배열로 답한다.
아니면 빈 문자열로 두고 이어서 한다.

1) names: 표기가 흔들리는 인물·지명마다 원문 표기(ja, 성이나 이름 한 덩어리), 맞는 표기(ko), 번역에 나온 틀린 표기들(wrong)을 적는다.
   프로그램이 모두 바꾸므로 이름 때문에 fixes 를 쓰지는 않는다. 흔들리지 않으면 넣지 않는다.
2) characters: 주요 인물과 말투(누구에게 존댓말·반말을 쓰는지, 서로 부르는 호칭)를 한 줄씩 정리한다.
3) fixes: 그 기준과 앞뒤 대사에 비추어 어색한 곳만 고친다.
   - 같은 인물의 말투·호칭이 앞뒤와 다른 곳, 묻고 답하는 말이 맞물리지 않는 곳, 문장이 여러 칸에 나뉘었는데 이어지지 않는 곳,
     주어·대상을 앞뒤 문맥과 다르게 옮긴 곳, 직역투라 대화로 어색한 곳{wrong}.
   - 원문(ja)의 뜻·감정·수위는 바꾸지 않는다. 원문에 없는 내용을 보태지 않는다. 원문이 일부러 말투를 바꾼 곳은 그대로 둔다.
   - 말풍선에 들어가야 하니 지금 번역보다 두세 글자 넘게 길어지지 않게 한다.
   - 원문은 판독기가 읽어 틀릴 수 있고, 말한 사람은 {who}. 확실하지 않으면 고치지 않는다.
   - 취향 차이일 뿐인 것은 넣지 않는다. ko 에는 번역문만, why 는 20자 안팎으로 짧게.
{glossary}
형식: '## 쪽' 아래에 '번호 | 말한 사람 | 원문 | 지금 번역' 이 읽는 순서대로 있다. JSON 으로만 답한다.

{lines}"""


@dataclass
class Polished:
    changes: dict[str, list[dict[str, Any]]] = field(default_factory=dict)   # 쪽 → [{id, before, after, why}]
    characters: list[dict[str, str]] = field(default_factory=list)
    skipped: str = ""
    error: str = ""
    usage: dict[str, Any] = field(default_factory=dict)


def _one(s: str) -> str:
    return " ".join((s or "").split())


def _lines(page: Page) -> list[Region]:
    return [r for r in page.ordered() if r.render and r.text_ko.strip()]


def script(book: list[tuple[str, Page]]) -> str:
    """한 권 대사를 읽는 순서대로 적은 글."""
    out = []
    for name, page in book:
        rs = _lines(page)
        who = (page.review or {}).get("speakers") or {}
        if rs:
            out.append(f"## {name}")
        out += [f"{r.id} | {_one(who.get(str(r.id), '?'))} | {_one(r.text_ja)} | {_one(r.text_ko)}" for r in rs]
    return "\n".join(out)


def estimate_usd(text: str) -> float:
    return max(0.03, len(text) * USD_PER_CHAR)


def _name_rules(names: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    """(원문 표기, 틀린 표기, 맞는 표기). 엉뚱한 낱말을 바꿀 수 있는 것은 버린다."""
    out = []
    for n in names:
        ja, ko = _one(n.get("ja", "")), normalize_ko(_one(n.get("ko", "")))
        if len(ja) < 2 or not ko or leftover_cjk(ko):
            continue
        for bad in n.get("wrong") or []:
            bad = _one(bad)
            # 맞는 표기 안에 틀린 표기가 들어 있으면 바꿀 때마다 글자가 불어난다
            if len(bad) >= 2 and bad not in ko and re.search("[가-힣]", bad):
                out.append((ja, bad, ko))
    return sorted(out, key=lambda t: -len(t[1]))


def apply(book: list[tuple[str, Page]], data: dict[str, Any], terms: list[Term] | None = None) -> dict[str, list[dict[str, Any]]]:
    """고침을 page 에 반영하고 쪽별 기록을 돌려준다. 이미 그려 둔 손글씨(page.lettering)는 다시 그려야 하므로 건드리지 않는다."""
    fixes = {(str(x.get("page")), x.get("id")): x for x in data.get("fixes") or [] if isinstance(x, dict)}
    rules = _name_rules([n for n in data.get("names") or [] if isinstance(n, dict)])
    changes: dict[str, list[dict[str, Any]]] = {}
    for name, page in book:
        for r in _lines(page):
            if r.lettering and (page.lettering or {}).get("svg"):
                continue
            before, new, why = r.text_ko, r.text_ko, ""
            x = fixes.get((name, r.id))
            if x:
                ko = fix_wrong(terms or [], r.text_ja, normalize_ko(str(x.get("ko") or "")).strip())
                limit = len(_one(before)) + max(4, int(0.3 * len(_one(before))))
                if ko and not leftover_cjk(ko) and len(ko) <= limit and ko != _one(before) \
                        and not breaks_terms(terms or [], r.text_ja, before, ko):       # 단어집이 이긴다
                    new, why = ko, str(x.get("why") or "")
            for ja, bad, good in rules:
                if ja in _one(r.text_ja) and bad in new:
                    new = new.replace(bad, good)
                    why = why or "이름 표기 통일"
            if new != before:
                r.text_ko = new
                changes.setdefault(name, []).append({"id": r.id, "before": before, "after": new, "why": why})
        if name in changes:
            page.review = {**(page.review or {}), "dialogue": changes[name]}
    return changes


def polish(cfg: Config, book: list[tuple[str, Page]], glossary: dict) -> Polished:
    """book 은 (쪽 이름, Page) 를 책 순서대로. 고친 번역은 page 에 바로 반영한다."""
    from .review import call_model

    g = glossary_prompt(glossary)
    # 검수를 거치지 않은 번역이면 오역도 함께 보게 하고, 말한 사람을 모른다고 알린다
    reviewed = any("fixes" in (p.review or {}) for _, p in book)
    text = _PROMPT.format(target=cfg.translate.target_lang,
                          done="이미 한 쪽씩 따로 번역·검수했기" if reviewed else "한 쪽씩 따로 번역했고 검수는 하지 않았기",
                          wrong="" if reviewed else ", 원문과 뜻이 분명히 다른 곳",
                          who="한 쪽만 보고 적은 짐작이다" if reviewed else "적혀 있지 않으니(?) 원문의 말투와 앞뒤로 가린다",
                          glossary=f"\n작품 용어집(반드시 따른다):\n{g}\n" if g else "",
                          lines=script(book))
    data, usage, err = call_model(cfg, [{"type": "text", "text": text}], _SCHEMA, model=cfg.review.model,
                                   effort=cfg.review.effort, timeout=max(900, cfg.review.timeout), page="(한 권)", stage=STAGE)
    if err or not data:
        return Polished(error=err or "답 없음", usage=usage)
    if _one(str(data.get("skip") or "")):
        return Polished(skipped=_one(str(data["skip"])), usage=usage)
    return Polished(changes=apply(book, data, glossary.get("terms")), usage=usage,
                    characters=[c for c in data.get("characters") or [] if isinstance(c, dict)])
