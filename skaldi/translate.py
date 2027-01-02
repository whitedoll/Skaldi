"""페이지 단위 번역. 거부·순화 감지 시 재시도 모델로 자동 전환."""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from .config import Config
from .glossary import glossary_prompt
from .llm import looks_refused
from .memory import StoryMemory
from .normalize import drop_sokuon_grunt, leftover_cjk, normalize_ko
from .ocr import OCR_MISMATCH
from .order import apply_kinds, filler_allowed, sfx_allowed_in_bubble, sibling_sfx
from .page import Page, Region
from .rows import keep_printed
from .sounds import polish_sounds
from .terms import Term, find_terms, fix_wrong, missing_terms

_ITEM = {
    "type": "object",
    "properties": {
        "ko": {"type": "string"},
        "note": {"type": "string", "enum": ["ok", "sfx", "filler", "unclear"]},
    },
    "required": ["ko", "note"],
}
_KIND = {"type": "string", "enum": ["dialogue", "narration", "label", "sfx"]}


def _keyed(ids: list[int], item: dict[str, Any]) -> dict[str, Any]:
    keys = [f"id{i}" for i in ids]
    return {"type": "object", "properties": {k: item for k in keys}, "required": keys}


def _schema(n: int, free: list[int]) -> dict[str, Any]:
    """번호마다 칸을 미리 만들어 둔 답 형식. free 는 종류도 함께 물을 말풍선 밖 글자(llm.order_by: panel).

    번호를 모델이 적는 목록 꼴([{id, ko, note}, …])에서는 번호를 건너뛰거나, 빠진 번호 없이 번역이 옆 번호로
    밀리거나, 같은 말을 끝없이 되풀이했다(25쪽 199개: 빠짐 8 → 0, 밀린 쪽 1 → 0, 3.6 → 2.7초/쪽)."""
    props: dict[str, Any] = {"free_kinds": _keyed(free, _KIND)} if free else {}
    props["translations"] = _keyed(list(range(n)), _ITEM)
    return {"type": "object", "properties": props, "required": list(props)}


_CAT_KO = {"dialogue": "대사", "narration": "나레이션", "label": "라벨/제목", "sfx": "효과음", "unknown": "미분류"}


def _targets(page: Page) -> list[Region]:
    # OCR 교차검증에서 걸린 영역은 원문이 가짜일 가능성이 커서 번역하지 않는다. 문맥으로 넣으면
    # 지어낸 문장이 같은 페이지의 다른 번역까지 흐린다.
    return [r for r in page.ordered()
            if r.text_ja.strip() and r.category in ("dialogue", "narration", "label", "unknown", "sfx")
            and not r.notes.startswith(OCR_MISMATCH)]


def _system(cfg: Config, glossary: dict, terms: list[Term]) -> str:
    # 끝의 '한 줄 JSON': 들여쓴 JSON 은 빈칸과 줄바꿈도 토큰이라 답이 길어진다 (6쪽 2285 → 1568토큰)
    base = (
        f"당신은 {cfg.translate.source_lang} 만화를 {cfg.translate.target_lang}로 옮기는 전문 번역가다. "
        "주어진 원문은 한 페이지의 글자를 읽는 순서대로 나열한 것이다. 문맥을 살려 자연스러운 만화 대사체로 번역하라. "
        "원문의 어조·감정·수위를 바꾸지 말고, 요약하거나 검열하거나 설명을 덧붙이지 말라. "
        "말풍선에 들어가야 하므로 간결하게. 일본어 글자를 남기지 말고 전부 한국어로 옮겨라. "
        "한자는 쓰지 말고 병기도 하지 말라 (무모(無毛) ✕ / 무모 ○). 식자 글꼴에 한자가 없다. "
        "ko 필드에는 번역문만 넣고 번호·괄호·종류 표시 같은 것을 붙이지 말라. "
        "note 필드: 보통 대사면 ok. 사물·동작 소리를 흉내낸 효과음(ドン, ゴキュッ, ボボボ)만 sfx(ko에는 음역). "
        "대답·질문·감탄·웃음처럼 뜻을 전하는 말(はい, そう, へぇ, え？, クスクス, ふふ)은 ok. "
        "filler: 뜻 있는 낱말 없이 모음·ん·は행 소리만 늘인 발성으로, 번역해도 음역밖에 안 되고 "
        "빼도 장면 이해에 지장이 없는 것. 신음·교성·헐떡임·감탄 비명(おおお, ほおお, おおっ, んほっ♥, あっ♡, "
        "あっあっ, はぁはぁ, ふぅ…, はひ…, うおお…)은 filler 다. 이런 발성을 ok 로 두지 말라. "
        "다만 같은 あっ 이라도 무언가를 알아차리거나 부르거나 놀라 반응하는 것이 문맥상 분명하면 ok. "
        "원문이 OCR 오류나 잘림으로 뜻을 알 수 없으면 unclear(ko에는 최선의 추정). "
        "각 항목을 같은 id로 돌려주고, 줄바꿈과 들여쓰기 없는 한 줄 JSON으로만 답하라."
    )
    g = glossary_prompt(glossary, terms)
    return base + ("\n\n" + g if g else "")


_SAID_END = re.compile(r"[。．.…‥!！?？♥♡〜～ーっッwWｗ]\s*$")
_QUOTE_GOES_ON = re.compile(r"\s*(?:と|って|て|の|を|が|に|で|へ|も|や|な|だ|らし|みたい|じゃ|は(?!い))")    # 「はい」と言った

_THOUGHT = re.compile(r"[(（]([^()（）「」『』]*)(?:[)）]|$)")
_KANA = re.compile("[ぁ-んァ-ヶ]")
THOUGHT_MIN = 8         # 괄호 안 글자가 이보다 적으면 나이·읽는 법·(笑) 같은 덧붙임으로 본다


def _thought_cuts(text: str) -> list[int]:
    """괄호로 묶은 속마음의 앞뒤 자리: (くっ…情けない…)清廉な生徒会長は… → 속마음, 설명글.
    말이 끝난 자리에서 열리고 안의 글이 긴 괄호만 본다. 朝倉(あさくら)·山田(24) 는 나누지 않는다."""
    cuts = []
    for m in _THOUGHT.finditer(text):
        head, inner = text[:m.start()].rstrip(), m[1]
        rest = text[m.end():]
        # 가나가 없는 조각(저자 표기, 웹 주소)은 따로 보내면 번역이 안 됐다고 보고 상자 전체를 버린다
        if not _KANA.search(inner) or (re.search(r"[^\W_ー]", rest) and not _KANA.search(rest)):
            continue
        if len(re.findall(r"[^\W_ー]", inner)) < THOUGHT_MIN:
            continue
        if head and head[-1] not in "」』)）" and not _SAID_END.search(head):
            continue
        cuts.append(m.start())
        if _SAID_END.search(inner) or not _QUOTE_GOES_ON.match(rest):
            cuts.append(m.end())
    return cuts


def split_quotes(text: str) -> list[str]:
    """한 상자에 든 여러 사람의 말을 따옴표와 속마음 괄호에서 나눈다: 『何で?!』「ブハハ」 → 『何で?!』, 「ブハハ」.

    한 번호로 보내면 모델이 말마다 번호를 하나씩 써서, 뒤쪽 번역이 모두 옆 번호로 밀리고 끝의 대사는 사라졌다.
    문장 속 인용(彼は「はい」と言った)과 따옴표 안의 따옴표는 나누지 않는다. 판독이 『…」 처럼 짝을 틀리기도 해서
    따옴표 종류는 따지지 않는다. 여는 따옴표가 더 많으면 하나를 잘못 읽은 것이므로 겹따옴표로 세지 않는다(세면 뒤가
    모두 한 덩어리가 되어 번역에서 끝의 말들이 빠졌다. Takeda SS 118쪽)."""
    cuts, depth = [], 0
    nested = sum(text.count(c) for c in "「『") <= sum(text.count(c) for c in "」』")
    for i, c in enumerate(text):
        if c in "「『":
            if depth == 0 and i and (text[:i].rstrip()[-1:] in ("」", "』") or _SAID_END.search(text[:i])):
                cuts.append(i)
            depth = depth + 1 if nested else 1
        elif c in "」』":
            depth = max(0, depth - 1)
            if depth == 0 and not _QUOTE_GOES_ON.match(text[i + 1:]):
                cuts.append(i + 1)
    # 따옴표 안에 든 괄호는 그 말의 일부다
    inside = lambda i: sum(text[:i].count(c) for c in "「『") > sum(text[:i].count(c) for c in "」』")  # noqa: E731
    cuts = sorted({*cuts, *(i for i in _thought_cuts(text) if not inside(i))})
    parts: list[str] = []
    for a, b in zip([0, *cuts], [*cuts, len(text)]):
        part = text[a:b].strip()
        if parts and not re.search(r"[^\W_ー]", part):      # 문장부호만 남은 조각은 앞말에 붙인다
            parts[-1] += part
        elif part:
            parts.append(part)
    return parts or [text]


def _prompt(regions: list[Region]) -> str:
    """번호는 영역 id 가 아니라 나열한 차례(0, 1, 2…)다. id 는 칸 순서와 어긋날 수 있는데, 뒤바뀐 번호(…5, 7, 6)로
    보내면 두 말풍선에 걸친 문장의 내용을 옆 번호에 몰아 담았다(실측 한 쪽 25번: id 6번, 차례 0번)."""
    lines = [f"[{i}] {r.text_ja}" + (f"  (흘려 쓴 글씨. 다른 판독: {' / '.join(r.readings)})" if r.readings else "")
             for i, r in enumerate(regions)]
    hints = []
    for cat in ("narration", "label", "sfx"):
        ids = [i for i, r in enumerate(regions) if r.category == cat]
        if ids:
            hints.append(f"{_CAT_KO[cat]} 항목: {ids}")
    hint = ("\n(" + " / ".join(hints) + ". 나머지는 대사)") if hints else ""
    if any(r.readings for r in regions):
        hint += ("\n'다른 판독' 은 같은 글을 기계가 다르게 읽은 것이다. 여러 판독 가운데 장면에 맞고 말이 되는 하나를 골라 그것만 번역하라. "
                 "판독이 갈린다고 unclear 로 답하지 말라. "
                 # 이 말이 없으면 マ゛ンゴ 를 '망고' 로 옮기거나 unclear 로 답했다(C101 016쪽: 6번 중 6번 → 4번 중 0번)
                 "이런 글씨는 혀가 풀린 말투라 맑은소리가 탁한 소리로 바뀐 말이 많다(イク→イグ, マンコ→マンゴ, チンコ→チンゴ). "
                 "원래 낱말로 되돌려 뜻을 옮기고, 고른 판독의 낱말은 빠뜨리지 말라. はらむ 는 '임신하다' 다.")
    return ("다음 원문을 번역하라." + hint + "\n\n" + "\n".join(lines)
            + '\n\ntranslations: {"id번호": {"ko": 번역, "note": 종류}} 꼴로, 번호마다 그 번호의 원문만 번역해 넣어라.')


def _kinds_prompt(ids: list[int]) -> str:
    return (
        f"\n\nfree_kinds: 말풍선 밖에 있는 글자 {ids} 만 {{\"id번호\": 종류}} 꼴로 답하라.\n"
        "  dialogue = 인물이 입으로 하는 말. 말풍선이 없어도 인사·감사·설명·권유하는 말투면 dialogue.\n"
        "  narration = 인물의 속마음이나 상황 설명 서술.\n"
        "  label = 누가 말하는 게 아닌 글자만. 인물 이름표, 작품·챕터 제목, 간판·표지판·화면 글자, 쪽 번호.\n"
        "  sfx = 사물·동작의 효과음·의성어·의태어.\n"
        "  문장이 길거나 말끝이 대화체면 label 이 아니다. 애매하면 dialogue."
    )


def _numbered(data: Any) -> list[tuple[int, Any]]:
    """{"id3": 값} 을 [(3, 값)] 으로. 답 형식을 강제하지 못하는 백엔드(gemini)가 [{id: 3, …}] 로 답해도 받는다."""
    if isinstance(data, dict):
        pairs = [(str(k).removeprefix("id"), v) for k, v in data.items()]
    else:
        pairs = [(str(d.get("id")), d) for d in data or [] if isinstance(d, dict)]
    return [(int(k), v) for k, v in pairs if k.isdigit()]


def _predict_limit(regions: list[Region], free: list[int]) -> int:
    """답 길이 상한(토큰). 번역문은 원문 글자 수의 1~1.5배쯤이라 넉넉히 3배를 준다. 되풀이 폭주만 끊는다."""
    return 300 + sum(40 + 3 * len(r.text_ja) for r in regions) + 15 * len(free)


def _call(client, model: str, system: str, before: str, regions: list[Region], ask_kinds: bool
          ) -> tuple[dict[int, tuple[str, str]], dict[int, str]]:
    """({영역 id: (번역, note)}, {영역 id: 종류}). 종류는 ask_kinds 일 때 말풍선 밖 글자 것만 온다.

    여러 사람의 말이 든 영역은 말마다 번호를 따로 줘서 묻고(split_quotes), 답을 다시 한 영역으로 합친다."""
    slots = [r.model_copy(update={"text_ja": part, "readings": r.readings if part == r.text_ja else []}) for r in regions
             for part in ([s.ja for s in r.says] if r.says else split_quotes(r.text_ja))]
    free = [i for i, s in enumerate(slots) if s.kind == "free_text"] if ask_kinds else []
    prompt = before + _prompt(slots) + (_kinds_prompt(free) if free else "")
    data: dict[str, Any] = client.chat_json(model, prompt, schema=_schema(len(slots), free), system=system,
                                            num_ctx=8192, num_predict=_predict_limit(slots, free))
    kinds = {i: str(v.get("kind", "") if isinstance(v, dict) else v) for i, v in _numbered(data.get("free_kinds"))}
    answer = {i: (str(v.get("ko", "")).strip(), str(v.get("note", "ok")))
              for i, v in _numbered(data.get("translations")) if isinstance(v, dict)}
    out: dict[int, tuple[str, str]] = {}
    out_kinds: dict[int, str] = {}
    for r in regions:
        mine = [i for i, s in enumerate(slots) if s.id == r.id]
        got = [answer.get(i, ("", "ok")) for i in mine]
        if any(looks_refused(slots[i].text_ja, ko) for i, (ko, _) in zip(mine, got)) and len(mine) > 1:
            out[r.id] = ("", "ok")                  # 한 마디라도 빠지면 통째로 다음 모델에 다시 묻는다
        else:
            notes = [note for _, note in got]
            note = next((n for n in ("unclear", "ok") if n in notes), notes[0])
            out[r.id] = (" ".join(ko for ko, _ in got), note)
            r.said = [(slots[i].text_ja, normalize_ko(ko)) for i, (ko, _) in zip(mine, got)] if len(mine) > 1 else None
        said = [kinds[i] for i in mine if i in free and kinds.get(i) in _KIND["enum"]]
        if said:
            out_kinds[r.id] = "dialogue" if "dialogue" in said else said[0]
    return out, out_kinds


def _ask_again(cfg: Config, client, model: str, system: str, regions: list[Region],
               result: dict[int, tuple[str, str]], kinds: dict[int, str], ask_kinds: bool) -> None:
    """두 판독기가 똑같이 읽은 글을 unclear 라고 했으면 그것만 모아 한 번 더 묻고 result·kinds 를 고친다.

    모델이 가끔 한 쪽을 통째로 unclear 로 답한다(mmchair 1쪽: 11곳 중 8곳. 번역문은 멀쩡했고 다시 물으면 모두 ok).
    그대로 믿으면 또렷한 대사까지 원본으로 남는다. 다시 물을 때는 앞쪽 대사를 붙이지 않는다: 붙이면 같은 대사를
    매번 unclear 라 하고 빼면 매번 ok 였다(7쪽, 3번씩). 번역문은 문맥을 보고 옮긴 첫 답을 그대로 쓴다.
    다시 물어도 unclear 면 받아들인다."""
    again = [r for r in regions if result.get(r.id, ("", ""))[1] == "unclear"
             and r.ocr_conf is not None and r.ocr_conf >= cfg.ocr.min_confidence]
    if not again:
        return
    try:
        answer, got = _call(client, model, system, "", again, ask_kinds)
    except Exception:  # noqa: BLE001  다시 묻기에 실패하면 첫 답을 쓴다
        return
    for r in again:
        ko, note = answer.get(r.id, ("", "unclear"))
        if note != "unclear" and not looks_refused(r.text_ja, ko):
            first = result[r.id][0]
            result[r.id] = (first if first and not looks_refused(r.text_ja, first) else ko, note)
            if r.id in got:
                kinds[r.id] = got[r.id]


def _ask_repeated(client, model: str, system: str, regions: list[Region], result: dict[int, tuple[str, str]]) -> None:
    """원문은 다른데 번역이 거의 같은 이웃 글을 하나씩 따로 다시 묻고 result 를 고친다.

    모델이 한 글의 번역을 옆 번호에도 넣는 일이 있다(C100 Blue 13쪽: '愛していた朝陽にウソをつき…' 자리에 앞 글의
    '그 후로 나는...' 이 들어갔다. 같은 물음에 5번 중 5번). 짧은 신음은 원문이 달라도 번역이 같을 수 있어 뺀다."""
    alike = lambda a, b: SequenceMatcher(None, a, b, autojunk=False).ratio()   # noqa: E731
    again: dict[int, Region] = {}
    for i, a in enumerate(regions):
        for b in regions[i + 1:i + 3]:
            ka, kb = result.get(a.id, ("", ""))[0], result.get(b.id, ("", ""))[0]
            if min(len(ka), len(kb)) >= 6 and min(len(a.text_ja), len(b.text_ja)) >= 8 and (
                    alike(ka, kb) >= 0.75 and alike(a.text_ja, b.text_ja) < 0.5):
                again |= {a.id: a, b.id: b}
    for r in again.values():
        said = r.said
        try:
            ko, note = _call(client, model, system, "", [r], False)[0][r.id]
        except Exception:  # noqa: BLE001  다시 묻기에 실패하면 첫 답을 쓴다
            r.said = said
            continue
        if note != "unclear" and not looks_refused(r.text_ja, ko):
            result[r.id] = (ko, result[r.id][1])
        else:
            r.said = said


def _ask_failed(client, model: str, system: str, regions: list[Region], result: dict[int, tuple[str, str]],
                kinds: dict[int, str], ask_kinds: bool) -> None:
    """번역이 안 된 글(빈 답, 거부, 번역 칸에 'sfx' 만 적은 답)을 같은 모델에 하나씩 다시 묻고 result·kinds 를 고친다.

    예전에는 바로 다른 모델로 넘겼는데, 대사 하나 때문에 모델을 내렸다 다시 올리느라 16~23초가 들었다. 하나씩
    물으면 0.7초다. 쪽 전체 호출이 실패했을 때(반복 폭주)도 여기서 하나씩 묻는다. 잇따라 실패하면 그만둔다.
    외부 CLI 는 한 번 부르는 데 수 초가 들어 못 한 것을 모아 한 번만 다시 묻는다."""
    failed = [r for r in regions if looks_refused(r.text_ja, result.get(r.id, ("", ""))[0])]
    groups = [failed] if failed and getattr(client, "slow_call", False) else [[r] for r in failed]
    errors = 0
    for group in groups:
        said = {r.id: r.said for r in group}
        try:
            answer, got = _call(client, model, system, "", group, ask_kinds)
            errors = 0
        except Exception:  # noqa: BLE001
            for r in group:
                r.said = said[r.id]
            errors += 1
            if errors >= 3:                     # Ollama 가 꺼졌거나 모델이 없다
                return
            continue
        for r in group:
            if looks_refused(r.text_ja, answer[r.id][0]):
                r.said = said[r.id]
            else:
                result[r.id] = answer[r.id]
        for i, kind in got.items():
            kinds.setdefault(i, kind)


def _fix_terms(terms: list[Term], r: Region, ko: str) -> str:
    if r.said:
        r.said = [(ja, fix_wrong(terms, ja, part)) for ja, part in r.said]
    return fix_wrong(terms, r.text_ja, ko)


def _ask_terms(client, model: str, system: str, regions: list[Region], result: dict[int, tuple[str, str]],
               terms: list[Term]) -> None:
    """단어집에 정한 낱말을 쓰지 않은 번역을 고친다. '고칠 표기'는 바로 바꾸고, 그래도 없으면 그 글만 다시 묻는다.

    다시 물을 때는 첫 번역을 보여 주고 낱말만 바꾸게 한다(첫 답은 앞쪽 대사를 보고 옮겨 말투가 맞는다).
    낱말이 들어가고 길이가 크게 늘지 않은 답만 받고, 아니면 첫 번역을 그대로 둔다."""
    todo: dict[int, list[Term]] = {}
    for r in regions:
        ko, note = result.get(r.id, ("", "ok"))
        if looks_refused(r.text_ja, ko):
            continue
        ko = _fix_terms(terms, r, ko)
        result[r.id] = (ko, note)
        need = missing_terms(terms, r.text_ja, ko)
        if need and note == "ok":                       # 효과음·신음·불명확은 원본을 남긴다
            todo[r.id] = need
    again = [r for r in regions if r.id in todo]
    for group in [again] if again and getattr(client, "slow_call", False) else [[r] for r in again]:
        said = {r.id: r.said for r in group}
        before = ("아래 번역은 정해 둔 낱말을 쓰지 않았다. 뜻·말투·길이는 그대로 두고 정한 낱말이 들어가게 고쳐 번역하라.\n"
                  + "\n".join(f"{r.text_ja} → {result[r.id][0]} (넣을 낱말: {', '.join(t.ko for t in todo[r.id])})"
                              for r in group) + "\n\n")
        try:
            answer, _ = _call(client, model, system, before, group, False)
        except Exception:  # noqa: BLE001  다시 묻기에 실패하면 첫 답을 쓴다
            for r in group:
                r.said = said[r.id]
            return
        for r in group:
            first, note = result[r.id]
            ko = _fix_terms(terms, r, answer[r.id][0])
            left = missing_terms(terms, r.text_ja, ko)
            if (looks_refused(r.text_ja, ko) or len(left) >= len(todo[r.id])
                    or len(ko) > 1.5 * len(first) + 8):
                r.said = said[r.id]
            else:
                result[r.id] = (ko, note)


def translate_page(cfg: Config, client, page: Page, glossary: dict, ask_kinds: bool = False,
                   memory: StoryMemory | None = None) -> None:
    """ask_kinds: 말풍선 밖 글자의 종류(대사/나레이션/라벨/효과음)도 같은 호출에서 묻는다.
    memory: 앞쪽 대사와 이름표. 주면 번역할 글 앞에 붙인다."""
    regions = _targets(page)
    if not regions:
        return
    fixed = glossary.get("terms") or []
    terms = find_terms(fixed, "\n".join(r.text_ja for r in regions))
    system = _system(cfg, glossary, terms)
    before = memory.prompt([r.text_ja for r in regions]) if memory is not None else ""
    before = before + "\n\n" if before else ""
    models = [cfg.llm.translate_model] + [m for m in cfg.llm.translate_fallbacks if m != cfg.llm.translate_model]
    if cfg.llm.external_model or cfg.llm.backend == "gemini":
        models = [cfg.llm.text_model]           # 로컬 예비 모델이 없는 PC 일 수 있다

    pending = list(regions)
    used: list[str] = []
    kinds: dict[int, str] = {}
    for model in models:
        if not pending:
            break
        try:
            result, got = _call(client, model, system, before, pending, ask_kinds)
            kinds.update(got)
        except Exception as e:  # noqa: BLE001
            page.warnings.append(f"번역 호출 실패 ({model}): {e}")
            result = {}
        _ask_failed(client, model, system, pending, result, kinds, ask_kinds)
        if not result:
            continue
        used.append(model)
        _ask_again(cfg, client, model, system, pending, result, kinds, ask_kinds)
        _ask_repeated(client, model, system, pending, result)
        if terms:
            _ask_terms(client, model, system, pending, result, terms)
        still: list[Region] = []
        for r in pending:
            ko, note = result.get(r.id, ("", "ok"))
            if looks_refused(r.text_ja, ko):
                still.append(r)
                continue
            r.text_ko = drop_sokuon_grunt(r.text_ja, normalize_ko(ko))   # 「」·ｗ·ー 등 표기와 말끝에 덧붙은 '윽' 정리
            r.refused = False
            vision_sfx = r.notes == "vision:sfx"
            # 말풍선 안 글자는 번역 모델 혼자 sfx 라고 하면 믿지 않는다(웃음·대답을 효과음으로 볼 수 있어서).
            # 다만 원문이 손으로 그린 글씨면 두 번째 근거가 된다: 250쪽 말풍선 속 'ゴキュッ' 은 비전 모델이
            # 번호를 빠뜨려 대사로 번역됐다. 실측으로 번역 모델은 손글씨 영역 중 진짜 효과음 5개(ゴキュッ ピーッ
            # ジッ！！ …)에만 sfx 라 답했고, 가타카나 규칙이 잘못 걸던 대사(フンッ イベント ヤバ)는 모두 ok 였다.
            hand_drawn = r.kind == "bubble_text" and r.style == "hand"
            if note == "sfx" and r.category != "sfx" and sfx_allowed_in_bubble(r.text_ja) and (
                vision_sfx or r.kind == "free_text" or hand_drawn
            ):
                r.category = "sfx"                    # 비전·번역 모델이 모두 소리 표현이라고 본 경우만 원본 유지
                r.render, r.erase = False, "none"
            elif note in ("filler", "sfx") and r.category in ("dialogue", "narration", "unknown") and filler_allowed(r.text_ja):
                # 번역 모델이 문맥상 뜻 없는 발성이라 보고, 원문도 발성 글자로만 된 경우만 원본 유지.
                # 모델은 신음(んほっ ほおおおおッ)을 filler 대신 sfx 라고 답하는 일이 많아 둘 다 받는다.
                r.category = "filler"
                r.render, r.erase = False, "none"
            elif note == "unclear":
                r.needs_review = True                 # 원문 불명확: 원본 유지, JSON에서 검토
                r.render, r.erase = False, "none"
                page.warnings.append(f"번역 모델이 뜻을 알 수 없다고 해 원본 유지 (id={r.id}): {r.text_ja[:20]}")
            else:
                r.needs_review = False
        if still and len(models) > 1:
            page.warnings.append(f"{model}: {len(still)}개 항목 거부/순화 감지, 다음 모델로 재시도")
        pending = still

    apply_kinds(regions, kinds)
    keep_printed(page)
    for r in pending:
        r.refused = True
        if not r.text_ko:
            r.text_ko = ""
    for r in regions:
        left = leftover_cjk(r.text_ko)
        if left and r.render:
            page.warnings.append(f"번역문에 일본어·한자가 남음 (id={r.id}): {left}")
        for t in missing_terms(terms, r.text_ja, r.text_ko) if r.render and r.text_ko else []:
            page.warnings.append(f"단어집 낱말이 번역에 없음 (id={r.id}): {t.ja[0]} → {t.ko}")
    sibling_sfx(page.regions)   # 번역 단계에서 효과음으로 확정된 것과 같은 말풍선의 짧은 조각도 묶는다
    names = [str(n) for n in (*(glossary.get("names") or {}), *(memory.names if memory is not None else ()))]
    polish_sounds(cfg, client, cfg.llm.text_model, page, names)
    page.models["translate"] = ",".join(used) if used else "-"
