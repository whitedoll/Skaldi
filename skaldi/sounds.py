"""가나 소리를 한글로 그대로 적기만 한 번역(れろれろ → '레로레로', んべ → '응베')을 한국어답게 고친다.

번역문이 원문 발음과 거의 같을 때만 손댄다. 뜻을 살려 옮긴 글은 후보에 들지 않아 이 단계가 망칠 수 없다.
1) 소리 사전(sounds.yaml)에 있는 소리는 정한 말로 바꾼다. 뜻 있는 말과 섞인 대사는 그 조각만 바꾼다.
2) 글 전체가 음역이고 사전에 없으면 번역 모델에 무슨 글인지와 한국어 표현을 묻는다.
3) 모델이 두 번 물어 두 번 다 맞는 말이 없다고 한 소리는 translate.keep_nonsense 면 원본을 두고, 아니면 음역을 그대로 쓴다.
아·하·응·꺄 만으로 된 번역은 한국어로도 자연스러운 감탄·숨·웃음이라 처음부터 뺀다.
모델이 뜻 있는 말이나 소리라고 하면서 음역과 같은 답을 낸 것은 그대로 둔다: 두근·팡·츄릅·꺄악 처럼 두 말의 소리가
본디 비슷한 것이 많아, 발음만 보고 빼면 멀쩡한 번역이 사라졌다(200곳 표본에서 원본으로 둔 84곳 중 절반)."""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING

from .llm import looks_refused

if TYPE_CHECKING:
    from .config import Config
    from .page import Page, Region

KEPT_NOTE = "소리:원본"                 # 옮길 말이 없어 원본을 둔 소리. 손글씨 변환(letter_local)도 건너뛴다
SAME = 0.8                              # 발음이 이만큼 같으면 음역으로 본다
SAME_BOOK = 0.7                         # 사전에 있는 소리는 덜 같아도 음역으로 본다 (じゅぽっ → '쥬푿')
MAX_KANA = 16                           # 이보다 긴 글은 문장으로 보고 통째로 묻지 않는다

_CUT = re.compile(r"[\s♡♥❤♪☆★.…．。,，、・･!?！？~〜～\"'“”「」『』（）()\-—―]+")
_KANA_ONLY = re.compile(r"^[ぁ-ゖァ-ヺー゛゜]+$")
_SMALL = str.maketrans("", "", "ぁぃぅぇぉっー゛゜")
_TAIL = re.compile(r"[^가-힣]*$")

_ROWS = {"": "あいうえお", "k": "かきくけこ", "s": "さしすせそ", "t": "たちつてと", "n": "なにぬねの", "h": "はひふへほ",
         "m": "まみむめも", "r": "らりるれろ", "g": "がぎぐげご", "z": "ざじずぜぞ", "d": "だぢづでど", "b": "ばびぶべぼ",
         "p": "ぱぴぷぺぽ"}
# 예사·된·거센소리와 일본어 청탁음은 옮긴이마다 달리 적으므로 한 소리로 묶는다
_ONSET = {"g": "k", "b": "p", "h": "h", "d": "t", "z": "c"}
_ROMA = {c: _ONSET.get(k, k) + v for k, row in _ROWS.items() for c, v in zip(row, "aiueo")}
_ROMA |= {"ち": "ci", "つ": "cu", "ぢ": "ci", "づ": "cu", "や": "ya", "ゆ": "yu", "よ": "yo", "わ": "wa", "を": "o",
          "ん": "n", "ゔ": "pu"}
_GLIDE = {"ゃ": "ya", "ゅ": "yu", "ょ": "yo"}
_CHO = ["k", "k", "n", "t", "t", "r", "m", "p", "p", "s", "s", "", "c", "c", "c", "k", "t", "p", "h"]
_JUNG = ["a", "e", "ya", "e", "o", "e", "yo", "e", "o", "wa", "e", "e", "yo", "u", "wo", "e", "wi", "yu", "u", "ui", "i"]

# 발음이 원문과 비슷해도 이미 한국어인 말. 모델이 맞는 말이 없다고 잘못 답해도(すッ → 스윽, プはッ → 푸핫) 빼거나 바꾸지 않는다
_KOREAN = re.compile(r"(?:팡|펑|쿵|쾅|콩|탁|톡|툭|뚝|딱|핑|징|붕|쏙|쑥|푹|꽉|꾹|꾸욱|꼬옥|쪽|쪼옥|스윽|스륵|스르륵|사르륵|주르륵|자르륵|드르륵|두근|"
                     r"파닥|타닥|바들|부들|부르르|찌릿|움찔|꿀꺽|낼름|할짝|츄릅|쥬릅|출렁|찰랑|반짝|냐아*|[푸풉크큭킥키낄깔갸하핫학흐흣호홋히힛헤헷]{2,})+")


def _hira(text: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in text)


def base(text: str) -> str:
    """사전에서 찾을 기본꼴: 히라가나로 바꾸고 늘임·촉음을 뺀다 (レロォッ → れろ, んべえ → んべ)."""
    out = ""
    for c in _hira(text).translate(_SMALL):
        if c in "あいうえお" and out and _ROMA.get(out[-1], "")[-1:] == _ROMA[c]:
            continue                                   # 늘인 모음
        out += c
    return out


def _squeeze(s: str) -> str:
    return re.sub(r"(.)\1+", r"\1", s)


def _say_ja(text: str) -> str:
    out = ""
    for c in _hira(text):
        if c in _GLIDE:
            out = (out[:-1] if out.endswith("i") else out) + _GLIDE[c]
        elif c in "ぁぃぅぇぉ":
            out += "aiueo"["ぁぃぅぇぉ".index(c)]
        else:
            out += _ROMA.get(c, "")
    return _squeeze(out.replace("cy", "c").replace("sy", "s"))


def _say_ko(text: str) -> str:
    out = ""
    for c in text:
        if "가" <= c <= "힣":
            n = ord(c) - 0xAC00
            out += _CHO[n // 588] + _JUNG[n % 588 // 28] + ("n" if n % 28 in (4, 16, 21) else "")
    return _squeeze(out.replace("cy", "c").replace("sy", "s"))


def sounds_same(ja: str, ko: str, least: float = SAME) -> bool:
    """ko 가 ja 를 소리 나는 대로 적은 것인가."""
    a, b = _say_ja(ja), _say_ko(ko)
    return bool(a and b) and SequenceMatcher(None, a, b, autojunk=False).ratio() >= least


def natural(ko: str) -> bool:
    """첫소리가 ㅇ·ㅎ 뿐인 감탄·숨·웃음(아앗, 하아, 으응, 후후)이나 꺄 비명인가."""
    return all((ord(c) - 0xAC00) // 588 in (11, 18) or c in "꺄꺅" for c in ko if "가" <= c <= "힣")


def load_sounds(path: Path) -> dict[str, str]:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    return {base(str(k)): str(v).strip() for k, v in (data or {}).items() if base(str(k)) and v}


def look_up(book: dict[str, str], piece: str) -> str:
    """조각 전체가 사전 소리로만 이뤄졌으면 옮긴 말, 아니면 빈 문자열. 글자를 가장 적게 쪼개는 길을 고른다."""
    text = base(piece)
    best: list[list[str] | None] = [[]] + [None] * len(text)
    for end in range(1, len(text) + 1):
        for start in range(end):
            word = book.get(text[start:end])
            if word and best[start] is not None and (best[end] is None or len(best[start]) + 1 < len(best[end])):
                best[end] = [*best[start], word]
    words = best[-1] or []
    return "".join(w for i, w in enumerate(words) if i < 3 or w != words[i - 1])      # 긴 되풀이는 세 번까지


def by_book(book: dict[str, str], ja: str, ko: str) -> str:
    """사전 소리를 바꾼 번역. 바꿀 것이 없으면 ko 그대로."""
    a, b = [p for p in _CUT.split(ja) if p], [p for p in _CUT.split(ko) if p]
    if len(a) == len(b):
        out, at = "", 0
        for pa, pb in zip(a, b):
            n = ko.index(pb, at)
            new = look_up(book, pa) if not (natural(pb) or _KOREAN.fullmatch(pb)) and sounds_same(pa, pb, SAME_BOOK) else ""
            out, at = out + ko[at:n] + (new or pb), n + len(pb)
        out += ko[at:]
        return re.sub(r"(?<=[~.])[ㄴㅇ](?![가-힣])", "", out) if out != ko else ko     # '레로오~ㄴ' 에서 떨어져 남은 끝소리
    if sounds_same(ja, ko) and not natural(ko):
        words = [look_up(book, p) for p in a]
        if all(words):
            return " ".join(words) + _TAIL.search(ko)[0]
    return ko


def needs_ask(r: Region, ko: str) -> bool:
    """통째로 소리뿐인 글을 음역해 둔 것인가. 한 조각이라도 뜻을 옮겼거나(もっと → 더) 말을 더듬은 글(ま…まっ)은 아니다."""
    core = _CUT.sub("", r.text_ja)
    if _KOREAN.fullmatch(_CUT.sub("", ko)):
        return False
    if not (_KANA_ONLY.match(core) and 2 <= len(base(core)) and len(core) <= MAX_KANA) or natural(ko) or not sounds_same(core, ko):
        return False
    a, b = [p for p in _CUT.split(r.text_ja) if p], [p for p in _CUT.split(ko) if p]
    if len(a) > 1 and len(base(a[0])) == 1 and a[0][0] == a[1][0]:
        return False
    return len(a) != len(b) or all(sounds_same(x, y, 0.7) for x, y in zip(a, b))


_SYSTEM = (
    "일본 만화의 짧은 글자를 한국 만화 식자에 쓸 말로 옮긴다. kind: "
    "word = 뜻이 있는 낱말·말·대답·사람 이름·외래어·지명. 혀 짧은 발음으로 흘려 말한 것도 word. "
    "voice = 한국 독자에게도 자연스러운 감탄·숨·웃음·비명(うわっ→우왓, きゃっ→꺄악). "
    "sound = 사물·동작 소리나 모양으로, 한국어에 실제로 쓰는 의성어·의태어가 있는 것(ざあざあ→쏴아, きらきら→반짝반짝). "
    "none = 입이 막히거나 혀가 풀려 나온 소리처럼, 가나를 한글로 적는 것밖에 안 되고 한국어에 맞는 말이 없는 것. "
    "ko 에는 한국어에서 실제로 쓰는 표현만 적고 가나 발음을 그대로 한글로 적지 말라. none 이면 빈 문자열. JSON 으로만 답하라."
)
_ANSWER = {"type": "object", "required": ["kind", "ko"],
           "properties": {"kind": {"type": "string", "enum": ["word", "voice", "sound", "none"]}, "ko": {"type": "string"}}}


def ask(client, model: str, texts: list[str]) -> dict[str, tuple[str, str]]:
    """{원문: (종류, 번역)}. 못 물은 것은 빠진다."""
    from .llm import TOKENS

    out: dict[str, tuple[str, str]] = {}
    texts = list(dict.fromkeys(texts))
    for n in range(0, len(texts), 20):
        part = texts[n:n + 20]
        keys = [f"id{i:02d}" for i in range(len(part))]
        schema = {"type": "object", "required": keys, "properties": {k: _ANSWER for k in keys}}
        try:
            with TOKENS.scope(stage="소리 옮기기"):
                got = client.chat_json(model, "\n".join(f"[{k}] {t}" for k, t in zip(keys, part)), schema=schema,
                                       system=_SYSTEM, num_ctx=8192, num_predict=60 + 50 * len(part))
        except Exception:  # noqa: BLE001  못 물었으면 첫 번역을 그대로 쓴다
            continue
        for k, t in zip(keys, part):
            if isinstance(v := got.get(k), dict) and v.get("kind") in _ANSWER["properties"]["kind"]["enum"]:
                out[t] = (v["kind"], str(v.get("ko") or "").strip())
    return out


def ask_twice(client, model: str, texts: list[str]) -> dict[str, tuple[str, str]]:
    """맞는 말이 없다(none)는 답은 그것만 차례를 바꿔 다시 물어 확인한다. 다른 답이 나오면 그 답을 쓴다.
    같은 이름(シズ)을 한 번은 word, 한 번은 none 이라 답했다. 한 번만 믿으면 이름이 번역에서 빠진다."""
    out = ask(client, model, texts)
    if nones := [t for t, (kind, _) in out.items() if kind == "none"]:
        again = ask(client, model, nones[::-1])
        for t in nones:
            out[t] = again.get(t, ("word", ""))              # 확인하지 못했으면 첫 번역을 둔다
    return out


def decide(ja: str, ko: str, kind: str, new: str) -> str | None:
    """모델의 답으로 정한 번역. None 이면 옮길 말이 없는 소리다."""
    if kind == "word":
        return ko
    if kind == "none":
        return None
    core = _CUT.sub("", new)
    usable = bool(re.fullmatch(r"[가-힣]+", core)) and not core.endswith("소리") and len(core) <= len(_CUT.sub("", ja)) + 2 and not looks_refused(ja, new)
    if not usable or sounds_same(ja, core):
        return ko
    return _TAIL.sub("", new) + _TAIL.search(ko)[0]


def polish_sounds(cfg: Config, client, model: str, page: Page, names: list[str] = ()) -> None:
    """음역만 해 둔 소리를 고치고, 옮길 말이 없으면 translate.keep_nonsense 에 따라 원본을 둔다. names: 건드리지 않을 이름."""
    from .normalize import normalize_ko

    book = load_sounds(cfg.abs(cfg.paths.sounds))
    todo: list[Region] = []
    for r in page.regions:
        if (not r.text_ko or r.said or r.says or r.needs_review or r.refused or r.category == "narration"
                or any(len(n) > 1 and n in r.text_ja for n in names)):
            continue
        ko = by_book(book, r.text_ja, r.text_ko)
        if ko != r.text_ko:
            r.text_ko = ko
        elif r.category != "label" and needs_ask(r, ko):       # 라벨은 이름·간판이 많아 사전만 쓴다
            todo.append(r)
    if not todo or getattr(client, "slow_call", False):        # 외부 CLI 는 한 번 부르는 데 수 초가 들어 사전만 쓴다
        return
    answers = ask_twice(client, model, [r.text_ja for r in todo])
    for r in todo:
        if r.text_ja not in answers:
            continue
        ko = decide(r.text_ja, r.text_ko, *answers[r.text_ja])
        if ko is not None:
            r.text_ko = normalize_ko(ko)
        elif cfg.translate.keep_nonsense:
            r.category, r.render, r.erase, r.notes = "sfx", False, "none", KEPT_NOTE
