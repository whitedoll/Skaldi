"""단어집: 원문 낱말마다 번역을 하나로 고정한다(glossary.yaml 의 terms, GUI '단어집' 탭).

지시문에 적어 두기만 하면 모델이 몇 %씩 어긴다. 그래서 세 겹으로 지킨다.
  1) 그 쪽 원문에 나온 낱말만 골라 번역 지시문에 넣는다. 안 나온 낱말은 보내지 않아 목록이 길어져도 느려지지 않는다.
  2) 번역에 '고칠 표기'(wrong)가 나오면 정한 번역으로 바꾸고 뒤따르는 조사를 맞춘다: 시오후키를 → 분수를, 아크메를 → 절정을.
  3) 그래도 정한 번역이 없으면 그 대사만 다시 묻는다(translate._ask_terms). 끝내 안 되면 경고로 남긴다.

적은 글자 그대로 찾는다. 가타카나·히라가나 표기는 따로 적어야 한다(자동으로 맞추면 オス 가 おすすめ 에 걸린다).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml

from .normalize import leftover_cjk


@dataclass
class Term:
    ja: list[str]                                       # 원문 표기들
    ko: str                                             # 고정할 번역
    wrong: list[str] = field(default_factory=list)      # 번역에 나오면 ko 로 바꿀 표기
    skip: list[str] = field(default_factory=list)       # 원문 낱말이 이 말의 일부면 무시한다(チンコ ↔ パチンコ)
    memo: str = ""
    on: bool = True


def _words(v: Any) -> list[str]:
    """목록이나 쉼표로 적은 글을 낱말 목록으로. 순서를 지키고 겹친 것은 뺀다."""
    items = v if isinstance(v, (list, tuple)) else re.split(r"[,，、\n]", str(v or ""))
    return list(dict.fromkeys(s for s in (str(x).strip() for x in items if x is not None) if s))


def parse_terms(raw: Any) -> list[Term]:
    """glossary.yaml 의 terms 를 읽는다. '원문: 번역' 으로 짧게 적은 것도 받는다. 원문이나 번역이 빈 것은 버린다."""
    if isinstance(raw, dict):
        raw = [{"ja": ja, "ko": ko} for ja, ko in raw.items()]
    out = []
    for d in raw if isinstance(raw, list) else []:
        if not isinstance(d, dict):
            continue
        ja, ko = _words(d.get("ja")), str(d.get("ko") or "").strip()
        if ja and ko:
            out.append(Term(ja, ko, _words(d.get("wrong")), _words(d.get("skip")), str(d.get("memo") or "").strip(),
                            d.get("enabled") is not False))
    return out


def merge_terms(*groups: list[Term]) -> list[Term]:
    """뒤에 오는 묶음(작품별 용어집)이 이긴다. 뒤에서 enabled: false 로 적으면 그 작품에서만 끌 수 있다."""
    out: list[Term] = []
    for group in groups:
        taken = {w for t in group for w in t.ja}
        out = [Term([w for w in t.ja if w not in taken], t.ko, t.wrong, t.skip, t.memo, t.on) for t in out] + group
    return [t for t in out if t.ja and t.on]


def check_terms(terms: list[Term]) -> list[str]:
    """저장하기 전에 볼 잘못들. 비었으면 괜찮다."""
    errors, seen = [], {}
    for t in terms:
        name = ", ".join(t.ja)
        if leftover_cjk(t.ko) or not re.search(r"[가-힣A-Za-z0-9]", t.ko):
            errors.append(f"'{name}' 의 번역은 한글로 적으세요: {t.ko}")
        for w in t.wrong:
            if w in t.ko:                               # 바꿀 때마다 글자가 불어난다
                errors.append(f"'{name}' 의 고칠 표기 '{w}' 가 번역 '{t.ko}' 안에 들어 있습니다")
        for w in t.ja if t.on else []:
            if w in seen:
                errors.append(f"원문 '{w}' 가 두 번 나옵니다({seen[w]} / {t.ko})")
            seen[w] = t.ko
    return errors


def find_terms(terms: Iterable[Term], text_ja: str) -> list[Term]:
    """원문에 나온 낱말들. 긴 낱말부터 찾고 찾은 자리는 지워, 긴 낱말에 든 짧은 낱말이 함께 걸리지 않게 한다."""
    text = re.sub(r"\s", "", text_ja)
    pairs = sorted(((w, t) for t in terms for w in t.ja), key=lambda p: -len(p[0]))
    found: list[Term] = []
    for word, term in pairs:
        rest = text
        for s in term.skip:
            rest = rest.replace(s, "\n" * len(s))
        at = [m.start() for m in re.finditer(re.escape(word), rest)]
        for i in at:
            text = text[:i] + "\n" * len(word) + text[i + len(word):]
        if at and term not in found:
            found.append(term)
    return found


def has_ko(term: Term, text_ko: str) -> bool:
    return re.sub(r"\s", "", term.ko) in re.sub(r"\s", "", text_ko)


def missing_terms(terms: Iterable[Term], text_ja: str, text_ko: str) -> list[Term]:
    return [t for t in find_terms(terms, text_ja) if not has_ko(t, text_ko)]


# (받침 뒤, 모음 뒤). 바꾼 낱말의 받침이 달라지면 바로 뒤의 조사를 맞춘다
_JOSA = [("이랑", "랑"), ("이나", "나"), ("이라", "라"), ("이야", "야"), ("이네", "네"), ("이지", "지"), ("이고", "고"),
         ("이니", "니"), ("이면", "면"), ("이었", "였"), ("이", "가"), ("을", "를"), ("은", "는"), ("과", "와"), ("아", "야")]
_COPULA = {"이라", "이네", "이지", "이고", "이니", "이면", "이었"}      # 뒤에 글자가 이어져도 된다(라는, 지만, 였다)


def _final(word: str) -> int | None:
    """마지막 글자의 받침 번호(0 은 받침 없음, 8 은 ㄹ). 한글이 아니면 None."""
    c = ord(word[-1]) - 0xAC00
    return c % 28 if 0 <= c < 11172 else None


def _fix_josa(old: str, new: str, tail: str) -> str:
    a, b = _final(old), _final(new)
    if a is None or b is None:
        return tail
    if re.match(r"으?로(?![가-힣])|으?로(?=[는도만])", tail):
        return ("로" if b in (0, 8) else "으로") + tail[tail.index("로") + 1:]
    if bool(a) == bool(b):
        return tail
    for closed, opened in _JOSA:
        src, dst = (closed, opened) if a else (opened, closed)
        # 한 글자 조사는 낱말이 끝날 때만 본다. 뒤에 글자가 이어지면 조사가 아닐 수 있다
        if tail.startswith(src) and (len(src) > 1 or closed in _COPULA or not re.match("[가-힣]", tail[len(src):])):
            return dst + tail[len(src):]
    return tail


def fix_wrong(terms: Iterable[Term], text_ja: str, text_ko: str) -> str:
    """원문에 그 낱말이 있을 때만, 번역에 나온 '고칠 표기'를 정한 번역으로 바꾼다.
    다른 낱말의 뒷부분일 수 있어(오페라 ↔ 페라) 말머리에 나온 것만 바꾼다."""
    for t in find_terms(terms, text_ja):
        for w in sorted(t.wrong, key=len, reverse=True):
            parts = re.split(rf"(?<![가-힣]){re.escape(w)}", text_ko)
            text_ko = parts[0] + "".join(t.ko + _fix_josa(w, t.ko, p) for p in parts[1:])
    return text_ko


def breaks_terms(terms: Iterable[Term], text_ja: str, before: str, after: str) -> bool:
    """검수가 고친 글(after)이, 고치기 전에는 지켰던 낱말을 빠뜨렸는가."""
    return any(has_ko(t, before) and not has_ko(t, after) for t in find_terms(terms, text_ja))


def terms_prompt(terms: Iterable[Term]) -> str:
    lines = [f"- {' / '.join(t.ja)} → {t.ko}" + (f" ({', '.join(t.wrong)} ✕)" if t.wrong else "") for t in terms]
    return "낱말 번역 고정 (원문에 나오면 반드시 이 낱말로 옮길 것):\n" + "\n".join(lines) if lines else ""


# ---------------------------------------------------------------- 파일에 쓰기 (GUI)
def _flow(v: Any) -> str:
    return yaml.safe_dump([v], allow_unicode=True, default_flow_style=True, width=10 ** 6).strip()[1:-1]


def dump_terms(terms: list[Term]) -> str:
    if not terms:
        return "terms: []\n"
    out = ["terms:"]
    for t in terms:
        out += [f"  - ja: {_flow(t.ja)}", f"    ko: {_flow(t.ko)}"]
        out += [f"    wrong: {_flow(t.wrong)}"] if t.wrong else []
        out += [f"    skip: {_flow(t.skip)}"] if t.skip else []
        out += [f"    memo: {_flow(t.memo)}"] if t.memo else []
        out += [] if t.on else ["    enabled: false"]
    return "\n".join(out) + "\n"


def replace_terms(text: str, terms: list[Term]) -> str:
    """glossary.yaml 글에서 terms 부분만 바꾼다. 이름·말투 방침과 설명(#)은 그대로 둔다."""
    lines = text.replace("\r\n", "\n").rstrip("\n").split("\n") if text.strip() else []
    start = next((i for i, ln in enumerate(lines) if re.match(r"terms\s*:", ln)), None)
    if start is None:
        new = "\n".join([*lines, dump_terms(terms)])
    else:
        end = start + 1
        while end < len(lines) and re.match(r"\s|-|$", lines[end]):
            end += 1
        new = "\n".join([*lines[:start], dump_terms(terms).rstrip("\n"), *lines[end:]]) + "\n"
    old_data, data = yaml.safe_load(text) or {}, yaml.safe_load(new) or {}
    if parse_terms(data.get("terms")) != terms or (
            {k: v for k, v in data.items() if k != "terms"} != {k: v for k, v in old_data.items() if k != "terms"}):
        raise ValueError("glossary.yaml 의 꼴이 달라 단어집만 바꿔 쓸 수 없습니다. 파일을 직접 고쳐 주세요")
    return new


def save_terms(path: Path, terms: list[Term], backup: Path | None = None) -> None:
    raw = path.read_bytes() if path.exists() else b""
    new = replace_terms(raw.decode("utf-8-sig"), terms)
    if raw and backup is not None:
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_bytes(raw)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes((new.replace("\n", "\r\n") if b"\r\n" in raw else new).encode("utf-8"))
    tmp.replace(path)
