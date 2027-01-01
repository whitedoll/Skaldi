"""번역이 쪽을 넘어 이어지게 하는 기억: 바로 앞쪽들의 대사·번역과, 작품에 나온 인물 이름표.

쪽마다 따로 번역하면 같은 이름이 쪽마다 다르게 옮겨지고(優花 → 유카/유우카) 말투가 끊긴다.
이름표는 묶음(perf.batch_pages)마다 새 이름이 보일 때만 번역 모델에게 물어 만들고, 한 번 정한 표기는 바꾸지 않는다.
용어집 names 에 있는 이름은 용어집이 이기므로 묻지 않는다.
"""
from __future__ import annotations

import json
import re
from collections import deque
from pathlib import Path

from .config import Config
from .page import Page

# 부르는 말이 붙은 한자·가타카나 = 이름 후보. 새 후보가 있을 때만 모델을 부른다
_NAMED = re.compile(r"([一-鿿々ァ-ヶー]{2,8})(?:さん|サン|くん|クン|君|ちゃん|チャン|様|さま)")
_HONORIFIC = re.compile(r"(?:さん|サン|くん|クン|君|ちゃん|チャン|様|さま)$")
_NAME_JA = re.compile(r"[一-鿿々ぁ-んァ-ヶー・]{2,10}")
_NAME_KO = re.compile(r"[가-힣]{1,8}(?: [가-힣]{1,8})?")
# 이름이 아니라 신분·관계를 부르는 말. 지시문으로 빼라고 해도 '勇者 → 유샤' 를 넣어 책 전체가 그렇게 번역될 뻔했다
_ROLE = re.compile(r"[一-鿿]*(?:者|司祭|神父|長|師|官|員|王|女|王子|騎士|執事|先輩|後輩|先生|教授|主人)"
                   r"|ご?主|旦那|奥|お?客|皆|神|仏|姫|嬢|お嬢|彼氏?|俺|僕|貴|父|母|兄|姉|弟|妹|息子|娘|子供|赤|隣|新人|素人|悪魔|天使"
                   r"|メイド|コーチ|オーナー|マスター|リーダー|マネージャー|オジ|オバ|オッ|ギャル|ママ|パパ")
_MAX_CHARS = 2000        # 앞쪽 대사로 보내는 글자 상한 (num_ctx 8192 안에 넉넉히 들어가게)

_SCHEMA = {
    "type": "object",
    "properties": {"people": {"type": "array", "maxItems": 12, "items": {
        "type": "object",
        "properties": {"ja": {"type": "string"}, "ko": {"type": "string"}},
        "required": ["ja", "ko"],
    }}},
    "required": ["people"],
}


class StoryMemory:
    """작품 하나를 번역하는 동안만 쓴다. path 를 주면 이름표를 그 파일에 남겨 이어서 할 때 같은 표기를 쓴다."""

    def __init__(self, cfg: Config, glossary: dict, path: Path | None = None, fresh: bool = False):
        self.cfg = cfg
        self.fixed = {str(k): v for k, v in (glossary.get("names") or {}).items()}
        self.fixed |= {w: t.ko for t in glossary.get("terms") or [] for w in t.ja}   # 단어집에 적은 이름도 묻지 않는다
        self.path = path
        self.names: dict[str, str] = {}
        self._asked: set[str] = set()
        # 번역문 글자가 아니라 Page 를 들고 있는다. 검수가 고친 번역이 다음 묶음의 문맥에도 반영된다
        self._pages: deque[Page] = deque(maxlen=8)
        if path is not None and path.exists() and not fresh:
            try:
                self.names = {str(k): str(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
            except (OSError, ValueError, AttributeError):
                self.names = {}

    def add(self, page: Page) -> None:
        self._pages.append(page)

    def lines(self) -> list[str]:
        """앞쪽 대사 '원문 → 번역'. 마지막 context_lines 줄만."""
        n = self.cfg.translate.context_lines
        if n <= 0:
            return []
        out = [f"{r.text_ja.strip()[:80]} → {r.text_ko.strip()[:100]}".replace("\n", " ")
               for p in self._pages for r in p.ordered()
               if r.category in ("dialogue", "narration") and r.render and not r.refused and not r.needs_review
               and r.text_ja.strip() and r.text_ko.strip()][-n:]
        while out and sum(map(len, out)) > _MAX_CHARS:
            out.pop(0)
        return out

    def prompt(self, texts: list[str]) -> str:
        """번역 지시문 앞에 붙일 글. 이름표는 이 쪽이나 앞쪽 대사에 나온 이름만 넣는다."""
        lines = self.lines()
        seen = "\n".join(texts + lines)
        names = [f"{ja}={ko}" for ja, ko in self.names.items() if ja in seen and not self._in_glossary(ja)]
        parts = []
        if names:
            parts.append("인물 이름 표기(이대로 쓸 것): " + ", ".join(names))
        if lines:
            parts.append("앞쪽 대사와 번역이다. 이름 표기·말투·상황을 이어 가는 데만 참고하고 다시 번역하지 말라.\n"
                         + "\n".join(lines))
        return "\n\n".join(parts)

    def _in_glossary(self, ja: str) -> bool:
        return any(ja in k or k in ja for k in self.fixed)

    def learn_names(self, client, pages: list[Page]) -> dict[str, str]:
        """새 이름 후보가 보이면 모델에게 한국어 표기를 물어 이름표에 보탠다. 이번에 더한 것을 돌려준다."""
        if not self.cfg.translate.name_table:
            return {}
        # 말풍선 밖 짧은 글은 대개 효과음이다. 넣으면 매미 소리(ミーン)를 이름으로 적는 모델이 있었다
        text = "\n".join(r.text_ja.strip() for p in pages for r in p.regions if r.text_ja.strip()
                         and (r.kind == "bubble_text" or (len(r.text_ja) >= 6 and re.search("[ぁ-ん]", r.text_ja))))
        found = {m for m in _NAMED.findall(text)}
        new = {m for m in found if m not in self._asked and not _ROLE.fullmatch(m) and not self._in_glossary(m)
               and not any(m in k or k in m for k in self.names)}
        if not new:
            return {}
        self._asked |= new
        try:
            data = client.chat_json(
                self.cfg.llm.text_model,
                "아래는 만화 대사다. 대사에 나오는 인물의 이름만 적어라. ja=원문 이름(さん·くん·様 같은 호칭은 뺀다), "
                "ko=한국어 표기(음역). 직업·신분·관계를 부르는 말(勇者, 司祭, 店長, 彼氏)은 이름이 아니니 넣지 말라. "
                "이름이 없으면 people 을 빈 목록으로.\n\n" + text[:3000],
                schema=_SCHEMA, system="일본 만화 대사를 읽고 인물 이름표를 만든다. JSON으로만 답하라.",
                num_ctx=8192, num_predict=500)
        except Exception:  # noqa: BLE001  (이름표는 없어도 번역은 된다)
            return {}
        added: dict[str, str] = {}
        for d in data.get("people") or []:
            if not isinstance(d, dict):
                continue
            ja, ko = _HONORIFIC.sub("", str(d.get("ja", "")).strip()), str(d.get("ko", "")).strip()
            if (_NAME_JA.fullmatch(ja) and _NAME_KO.fullmatch(ko) and ja in text and not _ROLE.fullmatch(ja)
                    and ja not in self.names and not self._in_glossary(ja)):
                added[ja] = ko
        self.names.update(added)
        if added and self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.names, ensure_ascii=False, indent=1), encoding="utf-8")
        return added
