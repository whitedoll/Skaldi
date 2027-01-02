"""음역해 둔 소리 고치기(sounds.py)와 말이 안 되는 소리 원본 두기. 모델은 흉내만 낸다.

실행: .venv/Scripts/python.exe -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skaldi.config import load_config  # noqa: E402
from skaldi.letter_local import _drawable  # noqa: E402
from skaldi.page import Page, Region  # noqa: E402
from skaldi.runner import SPEC_KEYS, build_cmd  # noqa: E402
from skaldi.sounds import KEPT_NOTE, by_book, load_sounds, needs_ask, polish_sounds  # noqa: E402

BOOK = load_sounds(Path(__file__).resolve().parents[1] / "sounds.yaml")


class Fake:
    """원문마다 정해 둔 (종류, 번역)을 답한다."""
    def __init__(self, answers, slow=False):
        self.answers, self.slow_call, self.asked = answers, slow, []

    def chat_json(self, model, prompt, schema=None, **kw):
        out = {}
        for line in prompt.splitlines():
            key, ja = line[1:].split("] ", 1)
            self.asked.append(ja)
            kind, ko = self.answers[ja]
            out[key] = {"kind": kind, "ko": ko}
        return out


def region(i, ja, ko, category="dialogue", **kw):
    return Region(id=i, kind="bubble_text", box=[0, 0, 50, 50], text_ja=ja, text_ko=ko, category=category, **kw)


def run(regions, answers, keep=True, slow=False):
    cfg = load_config(None)
    cfg.translate.keep_nonsense = keep
    page, client = Page(source="x.png", width=100, height=100, regions=regions), Fake(answers, slow)
    polish_sounds(cfg, client, "m", page)
    return page, client


class Book(unittest.TestCase):
    def test_replaces_transliteration(self):
        for ja, ko, want in [("んべ♡", "응베♡", "베에♡"), ("んぼっ♥んぼぼ♥", "응봇♥ 응보보♥", "읍♥ 으읍♥"),
                             ("レロレロォッ", "레로레로오", "낼름낼름"), ("ぐちゅっ！", "구츄!", "질퍽!"),
                             ("んべ♥んべ♥しゅきい♥", "응베♥ 응베♥ 좋아♥", "베에♥ 베에♥ 좋아♥"),
                             ("れろぉ〜ん", "레로오~ㄴ", "낼름~"), ("じゅぽっ", "쥬푿", "쭈웁")]:
            self.assertEqual(by_book(BOOK, ja, ko), want, ja)

    def test_leaves_real_translation(self):
        for ja, ko in [("れろれろ", "할짝할짝"), ("じゅるっ", "쥬릅"), ("ドキッ", "두근"), ("んっ", "으응"), ("はぁはぁ", "하아하아"), ("ごめん", "미안"), ("だめっ", "안 돼")]:
            self.assertEqual(by_book(BOOK, ja, ko), ko, ja)


class Ask(unittest.TestCase):
    def test_who_is_asked(self):
        for ja, ko, want in [("んほぎ", "응호기", True), ("あっあっ", "앗앗", False), ("きゃあ！", "꺄악!", False), ("プはッ", "푸핫", False),
                             ("すっ", "스윽", False), ("ドクン", "두근", False), ("ぶひゅう♡もっと", "부휴♡ 더", False),
                             ("ま．．．まっ", "마... 맛", False), ("本当だ", "혼토다", False), ("いや", "싫어", False)]:
            self.assertEqual(needs_ask(region(0, ja, ko), ko), want, ja)


class Polish(unittest.TestCase):
    ANSWERS = {"ざおばぉ": ("none", ""), "つかさ．．．": ("word", "츠카사"), "ぎゅぽっ♥": ("sound", "뽁"), "ビュル": ("sound", "뷰릇"),
               "ビキギュ": ("sound", "비명소리")}

    def make(self):
        return [region(0, "ざおばぉ", "자오바오"), region(1, "つかさ．．．", "츠카사..."), region(2, "ぎゅぽっ♥", "규폿♥", "sfx"),
                region(3, "ビュル", "뷰르"), region(4, "ビキギュ", "비키규"), region(5, "サヤ", "사야", "label")]

    def test_keep(self):
        page, client = run(self.make(), self.ANSWERS)
        r = page.regions
        self.assertEqual((r[0].render, r[0].erase, r[0].category, r[0].notes), (False, "none", "sfx", KEPT_NOTE))
        self.assertEqual([x.text_ko for x in r[1:]], ["츠카사...", "뽁♥", "뷰르", "비키규", "사야"])
        self.assertTrue(all(x.render for x in r[1:]))
        self.assertNotIn("サヤ", client.asked)
        self.assertNotIn(r[0], _drawable(page))           # 손글씨 변환이 음역을 다시 그리지 않는다

    def test_option_off(self):
        r = run(self.make(), self.ANSWERS, keep=False)[0].regions
        self.assertEqual((r[0].render, r[0].text_ko), (True, "자오바오"))
        self.assertEqual(r[2].text_ko, "뽁♥")

    def test_external_uses_book_only(self):
        page, client = run([region(0, "ざおばぉ", "자오바오"), region(1, "んべ", "응베")], {}, slow=True)
        self.assertEqual(([x.text_ko for x in page.regions], client.asked), (["자오바오", "베에"], []))

    def test_model_failure_keeps_first(self):
        r = run([region(0, "ざおばぉ", "자오바오")], {})[0].regions[0]
        self.assertEqual((r.render, r.text_ko), (True, "자오바오"))

    def test_none_needs_two_votes(self):
        class Flip(Fake):
            def chat_json(self, *a, **kw):
                out = super().chat_json(*a, **kw)
                self.answers = {"シズ": ("word", "시즈")}
                return out
        cfg, r = load_config(None), region(0, "シズ", "시즈")
        polish_sounds(cfg, Flip({"シズ": ("none", "")}), "m", Page(source="x.png", width=9, height=9, regions=[r]))
        self.assertEqual((r.render, r.text_ko), (True, "시즈"))


class Option(unittest.TestCase):
    def test_flag(self):
        self.assertEqual(SPEC_KEYS[-1], "keep_nonsense")
        self.assertIn("--no-keep-nonsense", build_cmd({"keep_nonsense": False}, ["a"])[0])
        self.assertIn("--keep-nonsense", build_cmd({"keep_nonsense": True}, ["a"])[0])
        self.assertFalse([f for f in build_cmd({}, ["a"])[0] if "nonsense" in f])


if __name__ == "__main__":
    unittest.main()
