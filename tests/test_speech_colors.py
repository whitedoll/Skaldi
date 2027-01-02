"""말마다 색 그리기, 어두운 판의 가로쓰기, 검수가 지어낸 원문 거르기. 합성 그림만 쓴다.

실행: .venv/Scripts/python.exe -m unittest discover tests"""
import sys
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skaldi.columns import Column, drop_ghosts, light_rows_on_dark, short_edges, stands_in_columns  # noqa: E402
from skaldi.config import load_config  # noqa: E402
from skaldi.erase import Eraser, _tinted  # noqa: E402
from skaldi.page import Page, Region  # noqa: E402
from skaldi.pipeline import Pipeline  # noqa: E402
from skaldi.placement import _above, _sources, voices  # noqa: E402
from skaldi.render.pillow_renderer import PillowRenderer  # noqa: E402
from skaldi.review import ReviewResult, apply_review  # noqa: E402

CFG = load_config(None)
FONT = ImageFont.truetype(str(CFG.abs(CFG.paths.font)), 40)
BLUE, PURPLE, BLACK = (12, 35, 193), (98, 14, 134), (5, 5, 5)


def vertical(colors, bg=(150, 160, 170), rows=12):
    """오른쪽부터 colors 차례로 한 열씩 세로로 쓴 그림(흰 외곽선)과 글자 상자."""
    w, h = 60 * len(colors) + 80, 46 * rows + 80
    img = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(img)
    for i, c in enumerate(colors):
        for k in range(rows):
            d.text((w - 90 - 60 * i, 40 + 46 * k), "가나다라마바사아자차카타"[k % 12], font=FONT, fill=c,
                   stroke_width=5, stroke_fill="white")
    return img, [20, 30, w - 20, h - 30]


def horizontal(fill, bg, lines=8, stroke=None):
    # 일본어처럼 닫힌 획(ㅁ·ㅂ·ㅇ)이 적은 글자만 쓰고, 줄마다 조금 밀어 글자 사이 틈이 세로로 늘어서지 않게 한다
    img = Image.new("RGB", (700, 60 * lines + 20), bg)
    d = ImageDraw.Draw(img)
    for i in range(lines):
        d.text((20 + 17 * (i % 3), 10 + 60 * i), "가나다라 자차카타 가너더러 저처"[:17 - i % 4], font=FONT, fill=fill,
               stroke_width=4 if stroke else 0, stroke_fill=stroke)
    return img


def talk(img, box, said, kind="bubble_text"):
    r = Region(id=0, kind=kind, box=box, category="dialogue", erase="lama", said=said,
               text_ja="".join(a for a, _ in said), text_ko=" ".join(b for _, b in said))
    return Page(source="x", width=img.width, height=img.height, regions=[r]), r


SAID = [("「ああああああああああ」", "하나 둘 셋 넷."), ("「いいいいいいいいいい」", "다섯 여섯 일곱."), ("「うううううううううう」", "여덟 아홉 열.")]


class SpeechColors(unittest.TestCase):
    def test_bubble_keeps_each_color_in_order(self):
        img, box = vertical([BLUE, BLACK, PURPLE])
        page, r = talk(img, box, SAID)
        self.assertEqual([t for t, _ in voices(r, np.asarray(img))], [b for _, b in SAID])
        r.target_box = list(box)
        blank = Image.new("RGB", img.size, (150, 160, 170))
        out = np.asarray(PillowRenderer(CFG).render(blank, img, page)).astype(int)
        mid = []
        for c in (BLUE, BLACK, PURPLE):
            ys = np.nonzero(np.abs(out - c).max(2) < 12)[0]
            self.assertGreater(len(ys), 100, c)
            self.assertTrue(box[1] <= ys.min() and ys.max() <= box[3])
            mid.append(ys.mean())
        self.assertEqual(mid, sorted(mid))

    def test_single_color_is_left_alone(self):
        img, box = vertical([PURPLE] * 3)
        self.assertIsNone(voices(talk(img, box, SAID)[1], np.asarray(img)))

    def test_pale_column_is_not_another_voice(self):
        # 말 하나의 둘째 열이 옅은 회색으로 재져도 나누지 않는다. 짙은 다른 색이면 나눈다
        for second, split in (((180, 181, 189), False), (BLACK, True)):
            img, box = vertical([(184, 14, 198), second])
            page, r = talk(img, box, [("「ああああああああ」", "가나다라마... 바사아자차")])
            r.said = None
            self.assertEqual(voices(r, np.asarray(img)) is not None, split)

    def test_short_speech_gets_its_own_column(self):
        # 경계 수와 색이 바뀌는 수가 같으면 차례대로 짝짓는다
        img, box = vertical([PURPLE, PURPLE, BLACK, BLUE, BLUE, BLUE, PURPLE, PURPLE])
        said = [("あ" * 60, "가"), ("い" * 8, "나"), ("う" * 70, "다"), ("え" * 60, "라")]
        rgb = [p.rgb for p in _sources(talk(img, box, said)[1], np.asarray(img))]
        for got, want in zip(rgb, (PURPLE, BLACK, BLUE, PURPLE)):
            self.assertLess(np.abs(np.subtract(got, want)).max(), 30)

    def test_tinted_needs_white_halo(self):
        self.assertTrue(_tinted(BLUE, (250, 253, 255)))
        self.assertFalse(_tinted(BLACK, (255, 255, 255)))
        self.assertFalse(_tinted(BLUE, (120, 120, 120)))
        self.assertFalse(_tinted(BLUE, None))


class DarkPanel(unittest.TestCase):
    def test_detects_only_light_horizontal_text(self):
        dark = (15, 15, 20)
        self.assertTrue(light_rows_on_dark(np.asarray(horizontal("white", dark))))
        self.assertTrue(light_rows_on_dark(np.asarray(horizontal("white", dark, lines=1))))
        self.assertFalse(light_rows_on_dark(np.asarray(horizontal("black", "white"))))
        self.assertFalse(light_rows_on_dark(np.asarray(horizontal("black", dark, stroke="white"))))
        img = Image.new("RGB", (500, 600), dark)        # 어두운 바탕의 흰 세로쓰기
        for i in range(6):
            for k in range(12):
                ImageDraw.Draw(img).text((20 + 80 * i, 10 + 46 * k), "가나다라마바"[k % 6], font=FONT, fill="white")
        self.assertFalse(light_rows_on_dark(np.asarray(img)))

    def test_title_and_body_stay_in_their_boxes(self):
        img = Image.new("RGB", (800, 700), (15, 15, 20))
        img.paste(horizontal("white", (15, 15, 20), lines=1), (50, 40))
        img.paste(horizontal("white", (15, 15, 20), lines=8), (50, 160))
        boxes = [[60, 45, 700, 115], [60, 165, 740, 655]]
        rs = [Region(id=i, kind="bubble_text", box=b, bubble_box=[30, 20, 780, 690], erase="white", category="dialogue",
                     text_ja="あ" * 20, text_ko="가나다라 마바사") for i, b in enumerate(boxes)]
        page = Page(source="x", width=800, height=700, regions=rs)
        cfg = CFG.model_copy(deep=True)
        cfg.erase.lama = False
        Eraser(cfg).clean(img, page)
        for r, b in zip(rs, boxes):
            self.assertEqual((r.target_box, r.text_color), (b, "white"))
            self.assertIsNone(_sources(r, np.asarray(img)))


class Order(unittest.TestCase):
    def test_above(self):
        self.assertTrue(_above((0, 0, 100, 40), (50, 60, 150, 100)))
        self.assertFalse(_above((0, 0, 40, 40), (50, 60, 150, 100)))       # 옆으로 비켜 있으면 오른쪽에서 왼쪽으로 읽는다
        self.assertFalse(_above(None, (0, 0, 1, 1)))


class GhostColumns(unittest.TestCase):
    """열 사이 잔조각을 열로 읽어 옆줄이 두 번 나오던 것."""

    def cols(self, peaks, n):
        return [Column(x1=p - 22, x2=p + 22, y1=0, y2=500, peak=p, rgb=(0, 0, 0), n=k) for p, k in zip(peaks, n)]

    def test_drops_only_columns_closer_than_a_glyph(self):
        kept = drop_ghosts(self.cols([40, 112, 148, 184, 256], [20, 30, 6, 25, 22]), 47)
        self.assertEqual([c.peak for c in kept], [40, 112, 184, 256])
        tight = self.cols([40, 90, 140, 190], [20, 5, 25, 22])      # 촘촘해도 글자 폭만큼 떨어졌으면 진짜다
        self.assertEqual(len(drop_ghosts(tight, 47)), 4)

    def test_reading_picks_the_better_agreement(self):
        import skaldi.pipeline as m

        class Ocr:
            def __init__(self, good):
                self.good = good

            def read_pair(self, crop):
                return ("あいうえお", "あいうえお" if crop.width in self.good else "ん")

        cols = self.cols([40, 112, 148, 184, 256], [20, 30, 6, 25, 22])
        old, m.measure_columns = m.measure_columns, lambda image, box: (cols, 47)
        try:
            img, pipe = Image.new("RGB", (400, 520)), object.__new__(Pipeline)
            r = Region(id=0, kind="free_text", box=[0, 0, 300, 510])
            self.assertEqual(pipe._read_columns(img, r, Ocr({54, 72, 76}))[0], "あいうえお" * 4)
            self.assertEqual(len(r.cols), 4)
            wide = r.cols[1][2] - r.cols[1][0]
            pipe._read_columns(img, r, Ocr(set(range(1, 60)) - {wide}))     # 가짜를 뺀 쪽이 더 안 맞으면 그대로 둔다
            self.assertEqual(len(r.cols), 5)
        finally:
            m.measure_columns = old


class ShortEdges(unittest.TestCase):
    """긴 대사 끝에 붙은 두세 글자짜리 열이 통째로 빠지던 것."""

    def page(self, edge_top=30, edge_n=3):
        img = np.full((900, 400, 3), 255, np.uint8)
        def glyph(x, y):
            img[y:y + 40, x - 20:x + 20] = 0
            img[y + 8:y + 32, x - 12:x + 12] = 255
        for x in (132, 204, 276, 348):
            for i in range(16):
                glyph(x, 30 + 50 * i)
        for i in range(edge_n):
            glyph(60, edge_top + 50 * i)
        cols = [Column(x1=x - 20, x2=x + 20, y1=30, y2=820, peak=x, rgb=(0, 0, 0), n=16, halo=(255, 255, 255))
                for x in (132, 204, 276, 348)]
        return img, cols

    def test_finds_short_column_one_step_away(self):
        got = short_edges(*self.page(), 44)
        self.assertEqual([(c.n, c.y1, c.y2) for c in got], [(3, 30, 170)])
        self.assertLess(abs(got[0].peak - 60), 4)

    def test_ignores_blank_single_and_lower_marks(self):
        for kw in ({"edge_n": 0}, {"edge_n": 1}, {"edge_top": 400}):
            self.assertEqual(short_edges(*self.page(**kw), 44), [], kw)

    def test_kept_only_when_both_readers_agree(self):
        img, cols = self.page()

        class Ocr:
            def __init__(self, alt):
                self.alt = alt

            def read_pair(self, crop):
                return "ううん", self.alt

        pipe = object.__new__(Pipeline)
        for alt, text, n in (("ううん", "本文ううん", 5), ("かきく", "本文", 4)):
            r = Region(id=0, kind="free_text", box=[0, 0, 400, 900])
            r.cols = [[c.x1, c.y1, c.x2, c.y2] for c in reversed(cols)]
            got = pipe._read_edges(Image.fromarray(img), r, cols, 44, ("本文", "本文"), Ocr(alt))
            self.assertEqual((got[0], len(r.cols)), (text, n))

    def test_single_letter_needs_a_mark(self):
        img, cols = self.page()
        pipe = object.__new__(Pipeline)
        for short, tall, text in (("か!!」", "か!!」", "本文か!!」"), ("ら", "ら……", "本文ら……"), ("ら", "ら", "本文")):
            class Ocr:
                def read_pair(self, crop):
                    return (tall, tall) if crop.height > 200 else (short, short)
            r = Region(id=0, kind="free_text", box=[0, 0, 400, 900])
            r.cols = [[c.x1, c.y1, c.x2, c.y2] for c in reversed(cols)]
            self.assertEqual(pipe._read_edges(Image.fromarray(img), r, cols, 44, ("本文", "本文"), Ocr())[0], text)


class ManyColumns(unittest.TestCase):
    """열이 열 줄을 넘는 대사는 통째로 못 읽는다. 열마다 잘 읽고도 버려 원문이 남던 것."""

    def block(self, turned):
        img = np.full((700, 700, 3), 255, np.uint8)
        for c in range(9):                          # 세로쓰기: 열 사이(70)가 글자 사이(46)보다 넓다
            for i in range(14 - c % 3):
                y, x = 20 + 46 * i, 40 + 70 * c
                img[y:y + 40, x:x + 40] = 0
                img[y + 12:y + 28, x + 12:x + 28] = 255
        return np.ascontiguousarray(img.transpose(1, 0, 2)) if turned else img

    def test_only_upright_text_stands_in_columns(self):
        self.assertTrue(stands_in_columns(self.block(False)))
        self.assertFalse(stands_in_columns(self.block(True)))

    def test_rescue_needs_failed_whole_and_sure_columns(self):
        from skaldi.ocr import columns_rescue
        good = "面白くないだろう。でも役に立てば考えてやるよ"
        self.assertTrue(columns_rescue((good, good), 0.09))
        self.assertFalse(columns_rescue((good, good), 0.7))         # 통째로도 꽤 읽혔으면 원래 기준을 따른다
        self.assertFalse(columns_rescue((good, good[::-1]), 0.09))


class Relight(unittest.TestCase):
    """비치는 말풍선을 밝게 고칠 때 진한 초록 글자를 테두리 선으로 보고 되살리던 것."""

    def test_green_strokes_do_not_come_back(self):
        pale, green = (205, 190, 200), (19, 88, 33)
        before = np.full((200, 200, 3), pale, np.uint8)
        before[90:110, 90:110] = green
        before[20:180, 20:24] = 0                   # 테두리 선은 되살려야 한다
        mask = np.zeros((200, 200), np.uint8)
        mask[15:185, 15:150] = 255
        after = before.copy()
        after[mask > 0] = (60, 60, 60)              # 메운 자리가 검게 변했다
        r = Region(id=0, kind="bubble_text", box=[30, 30, 170, 170], bubble_box=[10, 10, 190, 190],
                   render=True, erase="lama", text_rgb=[20, 90, 33])
        page = Page(source="", width=200, height=200, regions=[r])
        fill = lambda img, m: np.where(m[..., None] > 0, np.array(pale, np.uint8), img).astype(np.uint8)  # noqa: E731
        with mock.patch("skaldi.erase.text_mask", return_value=np.zeros((200, 200), np.uint8)), \
                mock.patch.object(Eraser, "_lama_run", side_effect=fill):
            Eraser(load_config(None))._relight(before, after, mask, page)
        self.assertLess(np.abs(after[100, 100].astype(int) - pale).max(), 20)
        self.assertLess(after[100, 22].max(), 30)


class ShortTint(unittest.TestCase):
    """서너 글자짜리 보라·파랑 글씨가 검정으로 그려지던 것."""

    def page(self, color, border=True):
        img = np.full((300, 110, 3), 255, np.uint8)
        if border:                                  # 좁은 말풍선의 검은 테두리가 상자에 걸린다
            img[:, :6] = img[:, -6:] = 0
        for i in range(3):
            y = 40 + 80 * i
            img[y:y + 50, 30:80] = color
            img[y + 10:y + 40, 40:70] = 255
        return img

    def color(self, img):
        from skaldi.erase import _columns_color
        r = Region(id=0, kind="bubble_text", box=[0, 0, 110, 300])
        with mock.patch("skaldi.erase.find_columns", return_value=([], 0.0)):
            _columns_color(img, r)
        return r.text_rgb

    def test_dark_tints_keep_their_color(self):
        for c in ((97, 4, 134), (5, 30, 198)):
            got = self.color(self.page(c))
            self.assertLess(max(abs(a - b) for a, b in zip(got, c)), 12, got)

    def test_black_stays_black(self):
        self.assertEqual(self.color(self.page((0, 0, 0), border=False)), [0, 0, 0])
        img = self.page((0, 0, 0), border=False)
        img[8:30, 40:60] = (200, 30, 30)            # 옆에 붉은 그림이 조금 있어도 글자는 검다
        self.assertNotEqual(self.color(img), [200, 30, 30])


class HandFont(unittest.TestCase):
    """손글씨 대사는 학교안심 민들레홀씨를 굵혀 그린다."""

    def drawn(self, bold, text="용사님"):
        from skaldi.config import load_config
        from skaldi.render.pillow_renderer import PillowRenderer
        cfg = load_config(None)
        cfg.render.font_bold = {"hand": bold}
        pr = PillowRenderer(cfg)
        path, _ = pr.pick_font(Region(id=0, kind="bubble_text", box=[0, 0, 9, 9], handwritten=True))
        edge, fill = Image.new("L", (400, 120)), Image.new("L", (400, 120))
        end = pr._glyph_masks(edge, fill, 20, 20, text, path, 50, 4)
        return path, np.asarray(edge).astype(int), np.asarray(fill).astype(int), end

    def test_bolder_strokes_keep_outline_and_width(self):
        path, edge0, fill0, end0 = self.drawn(0.0)
        _, edge1, fill1, end1 = self.drawn(0.016)
        self.assertIn("Mindeulleholssi", path)
        self.assertGreater(fill1.sum(), 1.15 * fill0.sum())
        self.assertGreater(edge1.sum(), edge0.sum())            # 흰 외곽선도 같이 밀려나 얇아지지 않는다
        self.assertEqual(end0, end1)

    def test_missing_syllables_use_fallback(self):
        from skaldi.textfit import split_runs
        path = self.drawn(0.016)[0]
        runs = split_runs("가큥퓩♥", path, "fonts/NanumSquareRoundB.ttf")
        self.assertEqual([t for t, p in runs if p == path], ["가"])      # 하트도 둥근 모양을 쓰려고 대체 글꼴로 보낸다


class OneHandFont(unittest.TestCase):
    """외침·소리도 손글씨 대사와 같은 글꼴로 그린다. 붓글꼴로 따로 그려 한 책에 손글씨가 두 가지였다."""

    def test_shouts_follow_the_configured_hand_font(self):
        from skaldi import letter_local as LL
        from skaldi import lettering as LT
        path, hand = LT.hand_font(load_config(None))
        self.assertIn("Mindeulleholssi", path)
        fonts = {hand: path, LT.HEART_FONT: "fonts/sfx/Jua-Regular.ttf", LL.PLAIN_FONT: "fonts/NanumSquareRoundR.ttf"}
        d = {"style": "hand", "box": [0, 0, 100, 400], "fill": None}
        us = [("가", True), ("큥", False), ("♥", True)]
        svg = LL.region_svg(d, us, fonts, {"bold": False, "pos": [[100, 0]] * 3}, "", hand=hand, least=0.032)
        used = [t.split('"')[0] for t in svg.split('font-family="')[1:]]
        self.assertEqual(used, [hand, LL.PLAIN_FONT, LT.HEART_FONT])     # 없는 글자와 하트는 다른 글꼴이 맡는다


class ReviewGuard(unittest.TestCase):
    JA = "昨日の夜は雨が降っていたので、みんなで家の中で本を読んで過ごしました。とても楽しかったです。"

    def apply(self, ja, conf):
        r = Region(id=1, kind="bubble_text", box=[0, 0, 9, 9], text_ja=self.JA, text_ko="원래 번역", ocr_alt=self.JA, ocr_conf=conf)
        page = Page(source="x", width=10, height=10, regions=[r])
        apply_review(CFG, page, ReviewResult(fixes=[{"id": 1, "ja": ja, "ko": "새 번역", "why": ""}]))
        return r, page

    def test_made_up_source_is_dropped(self):
        r, page = self.apply("XYZ" * 15, 0.9)
        self.assertEqual((r.text_ko, r.text_ja), ("원래 번역", self.JA))
        self.assertTrue(page.warnings)

    def test_close_or_unsure_reading_is_kept(self):
        self.assertEqual(self.apply(self.JA.replace("雨", "雪"), 0.9)[0].text_ko, "새 번역")
        self.assertEqual(self.apply("XYZ" * 15, 0.3)[0].text_ko, "새 번역")     # 두 판독이 달랐으면 검수를 믿는다


if __name__ == "__main__":
    unittest.main()
