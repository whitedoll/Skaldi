"""목차·인물 소개처럼 어두운 바탕에 가로로 쓴 흰 글의 크기와 자리, 검수가 바꿔치기한 원문 거르기. 합성 그림만 쓴다.

실행: .venv/Scripts/python.exe -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skaldi.columns import light_row_height  # noqa: E402
from skaldi.config import load_config  # noqa: E402
from skaldi.erase import _separate_leftovers  # noqa: E402
from skaldi.page import Page, Region  # noqa: E402
from skaldi.render.pillow_renderer import PillowRenderer  # noqa: E402
from skaldi.review import ReviewResult, apply_review  # noqa: E402
from skaldi.rows import find_rows  # noqa: E402

CFG = load_config(None)
FONT = ImageFont.truetype(str(CFG.abs(CFG.paths.font)), 60)
GRAY = (100, 100, 104)


def toc(texts, bg=GRAY, fill="white", rule=True, **kw):
    """한 줄 또는 여러 줄짜리 항목을 밑줄과 함께 차례로 쓴 목차와 항목마다의 상자."""
    img = Image.new("RGB", (1500, 220 * len(texts) + 40), bg)
    d, boxes = ImageDraw.Draw(img), []
    for i, t in enumerate(texts):
        top = 30 + 220 * i
        d.multiline_text((60, top), t, font=FONT, fill=fill, spacing=14, **kw)
        bottom = top + 76 * (t.count("\n") + 1)
        if rule:
            d.rectangle([50, bottom + 2, 1440, bottom + 8], fill=fill)
        boxes.append([30, top - 20, 1460, bottom + 20])
    return img, boxes


ITEMS = ["가나다라 자차카타 가너더러", "저처 가나 다라", "가나다라 자차카타 가너더러 저처\n가나다라 자차"]


class LightRows(unittest.TestCase):
    def test_same_size_for_same_source_size(self):
        img, boxes = toc(ITEMS)
        page = Page(source="x", width=img.width, height=img.height, regions=[
            Region(id=i, kind="free_text", box=b, category="label", text_ja="あ" * n, text_ko="가나 다라")
            for i, (b, n) in enumerate(zip(boxes, (40, 6, 12)))])
        r = PillowRenderer(CFG)
        r._measure_source(page.regions, 50, img)
        sizes = [x.src_font_size for x in page.regions]
        self.assertLessEqual(max(sizes) - min(sizes), 6, sizes)
        self.assertTrue(40 <= min(sizes) <= 62, sizes)

    def test_page_number_matches_its_line(self):
        # 굵은 숫자만 잰다. 가는 숫자는 속의 빈자리가 커서 외곽선을 두른 검은 글씨와 안 갈려 예전처럼 어림한다
        img, (box,) = toc(["P150"], rule=False, stroke_width=3)
        r = Region(id=0, kind="free_text", box=[30, box[1], 330, box[3]], category="label", text_ja="P150", text_ko="P150")
        PillowRenderer(CFG)._measure_source([r], 50, img)
        self.assertTrue(54 <= r.src_font_size <= 68, r.src_font_size)

    def test_gray_background_is_not_dark_text(self):
        img, boxes = toc(ITEMS)
        for b in boxes:
            self.assertIsNone(find_rows(np.asarray(img), b))

    def test_outlined_dark_text_is_not_light(self):
        img, boxes = toc(ITEMS, fill="black", rule=False, stroke_width=5, stroke_fill="white")
        for x1, y1, x2, y2 in boxes:
            self.assertIsNone(light_row_height(np.asarray(img)[y1:y2, x1:x2]))

    def test_vertical_text_is_not_rows(self):
        img = Image.new("RGB", (620, 620), GRAY)
        d = ImageDraw.Draw(img)
        for i in range(5):
            for k in range(8):
                d.text((40 + 115 * i, 20 + 74 * k), "가나다라자차카타"[(i + k) % 8], font=FONT, fill="white")
        self.assertIsNone(light_row_height(np.asarray(img)))


class Separate(unittest.TestCase):
    def pair(self, a, b):
        rs = [Region(id=i, kind="free_text", box=x, target_box=list(x)) for i, x in enumerate((a, b))]
        _separate_leftovers(rs)
        return [r.target_box for r in rs]

    def test_title_over_body_keeps_width(self):
        a, b = self.pair([964, 172, 1971, 338], [948, 333, 2006, 903])
        self.assertEqual((a[0], a[2], b[0], b[2]), (964, 1971, 948, 2006))
        self.assertLessEqual(a[3], b[1])

    def test_side_by_side_still_splits_sideways(self):
        a, b = self.pair([100, 100, 320, 700], [300, 120, 500, 720])
        self.assertLessEqual(a[2], b[0])
        self.assertEqual((a[1], a[3]), (100, 700))


class Swapped(unittest.TestCase):
    def apply(self, ja, conf, new):
        r = Region(id=1, kind="free_text", box=[0, 0, 100, 50], category="label", text_ja=ja, ocr_alt=ja, ocr_conf=conf,
                   text_ko="원래 번역")
        page = Page(source="x", width=100, height=100, regions=[r])
        apply_review(CFG, page, ReviewResult(fixes=[{"id": 1, "ja": new, "ko": "바뀐 번역"}]))
        return r.text_ko

    def test_short_line_replaced_by_other_text_is_dropped(self):
        self.assertEqual(self.apply("CHAP1後輩先生、学校の一日P003", 0.89, "「来てくれたんですね先輩、ついさっき着いたところです」"),
                         "원래 번역")

    def test_small_correction_and_short_cry_are_kept(self):
        self.assertEqual(self.apply("CHAP1後輩先生、学佼の一日P003", 0.89, "CHAP1後輩先生、学校の一日P003"), "바뀐 번역")
        self.assertEqual(self.apply("つおっ", 1.0, "うわっ"), "바뀐 번역")


if __name__ == "__main__":
    unittest.main()
