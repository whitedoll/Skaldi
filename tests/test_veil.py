"""반투명 판 위의 외곽선 글씨 찾기·지우기·색. 합성 그림만 쓴다.

실행: .venv/Scripts/python.exe -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skaldi.config import load_config  # noqa: E402
from skaldi.erase import Eraser  # noqa: E402
from skaldi.page import Page, Region  # noqa: E402
from skaldi.render.pillow_renderer import PillowRenderer  # noqa: E402
from skaldi.translate import _prompt  # noqa: E402
from skaldi.veil import VEIL_NOTE, look, mark_veils, missed_veils, read_veil, veiled, write_box  # noqa: E402

CFG = load_config(None)
FONT = ImageFont.truetype(str(CFG.abs(CFG.paths.font)), 90)
PINK, MAGENTA, BOX = (250, 120, 198), (209, 11, 137), [310, 210, 450, 640]


def page_of(fill, edge, plate, bg=(230, 120, 240)):
    """판 하나에 세로로 네 글자를 쓴 800×1600 그림."""
    img = Image.new("RGB", (800, 1600), bg)
    d = ImageDraw.Draw(img)
    d.rectangle([290, 190, 470, 660], fill=plate, outline=(0, 0, 0), width=5)
    for i, c in enumerate("가나다라"):
        d.text((335, 210 + 105 * i), c, font=FONT, fill=fill, stroke_width=7, stroke_fill=edge)
    return img


def strokes(img, color):
    return (np.abs(np.asarray(img).astype(int) - color).max(2) < 30).sum()


class Reader:
    """정해 둔 판독을 차례로 돌려주는 가짜 OCR."""
    def __init__(self, *pairs):
        self.pairs, self.seen = pairs, []

    def read_pair(self, img):
        self.seen.append(np.asarray(img.convert("L")))
        return self.pairs[len(self.seen) - 1]


class Veil(unittest.TestCase):
    def test_reads_by_majority(self):
        rgb = np.asarray(self.dark())
        ocr = Reader(("ぶひいいッ", "ぶんい"), ("ぶひいいい", "ぶん"), ("ぶひいいッ", "ぶ"), ("ぶひいいッ", "ぶん"), ("ぶひ", ""), ("いん", ""))
        (text, _), _, others = read_veil(ocr, rgb, veiled(rgb, BOX), ("ぶ", "ぶい"))
        self.assertEqual(text, "ぶひいいッ")
        self.assertIn("ぶひいん", others)                       # 두 열로 나눠 읽은 것
        g = ocr.seen[0]                                        # 판과 외곽선은 희고 획만 검다
        self.assertEqual(g[0, 0], 255)
        self.assertLess((g < 128).mean(), 0.5)
        self.assertGreater((g < 128).sum(), 0.8 * strokes(self.dark(), PINK))

    def test_dark_art_is_not_a_plate(self):
        art = np.asarray(page_of(PINK, (0, 0, 0), (62, 48, 66), bg=(62, 48, 66)))
        self.assertEqual(missed_veils(art, [], [(BOX, False)]), [])
        self.assertEqual(len(missed_veils(np.asarray(self.dark()), [], [(BOX, False)])), 1)

    def test_light_plate_only_when_added(self):
        rgb = np.asarray(page_of(MAGENTA, (255, 255, 255), (240, 225, 235), bg=(240, 225, 235)))
        self.assertIsNone(look(rgb, Region(id=0, kind="bubble_text", box=BOX)))
        v = look(rgb, Region(id=0, kind="bubble_text", box=BOX, notes=VEIL_NOTE))
        self.assertGreater(write_box(v)[0], v.box[0])

    def test_other_readings_reach_prompt(self):
        r = Region(id=0, kind="bubble_text", box=BOX, text_ja="ゴンゴ", readings=["マンゴ"])
        self.assertIn("マンゴ", _prompt([r]))
        self.assertNotIn("다른 판독", _prompt([r.model_copy(update={"readings": []})]))

    def dark(self):
        return page_of(PINK, (0, 0, 0), (62, 48, 66))

    def test_finds_strokes_and_color(self):
        img = self.dark()
        v = veiled(np.asarray(img), BOX)
        self.assertLess(np.abs(np.subtract(v.fill, PINK)).max(), 12)
        self.assertEqual(v.outline, [0, 0, 0])
        self.assertTrue(v.mask[np.abs(np.asarray(img).astype(int) - PINK).max(2) < 30].all())
        self.assertLess(v.mask[190:660, 290:470].mean(), 0.9)      # 판까지 지우지 않는다

    def test_takes_stroke_sticking_out_of_box(self):
        img = self.dark()
        ImageDraw.Draw(img).ellipse([420, 420, 465, 465], fill=PINK, outline=(0, 0, 0), width=7)
        box = [310, 210, 430, 640]
        self.assertTrue(veiled(np.asarray(img), box).mask[442, 455])
        edge = np.asarray(img.crop((0, 0, 452, 1600)))             # 쪽 끝에서 잘린 것도 지운다
        self.assertTrue(veiled(edge, box).mask[442, 450])

    def test_light_plate_needs_light(self):
        a = np.asarray(page_of(MAGENTA, (255, 255, 255), (222, 218, 226)))
        self.assertIsNone(veiled(a, BOX))
        self.assertEqual(veiled(a, BOX, light=True).outline, [255, 255, 255])

    def test_ignores_ordinary_text(self):
        for fill, edge, plate in (((0, 0, 0), (255, 255, 255), (255, 255, 255)),      # 말풍선의 검은 글
                                  ((255, 255, 255), (0, 0, 0), (90, 90, 90)),          # 회색 위의 흰 글
                                  (PINK, (255, 255, 255), (62, 48, 66))):              # 흰 외곽선
            self.assertIsNone(veiled(np.asarray(page_of(fill, edge, plate)), BOX))

    def test_missed_and_partial_box(self):
        a = np.asarray(self.dark())
        self.assertEqual(len(missed_veils(a, [], [(BOX, False), (BOX, True)])), 1)
        r = Region(id=0, kind="bubble_text", box=[310, 210, 450, 500])
        self.assertEqual(missed_veils(a, [r], [(BOX, False)]), [])
        self.assertGreater(r.box[3], 600)
        light = np.asarray(page_of(MAGENTA, (255, 255, 255), (222, 218, 226)))
        self.assertEqual(missed_veils(light, [], [(BOX, False)]), [])      # 효과음으로 본 밝은 판은 안 받는다
        self.assertEqual(len(missed_veils(light, [], [(BOX, True)])), 1)

    def draw(self, img, **kw):
        r = Region(id=0, kind="bubble_text", box=BOX, text_ja="おほんぉ", text_ko="오호옥", category="filler",
                   render=False, erase="none", **kw)
        page = Page(source="x", width=img.width, height=img.height, regions=[r])
        self.assertEqual(mark_veils(page, np.asarray(img)), 1)
        eraser = Eraser(CFG)
        plate = tuple(img.getpixel((300, 600)))

        def fill(a, mask):
            out = a.copy()
            out[mask > 0] = plate
            return out
        eraser._inpaint = fill
        clean = eraser.clean(img, page)
        return r, clean, PillowRenderer(CFG).render(clean, img, page)

    def test_erases_strokes_and_writes_in_source_color(self):
        for img, color, kw in ((self.dark(), PINK, {"lettering": "svg", "color_fix": [0, 0, 0]}),
                               (page_of(MAGENTA, (255, 255, 255), (222, 218, 226)), MAGENTA, {"notes": VEIL_NOTE})):
            r, clean, out = self.draw(img, **kw)
            self.assertEqual(strokes(clean, color), 0)
            self.assertEqual(clean.getpixel((300, 600)), img.getpixel((300, 600)))
            self.assertGreater(strokes(out, color), 1000)
            self.assertFalse(r.overflow)


if __name__ == "__main__":
    unittest.main()
