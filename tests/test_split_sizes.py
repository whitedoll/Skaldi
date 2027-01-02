"""말하는 사람마다 나뉜 글(split_from 이 같다)의 크기를 맞추는지. 합성 그림만 쓴다.

실행: .venv/Scripts/python.exe -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skaldi.config import load_config  # noqa: E402
from skaldi.page import Page, Region  # noqa: E402
from skaldi.placement import Piece, _even, place  # noqa: E402

CFG = load_config(None)
FONT_PATH = str(CFG.abs(CFG.paths.font))
FONT = ImageFont.truetype(FONT_PATH, 40)


class SplitSizes(unittest.TestCase):
    def sizes(self, split):
        """좁은 빈 칸에 짧은 말 둘과 긴 말 하나. 나머지 자리는 다른 글이 막는다."""
        clean = Image.new("RGB", (1000, 1400), "white")
        img, d = clean.copy(), None
        d = ImageDraw.Draw(img)
        regions = []
        for i, ko in enumerate(("가나 다라 마바사", "아자 차카타 파하", "가나다 라마바 사아자 차카타 파하가 나다라 " * 3)):
            x = 860 - 90 * i
            for k in range(12):
                d.text((x, 60 + 46 * k), "가나다라마바사아자차카타"[k], font=FONT, fill=(5, 5, 5))
            regions.append(Region(id=i, order=i, kind="free_text", category="dialogue", box=[x - 8, 50, x + 50, 625],
                                  text_ja="あ" * 12, text_ko=ko.strip(), split_from=split))
        walls = [Region(id=9, kind="bubble_text", box=b, bubble_box=b, text_ko="x") for b in ([0, 0, 560, 1400], [0, 520, 1000, 1400])]
        page = Page(source="x", width=1000, height=1400, regions=regions + walls)
        got = place(clean, img, page, regions, FONT_PATH, None, 1.2)
        self.assertEqual(len(got), 3)
        return [p.size for p in got]

    def test_pieces_of_one_block_share_a_size(self):
        apart, together = self.sizes(None), self.sizes(3)
        self.assertGreater(max(apart) - min(apart), 4, apart)       # 따로 두면 긴 말만 작아진다
        self.assertEqual(len(set(together)), 1, together)
        self.assertGreaterEqual(min(together), min(apart))          # 맞추느라 가장 작던 말까지 줄이지는 않는다

    def test_even_shrinks_in_place_and_keeps_shouts(self):
        def piece(size):
            return Piece(Region(id=0, kind="free_text", box=[0, 0, 9, 9]), "가", [0, 0, 9, 9], 40, size=size, lines=["가"],
                         at=(100, 100, 300, 160))
        a, b = piece(40), piece(36)
        _even([a, b])
        self.assertEqual((a.size, b.size), (36, 36))
        self.assertTrue(a.at[0] >= 100 and a.at[1] >= 100 and a.at[2] <= 300 and a.at[3] <= 160)
        a, b = piece(80), piece(36)
        _even([a, b])
        self.assertEqual(a.size, 80)


if __name__ == "__main__":
    unittest.main()
