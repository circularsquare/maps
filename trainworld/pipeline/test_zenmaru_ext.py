"""T-5597: the extended Zen Maru Gothic carries every Vietnamese, Latin Extended-A and Romanian letter, and no glyph
reaches past the font's ascent or descent (MapLibre's glyph tiles may clip it there)."""
import io
import unittest

from fontTools.ttLib import TTFont

import zenmaru_ext as zx


@unittest.skipUnless(zx.SRC.exists(), "upstream Zen Maru Gothic not downloaded (pipeline/glyphs.py)")
class Extended(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        buf = io.BytesIO()
        zx.build().font.save(buf)          # saving recalculates head.yMax and yMin over every glyph
        buf.seek(0)
        cls.font = TTFont(buf)

    def test_every_letter_mapped(self):
        cmap = self.font.getBestCmap()
        missing = [f"U+{cp:04X} {chr(cp)}" for cp in zx.wanted() if cp not in cmap]
        self.assertEqual(missing, [])
        self.assertEqual(len(zx.wanted()), 134 + 128 + 4 - 8)

    def test_no_glyph_past_the_ceiling(self):
        head = self.font["head"]
        self.assertLessEqual(head.yMax, zx.ASCENT)
        self.assertGreaterEqual(head.yMin, zx.DESCENT)

    def test_named_apart_from_upstream(self):
        self.assertEqual(self.font["name"].getDebugName(1), zx.FAMILY)
        self.assertIn("Open Font License", self.font["name"].getDebugName(13))


if __name__ == "__main__":
    unittest.main()
