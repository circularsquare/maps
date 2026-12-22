"""T-7482: a beta goes out only under its own series' name, and a retired one sends its players to the main game.

    venv/Scripts/python.exe -m unittest trainworld/tools/test_deploy_beta.py
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deploy  # noqa: E402


def app_with(root, version, channel):
    for sub in ("ui", "game"):
        os.makedirs(os.path.join(root, "src", sub))
    Path(root, "src", "ui", "updates.ts").write_text(f'  {{\n    version: "{version}",\n  }},\n    version: "v0.1",\n', encoding="utf-8")
    Path(root, "src", "game", "trackBuild.ts").write_text(f'export const BETA_CHANNEL = "{channel}";\n' if channel else "", encoding="utf-8")
    return root


class DeployBeta(unittest.TestCase):
    def refusal(self, version, channel):
        with tempfile.TemporaryDirectory() as d:
            return deploy.beta_refusal(app_with(d, version, channel))

    def test_series(self):
        self.assertIsNone(self.refusal("v0.6", "beta-0.6"))
        self.assertIsNone(self.refusal("v0.6.0.2", "beta-0.6"))
        self.assertIsNone(self.refusal("v0.5.0.7", None), "the 0.5 release code names no series")
        self.assertIn("v0.5.0.7", self.refusal("v0.5.0.7", "beta-0.6"))
        self.assertIsNotNone(self.refusal("v0.6", "next"), "a name that does not parse is refused")

    def test_this_code_names_a_series(self):
        code = Path(deploy.TW, "app", "src", "game", "trackBuild.ts").read_text(encoding="utf-8")
        self.assertRegex(code, r'(?m)^export const BETA_CHANNEL = "beta-\d+\.\d+";')

    def test_retire(self):
        with tempfile.TemporaryDirectory() as d:
            page, asset = Path(d, "index.html"), Path(d, "assets", "x.js")
            asset.parent.mkdir()
            asset.write_text("1", encoding="utf-8")
            page.write_text("---\nsitemap: false\nkept: yes\n---\n<html></html>", encoding="utf-8")
            deploy.retire_beta(d, True)
            self.assertIn("<html></html>", page.read_text(encoding="utf-8"), "a dry run writes nothing")
            deploy.retire_beta(d, False)
            html = page.read_text(encoding="utf-8")
            self.assertTrue(html.startswith("---\nsitemap: false\nkept: yes\n---\n"))
            self.assertIn('location.replace("../" + location.search + location.hash)', html)
            self.assertEqual(json.loads(Path(d, "beta.json").read_text(encoding="utf-8")), {"active": False})
            self.assertTrue(asset.exists())


if __name__ == "__main__":
    unittest.main()
