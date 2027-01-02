"""T-7482: a beta goes out only under its own series' name, a good one verifies, and a retired one sends its players to the main game.
T-7567: a publish stops before the website when its data on R2 fails the check, uploaded now or before.

    venv/Scripts/python.exe -m unittest trainworld/tools/test_deploy_beta.py
"""
import contextlib
import gzip
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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

    def test_verify_reads_the_whole_page(self):
        page = '<meta name="tw-channel" content="beta">/v9/' + " " * 5000 + '<script src="./assets/x.js"></script>'
        site = {"": page, "assets/x.js": "1", "builds.json": '{"builds": [], "unranked": ["b1"]}', "beta.json": '{"active": true}'}
        self.assertTrue(self.verified(site, "text/javascript"))
        self.assertFalse(self.verified(site, "text/html"), "a script served as a page fails the step")

    def verified(self, site, script_type):
        """verify() of a beta page made of `site`, with every data file on R2 as it should be."""
        def urlopen(req, timeout):
            cors = {"Access-Control-Allow-Origin": "*", "Cache-Control": "immutable"}
            if req.full_url.startswith(deploy.page_url_for("beta")):
                name = req.full_url.removeprefix(deploy.page_url_for("beta")).partition("?")[0]
                status, headers, body = 200, {"Content-Type": script_type}, site[name].encode()
            elif req.full_url.endswith("nyc.json"):
                status, headers, body = 200, {**cors, "Content-Encoding": "gzip"}, gzip.compress(b'{"bin_gz": {}}')
            else:
                status, headers, body = 206 if req.has_header("Range") else 200, cors, b"\x1f\x8b"
            r = mock.MagicMock(status=status, headers=headers, read=io.BytesIO(body).read)
            r.__enter__.return_value = r
            return r

        with tempfile.TemporaryDirectory() as d:
            folder = Path(d, *deploy.site_dir_for("beta").split("/"))
            folder.mkdir(parents=True)
            Path(folder, "builds.json").write_text(site["builds.json"], encoding="utf-8")
            with mock.patch.object(deploy.freeze, "WEBSITE", d), mock.patch.object(deploy.urllib.request, "urlopen", urlopen), \
                    mock.patch.object(deploy, "served_header", return_value={"bin_gz": {"parts": []}}), \
                    mock.patch.object(deploy, "range_through_members", return_value=(True, "")), \
                    mock.patch.object(deploy, "detours_by_range", return_value=(True, "")), \
                    contextlib.redirect_stdout(io.StringIO()):
                return not deploy.verify("v9", True, "beta")

    def publish(self, *checks, flags=("--smoked",), frozen=None, fake_offline=True):
        """main() with the uploads and website steps faked and the data check answering `checks` in turn (none: the real
        check, with nothing to fetch): (exit code, output, website steps run, checks made). `self.staged`: what is left of
        the upload's copies under the prefixes v8 and v9. With `frozen`, recording the upload fails."""
        info = {"commit": "c", "repo": "r", "app": "a", "zones": 1, "site": [], "data": [], "frozen": frozen}
        website = ("copy_site", "write_redirects", "record_release")
        fakes = {"preflight": ([], [], info), "summary": None, "remote_versions": [], "r2_terrain_count": 0,
                 "stage_bins": "bin", "stage_gz": "gz", "run": 0, **dict.fromkeys(website)}
        if fake_offline:
            fakes["publish_offline_list"] = 0
        out, code = io.StringIO(), 0
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(out), \
                mock.patch.multiple(deploy, **{k: mock.Mock(return_value=v) for k, v in fakes.items()}), \
                mock.patch.object(deploy.shutil, "which", return_value="rclone"), mock.patch.object(deploy.time, "sleep"), \
                mock.patch.object(deploy, "fetch", side_effect=OSError("not there")), \
                mock.patch.object(deploy, "verify", side_effect=checks or deploy.verify) as verify, \
                mock.patch.object(deploy, "MAPS", d), mock.patch.object(deploy, "STAGE", os.path.join(d, "publish")), \
                mock.patch.object(deploy.freeze, "mark_uploaded", side_effect=OSError("busy")), \
                mock.patch.object(sys, "argv", ["deploy.py", "--version", "v9", "--dist", d, "--channel", "live", *flags]):
            for half in ("v8/bin", "v8/gz", "v9/bin", "v9/gz"):
                Path(d, "publish", half).mkdir(parents=True)
                Path(d, "publish", half, "nyc").write_text("x", encoding="utf-8")
            try:
                deploy.main()
            except SystemExit as e:
                code = e.code
            self.staged = sorted(p.parent.relative_to(Path(d, "publish")).as_posix() for p in Path(d, "publish").rglob("nyc"))
            steps = [k for k in website if getattr(deploy, k).called]
        return code, out.getvalue(), steps, verify.call_count

    def test_failed_data_stops_the_publish(self):
        for flags in (("--smoked",), ("--smoked", "--skip-data")):
            with self.subTest(flags=flags):
                code, out, steps, tries = self.publish(flags=flags)
                self.assertEqual((code, steps, tries), (1, [], 2))
                self.assertIn(f"  - {deploy.PUBLIC}/v9/market-drives.bin\n", out)
                self.assertNotIn("git -C", out)

    def test_good_or_late_data_goes_on(self):
        for checks in ([[]], [["a.bin"], []]):
            code, out, steps, tries = self.publish(*checks)
            self.assertEqual((code, len(steps), tries), (0, 3, len(checks)))
            self.assertIn("git -C ../website push", out)

    def test_a_good_upload_removes_its_copy(self):
        """docs/orchestrator/publish.md "Publishing the game"."""
        everything = ["v8/bin", "v8/gz", "v9/bin", "v9/gz"]
        self.publish([])
        self.assertEqual(self.staged, everything[:2])
        self.publish([], flags=("--smoked", "--data-prefix", "v8"))
        self.assertEqual(self.staged, everything[2:], "the data's prefix, not the version")
        for why, checks, kw in (("the data check failed", (["a.bin"], ["a.bin"]), {}),
                                ("the freeze was not recorded", ([],), {"frozen": {"freeze": "x", "stamp": "s"}}),
                                ("nothing was uploaded", ([],), {"flags": ("--smoked", "--skip-data")}),
                                ("dry run", (), {"flags": ("--dry-run",)})):
            with self.subTest(why):
                self.publish(*checks, **kw)
                self.assertEqual(self.staged, everything)

    def test_a_dry_run_checks_nothing(self):
        code, out, _, tries = self.publish(flags=("--dry-run",))
        self.assertEqual((code, tries), (0, 0))
        self.assertIn("git -C ../website push", out)

    def test_offline_list_failure_does_not_stop_publish(self):
        import offline_list
        err = ValueError("layer 'map' is missing 1 zone(s): newz")
        everything = ["v8/bin", "v8/gz", "v9/bin", "v9/gz"]
        for label, checks, flags, target in (
            ("live", ([],), ("--smoked",), "build_manifest"),
            ("dry-run", (), ("--dry-run",), "check_layers"),
        ):
            with self.subTest(label), mock.patch.object(offline_list, target, side_effect=err):
                code, out, steps, _ = self.publish(*checks, flags=flags, fake_offline=False)
                self.assertEqual((code, len(steps)), (0, 3))
                self.assertEqual(self.staged, everything, "bin and gz survive so the retry command works")
                self.assertIn("NO OFFLINE LIST", out)
                self.assertIn("layer 'map' is missing", out)
                self.assertIn("offline_list.py build", out)
                self.assertIn("--layers-dir", out)
                self.assertIn("copyto", out)
                self.assertIn("Content-Encoding: gzip", out)
                self.assertIn("Cache-Control: public, max-age=300", out)
                self.assertIn("git -C ../website push", out)


if __name__ == "__main__":
    unittest.main()
