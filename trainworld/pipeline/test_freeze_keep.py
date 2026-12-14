"""Release holds and published prefixes protect freezes from rotation."""
import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
import freeze  # noqa: E402
from test_freeze_carry import Scratch  # noqa: E402


class FreezeKeep(Scratch):
    def names(self):
        return sorted(p.name for p in freeze.freezes(self.r.p))

    def test_kept_oldest_survives_rotation_until_cleared(self):
        oldest = self.r.freeze()
        self.r.freeze()
        self.r.freeze()
        freeze.keep(self.r.p, oldest.name, "v0.5")
        self.r.freeze()
        self.assertEqual(len(self.names()), 4)
        self.assertIn(oldest.name, self.names())
        self.assertEqual(freeze.rotated(freeze.freezes(self.r.p)), [])
        freeze.keep(self.r.p, oldest.name, None)
        self.assertEqual([p.name for p in freeze.rotated(freeze.freezes(self.r.p))], [oldest.name])
        self.r.freeze()
        self.assertNotIn(oldest.name, self.names())

    def test_keep_refuses_missing_stamp_and_empty_why(self):
        one = self.r.freeze()
        with self.assertRaises(SystemExit):
            freeze.keep(self.r.p, "20000101-000000", "x")
        with self.assertRaises(SystemExit):
            freeze.keep(self.r.p, one.name, "  ")
        self.assertNotIn("kept", freeze.read_manifest(Path(one)))

    def test_mark_shows_in_manifest_and_leaves_check_clean(self):
        one = self.r.freeze()
        freeze.keep(self.r.p, one.name, "v0.5")
        self.assertEqual(freeze.read_manifest(one)["kept"]["why"], "v0.5")
        self.assertEqual(freeze.check(one), [])

    def test_served_reads_committed_pages_only(self):
        self.assertEqual(freeze.served(), {})
        self.assertIn("no published page", freeze.published(self.r.p)[2])
        freeze.WEBSITE.mkdir()
        html = '<meta name="tw-data" content="https://data.example/trainworld/2026-12-13/" />'
        with mock.patch.object(freeze, "git", side_effect=["", html]) as git:
            self.assertEqual(freeze.served(), {"beta": "2026-12-13"})
            self.assertEqual(git.call_args_list, [
                mock.call(freeze.WEBSITE, "show", "HEAD:trainsworld/index.html"),
                mock.call(freeze.WEBSITE, "show", "HEAD:trainsworld/beta/index.html")])

    def test_unreadable_site_protects_all_uploads_until_pages_return(self):
        first, second, unmarked = self.frozen(), self.frozen(), self.frozen()
        freeze.mark_uploaded(first, "2026-12-13")
        freeze.mark_uploaded(second, "2026-12-13b")
        freeze.WEBSITE.mkdir()
        with mock.patch.object(freeze, "git", side_effect=PermissionError("unreadable")):
            for _ in range(freeze.KEEP):
                self.frozen()
        self.assertTrue(first.exists())
        self.assertTrue(second.exists())
        self.assertFalse(unmarked.exists())
        with mock.patch.object(freeze, "served", return_value={"live": "2026-12-13b"}):
            self.frozen()
        self.assertFalse(first.exists())
        self.assertTrue(second.exists())

    def test_suffixed_prefix_sorts_after_same_day_and_warns_when_missing(self):
        first, second = self.frozen(), self.frozen()
        pages = {"live": "2026-12-13", "beta": "2026-12-13b"}
        freeze.mark_uploaded(first, pages["live"])
        with mock.patch.object(freeze, "served", return_value=pages):
            channels, latest, warning = freeze.published(self.r.p)
            self.assertEqual(list(channels), ["beta", "live"])
            self.assertEqual(latest, first)
            self.assertIn("beta's 2026-12-13b has no freeze", warning)
            freeze.mark_uploaded(second, pages["beta"])
            self.assertEqual(freeze.published(self.r.p)[1:], (second, ""))
            pages["beta"] = "2026-12-99b"
            self.assertEqual(freeze.published(self.r.p)[1:], (first, ""))

    def test_upload_normalizes_prefix_and_preserves_hold(self):
        path = self.frozen()
        hold = freeze.keep(self.r.p, path.name, "release")
        freeze.mark_uploaded(str(path), "/2026-12-13/")
        self.assertEqual(freeze.read_manifest(str(path))["kept"], hold)
        freeze.keep(self.r.p, path.name, None)
        with self.assertRaises(ValueError):
            freeze.mark_uploaded(path, "///")
        self.assertEqual(freeze.read_manifest(path)["uploaded"], ["2026-12-13"])

    def test_published_survives_until_pages_move(self):
        first, second = self.frozen(), self.frozen()
        args = ["--root", str(self.r.p)]
        pages = {"live": "2026-11-25", "beta": "2026-12-13"}
        with mock.patch.object(freeze, "served", return_value=pages), contextlib.redirect_stdout(io.StringIO()) as output:
            freeze.mark_uploaded(first, "2026-12-12")
            freeze.main(["uploaded", first.name, pages["beta"], *args])
            freeze.mark_uploaded(first, pages["beta"])
            self.assertEqual(freeze.read_manifest(first)["uploaded"], ["2026-12-12", "2026-12-13"])
            self.assertEqual(freeze.published(self.r.p)[1:], (first, ""))
            freeze.mark_uploaded(second, pages["live"])
            for _ in range(freeze.KEEP):
                self.frozen()
            channels, latest, warning = freeze.published(self.r.p)
            self.assertEqual(list(channels), ["beta", "live"])
            self.assertEqual((latest, warning), (first, ""))
            self.assertEqual(channels["live"][1], second)
            freeze.main(["list", *args])
            self.assertIn("published (beta 2026-12-13)", output.getvalue())
            pages["beta"] = "2026-12-14"
            self.frozen()
            self.assertFalse(first.exists())
            _, latest, warning = freeze.published(self.r.p)
            self.assertEqual(latest, second)
            self.assertIn("beta's 2026-12-14 has no freeze", warning)
            self.assertIn("live's 2026-11-25", warning)
            pages["live"] = "custom"
            channels, latest, warning = freeze.published(self.r.p)
            self.assertEqual(list(channels), ["beta", "live"])
            self.assertIsNone(latest)
            self.assertIn("custom", warning)
            self.assertIn("2026-12-14", warning)

    def test_changed_zones_includes_additions_and_retirements(self):
        first = self.frozen()
        self.r.registry("abcde")
        self.r.plan({z: "shipped" for z in "abcde"})
        second = self.frozen()
        self.assertIn("e", freeze.changed_zones(first, second))
        self.assertIn("e", freeze.changed_zones(second, first))

    def test_changed_zones_includes_non_header_change(self):
        first = self.frozen()
        path = self.r.p / "data/packs/b.places.json"
        path.unlink()
        path.write_text("[]\n", encoding="utf-8")
        self.assertEqual(freeze.changed_zones(str(first), str(self.frozen())), {"b"})


if __name__ == "__main__":
    unittest.main()
