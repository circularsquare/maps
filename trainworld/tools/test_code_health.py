"""Fix commit counting in code_health.py uses notes/landings.jsonl first and strict FIX_WORDS outside it.
    python -m unittest trainworld/tools/test_code_health.py"""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import code_health  # noqa: E402


class CodeHealthFixCountTest(unittest.TestCase):
    def test_logged_change_overrides_subject(self):
        landings = {
            "aaa111222": "feature",
            "bbb333444": "fix",
            "ccc555666": None,
        }
        self.assertFalse(code_health.is_fix_commit("aaa111222", "line no longer breaks; fix label", landings))
        self.assertTrue(code_health.is_fix_commit("bbb333444", "station panel keeps its scroll position", landings))
        self.assertFalse(code_health.is_fix_commit("ccc555666", "fix crash on load", landings))

    def test_prefix_match_either_length(self):
        landings = {"abcdef123": "fix", "123456789": "feature"}
        self.assertTrue(code_health.is_fix_commit("abcdef1", "plain subject", landings))
        self.assertTrue(code_health.is_fix_commit("ABCDEF1234567890", "plain subject", landings))
        self.assertFalse(code_health.is_fix_commit("1234567", "fix something", landings))
        self.assertFalse(code_health.is_fix_commit("123456789abcdef0", "fix something", landings))

    def test_outside_log_uses_fix_words(self):
        landings = {"aaa111222": "fix"}
        for subj in ("fix crash", "Fixes rounding", "fixed gap", "bug in save", "bugs found",
                     "avoid regression", "revert T-1", "Reverted change"):
            self.assertTrue(code_health.is_fix_commit("999000111", subj, landings), subj)
        for subj in ("no longer drops stops", "broken line alert", "broke tie rule",
                     "review findings applied", "fixing wording"):
            self.assertFalse(code_health.is_fix_commit("999000111", subj, landings), subj)

    def test_read_landings_resolves_common_dir_and_skips_bad_line(self):
        with tempfile.TemporaryDirectory() as main_dir:
            notes = os.path.join(main_dir, "trainworld", "notes")
            os.makedirs(notes)
            ledger = os.path.join(notes, "landings.jsonl")
            with open(ledger, "w", encoding="utf-8") as f:
                f.write(json.dumps({"commit": "AbCd12345", "change": "fix"}) + "\n")
                f.write("{torn line\n")
                f.write(json.dumps({"commit": "deadbeef0"}) + "\n")
            with mock.patch.object(code_health, "git", return_value=os.path.join(main_dir, ".git") + "\n"):
                err = io.StringIO()
                with redirect_stderr(err):
                    got = code_health.read_landings(os.path.join(main_dir, ".tw-trees", "t1"))
            self.assertEqual(got, {"abcd12345": "fix", "deadbeef0": None})
            self.assertIn("skipping bad JSON", err.getvalue())
        with tempfile.TemporaryDirectory() as empty_dir:
            with mock.patch.object(code_health, "git", return_value=".git\n"):
                self.assertEqual(code_health.read_landings(empty_dir), {})


if __name__ == "__main__":
    unittest.main()
