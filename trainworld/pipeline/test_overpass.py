"""An Overpass mirror can send HTML with HTTP 200."""
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import campus_outlines
import overpass


def response(body):
    r = requests.Response()
    r.status_code = 200
    r._content = body
    return r


class OverpassTests(unittest.TestCase):
    @patch("time.sleep")
    @patch("requests.post")
    def test_unreadable_then_valid(self, post, sleep):
        with tempfile.TemporaryDirectory() as raw, patch.object(overpass, "RAW", raw):
            post.side_effect = [response(b"<html>error</html>"), response(b'{"elements": []}')]
            self.assertEqual(campus_outlines.get("test", "query"), {"elements": []})
            self.assertEqual(campus_outlines.get("test", "query"), {"elements": []})
            first, second = post.call_args_list
            self.assertNotEqual(first.args[0], second.args[0])
            sleep.assert_called_once_with(60)

    @patch("time.sleep")
    @patch("requests.post", return_value=response(b""))
    def test_unreadable_exhausts_attempts(self, post, sleep):
        with self.assertRaisesRegex(SystemExit, "test: Overpass failed"):
            overpass.query("test", "query")
        self.assertEqual(post.call_count, 6)


if __name__ == "__main__":
    unittest.main()
