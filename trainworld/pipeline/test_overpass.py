"""Only a free slot permits a query, including retries after malformed answers."""
import os
import sys
import unittest
from unittest.mock import patch

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import overpass


def response(body):
    r = requests.Response()
    r.status_code = 200
    r._content = body
    return r


@patch("overpass.shared_lock.held")
@patch("time.sleep")
@patch("requests.get", return_value=response(b"2 slots available now."))
@patch("requests.post")
class OverpassTests(unittest.TestCase):
    def test_unreadable_then_valid(self, post, status, sleep, held):
        def slots(*args, **kwargs):
            if status.call_count == 1:
                return response(b"0 slots available now.")
            self.assertEqual(post.call_count, status.call_count - 2)
            return response(b"1 slot available now.")

        status.side_effect = slots
        post.side_effect = [response(b"<html>error</html>"), response(b'{"elements": []}')]
        self.assertEqual(overpass.query("test", "query"), {"elements": []})
        held.assert_called_once_with("overpass", "test")
        self.assertEqual(status.call_count, 3)
        self.assertEqual(post.call_count, 2)

    def test_unreadable_exhausts_attempts(self, post, status, sleep, held):
        post.return_value = response(b"")
        with self.assertRaisesRegex(SystemExit, "test: Overpass failed after 6 tries"):
            overpass.query("test", "query")
        self.assertEqual(post.call_count, 6)
        self.assertEqual(status.call_count, 6)

    def test_status_timeout(self, post, status, sleep, held):
        status.side_effect = [requests.Timeout(), response(b"unreadable")]
        with patch("time.monotonic", side_effect=[0, 0, 15, 25, 599, 600]):
            with self.assertRaisesRegex(SystemExit, "waiting for a slot: HTTP 200 unreadable"):
                overpass.query("test", "query")
        post.assert_not_called()

    def test_query_time_does_not_use_slot_budget(self, post, status, sleep, held):
        post.side_effect = [requests.Timeout(), response(b'{"elements": []}')]
        with patch("time.monotonic", side_effect=[0, 0, 5, 615, 615, 616]):
            self.assertEqual(overpass.query("test", "query"), {"elements": []})
        self.assertEqual(status.call_count, 2)


if __name__ == "__main__":
    unittest.main()
