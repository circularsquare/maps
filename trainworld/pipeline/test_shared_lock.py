"""T-7486: a lock file whose owner's id Windows gave to a later process is free; a live owner's holds, however old."""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shared_lock  # noqa: E402

sys.path.append(str(shared_lock.checkout.MAPS))
import cores  # noqa: E402


class LockFileLive(unittest.TestCase):
    def test_owner_started_before_the_lock_was_written(self):
        with tempfile.TemporaryDirectory() as d:
            lock = Path(d) / "x.lock"
            lock.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
            self.assertTrue(shared_lock.lock_file_live(lock))
            before = cores.born(os.getpid()) - 60
            os.utime(lock, (before, before))
            self.assertFalse(shared_lock.lock_file_live(lock, limit_s=float("inf")))
            hours_ago = time.time() - 5 * 3600
            os.utime(lock, (hours_ago, hours_ago))
            with mock.patch.object(cores, "born", return_value=hours_ago - 60):
                self.assertTrue(shared_lock.lock_file_live(lock, limit_s=float("inf")))

    def test_a_lock_replaced_by_a_live_owner_while_it_is_read(self):
        with tempfile.TemporaryDirectory() as d:
            lock = Path(d) / "x.lock"
            lock.write_text(json.dumps({"pid": 99999999}), encoding="utf-8")
            os.utime(lock, (1000, 1000))

            def replaced(*args, **kw):
                lock.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
                return open(*args, **kw)

            with mock.patch.object(shared_lock, "open", replaced, create=True):
                self.assertTrue(shared_lock.lock_file_live(lock))


if __name__ == "__main__":
    unittest.main()
