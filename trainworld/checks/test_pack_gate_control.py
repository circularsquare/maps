"""T-5708: rows all failing the browser check one way are a fault of the check when the control zone fails it too, and
the rows' own when the control passes.

    venv\\Scripts\\python.exe -m unittest trainworld/checks/test_pack_gate_control.py
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack_gate as G  # noqa: E402

TIMEOUT = {"pass": False, "checks": [], "sig": "failed: [] page timed out after # s"}


class ControlZone(unittest.TestCase):
    def fault(self, seen, control_passes=False, readable=True):
        ctl = {"pass": True, "checks": []} if control_passes else dict(TIMEOUT)
        with mock.patch.object(G, "prepare", return_value=({}, {}, {}) if readable else {"verdict": "park"}), \
                mock.patch.object(G, "browser_row", return_value=({"id": G.CONTROL_ZONE}, {})), \
                mock.patch.object(G, "browser_run", return_value={G.CONTROL_ZONE: ctl}) as run:
            return G.control_fault(seen, {G.CONTROL_ZONE: {}}, {}, "out"), run.called

    def test_control_failing_too_is_a_fault(self):
        got, ran = self.fault({"mad": TIMEOUT, "bar": TIMEOUT})
        self.assertTrue(ran)
        self.assertIn("at fault", got)

    def test_control_passing_leaves_the_rows_to_park(self):
        self.assertEqual(self.fault({"mad": TIMEOUT}, control_passes=True), (None, True))

    def test_no_control_run_when_it_cannot_tell(self):
        other = dict(TIMEOUT, sig="failed: ['stations'] ")
        for seen in ({"mad": TIMEOUT, "bar": other},                        # two ways
                     {"mad": TIMEOUT, "bar": {"pass": True, "checks": []}},  # one passed
                     {}):
            self.assertEqual(self.fault(seen), (None, False), seen)
        self.assertEqual(self.fault({"mad": TIMEOUT}, readable=False), (None, False))


if __name__ == "__main__":
    unittest.main()
