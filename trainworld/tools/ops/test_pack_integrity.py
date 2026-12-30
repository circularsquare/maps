"""Unit tests for pack_integrity.py (T-5435). Run from the maps root:
    venv\\Scripts\\python.exe -m unittest trainworld/tools/ops/test_pack_integrity.py
"""
import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack_integrity as pi  # noqa: E402


def drives(ids):
    """A whole TWD1 table: each zone one drive to the next, one ferry, and an index of an empty market-zones.bin."""
    b = bytearray(b"TWD1") + struct.pack("<I", len(ids))
    for k in ids:
        b += struct.pack("<B", len(k)) + k.encode()
    b += struct.pack(f"<{len(ids)}H", *[1] * len(ids))
    for i in range(len(ids)):
        b += struct.pack("<Hbb", (i + 1) % len(ids), 0, 0)
    b += struct.pack("<I", 1) + struct.pack("<IHB", 0, 12, 1)
    return bytes(b + bytes(4 + 8 * len(ids) + 4) + hashlib.sha256(b"").digest())


class PackIntegrity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.packs = Path(self.tmp.name)
        self.reg = {"market": {"rule": {"border_table": {"ES": "0"}}}, "cities": [{"id": "bar", "place": 1}, {"id": "mad", "place": 2}]}
        self.rows = {"bar": {"place": 1, "zones": 3, "lon": 2.1, "lat": 41.4}, "mad": {"place": 2, "zones": 0, "lon": -3.7, "lat": 40.4}}
        for row in self.rows.values():
            row.update(country="ES", fx=1, tx=1, near_open=1)
        for c in self.reg["cities"]:
            cid = c["id"]
            for x in pi.ZONE_FILES:
                (self.packs / (cid + x)).write_text("{}")
            (self.packs / (cid + ".json")).write_text(json.dumps({"arrays": [{"offset": 0, "count": 2, "dtype": "u32"}]}))
            (self.packs / (cid + ".bin")).write_bytes(b"\0" * 8)
            n = self.rows[cid]["zones"]
            # zones past the head read, as in a real tens-of-MB pack
            pad = " " * (1 << 18 if cid == "bar" else 0)
            zones = ",".join(f"[{i},-{i}]" for i in range(n))
            (self.packs / (cid + ".market.json")).write_text(
                f'{{"format":3,"zone":"{cid}","place":{c["place"]},"frame":{{"kind":"equirect"}},{pad}"zones":[{zones}]}}')
        (self.packs / "market-drives.bin").write_bytes(drives(["bar", "mad"]))
        (self.packs / "market-zones.bin").write_bytes(b"")

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_border_inputs(self):
        for key in ("fx", "tx", "near_open"):
            self.rows["bar"][key] = 0
            self.assertIn(key, " ".join(pi.check(self.reg, self.rows, self.packs).mismatch))
            self.rows["bar"][key] = 1
        del self.reg["market"]["rule"]["border_table"]
        self.assertIn("border_table", " ".join(pi.check(self.reg, self.rows, self.packs).mismatch))

    def test_fitting_packs_pass(self):
        r = pi.check(self.reg, self.rows, self.packs)
        self.assertTrue(r.ok(), r.lines())

    def trips(self, **changes):
        self.rows["mad"]["zones"] = 1
        (self.packs / "mad.market.json").write_text('{"zone":"mad","place":2,"zones":[[0,0]]}')
        path = self.packs / "bar.market.json"
        pack = json.loads(path.read_bytes())
        pack.update(commute_home=[2, 1], commute_place=[2, 2], commute_work=[0, 0],
                    everyday_home=[1, 2], everyday_place=[2, 2], everyday_zone=[0, 0])
        pack.update(changes)
        path.write_text(json.dumps(pack))
        return pi.check(self.reg, self.rows, self.packs)

    def test_trips_fit(self):
        r = self.trips()
        self.assertTrue(r.ok(), r.lines())

    def test_unknown_place(self):
        for key in ("commute_place", "everyday_place"):
            r = self.trips(**{key: [2, 9]})
            self.assertEqual(r.mismatch, [f"bar.market.json {key}[1] names place 9 with no market row"])

    def test_past_destination(self):
        for key in ("commute_work", "everyday_zone"):
            r = self.trips(**{key: [0, 1]})
            self.assertEqual(r.mismatch, [f"bar.market.json {key}[1] is 1 for place 2 (mad, 1 zones)"])

    def test_past_home(self):
        for key in ("commute_home", "everyday_home"):
            r = self.trips(**{key: [2, 3]})
            self.assertEqual(r.mismatch, [f"bar.market.json {key}[1] is 3 for home place 1 (3 zones)"])

    def test_lost_market_pack_is_named(self):
        (self.packs / "bar.market.json").unlink()
        r = pi.check(self.reg, self.rows, self.packs)
        self.assertEqual(r.missing, {".market.json": ["bar"]})
        self.assertIn("MISSING .market.json: 1 of 2 zones: bar", r.lines())

    def test_registry_ahead_of_packs(self):
        self.reg["cities"].append({"id": "mnl", "place": 3})
        self.rows["mnl"] = {"place": 3, "zones": 1, "lon": 121.0, "lat": 14.6}
        r = pi.check(self.reg, self.rows, self.packs)
        self.assertEqual(set(r.missing), set(pi.ZONE_FILES))
        self.assertTrue(all(v == ["mnl"] for v in r.missing.values()))
        self.assertTrue(any("market-drives.bin lacks 1 market rows: mnl" in m for m in r.mismatch))

    def test_mismatches(self):
        self.rows["bar"]["zones"] = 4
        self.rows["mad"]["place"] = 7
        self.rows["old"] = {"place": 9, "zones": 1}
        (self.packs / "mad.bin").write_bytes(b"\0" * 4)
        m = " | ".join(pi.check(self.reg, self.rows, self.packs).mismatch)
        self.assertIn("bar.market.json has 3 zones, its row 4", m)
        self.assertIn("mad is place 2 in the registry, 7 in its row", m)
        self.assertIn("mad.json reaches byte 8 of a 4-byte mad.bin", m)
        self.assertIn("1 market rows of zones the registry lacks: old", m)

    def test_missing_drives(self):
        (self.packs / "market-drives.bin").unlink()
        self.assertEqual(pi.check(self.reg, self.rows, self.packs).missing, {"market-drives.bin": ["(the table)"]})

    def test_corrupt_drives_are_loud(self):
        whole = drives(["bar", "mad"])
        bad = {"short header": b"TWD1\x02", "cut before an id": whole[:12], "cut inside the last id": whole[:15],
               "cut in the counts": whole[:18], "cut in the ferries": whole[:-57], "cut in the index": whole[:-1],
               "id not utf-8": whole[:9] + b"\xff\xfe\xfd" + whole[12:], "not TWD1": b"\x1f\x8b" + whole[2:]}
        for what, b in bad.items():
            with self.subTest(what):
                (self.packs / "market-drives.bin").write_bytes(b)
                r = pi.check(self.reg, self.rows, self.packs)
                self.assertFalse(r.ok())
                self.assertTrue(any(m.startswith("market-drives.bin unreadable (") for m in r.mismatch), r.mismatch)

    def test_market_pack_not_utf8_is_loud(self):
        (self.packs / "mad.market.json").write_bytes(b'{"zone":"m\xffd","place":2,"zones":[]}')
        r = pi.check(self.reg, self.rows, self.packs)
        self.assertTrue(any(m.startswith("mad.market.json unreadable (") for m in r.mismatch), r.mismatch)


if __name__ == "__main__":
    unittest.main()
