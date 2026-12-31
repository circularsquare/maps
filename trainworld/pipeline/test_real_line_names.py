"""Every line of a real network has a name a player can read."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import realauto
import realnet


def line_name(master, member, called="CBA"):
    """The name `load_osm` gives a two-direction route whose master and relations carry these tags."""
    els = [{"type": "node", "id": i, "lon": i / 100, "lat": 0.0, "tags": {"name": n}} for i, n in enumerate(called, 1)]
    for rid, stops in ((11, (1, 2, 3)), (12, (2, 1))):  # the way back is mapped short
        els.append({"type": "relation", "id": rid, "tags": {"type": "route", "route": "train", **member},
                    "members": [{"type": "node", "ref": s, "role": "stop"} for s in stops]})
    els.append({"type": "relation", "id": 20, "tags": {"type": "route_master", **master},
                "members": [{"type": "relation", "ref": r, "role": ""} for r in (11, 12)]})
    with mock.patch("builtins.open", mock.mock_open(read_data=json.dumps({"elements": els}))), \
            mock.patch.object(realnet, "origin", return_value=(0.0, 0.0)), mock.patch("builtins.print"):
        return realnet.load_osm({"name": "osm", "pack": "x", "file": "x.json"}, lambda lon, lat: True)[2]["m20"]


class LineNames(unittest.TestCase):
    def test_a_route_is_named_by_its_master_then_its_members_then_its_ends(self):
        self.assertEqual(line_name({"ref": "M1", "name": "Metro"}, {"ref": "x"}), "M1")
        self.assertEqual(line_name({}, {"name": "Coast"}), "Coast")
        self.assertEqual(line_name({}, {}), "A - C")
        self.assertEqual(line_name({}, {}, ("C", "B", "")), "B - C")  # the longer pattern's far stop has no name

    def test_a_network_with_an_unreadable_name_does_not_ship(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(realauto, "OUT", folder), \
                mock.patch.object(realauto, "entry", return_value={}), mock.patch.object(realauto, "detours", return_value=[]), \
                mock.patch.object(realauto, "print_detours"):
            for end in (".save", "_track.json", "_corridors.json"):
                Path(folder, "x_real" + end).write_text(json.dumps({"lines": [1]}))
            for name, ok in (("M1", True), ("614P", True), ("DLR", True), ("m12465878", False), ("r123456", False), ("m-1", False), ("", False)):
                Path(folder, "x_real.json").write_text(json.dumps({"lines": [{"name": name, "route": "DLR"}]}))
                self.assertEqual(realauto.unready("x") is None, ok, name)


if __name__ == "__main__":
    unittest.main()
