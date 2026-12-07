"""T-5730: market_zones.pairs_gone names the packs whose commutes or everyday outings a rewrite would drop, since
the file solving the pack that draws them is gone.

    python -m unittest test_market_pairs_gone      (from pipeline/)
"""
import json
import tempfile
import unittest
from pathlib import Path

import market_zones

SCHOOL = 2


def pair_file(path, packs, solved, homes, acts, kinds=None):
    g = {"packs": packs, "solved": solved, "home_pack": homes, "home_zone": [[0, 0]] * len(homes), "trips": [1.0] * len(homes)}
    if kinds is None:
        g.update({"work_pack": acts, "work_zone": [[0, 0]] * len(acts)})
    else:
        g.update({"act_pack": acts, "act_zone": [[0, 0]] * len(acts), "kind": kinds, "walk": [0.0] * len(acts),
                  "site_kinds": [2, 3, 4]})
    path.write_text(json.dumps(g), encoding="utf-8")


class PairsGone(unittest.TestCase):
    def test_refuses_a_pack_whose_solving_file_is_gone(self):
        with tempfile.TemporaryDirectory() as d:
            packs, work = Path(d) / "packs", Path(d) / "work"
            packs.mkdir()
            work.mkdir()
            reg = {"cities": [{"id": c, "place": p} for c, p in (("val", 1), ("lis", 2), ("gir", 3), ("per", 4), ("ouj", 5))]}
            for cid, m in {"val": {"commute_place": [2], "everyday_place": [2], "everyday_kind": [0]},
                           "lis": {"commute_place": [1, 2], "everyday_place": [1], "everyday_kind": [0]},
                           "gir": {"commute_place": [1], "everyday_place": [4], "everyday_kind": [SCHOOL]},
                           "ouj": {"commute_place": []}}.items():
                (packs / f"{cid}.market.json").write_text(json.dumps(m), encoding="utf-8")
            # Spain's files: val and gir solved; lis a fixed neighbour whose pairs start there too (a home, not solved)
            es = ["val", "lis", "gir"]
            pair_file(work / "val-es.joint_commutes.json", es, ["val", "gir"], [0, 1, 2], [1, 0, 0])
            pair_file(work / "val-es.cross_everyday.json", es, ["val", "gir"], [0, 1], [1, 0], kinds=[0, 0])
            # France's everyday file, solving per (gir's school outings to per are per's to draw)
            pair_file(work / "fr.cross_everyday.json", ["per", "gir"], ["per"], [1], [0], kinds=[SCHOOL])
            old = market_zones.PACKS
            market_zones.PACKS = packs
            try:
                self.assertEqual(market_zones.pairs_gone(["val", "lis", "gir", "ouj", "new"], reg, work),
                                 [("lis", "lis", "*.joint_commutes.json"), ("lis", "lis", "*.cross_everyday.json")])
                (work / "fr.cross_everyday.json").unlink()
                self.assertEqual(market_zones.pairs_gone(["gir"], reg, work), [("gir", "per", "*.cross_everyday.json")])
            finally:
                market_zones.PACKS = old


if __name__ == "__main__":
    unittest.main()
