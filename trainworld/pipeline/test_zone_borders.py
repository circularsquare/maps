"""docs/world-run.md, A planned city. Settlement at the border of two zones."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from shapely.geometry import Polygon, box

import osm_units
import zone_borders as ou

LAT = 22.5


class Reclaim(unittest.TestCase):
    def test_reclaimed_strip_joins_longest_border(self):
        a = box(0.00, 0.00, 0.10, 0.02)     # unit A, above
        b = box(0.00, -0.02, 0.04, 0.00)    # unit B below, short border with the strip
        sea = box(-0.5, -0.5, 0.5, -0.0)    # old sea; the strip below A's south edge is land
        sea = sea.difference(box(0.04, -0.02, 0.10, 0.00)).difference(b)
        got = ou.reclaimed([a, b], sea, LAT)
        self.assertEqual([j for j, _ in got], [0])

    def test_open_inland_strip_stays_out(self):
        a = box(0.0, 0.0, 0.1, 0.1)
        sea = box(-0.5, -0.5, 0.0, 0.5)     # sea only to the west; land everywhere else
        self.assertEqual(ou.reclaimed([a], sea, LAT), [])

    def test_far_land_stays_out(self):
        a = box(0.0, 0.0, 0.1, 0.1)
        sea = box(0.3, -1, 1, 1).union(box(-1, -1, 0.2, -0.5))
        self.assertEqual(ou.reclaimed([a], sea, LAT), [])

    def _isle(self, x0, x1):
        a = box(0.00, 0.00, 0.10, 0.02)
        b = box(0.30, 0.00, 0.40, 0.02)     # far off: the island's nearest unit is A
        isle = box(x0, 0.005, x1, 0.015)
        sea = box(-0.5, -0.5, 0.8, 0.5).difference(a).difference(b).difference(isle)
        return [a, b], sea, isle

    def test_island_across_a_strait_joins_the_nearest_unit(self):
        geoms, sea, isle = self._isle(0.103, 0.109)       # 330 m off A's east shore
        got = ou.reclaimed(geoms, sea, LAT)
        self.assertEqual([j for j, _ in got], [0])
        self.assertAlmostEqual(got[0][1].area, isle.area, places=6)

    def test_island_reaching_far_out_is_kept_whole(self):
        a = box(0.00, 0.00, 0.10, 0.02)
        isle = box(0.103, 0.005, 0.125, 0.015)       # 2.4 km long, 330 m off the shore
        sea = box(-0.5, -0.5, 0.8, 0.5).difference(a).difference(isle)
        self.assertEqual([j for j, _ in ou.reclaimed([a], sea, LAT)], [0])

    def test_island_beyond_the_strait_stays_out(self):
        geoms, sea, _ = self._isle(0.115, 0.120)          # 1.6 km off
        self.assertEqual(ou.reclaimed(geoms, sea, LAT), [])

    def _bay(self):
        a = box(0.00, 0.00, 0.10, 0.02)
        sea = box(-0.5, -0.5, 0.5, 0.0)
        return a, sea

    def test_piece_in_foreign_land_is_dropped(self):
        a, sea = self._bay()
        sea = sea.difference(box(0.04, -0.02, 0.10, 0.00))     # a strip of reclaimed land below A
        self.assertEqual([j for j, _ in ou.reclaimed([a], sea, LAT)], [0])
        monaco = box(0.0, -0.1, 0.2, 0.0)
        self.assertEqual(ou.reclaimed([a], sea, LAT, monaco), [])

    def test_piece_in_own_country_is_kept(self):
        a, sea = self._bay()
        sea = sea.difference(box(0.04, -0.02, 0.10, 0.00))
        far = box(0.3, 0.3, 0.4, 0.4)
        got = ou.reclaimed([a], sea, LAT, far)
        self.assertEqual([j for j, _ in got], [0])

    def test_straddling_piece_keeps_own_part(self):
        a, sea = self._bay()
        sea = sea.difference(box(0.02, -0.02, 0.10, 0.00))     # strip x 0.02..0.10
        got = ou.reclaimed([a], sea, LAT, box(0.07, -0.1, 0.2, 0.0))   # abroad east of x=0.07
        self.assertEqual(len(got), 1)
        self.assertAlmostEqual(got[0][1].bounds[2], 0.07, places=3)
        # a piece mostly abroad goes whole, though its own part is above the noise floor
        got = ou.reclaimed([a], sea, LAT, box(0.03, -0.1, 0.2, 0.0))
        self.assertEqual(got, [])
        # and its own part under the noise floor goes too
        got = ou.reclaimed([a], sea, LAT, box(0.0203, -0.1, 0.2, 0.0))
        self.assertEqual(got, [])


    def coast(self, zones, sea, foreign):
        for i, p in ou.reclaimed(zones, sea, 35.5, foreign):
            zones[i] = zones[i].union(p)
        return zones

    def test_reclaimed_strip_joins_longest_border_pref(self):
        a = box(139.70, 35.50, 139.80, 35.52)
        b = box(139.70, 35.48, 139.74, 35.50)
        strip = box(139.74, 35.48, 139.80, 35.50)
        sea = box(139.20, 35.00, 140.20, 35.50).difference(strip).difference(b)
        got = self.coast([a, b], sea=sea, foreign=Polygon())
        self.assertGreater(got[0].area, a.area + 0.9 * strip.area)
        self.assertAlmostEqual(got[1].area, b.area, places=6)

    def test_foreign_or_neighbour_island_stays_out(self):
        a = box(139.70, 35.50, 139.80, 35.52)
        isle = box(139.803, 35.505, 139.809, 35.515)
        sea = box(139.20, 35.00, 140.40, 36.00).difference(a).difference(isle)
        kept = self.coast([a], sea=sea, foreign=Polygon())
        self.assertGreater(kept[0].area, a.area + 0.9 * isle.area)
        dropped = self.coast([a], sea=sea, foreign=isle.buffer(0.001))
        self.assertAlmostEqual(dropped[0].area, a.area, places=6)


class Settlement(unittest.TestCase):
    def test_sliver_with_tied_edges_keeps_plan_order_on_repeat(self):
        gap = box(.04999999, .02, .05000001, .08)
        a = box(0, 0, .05, .1).difference(gap)
        b = box(.05, 0, .1, .1).difference(gap)
        countries = {"a": {"AAA"}, "b": {"AAA"}}
        zones, changes = ou.settle({"a": a, "b": b}, countries, sea=Polygon(), side=lambda c, p: p)
        self.assertEqual([(o, h) for o, h, _ in changes], [(None, "a")])
        self.assertTrue(zones["a"].covers(gap))
        self.assertFalse(ou.settle(zones, countries, sea=Polygon(), side=lambda c, p: p)[1])

    def test_tiny_closed_hole_joins_longest_edge_but_open_strip_stays_out(self):
        hole = box(.05, .01, .0502, .0104)
        strip = box(.08, 0, .0802, .0004)
        short = box(0, 0, .05, .1)
        long = box(.05, 0, .1, .1).difference(hole).difference(strip)
        zones, changes = ou.settle({"s": short, "l": long}, {"s": {"AAA"}, "l": {"AAA"}},
                                   sea=box(-1, -1, 1, 0), side=lambda c, p: p)
        self.assertEqual([(a, b) for a, b, _ in changes], [(None, "l")])
        self.assertTrue(zones["l"].covers(hole))
        self.assertFalse(zones["l"].covers(strip.centroid))

    def scenario(self, width=.01, sea=False, distance=.1, countries=None, active=None, country_line=None):
        piece = box(0, 0, width, width)
        owner = box(-distance-.2, 0, -distance, .2).union(piece)
        host = box(-.05, -.05, .2, 0 if sea else .2).difference(piece)
        if sea:
            host = host.union(box(0, -.05, .2, .2).difference(piece))
        ocean = box(-.09, 0, 0, .2) if sea else Polygon()
        zones, changes = ou.settle({"a": owner, "b": host}, countries or {"a": {"AAA"}, "b": {"AAA"}},
                                   active, sea=ocean, side=country_line or (lambda c, p: p), loose=False)
        self.assertFalse(zones["a"].intersection(zones["b"]).area)
        self.assertEqual(zones["b"].covers(piece.centroid), not zones["a"].covers(piece.centroid))
        return zones, changes

    def test_enclosed_and_cape(self):
        for sea in (False, True):
            zones, changes = self.scenario(sea=sea)
            self.assertEqual(len(changes), 1)
            again, changes = ou.settle(zones, {"a": {"AAA"}, "b": {"AAA"}}, sea=Polygon(), side=lambda c,p:p)
            self.assertFalse(changes)
            self.assertTrue(all(zones[i].equals(again[i]) for i in zones))

    def test_harbour_and_large(self):
        self.assertFalse(self.scenario(distance=.004, sea=True)[1])
        self.assertFalse(self.scenario(width=.0644)[1])

    def test_owner_alone_keeps_piece(self):
        self.assertTrue(self.scenario(active={"a"})[0]["a"].covers(box(0, 0, .01, .01)))

    def test_island(self):
        a = box(0, 0, .1, .1)
        p = box(.2, 0, .21, .01)
        b = box(.3, 0, .4, .2)
        _, changes = ou.settle({"a": a.union(p), "b": b}, {"a": {"X"}, "b": {"X"}},
                               sea=box(-1,-1,1,1).difference(a.union(b).union(p)))
        self.assertFalse(changes)

    def test_hole_and_planned_land(self):
        hole = box(0, 0, .061, .061)
        a = box(-.1, -.1, .2, .2).difference(hole)
        for reserved in ([], [hole]):
            zones, _ = ou.settle({"a": a}, {"a": {"AAA"}}, sea=Polygon(), reserved=reserved, side=lambda c,p:p)
            self.assertEqual(zones["a"].covers(hole), not reserved)

    def test_big_gap_goes_to_the_zone_whose_units_hold_it(self):
        gap = box(0, 0, .1, .1)     # about 123 km2
        a = box(-.1, -.1, 0, .2)
        b = box(0, -.1, .2, .2).difference(gap)

        def run(planned):
            return ou.settle({"a": a, "b": b}, {"a": {"X"}, "b": {"X"}}, sea=Polygon(), side=lambda c, p: p,
                             planned=planned)

        self.assertTrue(run({"a": a.union(gap), "b": b})[0]["a"].covers(gap))
        self.assertFalse(run({"a": a, "b": b})[1])
        zones, _ = run({"a": a.union(box(0, 0, .1, .04)), "b": b.union(box(0, .04, .1, .1))})
        self.assertTrue(zones["b"].covers(gap))
        half = box(0, 0, .1, .05)     # both zones' units hold the same half: about 61 km2 is nobody's
        self.assertFalse(run({"a": a.union(half), "b": b.union(half)})[1])

    def test_neighbour_across_a_wide_gap_is_read(self):
        """The zone ends 22 km short of the pack across the gap; its plan land reaches that far."""
        a = box(0, 0, .1, .1)
        gap = box(.1, .02, .3, .08)
        land = {"a": a.union(gap), "wide": box(.3, -.1, .4, .2), "top": box(.1, .08, .3, .2),
                "low": box(.1, -.1, .3, .02)}
        # A stored bbox is measured after packs are cut out, so it can stop where the outline does.
        rows = [dict(id=i, units={"MYS": [i]}, bbox=list((a if i == "a" else g).bounds), iso2="MY")
                for i, g in land.items()]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for folder in ("pipeline", "app/src/game", "data/packs"):
                (root / folder).mkdir(parents=True)
            (root / "pipeline/world_plan.json").write_text(json.dumps({"metros": rows, "unit_sources": {}}))
            cities = [dict(id=i, box=g.bounds, country="MY") for i, g in land.items()]
            (root / "app/src/game/registry.json").write_text(json.dumps({"cities": cities}))
            for i, g in land.items():
                pack = a if i == "a" else g
                (root / f"data/packs/{i}.boundary.geojson").write_text(json.dumps({"geometry": pack.__geo_interface__}))
            with patch.object(osm_units, "row_extents",
                              side_effect=lambda rows, *_, **k: {r["id"]: land[r["id"]] for r in rows}), \
                    patch.object(osm_units, "sea_union", return_value=Polygon()), \
                    patch.object(ou, "own_side", side_effect=lambda c, p: p):
                zones, _ = ou.borders(["a"], root=root)
            self.assertTrue(zones["a"].buffer(1e-9).covers(gap))

    def test_plan_order(self):
        a, b = box(0,0,.2,.2), box(.1,.1,.3,.3)
        zones, _ = ou.settle({"a": a, "b": b}, {"a": {"A"}, "b": {"A"}}, sea=Polygon())
        self.assertTrue(zones["a"].equals(a))
        self.assertFalse(a.intersection(zones["b"]).area)

    def test_country_masks_outside_disputed_boxes_and_in_guest_countries(self):
        for place, x, y, owner, other in [
            ("Lahore", 74.35, 31.55, "PAK", "IND"),
            ("Amritsar", 74.87, 31.63, "IND", "PAK"),
            ("Kharkiv", 36.23, 49.99, "UKR", "RUS"),
            ("Belgorod", 36.59, 50.60, "RUS", "UKR"),
            ("Haifa", 34.99, 32.79, "ISR", "SYR"),
            ("Damascus", 36.29, 33.51, "SYR", "ISR"),
            ("Monaco", 7.424, 43.737, "MCO", "FRA"),
            ("Andorra", 1.52, 42.51, "AND", "ESP"),
            ("West Bank", 35.20, 31.90, "PSE", "ISR"),
        ]:
            with self.subTest(place=place):
                piece = box(x-.0005, y-.0005, x+.0005, y+.0005)
                self.assertTrue(osm_units.foreign_land({other}, ou.around(piece)).covers(piece))
                self.assertTrue(ou.own_side(other, piece).is_empty)
                self.assertTrue(ou.own_side(owner, piece).equals(piece))
                ring = piece.buffer(.02).difference(piece)
                zones, changes = ou.settle({"a": piece.union(box(x+.1, y, x+.2, y+.1)), "b": ring},
                                           {"a": {other, owner}, "b": {other}}, sea=Polygon(), loose=False)
                self.assertFalse(changes)
                self.assertTrue(zones["a"].covers(piece))

    def test_israeli_piece_ringed_by_the_west_bank_stays(self):
        piece = box(35.2, 31.9, 35.21, 31.91)
        original = piece.union(box(34.8, 32, 34.9, 32.1))
        ring = piece.buffer(.02).difference(piece)
        zones, changes = ou.settle({"a": original, "b": ring}, {"a": {"ISR"}, "b": {"PSE"}},
                                   sea=Polygon(), loose=False)
        self.assertTrue(ou.own_side("ISR", piece).is_empty)
        self.assertFalse(changes)
        self.assertTrue(zones["a"].covers(piece))

    def test_waiting_uses_both_sources_even_if_dates_match(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            reg = root / "app/src/game/registry.json"
            reg.parent.mkdir(parents=True)
            reg.write_text(json.dumps({"cities": [{"id": "a"}, {"id": "b"}]}))
            packs = root / "data/packs"
            packs.mkdir(parents=True)
            with patch.object(ou.plan_config, "load", return_value=([], {})), patch.object(
                    ou, "borders", return_value=({}, [("a", "b", box(0, 0, .01, .01))])):
                for stamped in ("a", "ab"):
                    for i in "ab":
                        source = ou.source(i) if i in stamped else "old"
                        (packs / f"{i}.boundary.geojson").write_text(json.dumps(
                            {"features": [{"properties": {"source": source}}]}))
                    self.assertEqual(ou.waiting(["a"], root)[0]["fault"], stamped == "ab")

    def test_neighbours_in_the_other_unit_country_do_not_close_a_gap(self):
        piece = box(74.35, 31.55, 74.37, 31.57)
        ring = box(74.33, 31.53, 74.39, 31.59).difference(piece)
        zones = {"owner": piece.union(box(74.5, 31.5, 74.6, 31.6)),
                 "host": ring.intersection(box(74.3, 31.5, 74.365, 31.6)),
                 "other": ring.intersection(box(74.365, 31.5, 74.4, 31.6))}
        countries = {"owner": {"IND", "PAK"}, "host": {"PAK"}, "other": {"IND"}}
        _, changes = ou.settle(zones, countries, sea=Polygon(), loose=False)
        self.assertFalse(changes)
        countries["other"] = {"PAK"}
        _, changes = ou.settle(zones, countries, sea=Polygon(), loose=False)
        self.assertEqual([(a, b) for a, b, _ in changes], [("owner", "host")])

    def test_empty_parts_on_either_side_of_500_metres(self):
        main = box(-.1, 0, 0, .1)
        near = box(499 / 111000, .01, .01, .02)
        far = box(501 / 111000, .03, .01, .04)
        with patch.object(osm_units, "_people_many", return_value=[0, 0]):
            kept, dropped, built = osm_units.outline_parts(main.union(near).union(far), 0)
        self.assertEqual(len(kept), 2)
        self.assertTrue(kept[1].equals(near))
        self.assertTrue(dropped[0].equals(far))
        self.assertFalse(built)

    def test_test_of_replaces_only_the_original_pack(self):
        from functools import partial
        old = box(0, 0, .1, .1)
        other = box(.1, 0, .2, .1)
        row = dict(id="trial", test_of="old", extracts=["e"], units={"MYS": ["u"]}, origin=[0, 0],
                   bbox=list(old.bounds), iso2="MY", name="Trial", utc_offset=8)
        cfg = ou.plan_config.config(row, {})
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for folder in ("pipeline", "app/src/game", "data/packs"):
                (root / folder).mkdir(parents=True)
            (root / "pipeline/world_plan.json").write_text(json.dumps({"metros": [], "unit_sources": {}}))
            cities = []
            for i, g in [("old", old), ("other", other)]:
                cities.append(dict(id=i, box=g.bounds, country="MY"))
                (root / f"data/packs/{i}.boundary.geojson").write_text(json.dumps({"geometry": g.__geo_interface__}))
            (root / "app/src/game/registry.json").write_text(json.dumps({"cities": cities}))
            with patch.object(osm_units.b, "WORK", d), \
                    patch.object(ou, "draw", return_value=old.union(other)), \
                    patch.object(ou, "borders", wraps=partial(ou.borders, root=root, loose=False)):
                self.assertTrue(ou.read(ou.outline("trial", cfg)).equals(old))

    def test_planned_us_uses_the_settled_footprint(self):
        import tier0
        import usa
        cfg = usa.plan_hooks({"id": "trial", "units": {"USA": ["01001"]}})
        self.assertNotIn("boundary_drawn", cfg)
        with tempfile.TemporaryDirectory() as d, patch.object(osm_units.b, "WORK", d), \
                patch.object(osm_units.b, "PACKS", d):
            settled = box(-86.7, 32.4, -86.6, 32.5)
            ou.write("trial", settled)
            self.assertTrue(tier0.build_boundary("trial", cfg).equals(settled))
            self.assertTrue(ou.read(Path(d) / "trial.boundary.geojson").equals(settled))

    def test_freeze_needs_one_owner_and_both_shipped_to_clear(self):
        move = {"from": "a", "to": "b", "at": [0, 0]}
        rows = [{"id": i, "status": "shipped", "run": {"moves": [move]}} for i in "ab"]
        reg = {"cities": [{"id": i} for i in "ab"]}
        yes, no = box(-1, -1, 1, 1), box(2, 2, 3, 3)
        for pair in ([yes, yes], [no, no], [no, yes]):
            with patch.object(ou, "read", side_effect=pair):
                complete, faults = ou.verify_moves(rows, reg, Path("."))
                self.assertEqual(bool(faults), pair[0] == pair[1])
                self.assertEqual(complete, [] if faults else [move])
        rows[0]["status"] = "built"
        with patch.object(ou, "read", return_value=yes):
            self.assertEqual(ou.verify_moves(rows, {"cities": [{"id": "b"}]}, Path(".")), ([], []))

    def test_pair_needs_both_files(self):
        rows = [{"id": i, "units": {"X": [i]}} for i in "abc"]
        with patch.object(ou.plan_config, "load", return_value=(rows, {})), patch.object(
                ou, "borders", return_value=({}, [("a", "b", box(0,0,.01,.01))])), patch.object(
                ou, "has_cells", return_value=True), patch.object(ou, "missing") as missing:
            missing.side_effect = lambda r: ["map"] if r["id"] == "b" else []
            self.assertEqual(ou.to_build("abc"), {"build": [], "jobs": list("abc"), "waiting": {"b": ["map"]}})
            missing.side_effect = lambda r: []
            self.assertEqual(ou.to_build("abc"), {"build": list("ab"), "jobs": ["c"], "waiting": {}})
            self.assertFalse(ou.to_build("ac")["build"])


if __name__ == "__main__":
    unittest.main()
