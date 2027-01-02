"""Which attractions are left out as gone, shut or an office, and what spares one; and where famous nature's visitors go
(docs/data-register.md "Which places are attractions")."""
import bz2
import io
import pathlib
import tempfile
import time
import unittest
import urllib.error
from unittest.mock import patch

import numpy as np

import attractions_json as aj

MUSEUM, ZOO, CASTLE, PALACE, RUIN = aj.MUSEUM, "Q43501", "Q23413", "Q16560", aj.RUIN
CLOSED, DEMOLISHED, PROPOSED = "Q104664889", "Q56556915", "Q811683"


def place(kind, *classes, figure=None):
    figs = [{"v": "500000", "t": f"{figure}-01-01"}] if figure else []
    return {"kinds": {kind}, "classes": {kind, *classes}, "figs": figs}


class GoneIds(unittest.TestCase):
    def gone(self, by, ended={}, state={}, standing=(), offices=(), closed={}):
        have = {"dissolved": [{"s": s, "p": p, "t": f"{y}-01-01"} for p, d in (("P576", ended), ("P3999", closed)) for s, y in d.items()],
                "state": [{"s": s, "u": u} for s, u in state.items()], "standing": [{"s": s} for s in standing]}
        return aj.gone_ids(have, by, set(offices))

    def test_each_sign(self):
        by = {"ended": place(ZOO), "destroyed": place(PALACE, aj.DESTROYED), "closed": place(ZOO), "demolished": place(CASTLE),
              "proposed": place(ZOO), "office": place(PALACE), "open": place(ZOO)}
        got = self.gone(by, ended={"ended": 2023}, state={"closed": CLOSED, "demolished": DEMOLISHED, "proposed": PROPOSED}, offices=["office"])
        self.assertEqual(got, {"ended": "end or closing date", "destroyed": "destroyed", "closed": "closed business",
                               "demolished": "demolished", "proposed": "proposed", "office": "government office"})

    def test_spared_as_ruin_listed_counted_or_by_hand(self):
        by_hand = next(iter(aj.STILL_STANDING))
        for spared in ({"x": place(RUIN, aj.DESTROYED)}, {"x": place(MUSEUM, aj.DESTROYED, figure=2024)}, {by_hand: place(MUSEUM, aj.DESTROYED)}):
            s = next(iter(spared))
            self.assertEqual(self.gone(spared, ended={s: 2000}, state={s: CLOSED}), {})
        self.assertEqual(self.gone({"x": place(MUSEUM, aj.DESTROYED)}, ended={"x": 2000}, state={"x": CLOSED}, standing=["x"]), {})

    def test_a_count_from_before_the_end_spares_nothing(self):
        self.assertIn("x", self.gone({"x": place(ZOO, figure=2019)}, ended={"x": 2023}))

    def test_a_date_still_to_come_is_no_sign(self):
        self.assertEqual(self.gone({"x": place(ZOO)}, ended={"x": time.localtime().tm_year + 1}), {})

    def test_an_official_closing_date_shuts_only_a_business(self):
        self.assertEqual(self.gone({"church": place("Q16970"), "zoo": place(ZOO)}, closed={"church": 1929, "zoo": 2018}), {"zoo": "end or closing date"})

    def test_a_closed_castle_stays(self):
        self.assertEqual(self.gone({"x": place(CASTLE)}, state={"x": CLOSED}), {})

    def test_only_a_museum_opens_an_office(self):
        by = {"museum": place(MUSEUM), "listed": place(PALACE, figure=2024)}
        self.assertEqual(self.gone(by, standing=["listed"], offices=by), {"listed": "government office"})

    def test_a_listing_spares_nothing_only_proposed(self):
        self.assertIn("x", self.gone({"x": place(ZOO)}, state={"x": PROPOSED}, standing=["x"]))


class Places(unittest.TestCase):
    def test_a_spot_replaces_wikidatas_point(self):
        moved = next(iter(aj.SPOTS))
        raw = {"items": [{"s": s, "g": "Point(1 2)", "sl": "9", "k": ZOO} for s in (moved, "other")],
               "figures": [], "countries": [], "labels": []}
        got = {s: (it["lon"], it["lat"]) for s, it in aj.places_of(raw).items()}
        self.assertEqual(got, {moved: aj.SPOTS[moved][:2], "other": (1.0, 2.0)})

    def test_a_wreck_out_at_sea_with_no_figure_is_left_out(self):
        wrecks = {aj.SHIPWRECK, "sunk submarine"}
        wreck, submarine = ({**place("Q839954", c), "id": "x", "lon": 0.0, "lat": 0.0} for c in (aj.SHIPWRECK, "sunk submarine"))
        aground = {**wreck, "id": next(iter(aj.ASHORE))}
        for it, figure, metres, out in ((wreck, None, 700, True), (submarine, None, 700, True),
                                        (wreck, None, 500, False), (wreck, 5000, 700, False),
                                        (aground, None, 700, False)):
            with patch.object(aj.aosm, "nearest", lambda *a: (0, metres)):
                self.assertEqual(aj.out_at_sea(it, figure, wrecks, None), out, (figure, metres))


class PageViews(unittest.TestCase):
    def test_a_refused_download_stops(self):
        refused = urllib.error.HTTPError(aj.PV_DUMP, 403, "Forbidden", {}, io.BytesIO())
        with patch.object(aj.urllib.request, "urlopen", side_effect=refused), patch.object(aj, "PV_DIR", pathlib.Path("none")), \
                patch.object(aj.time, "sleep", side_effect=AssertionError("asked again")), self.assertRaises(SystemExit):
            aj.pageviews([("en", "Foo")])

    def test_a_copy_is_read_once_and_a_bad_one_saves_nothing(self):
        dump = bz2.compress(b"en.wikipedia Foo 1 desktop 7 A7\n")
        kept = '{"en:Old": 12}'
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            copy, saved = d / aj.PV_DUMP.rsplit("/", 1)[-1], d / "pageviews.json"
            saved.write_text(kept, encoding="utf-8")
            with patch.object(aj, "PV_DIR", d), patch.object(aj, "PV_COPY", copy):
                for data, title in ((b"", "Foo"), (dump[:-8], "Foo"), (b"not bzip2", "Foo"), (dump, "Bar")):
                    copy.write_bytes(data)
                    with self.assertRaises(SystemExit, msg=(data, title)):
                        aj.pageviews([("en", title)])
                    self.assertEqual(saved.read_text(encoding="utf-8"), kept)
                copy.write_bytes(dump)
                self.assertEqual(aj.pageviews([("en", "Foo")]), {"en:Old": 12, "en:Foo": 84})

    def test_a_copy_must_bear_the_dumps_name(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("pageviews-202608-user.bz2", "pageviews-202609-spider.bz2"):
                other = pathlib.Path(d) / name
                other.write_bytes(b"")
                with self.assertRaises(SystemExit):
                    aj.views_copy(other)


class Reach(unittest.TestCase):
    """At 60 degrees north, where a bucket is half as wide as at the equator."""
    EAST_M = 1 / (aj.aosm.M_LON * 0.5)  # degrees of longitude a metre there

    def cells(self, metres_east=0):
        one = np.array([1.0])
        return {"lon": one * (10 + metres_east * self.EAST_M), "lat": one * 60, "pop": one * 600, "jobs": one * 400,
                "pack": np.array([0]), "country": np.array(["X"])}

    def test_the_list_reaches_3_km(self):
        places = [{"t": "n", "id": m, "lon": 10 + m * self.EAST_M, "lat": 60.0, "tags": {"tourism": "museum", "name": str(m)}}
                  for m in (2500, 3200)]
        with patch.object(aj.aosm, "pack_cells", self.cells), patch.dict(aj.aosm._index, clear=True), \
                patch.object(aj.aosm, "extracts", lambda: {"x": 0}), patch.object(aj.aosm, "read_places", lambda e: places), \
                patch.object(aj.aosm, "places_path", lambda e: pathlib.Path(__file__)):
            kept, dropped, _ = aj.aosm.osm_places(set(), [])
        self.assertEqual(([p["id"] for p in kept], dropped["far"]), ([2500], 1))

    def test_people_around_a_place_stop_at_2_km(self):
        for metres, people in ((1900, 1000), (2100, 0)):
            self.assertEqual(list(aj.aosm.people_near(self.cells(metres), [10.0], [60.0])), [people], metres)


LAKE = "Q23397"


def at(east, north):
    """A point that many km from (10, 45)."""
    return 10 + east / 78.7, 45 + north / 111.2


def sight(s, east, north, kind, views, fig=None):
    lon, lat = at(east, north)
    return {"id": s, "name": s, "lon": lon, "lat": lat, "kinds": {kind}, "classes": set(), "sl": 50, "cc": "X", "pv": views, "pop": 0.0, "fig": fig}


class FamousNature(unittest.TestCase):
    def groups(self, nature, towns, est=0.0, listed=()):
        """famous_nature's answer, with 1,000 people and the hotel rooms of `towns` [(east, north, rooms)] at each."""
        hotels = np.array([(*at(e, n), rooms) for e, n, rooms in towns], float)
        for it in nature:
            it["hotels"] = np.arange(len(hotels))
        cells = {"lon": hotels[:, 0], "lat": hotels[:, 1], "pop": np.full(len(hotels), 600.0), "jobs": np.full(len(hotels), 400.0)}

        def budget(places):
            for it in places:
                it["est"], it["pool"] = est, it["cc"]

        with patch.object(aj, "budget", budget):
            return aj.famous_nature(nature, set(listed), [], hotels, {"X": 0.0}, cells)

    def visits(self, *args, **kw):
        """{sight: [visits, km east, km north]}"""
        rows, _ = self.groups(*args, **kw)
        return {r["id"]: [round(r["v"]), round((r["lon"] - 10) * 78.7), round((r["lat"] - 45) * 111.2)] for r in rows}

    def test_one_hotel_town_takes_them_all(self):
        self.assertEqual(self.visits([sight("canyon", 0, 0, "Q150784", 9, 1e6)], [(10, 0, 500), (-20, 0, 50)]), {"canyon": [1_000_000, 10, 0]})

    def test_two_lakes_split_and_the_empty_summit_gets_nothing(self):
        nature = [sight("summit", 0, 0, aj.MOUNTAIN, 9, 1e6), sight("east", 11, 0, LAKE, 2), sight("west", -11, 0, LAKE, 1)]
        self.assertEqual(self.visits(nature, [(10, 0, 300), (-10, 0, 100)]), {"east": [750_000, 11, 0], "west": [250_000, -11, 0]})

    def test_a_mountain_in_a_park_counts_once_and_not_at_the_parks_point(self):
        nature = [sight("park", 1, 0, aj.NATIONAL_PARK, 9, 1e6), sight("mountain", 2, 0, aj.MOUNTAIN, 1, 3e6)]
        self.assertEqual(self.visits(nature, [(1, 0, 300)]), {"mountain": [3_000_000, 2, 0]})

    def test_an_estimate_stops_at_its_hotel_rooms(self):
        self.assertEqual(self.visits([sight("peak", 0, 0, aj.MOUNTAIN, 9)], [(10, 0, 100)], est=5e6)["peak"][0], 200_000)

    def test_an_uncounted_peak_climbers_go_to_draws_nobody(self):
        high = lambda fig=None: {**sight("peak", 0, 0, aj.MOUNTAIN, 9, fig), "climb": True}
        self.assertEqual(self.visits([high()], [(10, 0, 500)], est=5e6)["peak"][0], 0)
        self.assertEqual(self.visits([high(3e5)], [(10, 0, 500)], est=5e6)["peak"][0], 300_000)

    def test_a_ruin_is_nature_only_when_the_list_does_not_count_it(self):
        def ruin():
            return {**sight("ruin", 0, 0, LAKE, 9, 1e6), "kinds": {LAKE, RUIN}}

        self.assertEqual(self.visits([ruin()], [(1, 0, 300)]), {"ruin": [1_000_000, 0, 0]})
        self.assertEqual(self.visits([ruin()], [(1, 0, 300)], listed=["ruin"]), {})

    def merged(self, listed, count):
        """{sight: visits} of a list with a group in it: a park and a canyon, whose visitors go to the lake by the hotels."""
        nature = [sight("park", 0, 0, aj.NATIONAL_PARK, 9, count), sight("canyon", 5, 0, "Q150784", 2), sight("lake", 11, 0, LAKE, 1)]
        places = [{"id": s, "v": v, "src": 1} for s, v in listed.items()]
        return {it["id"]: round(it["v"]) for it in aj.with_nature(places, *self.groups(nature, [(10, 0, 300)]))}

    def test_a_listed_sight_whose_visitors_go_to_a_spot_nearby_leaves(self):
        listed = {"park": 400_000, "canyon": 200_000, "falls": 150_000, "museum": 120_000}
        self.assertEqual(self.merged(listed, 1e6), {"lake": 1_000_000, "falls": 150_000, "museum": 120_000})

    def test_a_listed_sight_given_a_share_keeps_its_larger_figure(self):
        self.assertEqual(self.merged({"canyon": 200_000, "lake": 2_000_000}, 1e6), {"lake": 2_000_000})
        self.assertEqual(self.merged({"canyon": 200_000, "lake": 300_000}, 1e6), {"lake": 1_000_000})

    def test_a_group_too_small_for_the_list_takes_nothing_out(self):
        for count in (9e4, 0.0):
            self.assertEqual(self.merged({"canyon": 200_000, "lake": 150_000}, count), {"canyon": 200_000, "lake": 150_000})

    def test_which_places_are_famous_nature(self):
        famous = lambda *kinds, heritage=(): aj.is_famous({"id": "x", "kinds": set(kinds)}, set(heritage))
        for kinds in ([aj.MOUNTAIN], [LAKE], [aj.MOUNTAIN, "Q46831"], [aj.NATIONAL_PARK, aj.ISLAND], [aj.NATIONAL_PARK, "Q811979"]):
            self.assertTrue(famous(*kinds), kinds)
        for kinds in ([aj.BAY], [aj.MOUNTAIN, aj.ISLAND], [LAKE, "Q8514"], [LAKE, "Q486972"]):
            self.assertFalse(famous(*kinds), kinds)
        self.assertTrue(famous(aj.BAY, heritage=["x"]))

    def test_a_valley_needs_a_count(self):
        famous = lambda s, *kinds: aj.is_famous({"id": s, "kinds": {aj.VALLEY, *kinds}}, set())
        self.assertFalse(famous("x"))
        self.assertTrue(famous("x", "Q150784"))
        with patch.dict(aj.FIGURES, {"x": (2e5, 2025, False)}):
            self.assertTrue(famous("x"))


if __name__ == "__main__":
    unittest.main()
