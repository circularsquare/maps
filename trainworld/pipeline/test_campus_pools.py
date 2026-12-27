"""T-3273: an institution's count is shared over its campuses in the world, members' counts come off
a system's, untagged campuses join by name, open universities are left out."""
import os
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import shapely
from shapely.geometry import MultiPolygon, box

import campus_pools as cp
import osm_features
import outlines
import tier0


def sites(rows):
    return pd.DataFrame(rows, columns=["kind", "name", "lat", "lon", "m2", "wikidata"])


COUNTS = {"Q1": (10000.0, ""), "Q2": (3000.0, ""), "Q9": (50000.0, ""), "Q7": (80000.0, ""), "Q8": (60000.0, "")}
PARENTS = {"Q3": {"Q1": 10000.0}, "Q4": {"Q1": 10000.0}, "Q2": {"Q9": 50000.0}, "Q5": {"Q9": 50000.0},
           "Q7": {"Q8": 60000.0}, "Q8": {"Q7": 80000.0}}
LABELS = {"Q1": ["Ming Chuan University", "銘傳大學"], "Q2": ["Kennesaw State University"],
          "Q6": ["National Open University"], "Q9": ["University System of Georgia"]}


class CampusPools(unittest.TestCase):
    def test_counted_campus_way_inside_relation(self):
        # Chiba's Wikidata id belongs to one outer way of an untagged university relation.
        way = box(0, 0, 0.005, 0.005)
        second = box(0.01, 0, 0.02, 0.005)
        areas = pd.DataFrame({
            "osm_id": ["12", None, None], "seq": [12, osm_features.WAY + 1, osm_features.WAY + 2],
            "name": ["University", "West campus", "School"], "amenity": ["university", "university", "school"],
            "other_tags": ["", '"wikidata"=>"Q1"', ""], "geometry": [MultiPolygon([way, second]), way, second],
        })
        areas["member_of"] = [None, *osm_features._members(areas.iloc[1:], [True, True], areas.iloc[:1])]
        with tempfile.TemporaryDirectory() as folder, patch.object(tier0, "raw", side_effect=lambda p: os.path.join(folder, p)), \
                patch.object(osm_features, "build"), patch("pyogrio.read_dataframe", side_effect=[areas, areas, areas.iloc[:0]]):
            self.assertEqual(list(osm_features.read("test", "multipolygons").name), ["University"])
            tier0.osm_education("test", box(-1, -1, 1, 1), "test")
            ed = tier0.osm_education("test")
        self.assertEqual(list(ed.name), ["University", "West campus"])
        rows, _ = tier0.university_sizes(ed, COUNTS, PARENTS)
        self.assertEqual(list(rows.inst), ["Q1", "Q1"])
        self.assertAlmostEqual(rows.weight.sum(), COUNTS["Q1"][0])

    def test_split_campus_comes_back(self):
        table = pd.read_csv(tier0.SPLIT_CAMPUSES, comment="#", keep_default_na=False).set_index("pack", drop=False)
        bristol, ntnu, lyon = table.loc["bry"], table.loc["trd"], table.loc["lyo"]

        def site(name, kind, q, geometry):
            return pd.DataFrame({"name": [name], "amenity": [kind], "geometry": [geometry],
                                 "other_tags": [f'"wikidata"=>"{q}"' if q else ""]})

        def around(s):
            return box(s.lon - 0.01, s.lat - 0.01, s.lon + 0.01, s.lat + 0.01)
        none = site("", "", "", None).iloc[:0]
        whole = site(bristol["name"], bristol.kind, bristol.wikidata, shapely.from_wkt(bristol.wkt))

        def read(city, sites):
            with tempfile.TemporaryDirectory() as folder, patch.object(tier0, "raw", side_effect=lambda p: os.path.join(folder, p)), \
                    patch.object(osm_features, "read", side_effect=[sites, none]):
                tier0.osm_education(city, box(-3, 51, -2, 52), "test")
                return tier0.osm_education(city)
        back = read("bry", none)
        self.assertEqual(back.to_dict("records"), [bristol.drop("pack").to_dict()])
        held = read("bry", whole)
        self.assertEqual(list(held.wikidata), [bristol.wikidata])
        pd.testing.assert_frame_equal(held, read("elsewhere", whole))
        self.assertTrue(read("elsewhere", none).empty)
        school = read("bry", site("School", "school", bristol.wikidata, around(bristol)))
        self.assertEqual(list(school.kind), ["school", "university"])
        # NTNU has no id: an outline of its kind holding its point is the campus, another kind's isn't.
        self.assertEqual(list(read("trd", none)["name"]), [ntnu["name"]])
        self.assertEqual(list(read("trd", site("Held", "university", "", around(ntnu)))["name"]), ["Held"])
        self.assertEqual(list(read("trd", site("College", "college", "", around(ntnu)))["name"]), ["College", ntnu["name"]])
        # Lyon 1's point lies in the outline of La Doua, another id.
        doua = read("lyo", site("Lyon-Tech La Doua", "university", "Q3208343", around(lyon)))
        self.assertEqual(list(doua.wikidata), ["Q3208343", lyon.wikidata])

    def test_registered_sites(self):
        # docs/demand-worldwide.md "Universities": overlapping extract boxes must not double a site's share.
        rows = sites([("university", "Ming Chuan Kinmen", 24.5, 118.4, 5e4, "Q3"),
                      ("college", "National Open University Kinmen", 24.4, 118.3, 1e4, "Q6"),
                      ("university", "Kennesaw State University", 34.0, -84.6, 8e5, "Q2"),
                      ("school", "School", 24.4, 118.3, 1e4, "")])
        with patch.object(tier0, "osm_education", side_effect=[rows, rows, None]) as read, \
                patch.object(outlines, "outlines", side_effect=[
                    ([box(118, 24, 119, 25)], ["west"], None), ([box(119, 24, 120, 25)], ["east"], None)]):
            result = cp.world_sites(["west", "east", "missing"])
        read.assert_called_with("missing")
        pd.testing.assert_frame_equal(result, rows.iloc[:2])

    def table(self, extra=()):
        w = sites([("university", "Ming Chuan Kinmen", 24.5, 118.4, 5e4, "Q3"),     # Q1's branch, far away
                   ("university", "銘傳大學 桃園校區", 25.0, 121.3, 15e4, ""),       # untagged, joins Q1 by name
                   ("university", "Kennesaw State University", 34.0, -84.6, 8e5, "Q2"),
                   ("university", "Kennesaw State University Marietta Campus", 33.9, -84.5, 7e5, "Q5"),
                   ("university", "Ming Chuan University", 51.0, 0.0, 1e4, ""),          # same name, too far
                   ("college", "National Open University Kinmen", 24.4, 118.3, 1e4, "Q6"),
                   ("university", "A", 10.0, 10.0, 1e4, "Q7"), ("university", "B", 10.0, 11.0, 1e4, "Q8"),
                   *extra])
        counts = dict(COUNTS, Q6=(90000.0, ""))
        return cp.build(w, counts, PARENTS, LABELS)[0], counts

    def test_institution_of(self):
        self.assertEqual(tier0.institution_of("Q1", COUNTS, PARENTS)[:2], ("Q1", 10000.0))
        self.assertEqual(tier0.institution_of("Q3", COUNTS, PARENTS)[2], "parent Q1")
        self.assertEqual(tier0.institution_of("", COUNTS, PARENTS)[0], "")

    def test_pools_names_members_and_open(self):
        t, _ = self.table()
        p = t["pools"]
        self.assertEqual(len(p["Q1"]["sites"]), 2)                 # the branch and the campus found by name
        self.assertEqual(p["Q1"]["count"], 10000.0)
        self.assertEqual(sum(s[2] for s in p["Q2"]["sites"]), 150.0)  # Marietta joins Kennesaw State, not the system
        self.assertNotIn("Q9", p)
        self.assertNotIn("Q6", p)                                   # an open university by its label
        self.assertIn("Q6", t["open"])
        self.assertEqual(p["Q7"]["less"], 0.0)                      # a pair naming each other is left alone

    def test_member_counts_come_off(self):
        t, _ = self.table([("university", "System office", 33.7, -84.4, 1e4, "Q9")])
        self.assertEqual(t["pools"]["Q9"]["less"], 3000.0)
        self.assertEqual(t["pools"]["Q9"]["count"], 47000.0)

    def test_site_order_does_not_choose_the_student_count(self):
        # The largest parent figure puts the name match above Q9's count.
        w = sites([("university", "East", 24.5, 118.4, 5e4, "Q3"),
                   ("university", "West", 24.6, 118.4, 5e4, "Q4"),
                   ("university", "Main", 24.7, 118.4, 5e4, "Q1"),
                   ("college", "North", 25.0, 118.5, 5e4, "Q5"),
                   ("college", "South", 24.8, 118.5, 5e4, "Q6"),
                   ("college", "Ming Chuan University", 24.9, 118.4, 5e4, "Q6")])
        parents = {"Q3": {"Q1": 15000}, "Q4": {"Q1": 6000}, "Q5": {"Q9": 12000}, "Q6": {"Q9": 8000}}
        counts = {"Q1": COUNTS["Q1"]}
        with patch.object(cp, "ANCHORS_MAX", 2):
            table, named = cp.build(w, counts, parents, LABELS)
            self.assertEqual(cp.build(w.iloc[::-1], counts, parents, LABELS), (table, named))
        self.assertEqual(named, 0)
        for q, expected in (("Q1", 15000), ("Q9", 12000)):
            pool = table["pools"][q]
            self.assertEqual(pool["raw"], expected)
            self.assertEqual(pool["count"], expected)
            self.assertAlmostEqual(sum(site[3] for site in pool["sites"]), expected, delta=0.2)

    def test_word_boundaries_and_cjk(self):
        n = cp._Names({"kennesaw state university": "Q2", "銘傳大學": "Q1"})
        self.assertEqual(n.held("Kennesaw State University Marietta"), {"Q2"})
        self.assertEqual(n.held("XKennesaw State University"), set())
        self.assertEqual(n.held("銘傳大學金門分部"), {"Q1"})

    def test_generic_label_dropped(self):
        w = sites([("university", "Fachhochschule Nord", 50.0, 8.0, 1e4, "Q11"),
                   ("university", "Fachhochschule Süd", 49.0, 8.0, 1e4, "Q12")])
        names = cp.name_index({"Q10": ["Fachhochschule Ost", "Fachhochschule"]}, {"Q10"}, w, {})
        self.assertNotIn("fachhochschule", names)                    # one word
        self.assertIn("fachhochschule ost", names)
        names = cp.name_index({"Q10": ["Hochschule Nord"]}, {"Q10"}, w, {})
        self.assertIn("hochschule nord", names)                      # "Fachhochschule Nord" holds it at no word boundary
        names = cp.name_index({"Q10": ["Fachhochschule Nord"]}, {"Q10"},
                              sites([("u", "Fachhochschule Nord A", 0, 0, 1, "Q11"), ("u", "Fachhochschule Nord B", 0, 0, 1, "Q12")]), {})
        self.assertNotIn("fachhochschule nord", names)               # held by two other ids' sites

    def test_pack_takes_its_world_share(self):
        t, counts = self.table()
        uni = sites([("university", "Ming Chuan Kinmen", 24.5, 118.4, 5e4, "Q3"),
                     ("college", "National Open University Kinmen", 24.4, 118.3, 1e4, "Q6")])
        rows, out = tier0.university_sizes(uni, counts, PARENTS, t, box(118, 24, 119, 25))
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(float(rows.weight.iloc[0]), 10000.0 * 5 / 20)
        rows, _ = tier0.university_sizes(uni, counts, PARENTS)           # no table: the whole count, as before
        self.assertAlmostEqual(float(rows.weight.iloc[0]), 10000.0)


    def test_buildings_inside_a_site(self):
        # T-3275: a building inside a counted campus joins it; inside an uncounted one it is left out
        uni = sites([("university", "Big U", 0.5, 0.5, 1e6, "Q1"), ("university", "Lecture Hall", 0.5, 0.5, 4e3, ""),
                     ("university", "Area College", 5.5, 5.5, 1e6, ""), ("university", "Physical Plant", 5.5, 5.5, 1e3, "")])
        uni["wkt"] = [box(0, 0, 1, 1).wkt, box(0.49, 0.49, 0.51, 0.51).wkt, box(5, 5, 6, 6).wkt, ""]
        rows, out = tier0.university_sizes(uni, COUNTS, PARENTS)
        self.assertEqual(list(rows.inst), ["Q1", "Q1", ""])
        self.assertTrue(rows.sized_by.iloc[1].startswith("inside"))
        self.assertEqual(list(out.why), ["inside a site with no count"])
        self.assertAlmostEqual(float(rows.weight.iloc[:2].sum()), 10000.0)
        # an uncounted outline drawn around a counted site is the same campus
        uni = sites([("university", "Campus", 0.5, 0.5, 2e6, ""), ("university", "Big U", 0.5, 0.5, 1e6, "Q1")])
        uni["wkt"] = [box(0, 0, 1, 1).wkt, box(0.4, 0.4, 0.6, 0.6).wkt]
        rows, _ = tier0.university_sizes(uni, COUNTS, PARENTS)
        self.assertEqual(list(rows.inst), ["Q1", "Q1"])
        self.assertAlmostEqual(float(rows.weight.sum()), 10000.0)

    def test_taiwan_has_a_national_figure(self):
        share, year = tier0.tertiary_share("TW")
        self.assertAlmostEqual(share, 0.0468, places=4)
        self.assertEqual(tier0.tertiary_source("TW")[1], "https://stats.moe.gov.tw/files/analysis/113_st_report.pdf")


if __name__ == "__main__":
    unittest.main()
