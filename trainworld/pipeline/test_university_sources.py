import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h3
import numpy as np
import pandas as pd
from shapely.geometry import box

import canada
import enrich_universities as u
import tier0
import usa


class UniversitySources(unittest.TestCase):
    def test_nonoverlapping_levels_online_exclusion_and_child_campus(self):
        directory = pd.DataFrame([dict(UNITID=i, INSTNM=str(i), LATITUDE=5.0, LONGITUD=5.0,
            ACT="G" if i == 2 else "A", CYACTIVE=1, NEWID=1 if i == 3 else -2,
            DEGGRANT=1, F1SYSNAM="same system") for i in range(1, 5)])
        enrollment = pd.DataFrame([dict(UNITID=i, EFDELEV=level, EFDETOT=total,
            EFDEEXC=online if i != 4 else -1) for i in range(1, 5)
            for level, total, online in [(1,1000,200),(2,900,150),(3,600,100),(11,300,50),(12,100,20)]])
        records, excluded = u.institutions(directory, enrollment, box(0,0,10,10))
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["enrollment"], 580)
        self.assertEqual(records[0]["exclusively_online"], 120)
        self.assertEqual(len(excluded), 3)
        # Equal coordinates/system do not collapse distinct reporting institutions.
        directory.loc[directory.UNITID == 2, "ACT"] = "A"
        records, _ = u.institutions(directory, enrollment, box(0,0,10,10))
        self.assertEqual(sum(r["enrollment"] for r in records), 1160)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            u.institutions(directory, pd.concat([enrollment,enrollment.iloc[:1]]), box(0,0,10,10))

    def test_not_applicable_online_blank_requires_full_in_person_evidence(self):
        directory=pd.DataFrame([dict(UNITID=1,INSTNM="One",LATITUDE=5.0,LONGITUD=5.0,
            ACT="A",CYACTIVE=1,NEWID=-2,DEGGRANT=1,F1SYSNAM="")])
        enrollment=pd.DataFrame([dict(UNITID=1,EFDELEV=3,EFDETOT=100,EFDEEXC=np.nan,
            XEFDEEXC="A",EFDENON=100)])
        rows,_=u.institutions(directory,enrollment,box(0,0,10,10))
        self.assertEqual(rows[0]["enrollment"],100)
        enrollment.loc[0,"EFDENON"]=90
        rows,excluded=u.institutions(directory,enrollment,box(0,0,10,10))
        self.assertFalse(rows)
        self.assertEqual(excluded[0]["reason"],"invalid_enrollment_or_online_count")

    def test_merger_splits_over_absorbed_campuses_by_prior_enrollment(self):
        # T-142: 1 absorbed 2 and 3 this year; 3 lies outside the pack, 4 is unrelated
        directory = pd.DataFrame([
            dict(UNITID=1, INSTNM="Merged", LATITUDE=5.0, LONGITUD=5.0, ACT="A", CYACTIVE=1, NEWID=-2, DEGGRANT=1, F1SYSNAM=""),
            dict(UNITID=2, INSTNM="Campus in", LATITUDE=6.0, LONGITUD=6.0, ACT="C", CYACTIVE=3, NEWID=1, DEGGRANT=1, F1SYSNAM=""),
            dict(UNITID=3, INSTNM="Campus out", LATITUDE=50.0, LONGITUD=50.0, ACT="C", CYACTIVE=3, NEWID=1, DEGGRANT=1, F1SYSNAM=""),
            dict(UNITID=4, INSTNM="Other", LATITUDE=7.0, LONGITUD=7.0, ACT="A", CYACTIVE=1, NEWID=-2, DEGGRANT=1, F1SYSNAM="")])
        now = pd.DataFrame([dict(UNITID=1, EFDELEV=3, EFDETOT=1000, EFDEEXC=0), dict(UNITID=4, EFDELEV=3, EFDETOT=50, EFDEEXC=0)])
        before = pd.DataFrame([dict(UNITID=i, EFDELEV=3, EFDETOT=t, EFDEEXC=o) for i, t, o in [(1, 300, 100), (2, 400, 100), (3, 500, 0), (4, 60, 0)]])
        rows, _ = u.institutions(directory, now, box(0, 0, 10, 10), before)
        by = {(r["unitid"], r.get("campus_unitid")): r["enrollment"] for r in rows}
        # shares 200 : 300 : 500 of last year's eligible; the outside campus's share is not in the pack
        self.assertEqual(by, {(1, 1): 200, (1, 2): 300, (4, None): 50})
        rows, _ = u.institutions(directory, now, box(0, 0, 10, 10))
        self.assertEqual({r["unitid"]: r["enrollment"] for r in rows}, {1: 1000, 4: 50})

        index = {h3.str_to_int(h3.latlng_to_cell(x, x, 9)): i for i, x in enumerate([5, 6, 7])}
        with patch.object(u, "source", side_effect=[(frame, "") for frame in (directory, now, before)]):
            weights, meta, _, _ = u.university_inputs(box(0, 0, 10, 10), index, len(index))
        np.testing.assert_array_equal(weights, [200, 300, 50])
        self.assertEqual(meta["source_total"], 550)

    def test_adults_exclude_all_under18_and_use_full_county_fallback(self):
        rows = []
        for key, children in [("36001000002",20),("34001000002",40),("09-000002",60)]:
            row = {"key":key,"B01001_E001":100}
            row.update({f"B01001_E{i:03d}":0 for i in [3,4,5,6,27,28,29,30]})
            row["B01001_E003"] = children
            rows.append(row)
        blocks = pd.DataFrame({"geoid":["360010000010001","340010000010001","090010000010001"],"pop":[100]*3})
        with patch.object(u.wfh,"extract",return_value=pd.DataFrame(rows)):
            weights, fallback = u.adult_weights(blocks)
        np.testing.assert_allclose(weights,[80,60,60])
        self.assertEqual(fallback,3)


# docs/country-data.md, Universities: an official count replaces the estimate even when the zone has no sites.
class PlannedUniversities(unittest.TestCase):
    def setUp(self):
        directory = pd.DataFrame([dict(UNITID=1, INSTNM="One", LATITUDE=5., LONGITUD=5.,
                                       ACT="A", CYACTIVE=1, NEWID=-2, DEGGRANT=1, F1SYSNAM="")])
        enrollment = pd.DataFrame([dict(UNITID=1, EFDELEV=3, EFDETOT=600, EFDEEXC=100)])
        inputs = iter([(directory, ""), (enrollment, ""), (enrollment, "")] * 2)
        source = patch.object(u, "source", side_effect=inputs)
        source.start()
        self.addCleanup(source.stop)
        self.boundary = box(0, 0, 10, 10)
        self.cell = h3.latlng_to_cell(5, 5, 9)
        self.index = {h3.str_to_int(self.cell): 0}

    def test_empty_and_unplaceable(self):
        weights, meta, _, _ = u.university_inputs(box(0, 0, 1, 1), self.index, 1)
        np.testing.assert_array_equal(weights, [0])
        self.assertEqual(meta["location_match_share"], 1)
        with self.assertRaisesRegex(ValueError, "coverage below 95%"):
            u.university_inputs(self.boundary, {}, 0)

    def test_largest_outline_and_point_fallback(self):
        index = {h3.str_to_int(c): i for i, c in enumerate(h3.grid_disk(self.cell, 1))}
        ed = pd.DataFrame([dict(kind="college", m2=area, wkt=box(5-d, 5-d, 5+d, 5+d).wkt)
                           for d, area in [(0.0001, 500), (0.005, 1200000)]])
        locate = tier0.campus_locator(ed, index, {})
        weights, meta, audit, _ = u.university_inputs(self.boundary, index, len(index), locate)
        self.assertEqual(np.count_nonzero(weights), len(index))
        self.assertAlmostEqual(meta["enrolled"], 500, places=4)
        self.assertEqual(meta["location_match_share"], 1)
        self.assertEqual(audit["institutions"][0]["cells"], len(index))
        self.assertIsNone(locate(6, 6))
        self.assertIsNone(tier0.campus_locator(ed, {}, {})(5, 5))

    def education(self, unit):
        cfg = usa.plan_hooks(dict(id="test", units={unit: ["01001" if unit == "USA" else "72001"]}))
        cfg["iso2"] = "US" if unit == "USA" else "PR"
        ed = pd.DataFrame([dict(kind=k, name=k, m2=10000, lat=5., lon=5., wkt="", wikidata="")
                           for k in ("school", "college")])
        header = {"arrays": [dict(name="pop", count=1, offset=0, dtype="f32")]}
        pack = ("test", header, np.array([1000], "<f4").tobytes(), list(self.index))
        with (tempfile.TemporaryDirectory() as work, patch.object(u.b, "WORK", work),
              patch.object(u.b, "CITIES", {"test": cfg}), patch.object(tier0, "osm_education", return_value=ed),
              patch.object(canada, "pack_cells", return_value=pack), patch.object(canada, "rewrite") as write,
              patch.object(tier0, "tertiary_share", return_value=(0.05, 2023)),
              patch.object(tier0, "wikidata_students", return_value={}),
              patch.object(tier0, "wikidata_parents", return_value={}), patch("campus_pools.load", return_value=None)):
            tier0.education_osm("test", self.boundary, 0.2)
            audit = json.loads(Path(work, "test.universities.audit.json").read_text())
        buf = write.call_args.args[2]
        return header, {a["name"]: np.frombuffer(buf, "<f4", a["count"], a["offset"]) for a in header["arrays"]}, audit

    def test_official_destinations_keep_planned_origins_and_schools(self):
        hand, _, _, _ = u.university_inputs(self.boundary, self.index, 1)
        header, arrays, audit = self.education("USA")
        np.testing.assert_array_equal(arrays["university_enrollment"], hand)
        self.assertEqual(header["university"]["enrolled"], 500)
        self.assertEqual(header["university"], audit["metadata"])
        np.testing.assert_array_equal(arrays["university_adults"], [800])
        np.testing.assert_array_equal(arrays["school_children"], [200])
        np.testing.assert_allclose(arrays["school_enrollment"], [200 * tier0.SCHOOL_ENROL])

    def test_puerto_rico_keeps_world_estimate(self):
        header, arrays, _ = self.education("PRI")
        self.assertIn("Wikidata", header["university"]["coverage"])
        np.testing.assert_array_equal(arrays["university_enrollment"], [50])


if __name__ == "__main__":
    unittest.main()
