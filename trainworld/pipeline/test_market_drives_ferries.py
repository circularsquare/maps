"""T-2426: which OSM ferries the routed drives take as car ferries, read from QLever's TSV as it comes."""
import json
import tempfile
import unittest
from pathlib import Path

import market_drives as M

WKT = '"{}"^^<http://www.opengis.net/ont/geosparql#wktLiteral>'
HEAD = M.FERRIES_HEAD


def row(osm, mc="", mv="", vh="", acc="", geom="LINESTRING(0 0,0 1)"):
    q = lambda v: f'"{v}"' if v else ""
    g = WKT.format(geom) if not geom.startswith("POINT") else geom
    return "\t".join([f"<https://www.openstreetmap.org/{osm}>", q(mc), q(mv), q(vh), q(acc), g])


class CarriesCars(unittest.TestCase):
    def test_the_most_specific_key_decides(self):
        self.assertTrue(M.carries_cars("", "yes", "", "", 5))
        self.assertTrue(M.carries_cars("", "", "yes", "", 5))
        self.assertTrue(M.carries_cars("yes", "no", "", "", 5))
        # motorbikes but no cars (Seatruck's Dublin - Liverpool is trucks only)
        self.assertFalse(M.carries_cars("no", "yes", "", "", 200))
        self.assertFalse(M.carries_cars("", "no", "yes", "", 200))
        self.assertFalse(M.carries_cars("", "", "no", "", 200))

    def test_an_untagged_ferry_carries_cars_from_the_floor_on(self):
        km = M.UNTAGGED_CAR_FERRY_KM
        self.assertTrue(M.carries_cars("", "", "", "", km))
        self.assertFalse(M.carries_cars("", "", "", "", km - 1))
        self.assertTrue(M.carries_cars("", "", "", "customers", km))
        for acc in ("no", "private", "permit"):  # rail and freight ferries are private
            self.assertFalse(M.carries_cars("", "", "", acc, 500), acc)


class FerryLines(unittest.TestCase):
    def test_rows_as_qlever_writes_them(self):
        # 0.5 degree of latitude is about 55 km, 0.1 about 11
        rows = [
            row("way/1", geom="LINESTRING(0 0,0 0.5)"),  # long, untagged: in
            row("way/2", geom="LINESTRING(1 0,1 0.1)"),  # short, untagged: out
            row("way/3", mv="yes", geom="LINESTRING(2 0,2 0.1)"),  # short, tagged: in
            row("way/4", mv="no", geom="LINESTRING(3 0,3 0.5)"),  # long, closed to cars: out
            row("way/5", geom="POLYGON((4 0,4 0.3,4.1 0.3,4 0))"),  # a closed way, about 75 km round: in
            row("relation/6", geom="GEOMETRYCOLLECTION(POINT(5 0),LINESTRING(5 0,5 0.3),LINESTRING(5 0.3,5 0.6))"),
            row("node/7", mv="yes", geom="POINT(6 0)"),  # no line
        ]
        with tempfile.TemporaryDirectory() as d:
            src, extra = Path(d) / "f.tsv", Path(d) / "x.json"
            src.write_text(HEAD + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
            extra.write_text(json.dumps({"ids": [], "lines": []}), encoding="utf-8")
            old = M.FERRIES_SRC, M.FERRIES_EXTRA
            M.FERRIES_SRC, M.FERRIES_EXTRA = src, extra
            try:
                lines = M.ferry_lines()
            finally:
                M.FERRIES_SRC, M.FERRIES_EXTRA = old
        self.assertEqual(sorted({round(ln[0][0]) for ln in lines}), [0, 2, 4, 5])
        self.assertEqual(sum(1 for ln in lines if round(ln[0][0]) == 5), 2)


if __name__ == "__main__":
    unittest.main()
