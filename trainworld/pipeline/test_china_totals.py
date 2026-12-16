"""china.derive_factors on a fixture: every row's townships sum to its total over the whole table, a
parent's remainder covers what its children don't, and each refusal names its row."""
import copy
import os
import tempfile
import unittest

import china

# 2020 count of each county (6-digit 2018 code)
COUNTY = {"310101": 100, "310102": 200, "310103": 300, "310201": 400, "310202": 100,
          "310301": 150, "310302": 50, "310401": 100, "320101": 50}


def row(codes, name, total, year="2024"):
    return {"codes": codes, "name": name, "year": year, "total": total, "source": "fixture"}


ROWS = [row("31", "Province", 1850), row("3101", "Pref A", 800), row("3102", "Pref B", 600),
        row("310103", "County A3", 450), row("310301+310302", "Merged pair", 300)]


class ChinaTotals(unittest.TestCase):
    def derive(self, rows=ROWS):
        return china.derive_factors(copy.deepcopy(rows), COUNTY)

    def test_each_row_sums_to_its_total(self):
        _, report = self.derive()
        for r, total, got in report:
            self.assertAlmostEqual(got, total, msg=r["name"])

    def test_remainder_covers_what_children_do_not(self):
        f, _ = self.derive()
        self.assertAlmostEqual(f["310103"], 1.5)                    # its own row
        self.assertAlmostEqual(f["310101"], 350 / 300)              # Pref A minus County A3, over A1 + A2
        self.assertAlmostEqual(f["310201"], 1.2)                    # Pref B: 600 over 500
        self.assertAlmostEqual(f["310401"], 1.5)                    # province minus its prefectures and pair
        self.assertAlmostEqual(f["310301"], 1.5)                    # one factor for a + set
        self.assertEqual(f["320101"], 1.0)                          # in no row

    def test_a_parent_its_children_cover_is_a_check_row(self):
        rows = [row("3101", "Pref A", 600), row("310101", "A1", 150), row("310102", "A2", 250), row("310103", "A3", 200)]
        f, report = self.derive(rows)
        self.assertAlmostEqual(f["310101"], 1.5)
        self.assertAlmostEqual(sum(got for r, _, got in report if r["name"] == "Pref A"), 600)

    def test_covered_parent_must_match_its_children(self):
        kids = [row("310101", "A1", 150), row("310102", "A2", 250), row("310103", "A3", 200)]
        self.derive([row("3101", "Pref A", 601)] + kids)  # rounding
        self.refuses([row("3101", "Pref A typo", 700)] + kids, "Pref A typo")

    def test_factor_far_from_2020_refuses(self):
        self.refuses([row("3101", "Pref A", 305), row("310103", "A3", 300)], "Pref A")  # 5 over 300 people

    def test_bad_totals_name_the_row(self):
        for bad in ("nan", "inf", "-5", "0", "abc", ""):
            self.refuses([row("3101", "Bad total", bad)], "Bad total")

    def test_empty_table_refuses(self):
        self.refuses([], "no rows")

    def test_csv_file_cases(self):
        with tempfile.TemporaryDirectory() as d:
            def write(text):
                p = os.path.join(d, "t.csv")
                with open(p, "w", encoding="utf-8") as f:
                    f.write(text)
                return p
            with self.assertRaises(SystemExit) as cm:
                china.read_rows(os.path.join(d, "missing.csv"))
            self.assertIn("missing.csv", str(cm.exception))
            with self.assertRaises(SystemExit) as cm:
                china.read_rows(write("codes,name,year\n31,A,2024\n"))
            self.assertIn("total", str(cm.exception))
            with self.assertRaises(SystemExit) as cm:
                china.read_rows(write("codes,name,year,total\n31,Short,2024\n"))
            self.assertIn("Short", str(cm.exception))
            self.assertEqual(china.read_rows(write("codes,name,year,total\n")), [])  # derive_factors refuses it
            self.assertEqual(len(china.read_rows(write("codes,name,year,total\n31,A,2024,5\n"))), 1)

    def refuses(self, rows, name):
        with self.assertRaises(SystemExit) as cm:
            self.derive(rows)
        self.assertIn(name, str(cm.exception))

    def test_refusals_name_the_row(self):
        self.refuses(ROWS + [row("319999", "Nowhere", 10)], "Nowhere")
        self.refuses(ROWS + [row("3101", "Pref A again", 900)], "Pref A again")
        self.refuses(ROWS + [row("310103", "A3 again", 900)], "A3 again")
        self.refuses(ROWS + [row("3201", "Other province", 10, "2025"), row("32", "Province 32", 60, "2025"),
                             row("320101", "Other year", 60, "2024")], "Other year")
        self.refuses(ROWS + [row("31+3201", "Mixed length", 10)], "Mixed length")
        self.refuses([row("3101", "Pref A", 400), row("310103", "A3", 450)], "Pref A")
        self.refuses([row("31", "Province", 900), row("3102", "Pref B", 500), row("310301+310201", "Straddler", 100)],
                     "Straddler")


if __name__ == "__main__":
    unittest.main()
