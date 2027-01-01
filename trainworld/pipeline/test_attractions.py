"""Which attractions are left out as gone, shut or an office, and what spares one (docs/data-register.md "Which places
are attractions")."""
import time
import unittest

import attractions_json as aj

MUSEUM, ZOO, CASTLE, PALACE, RUIN = aj.MUSEUM, "Q43501", "Q23413", "Q16560", aj.RUIN
CLOSED, DEMOLISHED, PROPOSED = "Q104664889", "Q56556915", "Q811683"


def place(kind, *classes, figure=None):
    figs = [{"v": "500000", "t": f"{figure}-01-01"}] if figure else []
    return {"kinds": {kind}, "classes": {kind, *classes}, "figs": figs}


class GoneIds(unittest.TestCase):
    def gone(self, by, ended={}, state={}, standing=(), offices=()):
        have = {"dissolved": [{"s": s, "t": f"{y}-01-01"} for s, y in ended.items()],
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

    def test_a_closed_castle_stays(self):
        self.assertEqual(self.gone({"x": place(CASTLE)}, state={"x": CLOSED}), {})

    def test_only_a_museum_opens_an_office(self):
        by = {"museum": place(MUSEUM), "listed": place(PALACE, figure=2024)}
        self.assertEqual(self.gone(by, standing=["listed"], offices=by), {"listed": "government office"})

    def test_a_listing_spares_nothing_only_proposed(self):
        self.assertIn("x", self.gone({"x": place(ZOO)}, state={"x": PROPOSED}, standing=["x"]))


if __name__ == "__main__":
    unittest.main()
