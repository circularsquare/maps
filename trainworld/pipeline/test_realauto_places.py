"""A stop's name is its place's (docs/architecture.md "Real networks"): the next city's names can break it unseen."""
import unittest

import realauto


def named(rows, routes=()):
    """{the stop's name: its name after `place_names`}, for stops (name, metres east) on routes of their names."""
    stops = {i: ({"name": n}, m / 111195.0, 0.0) for i, (n, m) in enumerate(rows)}
    ids = {i: {j for j, (n, _) in enumerate(rows) if n in r} for i, r in enumerate(routes)}
    out = realauto.place_names(stops, ids, 1.0)
    return [out.get(i, s)[0]["name"] for i, s in stops.items()]


class Places(unittest.TestCase):
    def test_route_labels(self):
        tags = {"ref": "A ↔ B", "name": "Tram: A → B"}
        self.assertEqual(realauto.pick_ref(tags), "")
        self.assertEqual(realauto.line_name(tags, ""), "A - B")
        row = [{"tags": {"name": name}} for name in ("", "North", "South")]
        train = {"route": "train", "ref": "IC 1234", "name": "Intercity"}
        self.assertEqual(realauto.route_name(train, [train], row), "North - South")
        self.assertEqual(train["ref"], "")
        master = {"name": "", "ref": ""}
        self.assertEqual(realauto.route_name(master, [{"route": "train", "name:en": "Circle"}], row), "Circle")

    def test_unlisted_track_is_different_from_missing_track(self):
        def reason(ways):
            return realauto.route_drop([{"route": "subway"}], [[(0, 0), (1, 0)]], [ways], {}, None, None, [])
        self.assertIsNone(reason([]))
        self.assertEqual(reason([42]), "no track in extract")

    def test_worded_endings(self):
        for was, now in (("Central, Platform 9", "Central"), ("Epping Station, Platform 1", "Epping"),
                         ("Paris Gare du Nord – Voie 41", "Paris Gare du Nord"), ("Atocha - Vía 1", "Atocha"),
                         ("出町柳駅1番線", "出町柳駅"), ("谷上駅4･5番線", "谷上駅")):
            self.assertEqual(realauto.unplatformed(was), now)

    def test_every_name_is_cut(self):
        stops = {1: ({"name": "中野", "name:en": "Nakano Platform 1"}, 0.0, 0.0)}
        self.assertEqual(realauto.place_names(stops, {}, 1.0)[1][0], {"name": "中野", "name:en": "Nakano"})
        self.assertEqual(stops[1][0]["name:en"], "Nakano Platform 1")

    def test_a_route_that_numbers_its_platforms(self):
        rows = [("Craigieburn 1", 0), ("Craigieburn 2", 150), ("Roxburgh Park 1", 3000), ("Roxburgh Park 2", 3020),
                ("Upfield 1", 9000), ("Craigieburn 3", 100), ("Upfield 2", 15000)]
        route = {"Craigieburn 1", "Craigieburn 2", "Roxburgh Park 1", "Roxburgh Park 2", "Upfield 1"}
        self.assertEqual(named(rows, [route]), ["Craigieburn", "Craigieburn", "Roxburgh Park", "Roxburgh Park",
                                                "Upfield", "Craigieburn", "Upfield 2"])

    def test_a_worded_ending_is_no_evidence_for_bare_numbers(self):
        rows = [("Atocha - Vía 1", 0), ("Atocha - Vía 2", 20), ("Móstoles-El Soto - Vía 1", 3000),
                ("Móstoles-El Soto - Vía 2", 3020), ("Getafe Sector 3", 9000)]
        self.assertEqual(named(rows, [{n for n, _ in rows}])[-1], "Getafe Sector 3")

    def test_numbers_that_are_names_stay(self):
        for names in (["Terminal 1", "Terminal 2", "Terminal 3"], ["Noida Sector 51", "Noida Sector 52"],
                      ["Getafe Sector 3", "Esplanade (Line 1)"]):
            rows = [(n, 1000 * i if "Noida" in n else 200 * i) for i, n in enumerate(names)]
            self.assertEqual(named(rows, [set(names)]), names)


if __name__ == "__main__":
    unittest.main()
