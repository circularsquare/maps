"""The names zones show (docs/zones.md "Names")."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zone_aliases  # noqa: E402

KINDS = ["city", "town", "village"]


def town(name, pop, km=0, *others):
    """A place-list row `km` north of every fixture zone's centre."""
    return [name, 1, 0.0, km / 111.2, pop, *([list(others)] if others else [])]


def zone(zid, name, trips=0, cc="RU"):
    return {"id": zid, "name": name, "center": [0.0, 0.0], "country": cc, "localTrips": trips}


class ShownNames(unittest.TestCase):
    def run_main(self, cities, places, hand=None, last=None):
        """zone-shown.json as `main` leaves it, from a temporary root."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            game, packs = root / "app" / "src" / "game", root / "data" / "packs"
            game.mkdir(parents=True)
            packs.mkdir(parents=True)
            (game / "registry.json").write_text(json.dumps({"cities": cities}), encoding="utf-8")
            (game / "zone-names.json").write_text(json.dumps(hand or {}), encoding="utf-8")
            if last is not None:
                (game / "zone-shown.json").write_text(json.dumps(last), encoding="utf-8")
            for zid, rows in places.items():
                (packs / f"{zid}.places.json").write_text(json.dumps({"kinds": KINDS, "places": rows}), encoding="utf-8")
            with mock.patch.multiple(zone_aliases, PACKS=packs, REGISTRY=game / "registry.json", HAND=game / "zone-names.json",
                                     OUT=game / "zone-aliases.json", SHOWN=game / "zone-shown.json"), mock.patch("builtins.print"):
                zone_aliases.main()
            return json.loads((game / "zone-shown.json").read_text(encoding="utf-8"))

    def test_a_kind_of_authority_gives_the_main_city(self):
        got = self.run_main(
            [zone("kvk", "Kavkazsky District"), zone("vok", "Voskresensky District"), zone("prm", "Permsky District")],
            {"kvk": [town("Kropotkin", 80_000, 5)],
             "vok": [town("Orekhovo-Zuyevo", 120_000, 58), town("Voskresensk", 90_000, 1)],
             "prm": [town("Kondratovo", 20_000, 1), town("Perm", 1_000_000, 8)]})
        self.assertEqual(got, {"kvk": "Kropotkin", "vok": "Voskresensk", "prm": "Perm"})

    def test_no_town_and_other_scripts(self):
        got = self.run_main(
            [zone("a", "Borzinsky District"), zone("b", "Liskinsky District"), zone("c", "Shilkinsky District")],
            {"b": [town("Лиски", 55_000, 1, "Лиски-город", "Liski")],
             "c": [town("Шилка", 90_000, 1), town("Pervomaysky", 9_000, 20)]})
        self.assertEqual(got, {"a": "Borzinsky", "b": "Liski", "c": "Pervomaysky"})

    def test_everyday_words_stay_and_brackets_go(self):
        places = {z: [town("Elsewhere", 500_000)] for z in ("k", "b", "o", "r")}
        got = self.run_main(
            [zone("k", "Kern County", cc="US"), zone("b", "Batangas City", cc="PH"), zone("o", "Oberbergischer Kreis", cc="DE"),
             zone("r", "Rotterdam [The Hague]", cc="NL")], places)
        self.assertEqual(got, {"r": "Rotterdam"})

    def test_hand_set_and_gone_zones_get_no_line(self):
        got = self.run_main([zone("a", "Klinsky District")], {"a": [town("Klin", 80_000)]},
                            hand={"a": {"name": "Klin town"}}, last={"a": "Klin", "gone": "Tara"})
        self.assertEqual(got, {})

    def test_a_written_name_stays_while_its_town_does(self):
        cities = [zone("n", "Bogorodsky District")]
        towns = [town("Noginsk", 100_000, 1), town("Elektrostal", 900_000, 1)]
        self.assertEqual(self.run_main(cities, {"n": towns}, last={"n": "Noginsk"}), {"n": "Noginsk"})
        self.assertEqual(self.run_main(cities, {"n": towns[1:]}, last={"n": "Noginsk"}), {"n": "Elektrostal"})
        self.assertEqual(self.run_main(cities, {"n": towns}, last={"n": "Bogorodsky"}), {"n": "Elektrostal"})

    def test_no_two_in_a_country_share_a_name(self):
        rows = [town("Tara", 30_000)]
        # a registry name shown as it is, or a hand-set one, wins over a written one
        for hand, fixed in (({}, "Tara"), ({"f": {"name": "Tara"}}, "Elsewhere")):
            self.assertEqual(self.run_main([zone("w", "Tarsky District", 9), zone("f", fixed)], {"w": rows}, hand=hand), {})
        two = [zone("small", "Tarsky District", 1), zone("big", "Tara Urban Okrug", 2), zone("abroad", "Tara District", 0, "IE")]
        got = self.run_main(two, {z["id"]: rows for z in two}, last={"small": "Tara"})
        self.assertEqual(got, {"big": "Tara", "abroad": "Tara"})


if __name__ == "__main__":
    unittest.main()
