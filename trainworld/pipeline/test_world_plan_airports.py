"""An airport belongs to the zone of the city it serves: airport_misfits lists an airport over 1M passengers whose
point is in a smaller zone than the city it serves, and nothing else."""
import unittest

from shapely.geometry import box

import enrich_airports as ea
import world_plan as wp

# Munich's shape: the airport 28 km north-east of Munich's centre, in the next zone, whose centre is 59 km off
MUC = ("MUC", "Munich Airport", 11.786, 48.354, 47e6)


def zones(city_people=2.83e6, other_people=1.05e6):
    return {"mun": {"name": "Munich", "people": city_people, "origin": (11.576, 48.142), "ll": box(11.0, 47.8, 11.7, 48.6)},
            "rse": {"name": "Rosenheim", "people": other_people, "origin": (12.059, 47.85), "ll": box(11.7, 47.4, 13.1, 48.6)}}


class HubShares(unittest.TestCase):
    def test_city_share_overrides_hub_estimate(self):
        changi = {"ident": "WSSS"}
        self.assertEqual(ea.od_share_of(changi, {}), (0.65, "hub table"))
        self.assertEqual(ea.od_share_of(changi, {"od_share": {"WSSS": 0.8}}), (0.8, "config"))


class AirportMisfits(unittest.TestCase):
    def test_airport_in_a_smaller_neighbour_is_listed(self):
        got = wp.airport_misfits([MUC], zones())
        self.assertEqual([(m["airport"], m["zone"], m["city"]) for m in got], [("MUC", "rse", "mun")])
        self.assertAlmostEqual(got[0]["km"], 27.8, delta=1.0)

    def test_airport_in_its_city_zone_is_not(self):
        self.assertEqual(wp.airport_misfits([("X", "x", 11.5, 48.2, 5e6)], zones()), [])

    def test_small_airport_is_not(self):
        self.assertEqual(wp.airport_misfits([MUC[:4] + (0.9e6,)], zones()), [])

    def test_holder_near_the_city_size_is_not(self):
        # a zone of over half the city's people is a city of its own, not a misfit to move
        self.assertEqual(wp.airport_misfits([MUC], zones(other_people=1.5e6)), [])

    def test_airport_in_no_zone_is_not(self):
        self.assertEqual(wp.airport_misfits([("Y", "y", 14.0, 48.0, 5e6)], zones()), [])

    def test_town_next_door_does_not_win_on_distance(self):
        # the airport 2 km from a 0.2M town's centre still serves the 2.83M city 28 km off
        z = zones()
        z["rse"].update(origin=(11.80, 48.37), people=0.2e6)
        self.assertEqual([m["city"] for m in wp.airport_misfits([MUC], z)], ["mun"])


class AirportOwner(unittest.TestCase):
    """An airport just off a zone's coast belongs to the nearest zone of its country within 1 km, else to none."""
    # Naha's shape: the point 18 m off the coast of the only zone near it (0.0002 degrees is about 20 m)
    ZONES = {"oka": ("JP", box(127.0, 26.0, 127.6, 26.5)), "kag": ("JP", box(128.0, 26.0, 128.5, 26.5))}

    def test_covered_airport_belongs_to_its_zone_only(self):
        self.assertEqual(ea.owners_of(127.3, 26.2, "JP", self.ZONES), {"oka"})

    def test_airport_just_off_the_coast_belongs_to_the_nearest_zone(self):
        self.assertEqual(ea.owners_of(127.6002, 26.2, "JP", self.ZONES), {"oka"})

    def test_airport_of_another_country_stays_out(self):
        self.assertEqual(ea.owners_of(127.6002, 26.2, "GI", self.ZONES), set())

    def test_airport_beyond_the_near_limit_stays_out(self):
        self.assertEqual(ea.owners_of(127.62, 26.2, "JP", self.ZONES), set())

    def test_orphan_check_lists_only_big_airports_with_a_zone_near(self):
        zones = {"oka": {"country": "JP", "ll": box(127.0, 26.0, 127.6, 26.5)}}
        ports = [("A", "a", 127.65, 26.2, 5e6, "JP"), ("B", "b", 127.6002, 26.2, 5e6, "JP"),
                 ("C", "c", 127.65, 26.2, 0.5e6, "JP"), ("D", "d", 129.0, 26.2, 5e6, "JP")]
        self.assertEqual([(m["airport"], m["zone"]) for m in wp.airport_orphans(ports, zones)], [("A", "oka")])


if __name__ == "__main__":
    unittest.main()
