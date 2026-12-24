"""T-3838: a place's `road` is the landmass most of its main land part's people live on, not the one at a single point."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
import market_zones as MZ  # noqa: E402

MAINLAND, ISLAND = 0, 19
STEP = MZ.ZONE_M  # one 6 km zone east


def field():
    """A world field with ISLAND west of longitude 0 and MAINLAND east of it."""
    return SimpleNamespace(wf=SimpleNamespace(countries=[{"iso2": "AA", "gdp": 1e4}],
                                              locate=lambda lon, lat: (0, ISLAND if lon < 0 else MAINLAND)))


def road(sites, people, centre):
    """`zone_centres`' road for a pack of one site per 6 km zone, each (zones east of 0, people, jobs, land part),
    with the header's parts table holding `people`, and its box centre at longitude `centre`."""
    reg = {"cities": [{"id": "zzz", "place": 0, "center": [centre, 0.0], "origin": {"lon": 0.0, "lat": 0.0}}]}
    n = len(people)
    own = ([[(k + 0.5) * STEP, 0.0, float(p), float(j)] for k, p, j, _ in sites], [0.0] * len(sites),
           [{part: float(p + j)} for _, p, j, part in sites],
           {"parts": {"people": people, "jobs": [0] * n, "open": [1] * n, "landmass": [-1] * n}}, None)
    with mock.patch.object(MZ, "own_sites", return_value=own), mock.patch.object(MZ.shared_lock, "read_json", return_value={"country": "AA"}):
        return MZ.zone_centres("zzz", reg, field()).road


class Road(unittest.TestCase):
    def test_people_outvote_the_box_centre(self):
        """Reggio Calabria: the box centre falls in a cell of Sicily's."""
        self.assertEqual(road([(0, 100, 10, 0), (1, 80, 10, 0)], [180], centre=-0.1), MAINLAND)

    def test_people_outvote_the_biggest_zone(self):
        """Ben Gardane: the main part's biggest zone is on Djerba, more of its people in all on the mainland."""
        self.assertEqual(road([(-1, 100, 0, 0), (0, 70, 0, 0), (1, 60, 0, 0)], [230], centre=-0.1), MAINLAND)

    def test_another_part_has_no_vote(self):
        """Virac: the other parts hold the box centre and, together, most of the pack's people."""
        self.assertEqual(road([(-2, 90, 0, 1), (-1, 80, 0, 2), (0, 110, 0, 0)], [110, 90, 80], centre=-0.1), MAINLAND)

    def test_main_part_is_by_people(self):
        """Muna: part 0 leads on people plus jobs, part 1 on people."""
        self.assertEqual(road([(0, 100, 90, 0), (-1, 120, 10, 1)], [100, 120], centre=0.1), ISLAND)


if __name__ == "__main__":
    unittest.main()
