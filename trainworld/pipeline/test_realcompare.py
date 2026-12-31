# docs/architecture.md "Real networks"
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))

import realauto
import realcompare
import realnet


def line(name="1", stops="ABCDEFGHIJ", tph=10, trip=60, trains=10, hop=1000, running=True):
    n = len(stops) - 1
    return {"name": name, "stops": list(stops), "running": running, "tph": tph, "trip_min": trip, "trains": trains,
            "hop_m": [[hop] * n, [hop] * n], "straight_m": [1000] * n}


def compare(old, new, **facts):
    r = realcompare.compare(old, new, **facts)
    return r["stop"], len(r["named"])


STEADY = [line(str(i), [f"{i}{c}" for c in "ABCDE"]) for i in range(9)]


class Lines(unittest.TestCase):
    def test_nothing_moved(self):
        self.assertEqual(compare(STEADY, STEADY), (False, 0))

    def test_fewer_trains_an_hour(self):
        old, new = [line(tph=10), *STEADY], [line(tph=5), *STEADY]
        self.assertEqual(compare(old, new), (True, 1))
        self.assertEqual(compare(old, new, asks=[9.0] * 10), (True, 1))
        self.assertEqual(compare(old, new, asks=[5.0] * 10), (False, 1))

    def test_a_line_that_stopped_running_runs_no_trains(self):
        self.assertEqual(compare([line(), *STEADY], [line(running=False, trip=0), *STEADY]), (True, 1))

    def test_gains_only_name_the_line(self):
        self.assertEqual(compare([line()], [line(tph=20, trains=20)]), (False, 1))

    def test_fewer_trains_on_a_shorter_trip(self):
        self.assertEqual(compare([line(trip=60, trains=10)], [line(trip=55, trains=9)]), (False, 0))

    def test_round_trip(self):
        self.assertEqual(compare([line(trip=100)], [line(trip=130)]), (True, 1))
        self.assertEqual(compare([line(trip=100)], [line(trip=115)]), (False, 1))
        self.assertEqual(compare([line(trip=100)], [line(trip=60)]), (False, 1))
        self.assertEqual(compare([line(trip=10)], [line(trip=14)]), (False, 0))

    def test_stops(self):
        old = [line(), line("2")]
        self.assertEqual(compare(old, [line(stops="ABCDEFGH"), line("2")]), (False, 1))
        self.assertEqual(compare(old, [line(stops="ABCDEFG"), line("2")]), (True, 1))

    def test_a_city_down_with_no_line_far_down(self):
        r = realcompare.compare(STEADY, [{**l, "tph": 8.9} for l in STEADY])
        self.assertEqual((r["stop"], r["fewer"], r["named"]), (True, True, []))

    def test_lost_station(self):
        old = [line(), line("2", "XYZ")]
        r = realcompare.compare(old, [line(), line("2", "XY")])
        self.assertEqual((r["stop"], r["lost"]), (True, {"routes": [], "stations": ["Z"]}))

    def test_another_spelling_of_a_name_is_no_loss(self):
        self.assertEqual(compare([line("Ｋｋ", ["Ｙｒｐ野比", "B"])], [line("KK", ["ＹＲＰ野比", "b"])]), (False, 0))

    def test_a_loop_on_one_hop(self):
        old, new = [line()], [line()]
        new[0]["hop_m"][1][2] = 1600  # the return run from H to G
        self.assertEqual(compare(old, new, offs=[[False] * 9]), (False, 1))
        self.assertEqual(compare(old, new, offs=[[k == 6 for k in range(9)]]), (True, 1))
        self.assertEqual(compare(old, new), (True, 1))
        new[0]["straight_m"][6] = 1100
        self.assertEqual(compare(old, new), (False, 0))

    def test_hops_off_the_mapped_track(self):
        pieces = [{"ends": [0, 1], "off_graph": False}, {"ends": [2, 1], "off_graph": True}, {"ends": [2, 3], "off_graph": False}]
        path = [[0, 1, 0], [1, -1, 0], [2, 1, 0]]
        self.assertEqual(realcompare.hops_off({"path": path, "stops": [0, 2, 3]}, pieces), [True, False])
        self.assertIsNone(realcompare.hops_off({"path": path, "stops": [0, 7]}, pieces))

    def test_renamed_and_reordered_lines_pair_up(self):
        old = [line("M1", "ABCD"), line("M2", "PQRS"), line("M2 express", "PS")]
        new = [line("Blue P - S", "PS"), line("Green", "PQRST"), line("Red", "DCBA")]
        self.assertEqual(realcompare.pairs(old, new), {0: 2, 1: 1, 2: 0})

    def test_equal_stops_pair_by_route_then_place(self):
        old = [line("A"), line("B"), line("B")]
        self.assertEqual(realcompare.pairs(old, [line("C"), line("B"), line("B")]), {0: 0, 1: 1, 2: 2})
        self.assertEqual(realcompare.pairs(old, [line("B"), line("B"), line("A")]), {0: 2, 1: 1, 2: 0})

    def test_a_pattern_joined_into_another_is_only_named(self):
        r = realcompare.compare([*STEADY, *STEADY[:1]], [{**STEADY[0], "tph": 20}, *STEADY[1:]])
        self.assertEqual((r["stop"], len(r["named"])), (False, 2))

    def test_lines_that_only_cross_are_two_lines(self):
        self.assertEqual(realcompare.pairs([line(stops="ABCDEF")], [line(stops="ABXYZ")]), {})
        self.assertEqual(realcompare.pairs([line(stops="ABCDEF")], [line(stops="ABXY")]), {0: 0})
        self.assertEqual(realcompare.pairs([line(stops="AB")], [line(stops="AX")]), {})

    def test_route_codes_from_the_lines_own_ends(self):
        lines = [{"name": "Southeastern Cannon Street - Dartford", "stops": ["Cannon Street / Bank", "Dartford"]},
                 {"name": "Southeastern Cannon Street - Dartford express", "stops": ["Cannon Street / Bank", "Dartford"]},
                 {"name": "Detkovo - Povarovo", "stops": ["Detkovo", "Povarovo"]}]
        self.assertEqual(realcompare.save_service(lines)[0], {"Southeastern", "Detkovo - Povarovo"})


class Ship(unittest.TestCase):
    """`ship` over plain rows standing in for the saves: Tokyo is hand-made, Shanghai and Moscow are built by `build`."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out, self.packs = Path(tmp.name, "out"), Path(tmp.name, "real")
        self.out.mkdir()
        self.packs.mkdir()
        self.rows = {}
        for patch in (mock.patch.object(realauto, "OUT", str(self.out)),
                      mock.patch.dict("os.environ", {"REALNET_PACKS_REAL": str(self.packs), "REALSAVE_EXE": "realsave"}),
                      mock.patch.object(realcompare, "rates", side_effect=lambda exe, save: self.rows[Path(save).name]),
                      mock.patch.object(realauto, "write_app_list")):
            patch.start()
            self.addCleanup(patch.stop)
        copy = mock.patch.object(realnet, "copy_shipped")
        self.copied = copy.start()
        self.addCleanup(copy.stop)

    def city(self, city, tph):
        self.rows.update({f"{city}.save": [line()], f"{city}_real.save": [line(tph=tph)]})
        (self.packs / f"{city}.save").touch()
        (self.out / f"{city}_real.save").touch()
        (self.out / f"{city}_real.json").write_text(json.dumps({"lines": [{"name": "1", "route": "1"}]}))
        (self.out / f"auto_{city}.json").write_text(json.dumps({"city": city, "pass": True, "detours": []}))

    def ship(self, *args):
        self.copied.reset_mock()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            realauto.cmd_ship(list(args))
        return (self.copied.call_args[0][0] if self.copied.called else []), out.getvalue()

    def test_an_accepted_city_ships_and_its_neighbor_stays(self):
        self.city("sha", 3)
        self.city("mos", 3)
        self.assertEqual(self.ship("sha", "mos")[0], [])
        copied, text = self.ship("sha", "mos", "--accept", "sha=its new timetable")
        self.assertEqual(copied, ["sha"])
        self.assertIn("accepted: its new timetable", text)
        self.assertIn('--accept mos="why"', text)

    def test_accept_needs_a_city_of_the_run_and_a_reason(self):
        self.city("sha", 3)
        for bad in ("sha=", "sha", "mos=why"):
            with self.assertRaises(SystemExit):
                self.ship("sha", "--accept", bad)
        with self.assertRaises(SystemExit):
            self.ship("sha", "--force")

    def test_a_hand_made_city_is_read_off_its_files(self):
        self.city("tyo", 10)
        (self.out / "auto_tyo.json").unlink()
        model = {"nodes": [{"xy": [x, 0]} for x in (0, 1000)], "edges": [{"a": 0, "b": 1}], "lines": [{"stops": [0, 1], "path": [0]}]}
        track = {"stations": [{"name": n} for n in "AB"], "demand": {"line_n": [2], "stops": [0, 1]},
                 "lines": [{"index": 0, "name": "1", "hop_m": [[1000], [1000]]}]}
        files = {"": {"lines": [{"name": "1", "route": "1", "tph": [10, 5, 1]}]}, "_track": track,
                 "_corridors": {"model": model, "pieces": [{"ends": [0, 1], "off_graph": False}], "lines": [{"path": [[0, 1, 0]], "stops": [0, 1]}]}}

        def write():
            for name, body in files.items():
                (self.out / f"tyo_real{name}.json").write_text(json.dumps(body))
        write()
        self.assertEqual(self.ship("tyo")[0], ["tyo"])
        self.rows["tyo_real.save"] = [line(tph=3)]
        self.assertEqual(self.ship("tyo")[0], [])
        self.rows["tyo_real.save"] = [line()]
        track["lines"][0]["hop_m"][1] = [3100]
        write()
        self.assertEqual(self.ship("tyo")[0], [])
        track["lines"][0]["hop_m"][1] = [1000]
        write()
        (self.out / "tyo_real_corridors.json").unlink()
        self.assertEqual(self.ship("tyo")[0], [])

    def test_compare_builds_no_program(self):
        with mock.patch.dict("os.environ"), mock.patch("simbin.exe") as build:
            del realauto.os.environ["REALSAVE_EXE"]
            with self.assertRaises(SystemExit):
                realauto.cmd_compare(["sha"])
            build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
