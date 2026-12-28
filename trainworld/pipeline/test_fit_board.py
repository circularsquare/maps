"""The board judges live numbers against the last accepted measurement."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import fit_board as board  # noqa: E402


def number(value, kind="national"):
    return dict(model=value, real=10, kind=kind)


def record(value, state="live"):
    return dict(country="XX", state=state, packs={}, live={"trips": number(value)})


class FitBoard(unittest.TestCase):
    def test_never_joined_island_sends_no_commuters_between_zones(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "island.market.json").write_text(json.dumps(dict(place=1)))
            (folder / "main.market.json").write_text(json.dumps(dict(place=2, commute_place=[2], commute_trips=[10])))
            self.assertEqual(board.commuters(folder, ["island", "main"], None), 0)

    def test_intervals(self):
        for kind, inside, outside in [("national", [6, 14], [5.99, 14.01]),
                                      ("at least", [6, 15], [5]),
                                      ("at most", [0, 13, 14], [15])]:
            with self.subTest(kind=kind):
                for value in inside:
                    self.assertFalse(board.off(number(value, kind)))
                for value in outside:
                    self.assertTrue(board.off(number(value, kind)))
        row = record(0)
        row["live"]["trips"]["kind"] = "at most"
        self.assertIsNone(board.ratio(row, "trips"))

    def test_cities_leave_the_range_in_charge(self):
        doc = dict(day="average", bands=["0-10", "10+"],
                   packs=[dict(id="a", country="PH", both=dict(per_resident=dict(total=[3, 1])),
                               domestic=dict(per_resident=dict(long=[0, 0])))])
        row = record(4)
        row["live"] = board.numbers("PH", doc, None, {}, None, 100, 0, ["a"])
        trips = row["live"]["trips"]
        self.assertEqual([c["place"] for c in trips["cities"]], ["Manila"])
        self.assertIsNone(trips["real"])
        self.assertFalse(list(board.misses(row, row["live"])))
        trips["model"] = 5
        self.assertEqual(list(board.misses(row, row["live"])), ["trips"])

    def test_one_sided_sources(self):
        for cc, key, kind in [("ZA", "trips", "at least"), ("ID", "between", "at most")]:
            ids, target, scope, card, _ = board.geography(cc, window=True, ids=["a", "b"])
            doc = dict(day="average", bands=["0-10", "10+"], packs=[dict(id=p, country=cc) for p in ids],
                       combined={v: dict(per_resident=dict(total=[3, 1], long=[0, 0])) for v in ("domestic", "both")})
            row = dict(record(4), country=cc, approved=dict(models=dict(trips=2)),
                       live=board.numbers(cc, doc, scope, card, target, 100, 0, ids))
            self.assertEqual(row["live"][key]["kind"], kind)
            self.assertIn("far", board.ranges(row))
            self.assertEqual(board.drift(row), ["trips"])

    def test_only_candidates_coexist_at_different_reaches(self):
        curve = dict(joint=True, decay_km=12, decay_pow=1)
        headers = {"a": dict(gravity=curve), "island": dict(gravity={})}
        self.assertEqual(board.reach_of(headers), 12)
        curve["border_factor"] = .5
        self.assertIsNone(board.reach_of(headers))
        rows = []
        for reach in [12, 16, 16]:
            for state in ["live", "candidate"]:
                board.update(rows, dict(record(10, state), packs_reach=reach))
        self.assertEqual([(r["state"], r["packs_reach"]) for r in rows],
                         [("live", 16), ("candidate", 12), ("candidate", 16)])

    def test_only_new_misses_hold(self):
        rows = []
        board.update(rows, record(15))
        board.update(rows, record(16))
        self.assertFalse(board.reasons(rows[0]))
        board.update(rows, record(11))
        self.assertEqual(rows[0]["accepted"]["trips"], number(11))
        board.update(rows, record(15))
        board.update(rows, record(18))
        self.assertEqual(board.reasons(rows[0]), ["trips"])
        self.assertEqual(rows[0]["accepted"]["trips"], number(11))
        board.update(rows, record(9))
        self.assertFalse(board.reasons(rows[0]))
        self.assertEqual(rows[0]["accepted"]["trips"], number(9))

    def test_first_switch_rechecks_old_misses_until_accepted(self):
        rows = [dict(record(16), chosen=False, accepted=record(16)["live"])]
        for value in (15, 16):
            board.update(rows, dict(record(value), chosen=True))
            self.assertEqual(board.reasons(rows[0]), ["trips"])
        board.update(rows, dict(record(14), chosen=True))
        self.assertFalse(board.reasons(rows[0]))
        self.assertTrue(rows[0]["accepted_chosen"])
        board.update(rows, dict(record(15), chosen=True))
        self.assertEqual(board.reasons(rows[0]), ["trips"])
        board.accept(rows[0])
        board.update(rows, dict(record(16), chosen=True))
        self.assertFalse(board.reasons(rows[0]))

    def test_first_record_on_no_cut_needs_a_pass_or_approval(self):
        rows = []
        board.update(rows, dict(record(16), chosen=True))
        self.assertFalse(rows[0]["accepted_chosen"])
        self.assertEqual(board.reasons(rows[0]), ["trips"])
        board.update(rows, dict(record(14), chosen=True))
        self.assertTrue(rows[0]["accepted_chosen"])
        self.assertFalse(board.reasons(rows[0]))
        other = []
        board.update(other, dict(record(6), chosen=True))
        self.assertTrue(other[0]["accepted_chosen"])

    def test_zero_reference_skips_one_number_and_never_hides_an_error(self):
        rows = []
        row = dict(record(15), chosen=True)
        row["live"]["between"] = dict(number(12), real=0)
        board.update(rows, row)
        self.assertFalse(board.off(row["live"]["between"]))
        self.assertEqual(board.reasons(row), ["trips"])
        row["error"] = "broken pack"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            board.save(root, rows)
            self.assertEqual(board.held(root), {"XX": ["broken pack"]})
            self.assertTrue(board.records(root)[0]["held"])

    def test_windows_own_only_changes_inside_the_measured_area(self):
        rows = []
        for cc in ("CH", "LU"):
            row = dict(record(10), country=cc, chosen=True)
            row["live"]["trips"]["real"] = None
            board.update(rows, row)
            self.assertEqual(board.reasons(row), ["trips"])
        for cc in ("GB", "IT"):
            board.update(rows, dict(record(10), country=cc))
        cities = [dict(country=cc, id=pid) for cc, pid in (("IT", "rom"), ("GB", "lon"), ("GB", "edi"))]
        bank = [dict(country=dict(id=r["country"]), countryiso3code=r["country"]) for r in rows]
        units = {"edi": ["S"], "lon": ["E"], "rom": ["E"]}
        with tempfile.TemporaryDirectory() as directory, patch.object(board.census, "RAW", Path(directory)), \
                patch.object(board.survey, "load", return_value={"targets": []}), \
                patch.object(board.census, "target_data", return_value=dict(area=["E"], pairs={})), \
                patch.object(board.census, "pack_units", side_effect=lambda pid, iso: units[pid]), \
                patch.object(board, "measure", return_value=dict(record(16), country="IT")) as measure:
            root = Path(directory)
            board.save(root, rows)
            before = root / "before.json"
            packs = root / "data/packs"
            packs.mkdir(parents=True)
            (root / "t562").mkdir()
            (root / "t562/worldbank_NY.GDP.PCAP.PP.KD.json").write_text(json.dumps([{}, bank]))
            registry = root / "app/src/game/registry.json"
            registry.parent.mkdir(parents=True)
            registry.write_text(json.dumps(dict(cities=cities)))
            board.write_stamps(root, before)
            for pid in ("tun", "edi"):
                (packs / f"{pid}.bin").write_bytes(b"x")
            self.assertEqual(board.settle(root, before), {"fit_measured": [], "fit_held_job": []})
            (packs / "rom.bin").write_bytes(b"x")
            self.assertEqual(board.settle(root, before), {"fit_measured": ["IT"], "fit_held_job": ["IT"]})
            board.write_stamps(root, before)
            self.assertEqual(board.settle(root, before)["fit_held_job"], [])
            self.assertEqual(set(board.held(root)), {"CH", "LU", "IT"})
            measure.assert_called_once_with("IT", root)
            (packs / "rom.market.json").write_text("{}")
            self.assertEqual(board.settle(root, before)["fit_held_job"], ["IT"])
            board.write_stamps(root, before)
            registry.write_text(json.dumps(dict(cities=cities[1:])))
            self.assertEqual(board.settle(root, before)["fit_measured"], ["IT"])

    def test_new_country_without_bank_data_is_measured_only_when_changed(self):
        doc = dict(packs=[dict(id="a", country="XX", both=dict(per_resident=dict(total=[4, 1])),
                               domestic=dict(per_resident=dict(long=[0, 0])))], bands=["0-10", "10+"])
        with tempfile.TemporaryDirectory() as directory, patch.object(board.census, "RAW", Path(directory)), \
                patch.object(board, "trip_bands", return_value=doc) as bands, \
                patch.object(board.borders, "commute_reach", return_value=10):
            root = Path(directory)
            registry = root / "app/src/game/registry.json"
            registry.parent.mkdir(parents=True)
            registry.write_text(json.dumps(dict(cities=[dict(country="XX", id="a"), dict(country="YY", id="b")])))
            (root / "t562").mkdir()
            (root / "t562/worldbank_NY.GDP.PCAP.PP.KD.json").write_text("[{}, []]")
            (root / "t562/eurostat_road_eqs_carhab.csv").touch()
            before = root / "before.json"
            board.write_stamps(root, before)
            packs = root / "data/packs"
            packs.mkdir(parents=True)
            header = dict(arrays=[dict(name="zone", offset=0, count=1), dict(name="pop", offset=4, count=1)],
                          gravity=dict(zone_m=2000, decay_km=10, decay_pow=1), totals=dict(pop=100))
            (packs / "a.json").write_text(json.dumps(header))
            (packs / "a.bin").write_bytes(struct.pack("<If", 0, 100))
            (packs / "a.market.json").write_text('{"place": 1}')
            self.assertEqual(board.settle(root, before), {"fit_measured": ["XX"], "fit_held_job": ["XX"]})
            row, = board.records(root)
            self.assertEqual(board.reasons(row), ["trips"])
            self.assertEqual(row["ranges"], {"trips": [1.93, 3.13], "far": [.22, .28]})
            self.assertEqual(row["name"], "XX")
            self.assertIsNone(row["traits"]["gdp"])
            self.assertEqual(row["default_reach"], 10)
            board.write_stamps(root, before)
            self.assertEqual(board.settle(root, before)["fit_measured"], [])
            bands.assert_called_once()

    def test_first_success_after_failure_sets_pre_switch_baseline(self):
        retry = dict(record(5), chosen=False, packs={"a": [1, 1]})
        retry["live"]["trips"]["real"] = None
        with tempfile.TemporaryDirectory() as directory, patch.object(board, "measure", side_effect=[ValueError("bad"), retry]):
            root = Path(directory)
            self.assertEqual(board.measure_stale(root, only={"XX"}), {"XX": ["XX: bad"]})
            rows = board.records(root)
            for key in ("live", "traits", "accepted", "packs"):
                self.assertEqual(rows[0][key], {})
            self.assertTrue(rows[0]["measured"])
            self.assertEqual(board.measure_stale(root), {})
            saved, = board.records(root)
            self.assertNotIn("before", saved)
            self.assertEqual(saved["off"], ["trips"])
            self.assertEqual(saved["accepted"], retry["live"])
            board.update(rows, dict(retry, chosen=True))
            self.assertEqual(board.reasons(rows[0]), ["trips"])

    def test_retry_on_new_packs_uses_last_success_before_transient_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            board.update(rows, dict(record(10), packs={"a": [1, 1]}, label="first"))
            board.update(rows, dict(record(11), packs={"a": [2, 2]}, label="second"))
            before = rows[0]["before"]
            self.assertEqual(before["live"], record(10)["live"])
            self.assertEqual(before["label"], "first")
            board.save(root, rows)
            retry = dict(record(12), packs={"a": [3, 3]})
            with patch.object(board, "measure", side_effect=[ValueError("bad"), retry]):
                self.assertEqual(board.measure_stale(root, only={"XX"}), {"XX": ["XX: bad"]})
                self.assertEqual(board.records(root)[0]["before"], before)
                self.assertEqual(board.measure_stale(root), {})
            saved, = board.records(root)
            self.assertEqual(saved["before"]["live"], record(11)["live"])
            self.assertEqual(saved["before"]["label"], "second")

    def test_unsurveyed_drift_uses_last_yes_even_with_a_regional_range(self):
        def reading(trips, far=.25, between=0):
            live = {k: dict(model=v, real=None) for k, v in
                    dict(trips=trips, far=far, between=between).items()}
            return dict(record(10), country="PL", chosen=True, live=live, packs={"a": [], "b": []})

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            board.update(rows, reading(2))
            board.save(root, rows)
            board.yes("PL", root)
            rows = board.records(root)
            board.update(rows, reading(2.8, .15))
            self.assertFalse(board.reasons(rows[0]))
            board.update(rows, reading(2.81, between=2))
            board.save(root, rows)
            saved, = board.records(root)
            self.assertEqual(saved["off"], [])
            self.assertEqual(saved["drift"], ["trips", "between"])
            board.update(rows, reading(2.81, .149, 1))
            self.assertEqual([s.split()[0] for s in board.reasons(rows[0])], ["trips", "far", "between"])
            board.save(root, rows)
            board.yes("PL", root)
            self.assertFalse(board.held(root))
            self.assertFalse(board.records(root)[0]["drift"])

    def test_regional_switch_checks_each_end_and_reports_the_nearest_miss(self):
        def switched(trips, far, between, packs=("a", "b")):
            live = {key: dict(real=None, model=value) for key, value in
                    dict(trips=trips, far=far, between=between).items()}
            row = dict(country="PL", state="live", chosen=True, live=live, packs=dict.fromkeys(packs))
            board.update([], row)
            return row

        for row in (switched(1.158, .392, 1.14), switched(4.382, .132, 15.54)):
            self.assertFalse(board.reasons(row))
            self.assertTrue(row["accepted_chosen"])
        row = switched(1.1, .4, 15.6)
        self.assertEqual(board.reasons(row), ["trips", "far", "between"])
        self.assertEqual(board.held_words([row])["PL"], [
            "trips per person 0.57x", "share over 10 km 1.43x", "commuters to another zone 1.41x"])
        self.assertEqual(board.reasons(switched(4.4, .13, 1.1)), ["trips", "far", "between"])
        island = switched(2, .25, 0, ("a",))
        self.assertFalse(board.reasons(island))
        self.assertEqual(board.reasons(switched(2, .25, 0)), ["between"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            board.save(root, [island])
            saved, = board.records(root)
            self.assertEqual(saved["ranges"], {"trips": [1.93, 3.13], "far": [.22, .28]})
            self.assertFalse(saved["off"])

    def test_old_board_gets_ranges_without_measuring_packs(self):
        row = dict(record(2), country="CH", chosen=True, accepted_chosen=False, accepted={}, held=True)
        row["live"]["trips"]["real"] = None
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / board.BOARD
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(records=[row])))
            self.assertEqual(board.measure_stale(root, only=set()), {})
            saved, = board.records(root)
            self.assertFalse(saved["held"])
            self.assertEqual(saved["ranges"]["trips"], [1.93, 3.13])

    def test_world_ranges_check_all_three_without_replacing_the_census(self):
        row = dict(record(10), chosen=True, packs={"a": [], "b": []})
        row["live"] = dict(trips=dict(model=1.15, real=None), far=dict(model=.4, real=None),
                           between=dict(model=.35, real=None))
        board.update([], row)
        self.assertEqual(board.reasons(row), ["trips", "far", "between"])
        self.assertEqual(board.ranges(row)["between"], [.6, 10])
        self.assertAlmostEqual(board.ratio(row, "between"), .35 / .6)
        for value in (.36, 14):
            row["live"]["between"]["model"] = value
            self.assertEqual(board.reasons(row), ["trips", "far"])
        row["live"]["between"]["model"] = 14.01
        self.assertEqual(board.reasons(row), ["trips", "far", "between"])
        row["live"]["between"] = number(10)
        self.assertNotIn("between", board.ranges(row))
        self.assertEqual(board.reasons(row), ["trips", "far"])
        self.assertEqual(board.ratio(row, "between"), 1)

    def test_unsurveyed_single_zone_switch_skips_cross_zone_check(self):
        doc = dict(packs=[dict(id="a", country="XX", both=dict(per_resident=dict(total=[3, 1])),
                               domestic=dict(per_resident=dict(long=[0, 0])))], bands=["0-10", "10+"])
        live = board.numbers("XX", doc, None, {}, None, 100, 0, ["a"])
        self.assertEqual(live["far"]["model"], .25)
        rows = []
        for chosen in (False, True):
            board.update(rows, dict(record(10), chosen=chosen, live=live, packs={"a": []}))
        self.assertFalse(board.reasons(rows[0]))
        self.assertEqual(set(board.ranges(rows[0])), {"trips", "far"})

    def test_missing_reference_and_range_still_need_a_yes(self):
        rows = []
        row = dict(record(2), chosen=True, packs={"a": []})
        row["live"]["trips"]["real"] = None
        with patch.dict(board.DEFAULT_RANGES, {}, clear=True):
            board.update(rows, row)
            self.assertEqual(board.reasons(row), ["no survey"])
            board.accept(row)
            self.assertFalse(board.reasons(row))

    def test_candidate_never_holds_and_yes_accepts_live(self):
        rows = []
        board.update(rows, record(10))
        board.update(rows, record(18, "candidate"))
        board.update(rows, record(5))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(board.measure_stale(root), {})
            board.save(root, rows)
            self.assertEqual(board.held(root), {"XX": ["trips"]})
            board.yes("XX", root)
            self.assertFalse(board.held(root))
            self.assertFalse(board.records(root)[0]["held"])
            self.assertEqual(board.records(root)[0]["accepted"]["trips"], number(5))

    def test_yes_freezes_only_when_idle(self):
        import freeze
        with tempfile.TemporaryDirectory() as directory, patch.object(board, "ROOT", Path(directory)), \
                patch.object(sys, "argv", ["fit_board.py", "yes", "xx"]), \
                patch.object(freeze, "live_runs", side_effect=[["batch"], [], []]), \
                patch.object(board, "is_held", side_effect=[True, False]), patch.object(freeze, "freeze") as make:
            for expected in (0, 0, 1):
                rows = []
                board.update(rows, record(10))
                board.update(rows, record(15))
                board.save(board.ROOT, rows)
                board.main()
                self.assertFalse(board.held(board.ROOT))
                self.assertEqual(make.call_count, expected)

    def test_unchanged_packs_skip_measurement(self):
        rows = []
        board.update(rows, record(10))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            board.save(root, rows)
            with patch.object(board, "geography", return_value=([],)), patch.object(board, "measure") as measure:
                self.assertEqual(board.measure_stale(root), {})
                measure.assert_not_called()

    def test_reach_change_only_refreshes_header_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "data/packs"
            folder.mkdir(parents=True)
            (folder / "a.json").write_text(json.dumps(dict(gravity=dict(joint=True, decay_km=12, decay_pow=1))))
            for suffix in (".bin", ".market.json"):
                (folder / ("a" + suffix)).touch()
            rows = []
            board.update(rows, record(9))
            board.update(rows, dict(record(10), reach=12, chosen=True, packs=board.stamps(folder, ["a"])))
            board.save(root, rows)
            with patch.object(board, "geography", return_value=(["a"],)), \
                    patch.object(board.borders, "commute_reach", return_value=16), patch.object(board, "measure") as measure:
                self.assertEqual(board.measure_stale(root), {})
                measure.assert_not_called()
            row, = board.records(root)
            self.assertEqual(row["reach"], 16)
            self.assertEqual(row["before"]["live"], record(9)["live"])
            self.assertFalse(row["chosen"])

    def test_broken_geography_holds_publication_but_not_an_unrelated_job(self):
        rows = []
        board.update(rows, record(10))
        with tempfile.TemporaryDirectory() as directory, patch.object(board, "geography", side_effect=ValueError("bad area")):
            root = Path(directory)
            board.save(root, rows)
            before = root / "fit-before.json"
            board.write_stamps(root, before)
            self.assertEqual(board.settle(root, before), {"fit_measured": [], "fit_held_job": []})
            self.assertEqual(board.measure_stale(root), {"XX": ["XX: bad area"]})
            self.assertTrue(board.records(root)[0]["held"])

    def test_failed_refresh_holds_until_retried(self):
        rows = []
        board.update(rows, record(10))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            board.save(root, rows)
            with patch.object(board, "geography", side_effect=ValueError("changed packs")):
                self.assertIn("changed packs", board.measure_stale(root)["XX"][0])
            with self.assertRaisesRegex(ValueError, "changed packs"):
                board.yes("XX", root)
            with patch.object(board, "geography", return_value=([],)), patch.object(board, "measure", return_value=record(11)):
                self.assertEqual(board.measure_stale(root), {})

