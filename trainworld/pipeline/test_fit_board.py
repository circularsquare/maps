"""The board judges live numbers against the last accepted measurement."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import fit_board as board  # noqa: E402


def number(value, lower=False):
    return dict(model=value, real=10, lower_bound=lower)


def record(value, state="live"):
    return dict(country="XX", state=state, packs={}, live={"trips": number(value)})


class FitBoard(unittest.TestCase):
    def test_never_joined_island_sends_no_commuters_between_zones(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "island.market.json").write_text(json.dumps(dict(place=1)))
            (folder / "main.market.json").write_text(json.dumps(dict(place=2, commute_place=[2], commute_trips=[10])))
            self.assertEqual(board.commuters(folder, ["island", "main"], None), 0)

    def test_inclusive_edges(self):
        for value in [6, 14]:
            self.assertFalse(board.off(number(value)))
        for value in [5.99, 14.01]:
            self.assertTrue(board.off(number(value)))

    def test_lower_bound(self):
        self.assertTrue(board.off(number(5, True)))
        self.assertFalse(board.off(number(15, True)))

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

    def test_unsurveyed_switch_without_a_region_needs_one_yes(self):
        doc = dict(packs=[dict(id="a", country="XX", both=dict(per_resident=dict(total=[3, 1])))],
                   bands=["0-10", "10+"])
        live = board.numbers("XX", doc, None, {}, None, 100, 2, ["a"])
        self.assertEqual(live["far"]["model"], .25)
        rows = []
        for chosen in (False, True):
            board.update(rows, dict(record(10), chosen=chosen, live=live))
        self.assertEqual(board.reasons(rows[0]), ["no survey"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            board.save(root, rows)
            board.yes("XX", root)
            self.assertFalse(board.held(root))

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
            board.update(rows, dict(record(10), reach=12, chosen=True, packs=board.stamps(folder, ["a"])))
            board.save(root, rows)
            with patch.object(board, "geography", return_value=(["a"],)), \
                    patch.object(board.borders, "commute_reach", return_value=16), patch.object(board, "measure") as measure:
                self.assertEqual(board.measure_stale(root), {})
                measure.assert_not_called()
            row, = board.records(root)
            self.assertEqual(row["reach"], 16)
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

