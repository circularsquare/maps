import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import snap_wasm as snap  # noqa: E402
import testroot  # noqa: E402


class SnapTest(unittest.TestCase):
    @patch.object(snap.subprocess, "check_output", return_value="fixture version")
    def test_store(self, version):
        tw = testroot.make(self)
        other = tw.parent / "other"
        for root, newline in ((tw, b"\r\n"), (other, b"\n")):
            for name in snap.INPUTS:
                path = root / name
                if not path.suffix:
                    path /= "fixture"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"input" + newline)
            (root / "sim/src/lib.rs").write_bytes(b'include!("../../app/table.tsv");' + newline)
            (root / "sim/src/tests.rs").write_bytes(b'include_str!("../../app/read-by-a-test.ts");' + newline)
            (root / "app").mkdir()
            for name in ("table.tsv", "read-by-a-test.ts"):
                (root / "app" / name).write_bytes(b"input" + newline)
        app = tw / "app"
        for module in ("track", "demand"):
            out = app / "src/wasm" / module
            out.mkdir(parents=True)
            (out / "sim_bg.wasm").write_bytes(module.encode())
            (out / "sim.js").write_text("binding")
        key = snap.build_key(tw / "sim")
        (app / snap.MARK).write_text(json.dumps(dict(source=key, **snap.module_hashes(app))))
        with snap.build_lock(key):
            snap.put(app, key)
            self.assertEqual(key, snap.build_key(other / "sim"))
            self.assertTrue(snap.take(other / "app", key))
        self.assertTrue(snap.built_full(other / "app", key))
        self.assertEqual((other / "app/src/wasm/demand/sim.js").read_text(), "binding")
        version.return_value = "different version"
        self.assertNotEqual(key, snap.build_key(other / "sim"))
        version.return_value = "fixture version"
        (other / "app/read-by-a-test.ts").write_bytes(b"changed")
        self.assertEqual(key, snap.build_key(other / "sim"))
        (other / "app/table.tsv").write_bytes(b"changed")
        self.assertNotEqual(key, snap.build_key(other / "sim"))
        (other / "app/table.tsv").write_bytes(b"input\n")
        (other / "sim/build.rs").write_bytes(b"Input\n")
        self.assertFalse(snap.take(other / "app", snap.build_key(other / "sim")))

    def test_outside_inputs(self):
        found = set(snap.outside_inputs(Path(__file__).resolve().parents[1] / "sim"))
        tables = {"app/src/game/" + name for name in ("countryIncome.json", "line-letter.tsv", "maxVehicles.json")}
        self.assertLessEqual(tables, found)
        read_by_test_files = {"app/src/game/income.ts", "app/src/game/trainMove.ts", "app/src/workers/saveFile.ts",
                              "app/vite.config.ts", "pipeline/readsave.py"}
        self.assertFalse(read_by_test_files & found)

    def test_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            tw = Path(tmp)
            app = tw / "app"
            sim = tw / "sim"
            rust = sim / "src/track/wasm/edit.rs"
            rust.parent.mkdir(parents=True)
            (sim / "src/track/wasm.rs").write_text("#[wasm_bindgen]\npub fn speed() {}")
            rust.write_text("""#[wasm_bindgen]
impl TrackApi {
    #[wasm_bindgen(constructor)]
    pub fn new() {}
    pub fn edit(&self) {}
}
impl TrackApi {
    pub fn helper(&self) {}
}
""")
            for module in ("track", "demand"):
                out = app / "src/wasm" / module
                out.mkdir(parents=True)
                (out / "sim_bg.wasm").write_bytes(b"full")
            mark = app / snap.MARK
            hashes = snap.module_hashes(app)
            mark.write_text(json.dumps(hashes))
            self.assertFalse(snap.built_full(app, "old"))
            mark.write_text(json.dumps(dict(source="old", **hashes)))
            self.assertTrue(snap.built_full(app, "old"))
            self.assertFalse(snap.built_full(app, "changed"))
            dts = app / "src/wasm/track/sim.d.ts"
            valid = "export class TrackApi {\n    constructor();\n    edit(): void;\n}\nexport function speed(): void;"
            dts.write_text(valid)
            snap.check_track_exports(sim, app)
            dts.write_text(valid.replace("edit()", "old_edit()"))
            with self.assertRaisesRegex(SystemExit, "TrackApi.edit"):
                snap.check_track_exports(sim, app)
            dts.write_text(valid.replace("speed()", "old_speed()"))
            with self.assertRaisesRegex(SystemExit, "speed"):
                snap.check_track_exports(sim, app)
