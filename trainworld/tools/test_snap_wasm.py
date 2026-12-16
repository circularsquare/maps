import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import snap_wasm as snap  # noqa: E402


class SnapTest(unittest.TestCase):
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
