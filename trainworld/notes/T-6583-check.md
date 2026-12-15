VERDICT: simplest
The laid-ends rule is currently hand-copied in three game sites ([crossings.rs:293-299](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L293-L299), [crossings.rs:543](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L543), [rebuild.rs:863-866](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L863-L866)) and omitted in test writes. Owning it once in `LaidEnds::gained` ([ends.rs:56-74](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L56-L74)) and wrapping it in `test_util::lay_piece` ([util.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/util.rs)) is the simplest model that preserves existing game behaviour (auto-marking inside `TrackWorld` would alter 7 production writes that intentionally omit `Op::Laid`).

2. edit time ok
`LaidEnds::gained` inspects only the single piece (`edge_ok`, track count, `a`/`b`/`pis`/`thru`, and `slot_of` per key in `data.tracks`), matching the O(tracks + pis) work of the branches it replaces; no whole-world scan or skipped cache.

3. derived state: none
`LaidEnds::gained` computes the laid set per edit from the stored piece and incoming `EdgeData`, as the three replaced branches already do.

4. visible: as asked
No behaviour change for the player: all three game sites emit the same `LaidEnds` as on master (verified against `edge_ops_strip` in [rebuild.rs:839-868](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L839-L868) and `single_at` in [tracks.rs:595-599](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tracks.rs#L595-L599)); no player text or changelog item.

4b. limits: ok
No fixed speed/memory numbers in stop rules; no penalty, rule, or test limit removed (step 4 explicitly forbids changing any expected value or assert).

5. gaps: three small implementation fixes needed (readers table verified complete against master for `LaidEnds::tracks`, `Op::lay`, `level_changed`, `sourceGates`, `isTest`, and the 12 `w.net.set_edge`/`edge_recs` writes):
- **`gates.test.mjs` temp repo vs `trackRulesGate`:** [gates.mjs:119](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L119) runs `trackRulesGate` whenever any changed file matches `trainworld/sim/src/track/`, which fails if `docs/track-rules.md` is absent. The temp repo in [gates.test.mjs:22-64](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.test.mjs#L22-L64) does not create `docs/track-rules.md`, so the new integration test must either use a non-track sim test path (e.g. `sim/src/foo_tests.rs`) or seed a minimal valid `docs/track-rules.md`.
- **Rust lifetimes in `rawTrackWrites`:** blanking Rust char literals in [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs) must match only single-char/escape literals, not lifetimes like `'a` or `'static`, or a lifetime will blank code up to the next `'`.
- **Line 129 fixture note ([T-6583-plan.md:129](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6583-plan.md#L129)):** `standin_plat_scene` replaces a 2-track piece with `Tracks::new(4)`, so `gained` returns `LaidEnds::tracks` (not `LaidEnds::of`) and `lay_piece` will panic on the shifted kept keys (`off`/`end`), routing it to the follow-up under step 4 rather than dropping in cleanly.

CHECK: PASS WITH FIXES
