VERDICT: simplest
One stateless `Network::track_part(seeds)` walk over live pieces avoids maintaining and repairing component labels on deletes, splits, and trial rollbacks, while covering both 7a (stub turns + line views) and 7b (mending gate) with the same helper. Storing `stub_parts` per single and `line_beside` beside `line_plats`/`line_ones` in `write_line_views` keeps one owner for each (`derive_with` / `write_line_views`).

2. edit time ok
- `track_part` visits only the connected component(s) touched (0 nodes in open ground); `merge_stub_parts` runs only when a single's part changed; the line-views stop pass is skipped when no reached node is a station; 7b's `track_part` walk runs only when `allow_mend && info.adds_track` and a line `was.broken`, and `Bridged` replaces the whole-save loop + `check_line` (`world/impact.rs:228-234`) with `lines_on_edge` + `back_over` (verified exact: `back_path` -> `back_run` in `perdir.rs:733-738` reads only `line_back`).
- Minor note for the builder: drop dead/non-single entries from `stub_parts` by checking `edges` rather than scanning all stored singles.

3. derived state: `stub_parts` (per single, `net.rs`) and `line_beside` (per line, `net.rs`), both written only by `derive_with` / `write_line_views` (and cleared in `set_line`), rebuilt whole on load (`world/load.rs:36-38`, `save/migrate_runs.rs:214`), and checked against a whole rebuild in every sim test.

4. visible: as asked
No change to routing, prices, trains, or player text; only faster ghost tracking (7a) and faster track clicks away from broken lines (7b).

4b. limits: ok
Stop rules (`T-6562-plan.md:156-161`) compare tree against master back-to-back in the same session with no fixed speed/memory numbers; no penalty, rule, or test limit is removed.

5. gaps: five concrete fixes before build:
- **Clearing `self.stubs` before `compile_piece` wipes stub turns on unchanged edits** (`T-6562-plan.md:75-76`, `net/derive.rs:185-187, 227-229`): if `self.stubs` is set to `Default::default()` before `compile_piece` (for I0) and `merge_stub_parts` is skipped when no single's part changed (e.g. open-ground edits), `self.stubs` stays empty for the whole world. Fix: `let saved = std::mem::take(&mut self.stubs);` before `compile_piece`, and restore `self.stubs = saved;` when nothing changed.
- **Line-only edits (`!recompile_stubs`) must still refresh `t.lines`** (`T-6562-plan.md:52` vs `:77-78`, `net/edit.rs:434`, `runs.rs:1236`): `set_line` calls `write_line_views(i, true)` (`mid_batch = true`), which can differ from `mid_batch = false` in `runs_plats` (`runs.rs:1236`). Skipping `t.lines` when `!recompile_stubs` contradicts line 52 and can fail the 7a proof. Fix: always run `write_line_views(i, false)` for `t.lines`; skip only `track_part` and stub work when `!recompile_stubs`.
- **Existing test broken by 7a's `cfg(test)` proof** (`wasm/exact_tests.rs:1347`): `t5202_exact_stop_check_scoped_to_affected_lines` manually injects `t.w.net.line_plats[l1].push((b1, 0, 99))` on Corridor 1 and then edits separate Corridor 2. Under 7a, `l1` is not in Corridor 2's `track_part`, so the bogus entry survives and will panic the proof at the end of `derive_with`. Update the test or exempt injected corruption.
- **Missing readers / trait derives**: `line_plats` also read at `wasm/platforms.rs:290, :838` (and mutated in tests `wasm/exact_tests.rs:1347`, `wasm/mend_tests.rs:460`). `StubTurns` and `StubW` (`stubturn.rs:28, :51`) need `PartialEq` to detect changed parts.
- **Done command names a non-existent script** (`T-6562-plan.md:154`): `trainworld/checks/boot-smoke.mjs` does not exist (`trainworld/checks/smoke.mjs` is the standing smoke check and takes `[url]`, not `--city nyc`, and is for master rather than agent trees); keep `held-saves.mjs` for the load path. No edit pricing/charging step is added.

6. goal P1 still untrue: map/page redraws from whole lists (held by T-6563), blueprint undo/redo (T-6560), unbuilt branches/crossovers/flyovers/merges/stations splitting built track (T-6564, T-6565, T-6566), Construct/New line/Delete line (T-6567), and the 3-size guard (T-6558).
goals: none further away

CHECK: PASS WITH FIXES
