# T-6480: why run_samples_lie_on_line_polylines_rails keeps failing (read from the code, nothing run)
**Premise of the failed runs:** a test can rebuild the rail point from (x, y, side) with a direction guessed from nearby points, and a plain double's run 1 is run 0's other side (MIRROR).
**What tests it:** the sim already holds the exact rail point (`SamplePt.own`, wasm/service.rs `run_samples`) and drops it on output. At x=364.06 own is y=2.0, on the rail. Only the test's rebuilt point was 0.3152 m off. Both halves of the premise are false, the sim's points are right.

**1. Plan against test.** Plan: every sample and bend point of both runs, plus or minus its side, lies on that run's `line_polylines` rail (no tolerance given; the app goal is 0.5 m). Still shown for +side on `double_line`. Loosened or never held:
- Ring 0.15 m, `single_curve` 0.2, spread turn 0.15. No reason in the code: polylines are cut to 5 cm (`render_chainages`), so 0.1 fits all. The ring has never run.
- `-side` is skipped silently where a line is not MIRROR (`double_line`, probably `single_curve`), so the partner's rail moved by a lead (`line_entry_pair`) has no sure check.
- `run_rail_polylines` drops only LINE_STROKE. It keeps LINE_ALT (a Terminal's other platform and scissors leg) and LINE_FADED, so a point on the wrong track at a Terminal can pass.
- The spread turn test never asserts the run has a turn (`shunts`). Both patch tests skip their compare when no span is found (`if let Some(sp)`).

**2. The causes.** All five logged failures are the test's own:
- 1.9982 m (twice): last two samples 4.5e-13 m apart, so no direction. The app looks 5 m either way and carries on past the end (`lineAtX`).
- 0.3152 m: the middle jumps 2 m (y 0 to 2) into the crossover while side goes 2 to 0; own stays at y=2. CPU reader (`networkEval.ts` `pointAt`, d-5 to d+5): 0.04 m off at worst. GPU (`TRAIN_VS`): shifts each end of a 20 m car by its own side, then re-aims, about 0. On its rail, so 5 m is fair for the CPU reader, but it isn't what the GPU does.
- 4.0 m: `double_line` is not MIRROR, run 1 has its own row. Last one (log 10:18, "expected MIRROR on plain double"): the scene had auto crossovers.

**A real sim fault the test doesn't reach:** a shunt (R83, t6390) runs out and back on one track. On a plain double `side` flips +2 to -2 there, so the app's blend crosses zero at the turn: up to 2 m off, the Suurekivi fault again. The spread scene can't show it (side 0).

**3. Simpler?** Model: the plan rejected a row per run (twice NYC's samples). Own rail with side 0 on every non-MIRROR row would also lose the slide to a Terminal's other platform (side times `acrossAt`). Keep the model. Test: yes, compare `own` directly, no direction needed.

**4. Next for the worker**
1. Sim: in `line_entry_pair`, no partner (own rail, side 0) for an entry whose neighbour in the same run is its own track the other way. This changes the plan's formula, so it needs the orchestrator's yes.
2. Move `run_samples`' sampler closure into a private helper, output unchanged. Test A, 0.1 m in every scene: `own` on that run's rows without STROKE, ALT, FADED, TERMINAL; `own` = middle + side left of the piece's heading in travel direction (1e-6); on MIRROR lines `other` on run 1's rail.
3. Test B, the reader: every metre, blend x, y, side as `lineAt` does, direction from d-5 to d+5, at most 0.5 m off own rail (the plan's goal; bends alone allow 0.25). This is the only place for the 5 m.
4. Scenes, MIRROR asserted and never `if`: `double_line` (no), `double_ring` closed (yes), `single_loop` (yes, leads both ends), `four_track`, `single_curve`, t6390's plain double and the spread turn (both assert `shunts` not empty). If a MIRROR assert fails, print `line_run_rows` and stop; don't swap the scene. Patch tests: require the span.
**For T-6201's brief (inferred):** (a) at a Terminal run 0 already starts on the arrival track (300, +2), so side times `acrossAt` = -1 draws it on the wrong platform, 4 m off; the start code must compare with the row's own first track. (b) `trainCarAt` gives both car ends the centre's side, up to 2 m off at a crossover; use each end's own side.
