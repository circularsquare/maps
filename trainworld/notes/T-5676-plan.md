# T-5676 plan: the load pass settles from the runs (stage 84-3b)

This plan is against master at b81cff229, as master will be once T-5675 lands (notes/T-5675-plan.md; I read its tree, .tw-trees/t5675, on 12-08). It was revised after Neon's check (notes/T-5676-check.md). Paths are under `trainworld/sim/src/track/`. Builder: Gemini Neon, stopping at Code written for an Opus review.

## Simplest model and invariant
- **The runs are the one record of where a line stops. Its stored path and return say where trains stand.**
  - Every edit makes the two agree through the writer: `CycleInput::on_track` → `apply_runs` → `settle_auto` (net/cycle.rs:167, :193-203).
  - A load should make them agree the same way, in one pass per line: re-split (T-5674's rule), settle (`settle_auto`, "the path wins"), and route once through the writer if the line is still off its path.
- **What goes:** `keep_plats` (platgoal.rs:524-562) works the answer out a second way:
  - It reads `plats_now` (:449-472), which goes through `line_places` → `way_stops` and `run_places`. It keeps only sides with two or more platforms, tidies by the stored picks, and writes a stop only where its stored side already matches (:536).
  - It settles only lines that are off their path (:548-555).
  - It overwrites `line_plats` from the path (:556-559). `refresh_line_views` (runs.rs:805-815) already fills `line_plats` from the runs at every derive.
  - This is the T-5527 fault: run 0's first stop is read by its leave side here, but by `start_stand` in I2.
- **Invariant:** after any reload, every line I2 checks (`invariant_line`, invariants.rs:146) has each Auto stop where its stored path or return stands. A line where that fails was routed once by the writer and passes `check_route_with`. If routing fails too, it is left as it was and S (the real-save test in the gates below) lists it. Pinned stops never move (R22).
- **A save from today's build changes nothing on load.** The pass leaves an already-settled line as it is, so running it twice changes nothing.
- **On the edge:** the pass is a backstop. On a current save it does nothing. It earns its place on older saves (`migrate_runs`, axis turns, merged stations, laid loops) and after `flip_right_hand`.
  - Running it only on lines a load step touched would need a record of which ones it touched.
  - One `settle_auto` walk per line costs less than `keep_plats` does today. I'd keep it over the whole network.

## What the player will see
- Nothing on a save from today's build.
- On older saves only, an Auto stop stored off its route moves to the platform trains use, and a line still off its route is routed once on load.
  - The track chip and platform colours then show the platform trains use.
  - T-5788's scan found 0 such breaks on NYC and Tallinn, so I expect no line routed again there. That is a guess until S runs.
  - A save holding split ends (the gap T-5545 handed on) gets them joined on load by `share_ends`.
- No new text. No changelog item, unless S shows a line routed again on NYC or Tallinn.

## Changes
- **world/load.rs.** T-5675 only changes `check_route_with`'s last argument at :56-:105, so no line numbers move. Its tree shows :112 and :638 as on master.
  - New `pub(crate) fn settle_lines(&mut self) -> bool` on `TrackWorld`. It is one loop over lines: the body of today's re-split loop (:90-108) plus two steps. For each line:
    1. **Re-split, unchanged.** Same set of lines (:93-97); `resplit_routed` with `on_track`; accepted by `check_route_with` and `set_line` (:104-107). If it is accepted, go to the next line: the writer has already routed and settled it.
    2. **Settle**, only where `invariant_line(l)`.
       - Clone `line_runs[i]`. Run `settle_auto(net, &mut runs, &[line_path, back_path(l).unwrap_or_default()], line_balloon(l))`, as platgoal.rs:549-550 does. Then run `share_ends(&mut runs, line_kind)`, as `sync_views` does (runs.rs:735).
       - Only where the runs differ from the stored ones: take `line_data(l)`, put the runs in, and call `set_line(l, Some(d))`.
       - The return stays, because `d.back` is the stored return (net/edit.rs:388).
       - `sync_views` refreshes picks, one-way stops and platform picks. `keep_plats`' direct write left these stale (T-5674-plan.md:195).
       - Rates stay, because `same_service` ignores runs (net.rs:656-659).
    3. **Route once**, where `stops_off_path(l)` still holds and `!net.cycle_lenient`.
       - Step 3 fetches its own line data: `let Some(mut d) = self.net.line_data(l) else { continue };`. Step 2 writes nothing where the runs didn't change, for example a Pinned stop off the path. After a write, `line_data` returns the settled runs.
       - A lenient save is mended right after by `mend_old_cycles` (wasm/saves.rs:145-146, mend.rs:60-76), so it is skipped here.
       - Call `CycleInput::on_track(&self.net, l, &mut d)`. Then call `check_route_with(l, &d.stops, &d.path, self.net.set_once(l, &d.stops, &d.path), d.back.as_ref(), d.rules(l), &d.runs)`, then `set_line`. The last argument is the one T-5675's tree passes (load.rs:105 there).
       - If any of these fails, leave the line as settled, as today.
    - The function returns whether any line was written.
  - `reload_with`: :88-112 become `if self.settle_lines() { touch_all; take_touch; derive }`. This is the same single derive :110 does now. It refreshes `line_broken` and the views (derive.rs:298-302).
  - `flip_right_hand` :637-638: delete `rekeyed |= self.net.keep_plats();`.
    - If no path was rekeyed, the reload at :625 has just run the pass, and a second run changes nothing: re-split already settles by T-5674's test, settle runs on unchanged paths, and routing was already tried.
    - If a path was rekeyed, the reload at :641 runs the pass.
    - This is reasoned, not run. wasm/flip_tests.rs and wasm/trackflip_tests.rs prove it.
- **platgoal.rs:** delete `keep_plats` (:524-562) and `plats_now` (:449-472).
  - T-5675 deletes `StopsAt`/`moved_at` (:53-73) and `stops_at` (:383-396), so both functions move up about 35 lines. Find them by name.
  - Module doc :6: "(`plats_now`)" becomes "(the load's settle, `settle_lines`)".
- **Comments naming the deleted functions:**
  - vias.rs:245 (`plats_now`).
  - save/migrate_runs.rs:171: "in `keep_plats`" becomes "in the load's settle pass".
  - save/tests.rs:978, and the expect text at :1034.
- **docs/track-and-service.md:1633-1634:** "after every edit, a load and a running-side switch the picks are set again from where the path and the return run stop (`plat_ops`, `keep_plats`)" becomes "after every edit (`plat_ops`), a load and a running-side switch (`settle_lines`) the picks are set again from where the path and the return run stop". It is the only doc line naming either function (grep of docs/, wiki/, SPEC.md). The R23 and R24 rows are unchanged; the task is mechanical.
- **Tests:**
  - legacy_merge_tests.rs:200: `split.net.keep_plats()` becomes `split.settle_lines()`.
  - New test `t5676_load_settles_auto_stops` in runs_tests.rs, on `four_track()` (docs/test-scenes.md:31; wasm/tests/scenes.rs:234, already imported at runs_tests.rs:7).
    - First assert `side_places(st_b, 0).len() >= 2`. If that fails, use `straight(4, ..)` instead.
    - Set Local's Auto stop at B to the other platform of its side, and flip run 0's first-stop side (the T-5527 shape).
    - Call `a.w.reload()`, then check:
      - every Auto stop equals `stand_at` on the path;
      - `line_breaks(local)` is empty;
      - Express is unchanged;
      - a second `settle_lines()` returns false.
- **notes/T-5676.md**, Deletes block: `symbols: keep_plats, plats_now`, `net lines: <= -30`.

## Deleted, kept, handed on
- **Goes:** `keep_plats`, `plats_now`, the flip's extra call, and the load-time write of path-derived platforms into `line_plats`. About -45 lines net: -63 in platgoal.rs, +18 in load.rs.
- **Kept:**
  - `line_places` (passing.rs:409, wasm/platforms.rs:228, overtake/tests.rs:481-492), for T-5871.
  - `tidy_plats` (net.rs:749, net/edit.rs:419), for T-5680.
- **Left in place for T-5684 and T-5687**, so the load pass stays one function neither needs to open:
  - wasm/saves.rs repairs: `reroute_against_ways` (:64-90, with `route_hops` at :83), `stop_every_pass` (:43-58), `straighten_legs` (:152). T-5684 deletes :152 only. The repairs' reload (:154) runs `settle_lines` after them either way.
  - The flip's broken-line loop (load.rs:645-672, with `route_hops` at :662) is T-5687's. Step 3 already routes run-once lines with `on_track`, the call T-5687 wants, so T-5687 can reuse it.
- **Also left:** `keep_old_picks`, `keep_backs`, `migrate_runs` and the fill loop (load.rs:45-78), for T-5677 and 72-4a.

## Saves
- No bytes change: no new header field and no new meaning for existing bytes, so no `sim/save-levels` file.
- A save from today's build round-trips byte for byte, because the pass does nothing on it. save/tests.rs t4910 (:982) proves this.
- Older saves keep loading:
  - The pass runs after `migrate_runs` (load.rs:50), so lines from saves before level 72 already have runs.
  - Lenient saves (≤ `OLD_CYCLES`) are settled but not routed.
  - A line with no path is skipped.
  - A 1-stop exact line's platform pick (T-5140; today `plats_now` :454-465) has lived in its runs since T-5675's `set_stop_pick`. So `refresh_line_views` gives the same `line_plats`. This is reasoned; exact_tests t5140 (:340) proves it.
- The split plan named `t1826-saves.mjs` for this landing. That check tests backups and saves from newer builds, which this task doesn't touch, so I dropped it; S covers the load.

## Edit time and derived state
- **Edit time ok.** `reload` runs on load, mend (mend.rs:82), the right-hand flip, water arriving (wasm/world_data.rs:295) and the load repairs, never on an edit.
  - Per line it costs one `settle_auto` walk, in place of `line_places`' `way_stops` plus two `run_places`.
  - A `line_data` clone happens only where the runs changed or the line is still off its path, and routing only for lines off their path.
- **Derived state: none new, and one writer fewer.** `line_plats` now comes only from the runs (`refresh_line_views`).

## Done command, fixture, budget
- **Gates** (all six are allowed in the worker's own tree, per Neon's check):
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (stops can move on load)
  - S: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`. Run S in your tree before editing (the master baseline), then again after edits: 0 breaks both times and the same `running` count. `worker_allowlist.py` refuses `agent_cargo.py --tree` (:35-36), so never point it at another tree.
  - `node trainworld/checks/deletes.mjs trainworld/notes/T-5676.md`
  - `node trainworld/checks/line-limit.mjs`
  - `node trainworld/checks/gates.mjs --change refactor`
- **Fixture:** `four_track()`, docs/test-scenes.md:31.
- **Stop rules:**
  - More than 10 tests fail on the first run: write the cause table and hand back.
  - S after edits shows a line newly stopped: report which one, don't chase it.
- **Budget row:** "Trip figures, sim". The orchestrator runs the NYC figure diff at landing.

## Production files
- Code: world/load.rs, platgoal.rs.
- Comments only: vias.rs, save/migrate_runs.rs.
- Tests: runs_tests.rs, legacy_merge_tests.rs, save/tests.rs (comment and expect text).
- Docs and notes: docs/track-and-service.md, notes/T-5676.md.
- Read but unchanged: runs.rs, invariants.rs, net/cycle.rs, net/edit.rs, net/derive.rs, wasm/saves.rs, wasm/mend.rs.

## Neon's check, finding by finding
1. **docs/track-and-service.md:1634 names `keep_plats`:** holds. My first grep's file filter missed it. The doc is now in Changes and Production files.
2. **Gate S on master, then on the tree, needs `--tree`:** holds (worker_allowlist.py:35-36 refuses it). Reworded: S runs twice in the worker's own tree, before and after edits.
3. **Step 3 used `d` from step 2:** holds. Step 2 takes `line_data` only where the runs changed, so a Pinned stop off the path would reach step 3 with no `d`. Step 3 now fetches its own.

## Estimate
- Similar finished tasks (landings.jsonl): T-5672 took 32 minutes, T-5673 40, T-5788 57, T-5661 63. The split plan said 65.
- The work is one existing loop moved into a function and given two more steps, two deletes, one test, and a few comment and doc rewordings. **About 60 minutes, Gemini Neon, one landing.**

VERDICT: simplest
edit time ok
derived state: none
visible: on older saves only, an Auto stop stored off its route moves to the platform trains use, and a line still off its route is routed once on load; saves from today's build load unchanged
gaps: the pass stays a whole-network backstop for older saves and flips (on the edge; T-5677 narrows what it meets); `line_places` stays for platforms (T-5871); the flip and load repairs still route run-once lines stop to stop (T-5687)
