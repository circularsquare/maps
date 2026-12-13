**Mid-build call (orchestrator 0, 12-13, from notes/T-6361-diag2.md):** keeping the stored run 0 pairs it with the fill's run 1, which complements the fill's own run 0, so a stop can fall in neither run (Korea 23's 4418). Rule (b): keep the stored run 0 and add each stop neither run lists to run 1 at its place in reverse order; fall back to rule (a) (keep run 0 only when run 1 covers every stop it leaves out) if run 1 then fails the check on 23. The fast fixture is dropped (two tries, plan's limit); the Korea test is the proof. 143 and 153 stop on master since T-6323 (T-6333's).

# T-6361 plan: old saves keep a stored outward run that already passes

Written 12-12 against master as it is now (T-6336 reverted in 3c153c41c; that revert touched `wasm/mend.rs`, not the
load fill, so nothing here depends on it). Cause from notes/T-6337.md cause C. Paths are under `trainworld/sim/src/track/`.
Nothing here was run.

## Simplest model and invariant
- **Invariant: the load fill never rewrites a stored run 0 that passes its own check.** When run 0 is stored and
  passes, the fill only supplies what is missing (run 1). This is the precedence line "existing rails/routes staying
  put > cheapest automatic choice" (docs/track-rules.md top) applied to the load.
- **What happens today.** `world/load.rs` `TrackWorld::reload_with`, the T-3954/T-6332 fill loop: for a simple
  (non-exact) two-way line with no passing stored return, the branch for `d.runs[0].is_empty() || d.runs[1].is_empty()`
  calls `runs::autofill_in` and writes **both** runs. Korea line 23 was saved with run 0 of 35 stops (39 in all) and
  no run 1; the fill made run 0 37 stops, which no longer matches the saved path (`StopsOffPath`), and the mend skips
  `StopsOffPath` lines, so it stops.
- **The fix.** The loop already computes `forward` (stored run 0 checked alone against the saved path,
  `check_route_with(.., once = true, ..)`, validate.rs). Split the simple-line branch on it:
  - run 0 empty, or `forward` false: fill both runs as now (nothing stored is worth keeping);
  - run 0 stored and `forward` true, run 1 empty: run the same `autofill_in` (same hint) and take **only its run 1**;
    run 0 stays as saved.
  - Exact lines are unchanged: their branch (`runs::seed_empty_lap1`, exact arm) already builds run 1 from run 0
    without touching it.
- **Why nothing simpler works.** The fill can't be dropped: the mend needs both runs' stops (the loop's own comment,
  T-6332). Teaching `autofill_in` to preserve run 0 would change every edit-time caller (lines.rs, platforms.rs,
  impact.rs ...). Changing `seed_empty_lap1`'s simple arm to keep run 0 would be the more general helper, but it also
  changes edit-time behaviour in `world/impact.rs` (two callers, where run 0 was just re-split from the same path) with
  no reported bug; left alone (a lead only, not a task).
- **One thing to watch:** the filled run 1 was decided against the filled run 0. Paired with the stored run 0, a stop
  could end up served by neither run. The tests below assert it doesn't on Korea 23. If it does, stop and report
  (stop rule), rather than adding a repair branch.

## Changes
- **world/load.rs `TrackWorld::reload_with`:** the simple-line fill branch keeps a stored, passing run 0 and takes run
  1 from the fill, as above. A few lines; no new state, no new function.
- **wasm/mend_tests.rs:**
  - `t6332_korea_old_lines` (ignored, real save): add line 23: not broken after load (`line_broken` false,
    `check_line` ok), its run 0 is the saved run 0, and every stop of line 23 is passed by run 0 or run 1. Also print
    `load_stopped()` so the count can be compared with T-6337's 6.
    - **Getting the saved run 0:** Korea is level 41 (before `LRS1`), so `save::decode_at` leaves `line_runs[23]`
      empty; runs come from `load_table` only in `Network::migrate_runs` (save/migrate_runs.rs). Decode as
      `t6299_old_save_end_without_room_runs` does, then on that decoded network `touch_all`, `take_touch`, `derive`
      and `migrate_runs`, as `reload_with` does before the fill. Its `line_runs(23)[0]` is the run 0 the fill sees.
    - **Compare `node` and `serves` per stop**, not whole `RunStop`s: `settle_auto` and the mend may settle Auto
      `side`/`place` after the fill.
  - New fast test `t6361_old_line_keeps_passing_run0`, shaped like `t6332_old_line_without_return_is_mended`, but with
    **three** stations: `old_save()`/`double_at` give line 0 only two, so the test builds its own double (as
    `double_at` does) with a third station between them, sets line 0 with `old_line` on all three, and saves. Before
    saving: drop the middle stop from `line_runs[0][0]` while it stays in the line's stops, clear `line_runs[0][1]`
    and `line_back[0]` (so `autofill_in` sees no run 1, `had_r1` false, as on Korea 23; a platform pick or Pin on a
    stop still in run 0 would not reproduce it, since `autofill_in` keeps those). Load at `OLD_CYCLES`. Show: run 0
    comes back with the same `node`/`serves` (two stops, the middle one left out), the middle stop is served by run 1,
    and the line runs. Confirm first that master rewrites run 0 for this shape. If it doesn't reproduce in 2 tries,
    drop this test and keep only the Korea one (say so in the report).

## Readers, from a search
- **`reload_with`:** world/load.rs:18 (`loaded`, every load), :24 (`reload`, bulk builds and `assert_settled`
  mend_tests.rs:622), wasm/saves.rs:181 (load path). One owner: `world/load.rs`.
- **`seed_empty_lap1`** (not edited): world/load.rs:67, world/impact.rs:291, :337. Owner: runs.rs.
- **`autofill_in` from this loop:** world/load.rs:65 only. Its other callers (lines.rs, platforms.rs, impact.rs,
  onetrack.rs, runs.rs) are untouched.
- **What reads the filled runs next:** `CycleInput::on_track` (net/cycle.rs, the `routed` step in the same loop, kept
  only when the saved path and stops are unchanged and the full check passes), then `set_line`, then the old-save
  mend `mend_old_cycles` (wasm/mend.rs), which already skips `StopsOffPath`.

## Deletes
- None.

## What the player will see
Korea community save (day-1737): line 23 runs after loading, with the stops it was saved with on its outward run,
instead of stopping. Any other old save line saved with a good outward run and no return keeps that outward run as
saved. Fresh games and new saves see nothing. No new player text.

## Edit time
No change at edit time: the loop runs only inside `reload_with` (loads and bulk rebuilds), once per line, and the fix
does the same single `autofill_in` call it does today (it uses less of the result). No whole-world scan added.

## Derived state
None. The stored run 0 is kept as saved; run 1 is filled once as today.

## Production files (for `--files`)
- `trainworld/sim/src/track/world/load.rs#reload_with`
- `trainworld/sim/src/track/wasm/mend_tests.rs#t6332_korea_old_lines#t6361_old_line_keeps_passing_run0`
- Read only: `trainworld/sim/src/track/runs.rs` (`autofill_in`, `seed_empty_lap1`), `net/validate.rs`
  (`check_route_with`), `net/cycle.rs` (`on_track`), `save/migrate_runs.rs` (`migrate_runs`, called by the Korea
  test), `wasm/mend_tests.rs` `double_at`, `old_line`, `save_net` (used, not edited).
- No doc change: no rule row changes (the precedence line already says it); the T-6337 note's cause C row can say
  "T-6361" in the report.

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --save ../../artifacts/trainworld/scratch/t6243/fetched/trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save t6332_korea_old_lines -- --ignored --nocapture`
  (about 290 s a load). Stop rule: line 23 runs, its run 0 is the saved one, every stop served; `load_stopped()` no
  longer than T-6337's six (61, 87, 97, 141, 9, 23) minus 23. A line newly stopped there is reported, not chased.
- `node trainworld/checks/gates.mjs --change fix`
- Fixtures: `t6332_old_line_without_return_is_mended` and `double_at` (mend_tests.rs), widened to three stations
  inside the new test, for the fast test; the Korea save above for the real one. Budget row: "Trip figures, sim", no `--full` (no route or capacity change outside old-save loads).

## Overlap with open trees
- **t6283 holds `world/load.rs`** (and `wasm/saves.rs#load`). Same file as this fix. Launch after t6283 lands, or
  rebase onto it; the edit is a few lines inside `reload_with`'s fill loop, so a conflict there is small text.
- **t6323** changes `wasm/mend.rs` and `wasm/turns.rs#lay_once`. No shared function; it may change which Korea lines
  the mend saves, so the `load_stopped()` comparison is against master in the same run if t6323 lands first.

## Estimate and builder
- T-6332 (same loop, 50 lines added) took Astra 9.4 + 20 min; this is smaller but includes two Korea loads.
- **About 30-40 min, Astra (codex_agent.py).**

VERDICT: simplest
