# T-6805 plan: panel rows keep up with quick stop clicks

Written 12-17 against master ef5a2c498 and live 0.4.7.4 (tag bench/v0.4.7.4, 882d5358c). Read only: code, git, the edit
ledger and the two passes' existing split files. Nothing was built or run. Paths are under `trainworld/` unless they start
with `artifacts/`. Scratch scripts and their output: `artifacts/trainworld/scratch/p6805/`.

## What the numbers already say (no new bench needed for the bursts)
Every burst click is already split in `artifacts/trainworld/editbench/splits/` for both passes (master runs
`...@20261217123156` and `...@20261217131214`, live `...@20261217125320` and `...@20261217132234`): post, word, rowsIn,
rows, and the click's worker laps (`burst_split.py`, `apply_by_action.py`, `rows_laps.py` in the scratch folder).

| 0.4 s burst, medians (ms) | master long | live long | master short | live short |
|---|---|---|---|---|
| press to post (page) | 3 | 6 | 2 | 5 |
| post to word (worker: queue + apply) | 88.5 / 94 | 29.5 / 28.5 | 51 / 71 | 18.5 / 19 |
| word to rows in | 15.5 / 17 | 15 / 14 | 13.5 / 17 | 10.5 / 12.5 |
| rows in to drawn (page) | 48 / 48 | 59 / 56.5 | 22.5 / 22.5 | 27 / 28 |

- The whole gap is in the worker before the click's word. The page is faster on master.
- By click kind (both passes agree): **removes are at parity** (long 128/133 vs 131/105 ms, short 74/67 vs 63/69).
  **Re-adds carry the gap**: rows 177/207 vs 109/105 (long), 143/160 vs 57/61 (short).
- A re-add's `apply` (the sim's edit) is 64/75 ms on the long line in a 0.4 s burst, 24-29 ms in a 1.5 s burst, and
  8 ms on live; short line 38-49 vs 6-7. A remove's is 22-27 (long) and 4 (short). Its `queued` (waiting behind the
  follow-up's pieces or the panel's questions) is 9-54 ms median, live 0.
- Two clicks waited 660 and 797 ms behind one `network: lines` piece whose `n.lines.bands` lap was 724 ms (a whole
  rebuild of the line bands): rare, but it is the burst's worst case.
- At 1.5 s the re-add's extra apply is offset by master's faster page, so rows are even. That is why only 0.4 s shows.

## Cause
1. **A re-added stop's edit is 5-10x live's.** `toggle_stop` -> `add_stop` -> `commit_runs` -> `commit_line_in`
   (sim/src/track/wasm/platforms.rs) runs R77's reorder (`order_table.rs#quickest_runs`, whose `HopTable::prepare_with`
   searches from every station not already in the table: the one just re-added), then `commit_order`'s whole-cycle
   `route_on_track`, then `crossovers.rs#run_line_turnbacks_core` (`lay_line` rounds, which route the cycle again,
   and `sketch_cleanup_turnbacks`). Live ran one `Op::Line`. A removal adds no station to the table, which is why
   removes are cheap and adds are not. Note `kept.rs#note_model_change` drops the whole order table on any edit that
   dirties a node or edge, so it may be cold at each click.
2. **In a fast burst the re-add also pays train work the clicks before it owe.** Master's follow-up sends a stop
   click's path state first and runs the owed train work after it (clockFollowUp.ts `followSteps`, T-6675), so the next
   click 0.4 s later finds it unpaid. Removes are owed together (`history.rs#commit_local`) and don't double; a re-add's
   apply doubles (24-29 -> 64-75 ms), so it reaches `pay_owed` (via `run_answered` when `owed_rejoins` is false, or
   `Local::Whole` -> `commit`).
3. Smaller: the click waits for the follow-up piece in progress (`network: lines`, 45-55 ms typical on NYC).

Reading names the path but not which of 1's three steps, or 2, holds the time, so step 1 measures it natively.

**Shared with T-6807.** T-6807 (drop end stop) is the same commit path (`commit_order`, `run_line_turnbacks_core`,
`lay_line`) and plans a native probe and "route the cycle once per edit, seed `lay_line`'s `Known`" for removals. Not
shared with T-6804 (undo's restore tallies) or T-6806 (the station name's restart). Cause 3's long piece is T-6804's
left "buffers" leg (`lines.slots`, `lines.bands`); not planned here.

## Simplest model and invariant
**Invariant: a stop click's answer waits only for its own edit, and its edit works out each thing once: the hop times
the reorder reads stay until track changes, the line's cycle is routed once and handed on, and train work earlier
clicks owe is owed together, never paid inside a click.**
- Hop times are track times; a stop click changes no track. Keeping the table (store once) beats re-searching it.
- The cycle hand-on is T-6807's Fix A; the Add branch of `commit_order` routes it too (`routed_existing`), so the same
  seed serves it with one more call site.
- Nothing simpler: bringing back live's 500 ms hold (T-4463 removed it) would undo master's 2-5x faster line path.
- Track rules: none touched (speed only). Rows added 0, removed 0.

## Step 1: native probe (builder, about 20 min; one probe for T-6805 and T-6807)
- An `#[ignore]` probe in sim/src/track/wasm/scan_tests.rs, pattern `t6454_click_split_probe`
  (`git show a81b4d295^:trainworld/sim/src/track/wasm/scan_tests.rs`), on `T-007-real-nyc.save`, the line edit_bench
  picks (most stops; line "2", 49 stops) and four consecutive middle stops. Deleted before landing.
- Three runs of: remove the four, add them back, through `toggle_stop`, three ways: (quiet) `settle_owed` between
  clicks; (burst) nothing between; (mid) `settle_owed_step` until `owed_piece` reaches the timing piece between.
- Per click: whole ms; test-only scopes (`crate::track::scans`) around `quickest_runs` (and `HopTable` searches made,
  table warm or cold), `route_on_track`, `lay_line`, `sketch_cleanup_turnbacks`, `pay_owed` (and `owed_rejoins`), and
  the commit (`commit_local` Answered or Whole). If T-6807's step 0 runs first, add these clicks to its probe instead.
- Pick by the add's largest part, and by the part that grows from quiet to burst:
  - **H, hop searches:** Fix H.  **R, the cycle routed twice:** Fix R.  **P, owed work paid in the add:** Fix P.
  - None over a third of the add's time: stop and report the probe table; build nothing.

## Changes (step 2, only the branch step 1 picks)
- **Fix H.** sim/src/track/wasm/kept.rs `note_model_change`: drop the order table only when the edit changed track
  (pieces, ends, tracks, ways), not for a stop or station-row change. `order_table.rs#HopTable::prepare_with` then reuses
  searches for stations it has seen; its `stations` set keeps every station searched, not only this edit's stops.
- **Fix R.** After T-6807's Fix A lands: platforms.rs `commit_order`'s Add branch passes `routed_existing` as the seed to
  `run_line_turnbacks_kind`, as the Removal branch does. If T-6807 has not landed, this task waits for it (same functions).
- **Fix P.** Opus re-plan before code: the owed-run rule (T-4442, `owed_rejoins`, `put_back_run`) or the follow-up's order
  (`followSteps`, T-6675) decides it, and both are design calls.

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `w.order_table` | world.rs:391 | order_table.rs:70-78 (`prepare_with`), :469 (`quickest_runs`); kept.rs:502 (dropped); world/load.rs:41 (dropped on load) |
| `note_model_change` | kept.rs:497 | edits.rs:80 (edit), :87 (refused); buildings.rs:48, :67, :89; links.rs:32, :48 |
| `quickest_runs` | order_table.rs:423 | platforms.rs:1004 (`commit_line_in`) |
| `route_on_track` | platforms.rs:634 | platforms.rs:672, :830, :976 (`plan_removal_ops`), :1069 (`commit_order` Add) |
| `run_answered` | edits.rs:157 | crossovers.rs:1590; draw.rs:640; links.rs:827; platforms.rs:1045, :1061; stations.rs:363 |
| `owed_rejoins` | history.rs:700 | edits.rs:168 (`run_answered`); history.rs:611 (`commit_local` assert) |
One owner for "may the hop table stay": `note_model_change`. Nothing else drops it but a load.

## Deletes
- The probe and its test-only scopes, before landing.
- Fix H: the drop on stop-only edits. Fix R: `commit_order`'s second whole-cycle route for an add.

## What the player will see
Clicking stops back onto a line quickly in Edit stops: each stop's panel row and stats update about as fast as on
0.4.7.4, and the line path still shows up 2-5x sooner than there. Removing stops is unchanged (already as fast). No new
text or control. One changelog item if the bench passes: "Adding stops to a line in quick succession shows up faster"
(area lines).

## Not asked for
- Nothing to build. Two ideas for her, neither in this task:
  - The group panel's rows (name, look, merge) are 5-15 ms slower than live because master's rows-only build is 11.7 vs
    4.5 ms (stamps and take +3, marks +2, the rest +2; `rows_laps.py`). Split is +25-30 ms, not explained by reading. A
    player can't see 10 ms; I'd not file it. Worth a task?
  - Click run first confirm (35 vs 22 ms, 3 samples, unsplit) is the station tool's first click, T-6806's path. Fold
    its check into T-6806's step 3 bench rather than a task of its own?

## Edit time and derived state
- Edit time: better. Fix H removes searches per stop click; Fix R removes one whole-cycle route per add. No scan added
  inside a loop over stops, pairs or lines; no whole-save work per edit.
- Derived state: Fix H keeps the hop table longer. It must stay keyed on track: the invariant is "dropped whenever a
  track piece, end, track count or way changes". The step 2 test pins it.

## Production files
- `trainworld/sim/src/track/wasm/kept.rs#note_model_change` (Fix H)
- `trainworld/sim/src/track/wasm/order_table.rs#prepare_with` (Fix H)
- `trainworld/sim/src/track/wasm/platforms.rs#commit_order` (Fix R, after T-6807)
- `trainworld/sim/src/track/wasm/scan_tests.rs#*` (probe, removed before landing)
- `trainworld/sim/src/track/wasm/order_table_tests.rs#*` (Fix H's test)

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (the reorder decides routes).
- Fix H test (order_table_tests.rs, copy an existing `HopTable::prepare` fixture): after a stop toggle the table is kept
  and `quickest_runs` gives the same runs as on a cold table; after a track edit it is dropped. Must keep passing:
  `stop_edit_tests.rs`, `order_table_tests.rs`, `quad_edit_tests.rs`.
- `node trainworld/checks/gates.mjs --change fix`.
- Stop rule (Sonnet bench builder): `edit_bench --save nyc --runs 3 --only burst` on the tree's dist and on
  `artifacts/trainworld/perfbench/dist/v0474-bench` with `--compare`, master's beside both, in one `bench_hold.ps1`
  session. Done when both 0.4 s burst panel rows are within 20% of live's from that session; else report the add's apply
  and queued from the run's split file (the same scripts) and leave the rest.

## Goals
No refusal, rollback or "edit is undone" is added; serves P2 (edit speed). No goal is made less true.

## Estimate and builder
About 70 min: probe 20, Fix H 30 (two functions and a test; T-6320's hop-table work, 83+/14-, and T-6399, 50+/19-, were
similar), full suite 15, bench builder 10. Builder: Gemini Neon (sim, reorder). Opus if the probe picks P.

VERDICT: not yet simplest. The burst gap is located (the re-add's edit in the worker) but not to one function; step 1's
probe picks the fix, and it should be one probe with T-6807's step 0. Groups rows and click-run confirm are left out.
