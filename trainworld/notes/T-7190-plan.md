# T-7190 plan: a line's stored route never names removed track

**Call made mid-build, 12-19 22:03 (orchestrator, to t7190):** Heads-up: t7191 (landing now) also changes sim/src/track/net/cycle.rs and save/tests.rs. Before you report, run node trainworld/checks/agent-tree.mjs rebase t7190; on a conflict keep both changes and run agent-tree.mjs continue t7190, then rerun your tests.

**Call made mid-build, 12-19 22:05 (orchestrator, to t7190):** FYI: if your game check after a delete shows the page error '[invariant] line.empty-run ... 0 path entries', that is T-7210's fault (a broken line still read as running while its train work is owed), not yours: note it in your report and carry on.

**Call made mid-build, 12-19 22:24 (orchestrator, to t7190):** review findings: artifacts/trainworld/review/t7190-review.md. Mid-build call on its PLAN CHANGE (finding 1): keep the cycle.rs:104 guard through the one owner, as the review proposes: '... && !d.path.is_empty() && net.gone_entry([&d.path, &[]]).is_none()', so the delete edit's loop search reads the same rule as the next edit; add a test for that loop case (a hand-set Circle loop losing a piece where the only other way reverses partway reroutes as before). Finding 4: add '&& net.line_broken[l]' to gone_ops's clear so it matches the plan's invariant. Findings 2 and 3: leave as they are, one line each in your report. Rebase onto master first (agent-tree.mjs rebase t7190; T-7191 just landed cycle.rs/save tests), then run your full tests (agent_cargo.py test --full) and report. A failing test: fix your code; ask before changing an expected result, loosening a check or changing a rule.

**Call made mid-build, 12-19 22:39 (orchestrator, answering t7190's question 1):** Option A. gone_entry means a track that is gone (dead piece or key not on the piece: self.span_of(p).slot.is_none()), as the plan's invariant and encode.rs say; turn_place keeps its own entry_track way check. A wrong-way entry on a live one-way track is not gone, so those ring tests keep their expected Err(NoLapBack). Rerun the full suite and report the other 3 failures with your read if they remain; ask before changing any expected result. Question: "Full test suite failed 11 tests. 8 are one-way ring tests (closed_loop_no_lap_back_gets_no_turn_row, 4 loop_way_tests, t6022, t5668, t4116) because gone_entry used entry_track(p).is_none(), which treats a wrong-way entry on a live one-way track as gone (Review Finding 2) and clears the ring path, changing Err(NoLapBack) to Err(LinePath). Option A (my pick): narrow gone_entry to self.span_of(p).slot.is_none() (dead piece or track key missing from piece, matching encode.rs:28 and the invariant text), and keep the entry_track(p).is_none() check in gap.rs turn_place. Option B: keep entry_track in "

**Call made mid-build, 12-19 22:47 (orchestrator, answering t7190's question 2):** Option A's second form: change t5787's setup to delete_tracks(&[anchor_edge, west_edge], &[1, 1]) in one edit, so L stays running, and keep assert!(!ld.path.is_empty()) and the other checks. After the two separate deletes L really has no route, so an empty path is right under T-7190's invariant; the old pass came from stale entries. No option B: mending on a delete would be a rule change. Say this in your report, then report. Question: "Full suite is now 1149 passed, 1 failed: t5787_station_stays_where_clicked_near_a_joint (station_sweep_tests.rs:110: assert!(!ld.path.is_empty(), line path preserved)). Cause: line 105 delete_tracks(&[anchor_edge], &[1]) removes slot 1 on anchor_edge while west_edge is still double-track, breaking line L with a gone track entry (slot 1), so gone_ops clears ld.path; line 106 delete_tracks(&[west_edge], &[1]) does not mend (adds_track is false), leaving L broken with empty path. On master L was also broken after lines 105-106 and only had a non-empty path because master kept stale track entries."

**Call made mid-build, 12-19 22:50 (orchestrator, answering t7190's question 3):** Yes: restore the two separate delete_tracks calls and assert the line is broken with an empty path there. L had no route on master too; the old non-empty path was the stale entries T-7190 removes, so this is T-7190's own invariant, not a looser check. Keep every check about where the station stays (the test's point). Record this as a mid-build call in your report, rerun the full suite and report. Question: "t5787 still fails with delete_tracks(&[anchor_edge, west_edge], &[1, 1]) in one edit: st_west and st_east stay on double-track pieces outside those two edges (cut by crossovers), so removing slot 1 on anchor_edge and west_edge still leaves line L broken with no route, and gone_ops clears ld.path. On master L was broken too and only passed assert!(!ld.path.is_empty()) because master kept stale track entries. Proposal: restore the two separate delete_tracks calls (keeping the T-6551 test) and replace assert!(!ld.path.is_empty(), line path preserved) with asserting the line is broken with empty p"

**Call made mid-build, 12-19 23:58 (orchestrator, to t7190):** Your left step is settled: the orchestrator ran held-saves with master's WASM and master fails the same 7 with the same numbers (artifacts/trainworld/scratch/orchestrator/held-master-2026-12-19.log); diagnosis t7190d showed T-7190's code doesn't run on those lines. They are filed as T-7218, not pinned as T-7190 changes. Nothing to change in code: add one line on this to notes/T-7190.md and report again with Fate: done.

Written 12-19 against master 513fcc311, read only; nothing here was run. Revised after Neon's check
(notes/T-7190-check.md): its model replaces the first draft's trimming. Paths are under `trainworld/sim/src/track/`
unless they start with `app/`. The three symptoms come from **two faults**. This plan does one of them; the junction
half is T-7195. That is narrower than the task's goal as written: "patched rows always match the state" lands with T-7195.

## Cause, read from the code
1. **`line.path-edge-missing line 111: pieces 5574`.** A delete that leaves a line with no route keeps the line's
   stored path as it was, removed pieces included. `rederive_ops` (world/impact.rs) just `continue`s when `route_once`
   finds nothing, and nothing else writes the line. `snapshot.rs` `line_path` sends that path to the page (state rows
   and the click patch's newly broken branch, clockPatchLines.ts `movedPaths`), and the page check flags it. T-859
   ("left broken", reroute.rs `check` doc) and T-2820 (saves carry the dead id) kept it so, and nothing needs the dead
   entries. Same cause as T-6704 (station delete on NYC, pieces 1716 and 1718): this landing does T-6704 too.
2. **`T-4214 check ... nodes 9377: crosses`** (full text from d7184's run log): the click patch reads junction
   conflicts (`Kept::busy`) from the services the edit still owes. Filed as T-7195.
3. **"I5 drawn gap, found later":** no detail was saved (no line or pieces). Not explained; T-7195's game run saves
   the detail if it comes back.

## Simplest model and invariant
- **Invariant: no live rail line's stored path or kept return names a track that is gone.** A line an edit leaves
  with no route over removed track stores **no path** (`path` empty, `back` None). It keeps its stops, runs and
  waypoints, so it mends as before.
- An empty path on a broken line is already a supported state: `t5916_end_stop_removed_auto_off_commits_unrouted`
  (wasm/stop_edit_tests.rs:503) commits one, and impact_tests.rs:105-112 builds one for `t6657`.
- The three guards that read "names a dead piece" as "cut by removal" already treat an empty path the same way:
  reroute.rs:432 (`check`), gap.rs:492 (`turn_place`), cycle.rs:104 (`CycleInput::of`). No new helper.
- **Why not trim the gone entries (the first draft):** a deleted end piece leaves `[e2, e3]`, which has no hole, so
  `check` would refuse (R35, goal T4), `turn_place` would mark "Trains can't turn back here" on the wrap, and an
  exact loop's `no_partway` would run on a fragment (Neon's points, checked against those lines: right).
- **Why not filter at the read** (`line_path` skipping dead ids): the save, `rebuild_edge_lines` (lists dead pieces)
  and `line_units` (kept shares) would still read stale ids. That is derive-and-repair.
- **Mending after a clear:** impact.rs:239 classifies an op's own line as `Why::Broken` only when its path is
  non-empty, so a later station removal naming an empty-path broken line would skip rerouting (`rederive_ops` :302).
  The guard becomes "was broken, or has a path". That also mends today's empty-path broken lines.
- **Track rules: 0 rows added, 0 removed.** R33 and R35 are unchanged. What a broken line stores is internal.

## Changes
- **world/reroute.rs**
  - `via_ops` becomes `gone_ops(aff_ids, pool)`: one pass over what a line stores that names gone track, one
    `Op::Line` per line from one `line_data` read, in the batch `apply_rerouted_inner` already applies there.
    - Waypoints for `aff_ids`, as today (T-4929), computed before any clear.
    - For every line in `pool` whose path or kept return has a `gone_entry`: `path` emptied and `back` None.
      Waypoints are kept (goal T6: picks stay). The kept return is read from `line_back[l]` itself, not `back_path`
      (`back_run`, perdir.rs:668-673, hides it on a line that runs once).
    - The inverse folds into `inv` as today: undo restores the old path with its pieces, and redo replays the clear.
  - `check`: drop the "all live" clause at :433. `!is_empty()` now says the same thing.
- **world/impact.rs `affected_lines`**
  - :239 becomes `info.track_or_station && (was_brk || !path.is_empty()) && issue`. `was_brk` is read at :237 already.
  - Its `dead` scan (:213) reads the paths before `gone_ops` clears them, as it must. Add a one-line comment saying so.
- **net/cycle.rs `CycleInput::of`:** drop the "all live" clause at :104 (an empty path already skips it).
- **invariants.rs**
  - `dead_step` becomes `gone_entry`: the first entry whose piece is dead or which names no track of its piece
    (`entry_track` None, the test gap.rs:497 and encode.rs:28 already make).
  - `line_breaks`: for every live rail line (not bus or ferry), a `gone_entry` is an I1 break, checked before the
    `invariant_line` return, over the path and `line_back[l]` read directly (as in `gone_ops`). Running lines keep
    their checks as now.
  - `runs_off_path` keeps its guard, renamed. Module doc I1: add "and no rail line's stored path names a gone track".
- **wasm/gap.rs `turn_place`:** the `dead_step || entry_track none` guard becomes `gone_entry(...).is_some()`.
  `dead_track_entry_gets_no_turn_row` still hand-builds such an entry. Its setup assert at gap_tests.rs:232
  (`dead_step == None`, saying the old test missed this entry) becomes `gone_entry == Some((0, 0))`. That is the setup
  stating the widened test, not a changed expected result: the test still expects no reason-3 row.
- **save/decode.rs `decode_read_at` / `path_in`:** an entry past the dense ids is still read. When the path or
  the return has one, the line is stored with `path` empty and `back` None, both, as `gone_ops` does. The `dead_edge` slot goes. Stops keep `dead_node`.
- **vias.rs:5** (doc): names `gone_ops`.

## Readers, from a search (each with its one owner)
Owner of "a stored entry names gone track": `Network::gone_entry` (invariants.rs). Owner of the clear: `gone_ops`.
- `dead_step`: invariants.rs:175, :179-180, :198; wasm/gap.rs:496; wasm/gap_tests.rs:204, :232.
- inline "all live": world/reroute.rs:432-433; net/cycle.rs:104. No edit needed at three more:
  wasm/polylines.rs:366 (broken lines already left out at :362), wasm/mend.rs:74 (load mend, an empty path returns
  false at :69), net/validate.rs:532 `path_runs`.
- empty-path guards relied on: world/reroute.rs:432; wasm/gap.rs:492; net/cycle.rs:104; world/impact.rs:239, :302.
- dead slot at load: save/decode.rs:71, :108, :118, :304, :312. Writer: save/encode.rs:25-29 (keeps its fallback).
- `via_ops`: world/reroute.rs:258, :392; vias.rs:5.
- stored path read with dead ids today, fixed by the invariant, no edit: net/derive.rs:605-627 `rebuild_edge_lines`;
  wasm/kept.rs:298 `line_units`; wasm/snapshot.rs:361-363 `line_path`; app/src/workers/clockPatchLines.ts:55;
  app/src/game/invariants.ts:94.

## Deletes
- `Network::dead_step` (renamed and widened to `gone_entry`).
- The "all live" clauses at reroute.rs:433 and cycle.rs:104.
- The `entry_track` clause in gap.rs `turn_place` (inside `gone_entry` now).
- The `dead_edge` slot in save/decode.rs.
- `via_ops` as a separate pass (folded into `gone_ops`).

## What the player will see
Nothing changes in play. Broken lines are already not drawn (networkLines.ts skips `!l.ok`), keep their "Show where"
marks (`route_faults` reads runs, not the path) and mend as before. One fix a player could meet: a broken line with
no stored path now mends when a station removal names it. On 8800 the red `line.path-edge-missing` log after a
delete is gone. No new player text, and no changelog item.

## Not asked for
None.

## Edit time and derived state
- **Edit time ok.** `gone_ops` walks lines already in `pool`, linear in their entries, and rides the existing batch.
  There is no extra derive and no new whole-save pass.
- **Derived state: none added.** A stored fact (no path) replaces stale ids.

## Production files
- sim/src/track/world/reroute.rs#apply_rerouted_inner#gone_ops#check
- sim/src/track/world/impact.rs#affected_lines
- sim/src/track/net/cycle.rs#of
- sim/src/track/invariants.rs#gone_entry#runs_off_path#line_breaks (module doc)
- sim/src/track/wasm/gap.rs#turn_place
- sim/src/track/save/decode.rs#decode_read_at#path_in
- sim/src/track/vias.rs (module doc line 5)
- sim/src/track/wasm/gap_tests.rs#sikora_branch_between_platform_and_crossover_marks_turn_place (rename) #dead_track_entry_gets_no_turn_row (rename, and its setup assert at :232)
- sim/src/track/wasm/pick_removal_tests.rs, sim/src/track/save/tests.rs (new tests)
- docs/track-and-service.md, the T-859 sentence ("left broken, T-859"): add "and stores no path until it routes again".
- docs/ui-building.md, "One-way and turn-back marks": "with all stored path entries live" becomes "with a stored path".

## Tests (what each must show)
Fixture: `scenes::straight` (wasm/tests/scenes.rs, reached as `test_util::scenes`, as gap_tests.rs:189 does). It
has two or three stations and one line. No new scene.
1. **Delete tool, an end piece** (`delete_parts` on the piece at the first station, as T-7184's 5574):
   - the delete is not refused, the line is broken, its path is empty and `back` is None;
   - `line_breaks` is empty and `route_faults` gives no reason-3 row;
   - undo gives back the exact path from before.
2. **Pick of a chain with a station on it** (`delete_pick`, R88; the long-chain and T-6704 shapes): not refused
   (R35), the line is broken, and it has no path.
3. **Mend after a clear:** after test 1's delete, redraw the piece. The line runs again (`allow_mend`). Then, on a
   three-station line broken by deleting an end piece, removing the unreachable station mends it (the impact.rs:239 change).
4. **Old save** (save/tests.rs): a broken line whose path names a piece the save lacks (built as gap_tests.rs:227-230
   builds a stale entry, then encoded) decodes with no path, its stops kept.
5. These stand unchanged in what they expect: `t5916_end_stop_removed_auto_off_commits_unrouted`, `t6657_remote_track_skips_broken_line`,
   `t5830_deleting_turnback_crossover_breaks_or_reroutes_instead_of_refusing`, `t6094_removing_a_stop_takes_it_out_of_both_runs`,
   `t5249_remove_platform_with_stopping_lines`, `t5417_mended_and_undo_exact`, and the gap_tests turn-place tests. If any expected result changes, stop and ask.
- If test 1 or 2 doesn't reproduce a dead entry on master in 2 runs, stop and report the shape you need.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (it moves what broken lines store)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6179_day324_loads_in_time --ignored --nocapture --secs 600` (the command its doc comment gives)
  (wasm/load_timing_tests.rs, a real save through `load_breaks`; `t5531` no longer exists): compare its breaks and
  broken-line count with master's in the same run. A new I1 break there is a dead entry the load missed: report it.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs` (load
  path touched). A held save whose broken line now loads with no path is a route change to pin with its reason:
  stop and report it, don't re-pin.
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim". The orchestrator may run T-6704's NYC station delete and undo as the one game check.

## Estimate and builder
- Gemini Neon, **70-85 min**, about 150 lines with tests. It is slightly smaller than the first draft (no new helper).
- Similar runs: T-5852's L1a took 58 min for +229 lines. t7147 and t7152 (177 and 149 lines) took about 130 min from
  launch to landing, queue included.
- T-7195 (the junction rows) comes after it, on the same line.

VERDICT: simplest
