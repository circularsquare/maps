# T-5916 plan: an edit that closes no cycle lays crossovers before routing; route_runs goes

Opus, 2026-12-10, rewritten against master d0b256561 (T-6017, T-6019, T-6021, T-6022, T-6027 landed). Landing 2 of
notes/T-5486-plan.md. Paths are under `trainworld/sim/src/track/` unless they start with `docs/` or `notes/`. Line
numbers below are master's, for the readers table only; the worker re-greps after rebasing on T-6029.

**Calls made mid-build (orchestrator, 12-10):**
- An Add whose stops don't connect reports `NoRoute` ahead of any `NoWayBack` from the turnback pass: one error order in `commit_line_in`, no `had_path` flag (close check artifacts/trainworld/review/close-check-T-5916-2026-12-10.md).
- t4037 keeps every assert on a loop that closes at the anchor without an off-stop reversal on the stem (cycle.rs's off-stop lock at stop 0 stays).
- t5195: a platform past a line's end beside a dead end is reachable by running past it and turning back at the track end (real operation), so its expected reach becomes "all reachable"; its assert that reach matches the platform the click stops at stays.

## What changed since the 12-09 plan
- T-6019 deleted `fits` and `other_end_follows` (so no `Reverses` arm, no `proposal` helper; a plain `Result`); T-6021
  deleted `base_no_rev`. An unrouted removal now commits not running in `run_line_turnbacks_core` (R35), so
  `drop_line_via` is unchanged. T-6022's broken-commit takeback means an unrouted Add refuses `NoWayBack` before
  committing. `propose_cycle` already charges 20 s per crossover (`XO_TIE_S`, D1), settling "on the edge". After T-6029,
  `choose_runs`' cost has no reader and `beats_choice` one caller.

## Simplest model and invariant
- **Invariant:** a line's stored path is only ever a cycle the one router found. An edit whose stops close no cycle on
  existing track goes to `lay_line` with no path; `lay_line` lays the proposer's crossovers from the runs and then routes
  the line on the track as laid. A stop click prices each candidate at the cycle its commit will run.
- **Why.** Today `route_runs` stores a stop-to-stop placeholder that `lay_line` then repairs; storing nothing until the
  router finds a cycle removes the repair and the old hop router's last production callers.
- **Nothing simpler works.** Sending every no-cycle edit to the planner (`plan_crossovers_for_edit_inner`) lays R30
  lane changes with `MidRun::Lay` where today they are a detour offer, skips `with_detour_offer`, and does nothing for
  removals. Keeping `choose_runs`' pass order (existing track first, proposals only when nothing closes) makes a slot
  that needs one turnback always lose to a backtrack insert on existing track; T-5971's
  `t5971_platform_click_past_end_keeps_old_end_both_ways` depends on today's behaviour. Deriving a Terminal's arrival
  track from the runs fails for Auto stops, whose track is known only after routing, so scissors wait for the path.

## Places that change (one landing)
1. **wasm/platforms.rs, routing on existing track.**
   - New free fn `unrouted(net, d)`: a clone with no path and no return, stops synced. Replaces the hand copies in
     `plan_removal_ops`, `commit_line_in`'s removal fallback and its one-station case.
   - New free fn `on_track_ok(net, id, ld, allow_dup)`: not `runs_turn_back_past_end` and not `new_dup_refused`, the
     filter `route_existing_in` applies today.
   - `route_on_track_in` and `route_on_track` return `Result<LineData, LineData>`: Ok where `CycleInput::route` closes on
     the post-split line (through `apply_runs` as today), else Err(`unrouted` of that same post-split line), so the runs
     `lay_line` and pricing see are the ones the router saw. Rewrite its doc.
   - `route_existing_in` = the Ok arm filtered by `on_track_ok`; signature unchanged.
   - Delete `route_runs` and `Arrived` from the `net` import.
2. **wasm/platforms.rs, commits.**
   - `plan_removal_ops`: the Ok or the Err line, whichever comes back; its body's hand copy goes. Doc: "its cycle on
     existing track, else the line with no path, for `lay_line`".
   - `commit_line_in` Removal: every planned line goes to `run_line_turnbacks_kind(.., Removal)`; the
     `filter(!path.is_empty())` goes. The not-running fallback stays for `!vias_ok` and refusals, using `unrouted`.
   - `commit_line_in` Add: `route_on_track_in` (fresh memo) in place of `route_existing`, still inside the `pre_ops`
     sketch. Ok passing `on_track_ok` goes to `lay_line` as today; Ok failing it goes to the planner as today; Err goes
     to `run_line_turnbacks_kind` when `turnbacks_enabled`, else to the planner, which offers `NeedCrossovers` as it
     does today after the placeholder's `NoWayBack`. Everything after is unchanged. Rewrite the comment above it.
3. **wasm/turns.rs.** The Terminal scissors block of `lay_line` moves unchanged into a new method `terminal_scissors`.
   `lay_line`: a line with a path gets its scissors first, as today (D2); a line sent with no path lays its crossovers,
   writes its cycle forced, then, once it has a path, gets `terminal_scissors` and, where that laid anything, its cycle
   written again. `write_cycle_runs` bails on an empty path only when not forced (its `force = false` callers are
   unchanged). Docs of both and the module doc say a line sent with no path takes the cycle found once its crossovers
   are laid.
4. **wasm/crossovers.rs `run_line_turnbacks_core`.** Note whether the line was sent with no path and has a cycle input
   (read once `base_inv` is sketched, so it sees `pre_ops`). Right after `lay_line`, before `unsketch_laid` (after it
   the path read is the pre-edit line's), note whether it still has no path. After the existing no-room return: if it
   was sent with no path and still has none, release what was laid; a removal commits the base op (not running, R35), an Add returns `NoWayBack`. Doc: with
   turnbacks off, `commit_line_in` never sends an unrouted Add here; an unrouted removal goes through
   `cycle_on_track` and commits not running.
5. **wasm/platforms.rs `choose_runs`, `beats_choice`, `with_pre_ops`: one ranking.** `choose_runs` loses the flag and
   returns the index and the routed line only. One loop: `settle_edit`, `route_on_track_in`; Ok passing `on_track_ok`
   is priced by `line_cycle_cost`; anything else is skipped when `new_dup_refused`, else priced at `propose_cycle`'s
   `cycle.cost_s` on the line the commit will send (the Err line, or the candidate), kept only where it lays at least one
   crossover (one laying none is refused at commit). All ranked by `beats_choice` as pass 1 is today. `beats_choice`
   loses the pass number and turns private (a proposer-priced candidate has no routed line, so a tie keeps the earlier).
   `with_pre_ops` loses its bool; wasm/lines.rs `best_runs` drops `self.turnbacks_enabled()`. Rewrite `choose_runs`' doc.
6. **Docs.** track-rules.md Part A "Editing and turnbacks", after the proposer sentence: "A stop edit that closes no
   cycle on existing track lays the proposer's crossovers first and is then routed; a new Terminal end gets its scissors
   once the line has a route." D1's code cell adds `wasm/platforms.rs` `choose_runs`. track-and-service.md's
   stop-insertion pricing and ui-building.md's "Map clicks price" sentences add "else the proposer's cycle with the
   crossovers it lays (`propose_cycle`)". notes/T-5916.md: results, moved tests.

## Readers (owner first, master d0b256561)
| Thing | Owner | Readers |
|---|---|---|
| `route_runs` (goes) | wasm/platforms.rs:367 | platforms.rs:447 (twice), :574; doc mentions :364, :429, :533, :633, :721 |
| `route_on_track_in` / `route_on_track` (Result) | platforms.rs:430, :455 | :462 `route_existing_in`; :637 `plan_removal_ops`; new: `commit_line_in`, `choose_runs` |
| `route_existing_in` / `route_existing` | platforms.rs:461, :466 | :551 `choose_runs` and :725 `commit_line_in` (both replaced); wasm/route_search.rs:265 `close_offer`, :324 `turn_offers` (unchanged: they already refuse a lap that does not close) |
| `plan_removal_ops` | platforms.rs:635 | platforms.rs:679; wasm/links.rs:1265 (station delete batch); wasm/onetrack.rs:290, :311 (`plan_bad` already treats an empty path as bad) |
| `choose_runs` (no flag, no cost) | platforms.rs:534 | platforms.rs:940, :1064, :1093; wasm/lines.rs:1116, :1123 (:1123 goes with T-6029) |
| `beats_choice` (private, no pass) | platforms.rs:496 | platforms.rs:556; wasm/lines.rs:1125 (goes with T-6029) |
| `with_pre_ops` (no bool) | platforms.rs:1073 | platforms.rs:938, :1060, :1091 |
| `lay_line` | wasm/turns.rs:331 | wasm/crossovers.rs:1904; :2490 (`apply_offer_inner`, routed line); wasm/mend.rs:99 (`mend_one`: only lines with a path reach it); mend.rs:164 (`cycle_line`, fixtures and `bench::synth`: a fixture line that closed nothing is now routed after its turnbacks) |
| `write_cycle_runs` | turns.rs:288 | turns.rs:339; crossovers.rs:2160 and wasm/saves.rs:161 (`force = false`, unchanged) |
| `ensure_terminal_scissors` / new `terminal_scissors` | turns.rs:406 | turns.rs:334 (moves); crossovers.rs:2159 (unchanged) |
| `run_line_turnbacks_core` | crossovers.rs:1860 | via `_kind`: platforms.rs:688, :731, wasm/vias.rs:121 (`drop_line_via`), turns_tests.rs:266; via `run_line_turnbacks`: vias.rs:83; via `_inner`: exact_tests.rs:1406 |
| `route_exact_hops`, `route_hops_t` | net/paths.rs | lose their last callers in platforms.rs (:391, :393); deleting them is T-5687's |

## Deletes
symbols: route_runs
net lines: <= -30

- Goes: `route_runs`; `choose_runs`' passes 2 and 3; the pass number in `beats_choice`; `choose_runs`' flag and
  `with_pre_ops`' bool; three hand copies of an unrouted line; `Arrived` from platforms.rs' imports. Gate `--change delete`.
- Held up, and now: `route_runs` gave a no-cycle line a path, so `lay_line` found its Terminal ends, removals ran and
  pass 1 priced a turnback slot; now `lay_line` routes a line with no path (place 3), removals go through it (place 2),
  pricing uses the proposer (place 5). Pass 2 (auto off) matched an offer laid from the proposer's cycle, which pricing
  now uses. The pass order's preference for existing track is the proposer's 20 s per crossover.

## What the player will see
Almost nothing. Extending a line or removing an end stop still lays the turnback and the line runs; a new Terminal end
gets the same scissors. A place that needs new crossovers is now compared on its real round trip, 20 s per crossover
included, so a click rarely picks another place; with automatic crossovers off it offers the quickest such round trip's
crossovers. A station delete that leaves a line unable to turn still leaves it not running, now with no route kept
instead of a rough one that failed the check. No new player text, no changelog item.

## Edit time
Commits skip two hop searches per no-cycle edit; a Terminal end adds one `route_cycle` and one write. Clicks and hovers:
a candidate that closes no cycle runs `propose_cycle` even when another closes, at most the shortlist (about 12 with
pinned variants). No whole-world scan in a loop, no whole-save work; guarded by `edit_scans_real_nyc`.

## Derived state
None: the line with no path lives inside one edit's sketch, or is committed not running, a state lines already have.

## Production files
- Code: wasm/platforms.rs, wasm/turns.rs, wasm/crossovers.rs, wasm/lines.rs (`best_runs`' `choose_runs` call only).
- Tests: wasm/stop_edit_tests.rs (two new); auto-off tests restated only if they move.
- Docs: docs/track-rules.md, docs/track-and-service.md, docs/ui-building.md, notes/T-5916.md.
- **Overlap with T-6029 (lands first):** wasm/platforms.rs (`routes_simply`, `plan_click`'s `autofill_in` calls beside
  the `choose_runs` call at :938-944) and wasm/lines.rs (`best_runs`' turned block, which it deletes); docs in other
  sections. No function body rewritten by both; rebase and re-grep. T-6040 edits `settle_edit`: one at a time.

## Done command, tests, fixture
- **Before any edit:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_scans_real_nyc -- --nocapture`;
  record the "drop end stop", "stop hover" and "stop click" counts.
- **New tests** (wasm/stop_edit_tests.rs), fixture `scenes::straight(2, 4000.0, &[(500.0, "A"), (1500.0, "B"),
  (2500.0, "C"), (3500.0, "D")])` (docs/test-scenes.md, wasm/tests/scenes.rs:413), each track set one way, opposite
  ways (`set_tracks_way`), line A-B-C-D, auto crossovers on. Premise first: `CycleInput::route` for runs A-B-C finds no
  cycle. `t5916_end_stop_removed_keeps_running`: `take_stop(l, D)` returns 0, stops A, B, C, `check_line` ok, and a
  turnback now serves C. `t5916_terminal_end_gets_scissors_after_routing`: C bought Terminal first; after the removal
  both arrival-side legs at C exist (`throat_crossover` Some for false and true) and the line runs. If a shape does not
  reproduce in 2 runs, stop and report the shape needed.
- `agent_cargo.py test` while working; `--full` once at the end (a click may pick another place).
- **Must hold unchanged:** `t5685_click_path_is_the_commit`, `t5545_open_line_end_is_one_stop_on_removal_and_click`,
  `t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks`, `t5971_platform_click_past_end_keeps_old_end_both_ways`,
  the three `t5415_terminal_*`, `t5462_terminal_overlapping_x_scissors`, `t5181_four_track_terminal_local_and_express_plain_click`,
  `t5350_terminal_upgrade_two_way_scissors_and_both_platforms_invariant`, `a_ring_clicked_once_each_stays_open_until_closed_and_then_stops_once_each`,
  `t5416_can_equals_click_and_dry_is_clean`, `t5475_previews_leave_the_game_as_it_was`, `drop_stop_end_line_and_stop_passed_keep_the_path`,
  `removing_past_a_station_stops_at_its_platform_end`; world/impact_tests.rs and wasm/mend_tests.rs whole.
- **Stop rules.** A click test picking another place, or a removal that no longer runs: stop, report picks and costs or
  the shape; never add a pass back or relax an assert. An `auto_off` test whose offer moves: restate it in
  notes/T-5916.md unless it asserted a refusal. A `cycle_line` fixture now routed: report (expected). A scan count over
  `BUDGET`: stop; above the first run's but within it: report with how many candidates the proposer priced.
- **End:** `edit_scans_real_nyc` again; `node trainworld/checks/track-rules.mjs --enforce`;
  `node trainworld/checks/gates.mjs --change delete --deletes trainworld/notes/T-5916-plan.md`.
- Budget row "Trip figures, sim": no WASM build, typecheck, game run or benchmarks. Load is untouched (`force = false`
  writers, `mend_one` sees only lines with a path), so the orchestrator's NYC figure diff should show no change.

## Estimate and builder
- Similar, launch to landing: t5684 113 min (+49/-171), t6022 115 (+102/-141), t5875 80 (+112/-122), t6021 83,
  t6017 70. This: about +150/-150 (80 of tests), one full suite, a rebase on T-6029: **about 100 minutes**, one landing,
  Gemini Neon. No safe split: `route_on_track_in` feeds commits and pricing alike. If place 5 moves a click test, hand back.
- After T-6029; not alongside T-5686 (`best_runs`), T-5877 (a new `choose_runs` caller in wasm/vias.rs) or T-6040.

edit time ok (one propose_cycle per shortlisted candidate that closes no cycle on existing track, guarded by edit_scans_real_nyc)
derived state: none
visible: rare different click placements where a place needs new crossovers (20 s each, auto-off offers included); a station delete that leaves a line unable to turn keeps no route instead of a rough one
gaps: batch station deletes (links.rs, onetrack.rs) still lay no turnbacks, as before; T-5687 deletes route_exact_hops and route_hops_t after this

## Neon's check, folded in
notes/T-5916-check.md (PASS WITH FIXES): its one fix is in place 4 (read "still no path" before `unsketch_laid`, and
the cycle input after the base op is sketched). The station-delete change in "What the player will see" is accepted by
the orchestrator. The 12-09 check's four findings no longer apply.

VERDICT: simplest
