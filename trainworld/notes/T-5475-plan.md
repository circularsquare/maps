I couldn't write the plan file because Write is disabled in this session, so the whole plan is below. Nothing was run and no files were changed.

# T-5475 plan: edit previews are dry runs of the edit (sim landing; the page half becomes its own task)

Read-only round (Opus, 2026-12-09), written against master 95c69edec. T-5484 (all stages), T-5501 (purpose.rs gone) and T-5417 have landed. Paths are under `trainworld/sim/src/track/` unless they start with `docs/` or `app/`.

## Context
- **R36** (docs/track-rules.md:138): a preview is a dry run of the real edit, so the preview and the edit always agree. Its Code column still says `(target: T-5475)`.
- **Today a preview copies its edit in three shapes:**
  - **A mode passed through the stop-click functions.**
    - `Commit::{Real, Dry}` (platforms.rs:36-41) goes through `commit_runs`, `commit_line` and `commit_line_in`.
    - `dry_run: bool` sits on `run_line_turnbacks_core` (crossovers.rs:1862) and `apply_offer_inner` (:2490).
    - Each has its own dry branch: `validate_line_turnbacks_dry`, `run_dry`, `validate_offer_dry`, `apply_crossover_offer_core`.
    - Those branches already differ from the click. The dry Removal returns Ok without checking anything (platforms.rs:539-541). The dry offer skips the waypoint check the real one makes (crossovers.rs:2549-2558).
  - **A plan that carries its own impact rows.**
    - `WayPlan = (Op, rows)` (oneway.rs:323-324).
    - `way_lines` runs a whole `trial_impact` pass (oneway.rs:688) on every way change and every Add a track (crossings.rs:194).
    - The real edit then throws those rows away and runs the same pass again.
  - **A copied loop.** `parts_removal_rows` (links.rs:628-642) copies the retry loop in `delete_parts` (links.rs:563-581). `station_track_rows` (oneway.rs:178-187) copies `delete_station_track` (oneway.rs:126-140).
- **World side:** three functions that apply, read and roll back: `trial_check`, `trial_impact`, `trial_impact_with` (world/history.rs:319-346).
- **What changed since the 12-06 notes:**
  - `removal_lines_for` is already gone; removals already dry-run the exact op.
  - purpose.rs is gone (T-5501).
  - `cycle_on_track` (crossovers.rs:1840-1855) now calls `trial_check`.
  - crossovers.rs no longer has any `route_cycle` call, so T-5486 no longer touches the same hunks as this task.

## 1. Simplest model and invariant
- **Model.** Each edit exists once, as the function the click calls. A preview calls that same function with the API in dry mode.
  - Dry mode is one field, `TrackApi::dry`. Only the commit points read it: `run`, `run_answered`, `run_off_history`, `run_priced`, `run_charged` and `step`.
  - In dry mode a commit applies its op as a trial: all the checks and the line-impact pass, but no services, no money and no history. It keeps the inverse and answers the way a real commit does.
  - At the end, `dry()` applies the inverses and puts back what the edit wrote outside its commits.
- **Invariant:** *a preview runs the edit's own function; only the commit points know it is a preview, and afterwards the game is exactly as it was.* Rows R36 and I4; the precedence rules are untouched.
- **Why the problem disappears.** With no mode parameter, there is no second branch left to drift from the click. Stop clicks, way changes and deletes each have one body.
- **Why nothing simpler works:**
  - **A real edit, then undo.** It rebuilds services (0.4-0.8 s for a long line on a shared network, T-1779), pays owed work and trains, moves `edit_at`, and clears the player's redo.
  - **Cloning the world for each hover.** Far too big on NYC.
  - **Pure planners that return ops.** A stop click commits, checks the line, takes the edit back and tries again (crossovers.rs:1899-1947). It can't become one op without a much larger rewrite.
- **On the edge: `dry()` keeps a hand-made list of fields to put back.**
  - The list: what edit functions write outside their commits (`crossover_offer`, `placed_turnbacks`, `removal_done`, `net.links`); what `refuse` and the commit write (`issues`, `impact`, `money_short`); and `net.line_broken`, which a mending trial leaves changed (`trial_impact_with` already restores it, history.rs:336-344).
  - **The risk:** a future edit that writes a new field after its commit would leak into previews.
  - **Two guards:**
    - A `debug_assert!` in `settle` and `pay_owed` fails any commit point that misses the dry check.
    - The new test compares the save bytes and those fields before and after every preview.
  - **Why not group the fields:** putting them in one struct that is swapped whole would remove the list. But it renames fields across a dozen wasm files for little gain now.

## 2. One landing, and the split
- **T-5475 (this plan) is the sim landing only.** About 85 minutes.
- **The page half becomes a new task** (filing text at the end).
  - It measures click-to-word on NYC for the six guess kinds in `app/src/game/editGuess.ts`.
  - It then deletes the guessers that the worker already answers within two frames.
  - It shares no file with this landing. Its gate is notes/T-5475-s2.md.
  - The measurement moves there from the old Stage 1 note, because it only decides what that landing deletes.
- **Station placement keeps its own `dry: bool` for now.**
  - Where: stations.rs:317-345 and :348-418, across.rs:313, bus.rs:370.
  - It is the same model done locally, but it needs the price (`station_cost` from `trial_light`), which the dry commit doesn't give.
  - Folding it into `TrackApi::dry` is a follow-up task.

## 3. Steps
1. **world/history.rs**
   - New `pub(crate) fn dry_apply(&mut self, op: Op, mend: bool) -> Result<(Op, Vec<LineImpact>), Vec<Issue>>`. It calls `apply_checked_inner(op, true, Some(mend))` and returns the inverse and the rows, with no rollback.
   - `trial_check` (:319-326) keeps its signature for its two probes, `cycle_on_track` and the station hover. Its body becomes `dry_apply(op, false)`, inspect, then `unsketch(inv)`.
   - Delete `trial_impact` (:328-332) and `trial_impact_with` (:334-346). Reword the `apply_checked_inner` doc comment (:1084-1085).
2. **wasm.rs:** add a field `dry: Option<edits::DryRun>` to `TrackApi` (:45-), initialised `dry: None` next to `crossover_offer: None` (:394).
3. **wasm/edits.rs**
   - **New types:** `pub(super) struct DryRun { mend: bool, undo: Vec<Op> }` and `pub(crate) struct DryOut<T> { value: T, issues: Vec<Issue>, rows: Vec<LineImpact>, offer: bool }`.
   - **`pub(crate) fn dry<T>(&mut self, mend: bool, f: impl FnOnce(&mut Self) -> T) -> DryOut<T>`:**
     1. `debug_assert!` that it isn't already in dry mode.
     2. Take `issues`, `impact`, `money_short`, `crossover_offer` and `removal_done`. Clone `placed_turnbacks`, `w.net.links` and `w.net.line_broken`.
     3. Set `self.dry` and run `f`.
     4. Read `issues`, the rows and `crossover_offer.is_some()` into the output **before** putting anything back.
     5. Unsketch the inverses in reverse order.
     6. Put back every field. Restore `line_broken` slot by slot, as history.rs:342-344 does, because a line may have been added.
   - **`fn dry_commit(&mut self, op: Op) -> u32`:**
     - It calls `self.w.dry_apply(op, mend)`.
     - On Ok: push the inverse, clear `issues`, set `impact` to the rows, set `money_short` to None, return 0.
     - On Err: clear `impact`, set `issues`, return their count (at least 1).
     - It never touches `last`, `touched`, `kept`, cash or the fleet.
   - **Guards.** Each is `if self.dry.is_some() { return self.dry_commit(op); }`, placed as follows:
     - In `run` (:43), first move the `fit_kind` match (:47-53) above `pay_owed`; it only reads track kinds, which owed services never change. The guard goes after it.
     - In `run_answered` (:74) and `run_priced` (:269), just after their `crossover_offer = None`, so a dry run's offer state follows the click's.
     - In `run_off_history` (:243) and `run_charged` (:285), as the first line. `run_free` and `run_unrecorded` go through these.
   - **`step`** (:1113): in dry mode it pops one inverse, unsketches it and returns 0, with `debug_assert!(!redo)`.
   - **New `pub(super) fn take_back(&mut self)`:** `step(false)`, then `self.w.clear_redo()` only when not in dry mode. This becomes the one owner of "take back the edit just made".
   - **Asserts:** `debug_assert!(self.dry.is_none(), "a commit point without the dry guard")` as the first line of `settle` (:325) and `pay_owed` (:99).
   - **Comments** must not start a sentence with "Dry", because the gate greps the whole word `Dry`. Write "a dry run".
4. **wasm/platforms.rs**
   - Delete `Commit` (:36-41) and the `mode` parameter of `commit_runs` (:508-520), `commit_line` (:523-525) and `commit_line_in` (:528-650). Keep only the Real branches:
     - :538-541: the dry Removal return goes.
     - :579-587: becomes `Ok(self.run(op))`.
     - :599-619: the Real branch, now through `with_detour_offer` (step 5).
     - :628-641: the Real branch.
   - **`can_platform_stop`** (:652-658) becomes a dry run of the click:
     - `let out = self.dry(false, |a| a.platform_stop(id, station, side as u32, place));`
     - The result is `Ok` when `out.value == 0 || out.offer`, else `reach_of` of the first issue (:363).
     - `refuse_reach` (:485-491) and `reach_of` undo each other, so `Tram` and `NoRoom` survive the round trip.
     - `mend` is false, as `trial_check` is today (T-5417: hover previews don't reroute every broken line).
   - **Drop the last argument** at platforms.rs:280, :298, :327; lines.rs:293, :316, :411, :483, :499, :526, :538, :569, :900, :913, :935, :1099, :1106; standin.rs:31; stopchip.rs:70.
5. **wasm/crossovers.rs**
   - **New `fn with_detour_offer(&mut self, id: u32, f: impl FnOnce(&mut Self) -> u32) -> u32`**, next to `run_line_turnbacks`:
     - It snapshots the line's hops only when not in dry mode, then runs `f`.
     - It calls `check_detour_offer` only when the code is 0 and not in dry mode.
     - Both helpers already return early for bus and ferry lines (detour.rs:67, :87), so the `is_rail` guard goes.
     - Callers: `run_line_turnbacks` (:1817-1825) and the Real branch in `commit_line_in` (platforms.rs:606-612).
     - detour.rs itself is not touched; it belongs to T-5486.
   - **Delete `validate_line_turnbacks_dry`** (:1857-1860).
   - **`run_line_turnbacks_core`** (:1862):
     - Drop `dry_run`, the `run_dry` closure (:1892-1898) and the dry branches. Lines :1914 and :1925 become `return commit(..)`; lines :1929-1933 go.
     - In the `commit` closure, `step(false); clear_redo()` (:1902-1903) becomes `this.take_back()`.
     - Its caller `run_line_turnbacks_kind` (:1832) drops the argument.
   - **`apply_crossover_offer`** (:2471-2476): take the offer (if there is none, return 1, as `_core` did), then call `apply_offer_inner(offer)`. Delete `validate_offer_dry` (:2478-2481) and `apply_crossover_offer_core` (:2483-2488).
   - **`apply_offer_inner`** (:2490): drop `dry_run` and its branch (:2528-2536). Lines :2543-2544 and :2555-2556 become `take_back()`.
   - **Reword the doc comment at :2421**, which names `Commit::Dry`.
   - **`cycle_on_track`** (:1843) keeps `trial_check`, unchanged.
6. **wasm/vias.rs:150-151:** becomes `take_back()`.
7. **wasm/oneway.rs (way changes)**
   - Delete `WayPlan` (:323-324). `oneway_plan` and `oneway_plan_on` (:533-568) return `Result<Op, Issue>`.
   - `way_lines` (:682-690) becomes `pub(super) fn way_op(&self, mut ops: Vec<Op>) -> Op`: append `way_conns` and batch, with no trial. Callers: oneway.rs:567 and crossings.rs:194 (`let op = self.way_op(ops);`).
   - `run_way_plan` (:507-517) takes `Result<Op, Issue>`.
   - Delete `release_way_plan` (:519-525). A dry run's fresh nodes come back through the inverse, and `run_way_plan` still releases a refused one.
   - `effect_rows` (:328) takes `&[LineImpact]`.
   - `track_way_effects` (:81-86) and `oneway_effects_many` (:288-293):
     - Run `let out = self.dry(true, |a| a.set_tracks_way(..))`, or `set_edges_oneway`.
     - Return `effect_rows(&out.rows)` when `out.value == 0`, otherwise empty, as now.
   - Reword the comments at crossings.rs:130 and rebuild.rs:436. rebuild.rs is at 1,992 lines, so comment-only there.
8. **wasm/links.rs and oneway.rs (removals)**
   - `removal_rows` (links.rs:644-689) becomes `fn removal_rows(&mut self, stations: &[u32], edit: impl FnOnce(&mut Self) -> u32) -> Option<Vec<RemovalRow>>`:
     1. Find the bus and ferry lines stopping at `stations`, using a sorted, de-duplicated copy. The old code searched `plan.stations`, which `plan_removal` sorts at :908-910; the argument may arrive unsorted.
     2. Run `self.dry(true, |a| { let r = edit(a); (r, others_broken(a)) })`.
     3. Return None when the code isn't 0; otherwise build the rows as now, from `out.rows`.
   - `removal_parts_lines` (:593-595) and `removal_report` (:604-617) pass either `|a| a.delete_parts(edges, parts, stations)` or `|a| a.delete_station_track(edges, slots, parts, at)` (the second with `&[]` for stations).
   - `station_track_removal_lines` (oneway.rs:157-160) does the same.
   - Delete `parts_removal_rows` (links.rs:626-642) and `station_track_rows` (oneway.rs:177-187).
9. **docs/track-rules.md, row R36** (:138):
   - Code column: `wasm/edits.rs` `dry` and `world/history.rs` `dry_apply`. Keep `wasm/route_search.rs` `turn_offers`, `close_offer` and `wasm/lines.rs` `loop_tiers`. Drop `(target: T-5475)`.
   - Test column: add `runs_tests.rs` `t5416_can_equals_click_and_dry_is_clean` and `t5475_previews_leave_the_game_as_it_was`.
10. **docs/track-and-service.md:**
    - Lines :360, :521, :543 and :1121 name `way_lines`. Change them to "the edit's own line pass (T-5417)".
    - While in :543, check "refused naming one left with no way" against addtrack_tests.rs:249, which says that since T-5417 that add succeeds and reports the line broken. Write whichever is true.
11. **Tests:** see section 9.

## 4. Readers, from grep, with the owner after

**Dry mode (`TrackApi::dry`).** Owner: `TrackApi::dry()`, its only writer.
- Read at:
  - edits.rs:43 `run`, :74 `run_answered`, :243 `run_off_history`, :269 `run_priced`, :285 `run_charged`, :1113 `step`;
  - the new `take_back` and `with_detour_offer`.
- Asserted absent in edits.rs:99 `pay_owed` and :325 `settle`.

**World edit paths that skip the commit points.** None of them is in a previewed edit, so none gets a guard. See section 12.
- lines.rs:77: `set_stops` pins, written with a raw `self.w.apply`.
- links.rs:225-227: a sketch inside construction planning.
- rebuild.rs:1994: `apply_priced`.

**`trial_impact` / `trial_impact_with`** (deleted). Owner after: `dry_apply`.
- oneway.rs:688: goes with `way_lines`.
- links.rs:658: `removal_rows`, which becomes a `dry` call.
- history.rs:331: internal.
- impact_tests.rs:421 and :465.

**`trial_check`** (kept, now built on `dry_apply`). Owner: history.rs.
- crossovers.rs:1843 `cycle_on_track`: stays.
- crossovers.rs:1893 `run_dry`: goes.
- crossovers.rs:2529, the dry offer: goes.
- stations.rs:326 `attempt_with`: stays.
- Comments that stay true: stations.rs:44, across.rs:110, net/spread.rs:883.

**`Commit`** (deleted).
- platforms.rs:38, :280, :298, :327, :515, :523, :528, :539, :580-581, :601, :606, :632-633, :655.
- lines.rs:293, :316, :411, :483, :499, :526, :538, :569, :900, :913, :935, :1099, :1106.
- standin.rs:31; stopchip.rs:70.

**`can_platform_stop`** (kept, now a dry run of `platform_stop`). Owner: platforms.rs.
- platforms.rs:198 (`platform_reach`); runs_tests.rs:117; a comment at exact_tests.rs:1943.
- App: clockQueries.ts:26 (`platformReach`); stopMarkers.ts:279 and :538.

**`WayPlan`, `oneway_plan`, `effect_rows`.** Owner: oneway.rs.
- oneway.rs:64, :76, :83, :85, :290, :292, :328, :507, :520, :533, :540.
- trackflip_tests.rs:101.
- App: clockQueries.ts:41 (`oneWays`) and :43 (`trackWays`).

**`way_lines`** (becomes `way_op`).
- Code: crossings.rs:194; oneway.rs:567.
- Comments: crossings.rs:130; rebuild.rs:436; addtrack_tests.rs:715; trackflip_tests.rs:869.
- Docs: track-and-service.md:360, :521, :543, :1121.

**Removal previews.** Owner: `removal_rows`, running the real delete.
- `parts_removal_rows`: links.rs:594 and :606.
- `station_track_rows`: links.rs:603 (comment) and :608; oneway.rs:159.
- `removal_report`: app clockQueries.ts:71.
- `removal_lines`, `removal_parts_lines`, `track_removal_lines` and `station_track_removal_lines` are called only from tests: edit_fuzz.rs, invariants_tests, and the addtrack, anchor, crossover, exact, oneleg, oneway, t5466, stroke, trackflip, turns, vias and impact tests.

**`step(false)` followed by `clear_redo`** (becomes `take_back`). Owner: edits.rs.
- crossovers.rs:1902-1903, :2543-2544, :2555-2556; vias.rs:150-151.

**Fields `dry()` puts back, and where the previewed paths write them:**
- `crossover_offer`: edits.rs:44, :75, :270, :379, :1114; platforms.rs:634; crossovers.rs:2416, :2484, :2699; detour.rs:120 (not reached in dry mode); vias.rs:153.
- `placed_turnbacks`: crossovers.rs:1937, :2560; vias.rs:152.
- `removal_done`: links.rs:558, :573; oneway.rs:127, :132.
- `w.net.links`: links.rs:571.
- `w.net.line_broken`: changed by the mending trial; history.rs:336-344 is today's restore.
- `issues`, `impact`, `money_short`: written by `refuse` (edits.rs:363-368), `done`, `settle` and the new `dry_commit`.
- **Not put back, on purpose:**
  - `last`, `touched`, `kept` and `service_moved`: only `done` and `note_dirty` write them, and a dry commit calls neither.
  - `kept.extras`: set by `note_extras` in `delete_parts` (links.rs:572). It only costs one extra recompute of passage money.

## 5. Deletes
Replace the first `## Deletes` block of notes/T-5475.md (the gate file) with:
```
## Deletes
symbols: Dry, validate_line_turnbacks_dry, validate_offer_dry, apply_crossover_offer_core, run_dry, trial_impact, trial_impact_with, removal_lines_for, way_lines, WayPlan, release_way_plan, parts_removal_rows, station_track_rows
net lines: <= -40
```
- **Off the old list:**
  - `can_platform_stop`: now a three-line dry run, and tests call it.
  - `trial_check`: two probes keep it, now built on `dry_apply`.
  - `run_way_plan`: stays, taking an `Op`.
- **Added to the list:** `parts_removal_rows` and `station_track_rows`.
- **Never listed:** `Commit` (it also appears in checks/agent-tree.mjs, checks/t5149-locks-settle.mjs and pipeline/run_commit.py) and `dry_run` (tools/*.py). Both still go from sim/.
- **`removal_lines_for`** is already gone from the code. Its last mentions are an assert message at impact_tests.rs:294 and a comment at :489; reword both.
- **Net about -50 lines.**
  - By file: platforms.rs -27, crossovers.rs -37, history.rs -14, oneway.rs -26, links.rs -12, edits.rs and wasm.rs +60.
  - The old target of -100 counted `removal_lines_for` (59 lines) and purpose.rs, both already deleted by other tasks.
- **crossovers.rs** is at 2,842 lines, over the 2,000 cap. It shrinks by about 37, so the cap check passes.

## 6. What the player will see
Nothing new. Platform markers in Edit stops, the list of lines in the delete warning, and the one-way and track-way warnings show the same as before. The difference is that they now come from running the click's own edit as a trial.

Setting a track's way, making track one way and Add a track no longer work out the affected lines twice, so those clicks get a little faster. This isn't measured.

A refused Add a track may now name every reason the edit has instead of only the first. With auto crossovers off, a platform reachable only through offered crossovers shows as reachable exactly when clicking it opens the offer. That is the rule test t5416 already checks; today's preview also tried laying the crossovers, which comes out the same in practice.

No new player text, and no changelog item.

## 7. Edit time
**Ok.**
- **Previews do the same work as today:** one trial of the same op, with the same `mend` setting.
  - Extra per preview: copies of `line_broken` (one bool per line), `links` and `placed_turnbacks` (a few dozen entries at most).
  - `platform_reach` makes one dry run per platform row at a station, as now.
  - The after-edit detour search (two `route_cycle` calls plus `lay_input`) is skipped in dry mode, as the old dry branch skipped it.
- **Real edits get cheaper:** `set_tracks_way`, `set_edges_oneway`, `add_track` and `preview_add_track` each lose one whole affected-line pass (the `trial_impact` inside `way_lines`).
- No whole-world scan inside a loop over stops, pairs or lines; no cache skipped; no whole-save work per edit or preview.

## 8. Derived state
**None stored.** The stack of inverses lives inside one `dry()` call. The only thing kept in step is the restore list in `dry()` (section 1, "On the edge"). It lives in that one function, with the two guards named there.

## 9. Done command, tests, fixture
- **Commands** (Neon is allowed to run all of them):
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`. No `--full`, because no route or capacity moves.
  - `node trainworld/checks/gates.mjs --change delete --deletes trainworld/notes/T-5475.md`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then one short `node trainworld/checks/play.mjs` run on NYC, about 5 minutes:
    - Edit stops on a line, hover a station: the markers look as before.
    - Delete tool over a piece a line uses: the warning lists its lines.
  - No app typecheck: no TypeScript changes and no WASM signature changes.
  - No NYC figure diff: no trip numbers move.
- **Tests to change:**
  - turns_tests.rs:252-267, `t5415_same_choice_every_entry`:
    - Call `a.dry(false, |a| a.run_line_turnbacks_kind(0, d, vec![], false, EditKind::Add))`.
    - Assert `.value == 0` and that the crossover places are unchanged.
    - Reword the doc comment at :253.
  - world/impact_tests.rs, tests 13 and 14 (:408-479):
    - `trial_impact(op)` becomes `dry_apply(op, true)`, then `unsketch(inv)`.
    - Reword :408, :427, :471, :489 and the message at :294.
  - trackflip_tests.rs:101: read the rows from `a.dry(true, |a| a.set_tracks_way(..)).rows`. Reword the comment at :869.
  - addtrack_tests.rs:715: reword the comment.
- **New test `t5475_previews_leave_the_game_as_it_was`** in runs_tests.rs:
  - **Fixture:** copy `corridor` (runs_tests.rs:14, which uses `scenes::straight`) and the line setup of `t5416_can_equals_click_and_dry_is_clean` (:94-111). Run it for 1 track and for 2 tracks. Pick pieces with `test_util::edge_at` (wasm/tests/util.rs:56). Read the offer with `has_offer` (:10).
  - **Setup:** make one real edit and `undo()` it, so the redo stack isn't empty.
  - **Snapshot:** `save()` bytes, `can_undo()`, `can_redo()`, `issue_text()`, `has_offer`, `removal_done()`.
  - **Then run, checking the snapshot after each:**
    - `platform_reach` at every station;
    - `removal_report` for a piece between two stations, once for the whole piece and once by slot;
    - `track_way_effects` (2 tracks);
    - `oneway_effects_many` (1 track).
  - **Finally:** `redo() == 0`. This catches the redo-wiping hazard found in the 12-06 refresh.
- **Kept as they are, and must still pass:**
  - runs_tests.rs:94 (reach matches the click, and issues and the offer are untouched);
  - impact_tests.rs:615 `t5496_removal_report_parity`;
  - exact_tests.rs:2029-2071; station_tests.rs:16-20; platform_tests.rs:12-16;
  - the turns, detour, stubturn and wrongway tests.
- If a shape doesn't come out in 2 runs, stop and report the shape needed.
- **Budget:** the "Trip figures, sim" row without `--full`, plus the one game run above. No benchmark runs.

## 10. Estimate and builder
- **Similar finished runs** (launch to landing, from launches.jsonl and landings.jsonl):
  - T-5680: 38 min (delete, +152/-200)
  - T-5677: 77 min (refactor, +124/-143)
  - T-5655: 134 min (+73/-8, a subtle edit-path fix)
  - T-5501: 185 min wall clock (delete, +113/-537, including its review)
- **This task:** about +150/-200 lines of production code over 13 files, plus about +60/-30 in tests. Half is mechanical (the `Commit` argument and the deletions). The dry wrapper and its restore list are the parts that need care.
- **About 85 minutes (70-110)**, as one landing. That is under the 150-minute line.
- **Safe stop if the run fills up:** land steps 1-6 with their tests: the dry wrapper and the stop-click path, about -60 net lines on their own. File steps 7-8 (the way and removal previews) as the rest; they need nothing new.
- **Builder:** Gemini Neon (track work), with an Opus review before landing.

## 11. Production files and order
- **Code:** world/history.rs, wasm.rs, wasm/edits.rs, wasm/platforms.rs, wasm/crossovers.rs, wasm/vias.rs, wasm/oneway.rs, wasm/links.rs, wasm/crossings.rs, wasm/lines.rs, wasm/standin.rs, wasm/stopchip.rs, wasm/rebuild.rs (comment only).
- **Tests:** runs_tests.rs, wasm/turns_tests.rs, world/impact_tests.rs, wasm/trackflip_tests.rs, wasm/addtrack_tests.rs.
- **Docs and notes:** docs/track-rules.md (R36), docs/track-and-service.md (:360, :521, :543, :1121), notes/T-5475.md (the Deletes block).
- **Order against other open work:**
  - **T-5532** is in review in `.tw-trees/t5532`. It also edits wasm/links.rs (:1288-1314, against this task's :556-690), another paragraph of docs/track-and-service.md, and track-rules.md (R32). Launch T-5475 after T-5532 lands, from that master.
  - **T-5481 L1a** also edits wasm/edits.rs (:830, against this task's :43-300 and :1113) and wasm/links.rs (:353). No hunk is shared, so the two can run side by side; whichever lands second rebases with agent-tree.mjs. T-5914 (L1b) shares no file.
  - **T-5486** no longer shares a hunk. Its `route_cycle` calls are now in platforms.rs:985 and :1008, detour.rs, turns.rs and vias.rs:250-255. This task leaves detour.rs alone, because the detour skip sits in the callers. The old rule that T-5486 lands first no longer applies.
  - **t5348** (compile, cycle, validate, shunt, stubturn; R27) shares no file.

## 12. Found on the way (not in this landing; check before filing)
1. **`set_stops` writes its pins with a raw `self.w.apply`** (lines.rs:77).
   - That makes a second undo step outside `run`, so one undo after editing an exact line's stops may take back only the pins.
   - The API also never records what that write touched.
   - It would escape a dry run if `set_stops` were ever previewed.
2. **`take_back` in real mode with `join` on** goes through `step(false)`, which takes back the whole joined player action, not just the one op just made. Check whether a stop click ever runs with `join` set.
3. **The money check:** a stop click can still be refused for cash (`Money:`) while its marker shows it as reachable. This is the same as today; previews have never priced edits.
4. **oneway.rs:55 and :106 still say these edits are refused with `OneWayNoWay`.** addtrack_tests.rs:249 says T-5417 made one such case report the line broken instead, but tracksel_tests.rs:78 still sees `OneWayNoWay`. Find out which is true and fix the comments.

## Task text
**T-5475 (rewrite):**
- Title: Make edit previews dry runs of the edit (sim)
- Context: notes/T-5475-plan.md. One `TrackApi::dry` mode read at the commit points; stop-click, way and delete previews call their real edit. Deletes `Commit`, the dry arms, `WayPlan` and two `trial_*` variants; about -50 lines. Neon, about 85 min, after T-5532 lands.
- Goal: Every stop-click, way-change and delete preview runs the click's own edit as a trial, so the two can't disagree

**New task (the page half), `{after:T-5475}`:**
- Line: track-simplify. Priority: P1, as its parent.
- Title: Drop the page's edit guesses the worker answers in time
- Context: Stage 2 of T-5475 (gate notes/T-5475-s2.md). First measure click-to-word on NYC for each guess kind in editGuess.ts (`lineGuess`, `stationGuess`, `pieceGuess`, `linkGuess`, `groupGuess`, `busGuess`); a kind answered within two frames goes.
- Goal: The page shows an edit from the worker's answer, keeping only the guesses it needs for speed

**Follow-up (file if the orchestrator agrees):**
- Title: Station placement previews use the same dry run
- Context: stations.rs, across.rs and bus.rs pass a `dry: bool` through station_at, station_ops, place_planned, free_station and road_station. Fold it into `TrackApi::dry` once a dry commit can give the price (`station_cost`). After T-5475.
- Goal: One preview mode for every edit

VERDICT: simplest
edit time ok
derived state: none stored (the restore list in `dry()` is on the edge: kept by hand, guarded by a debug assert at the commit points and the new test)
visible: nothing new; way changes and Add a track a little faster; a refused Add a track may name every reason
gaps: station placement keeps its own `dry: bool` (follow-up above); previews leave out the money check, as today; the page half is its own task
