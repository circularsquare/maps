# T-6804 plan: undo is as quick as on live

**Call made mid-build, 12-17 08:59 (orchestrator, to t6804):** Step 1's split is in: trainworld/notes/T-6804-split.md on master (read it from the main tree path C:/Users/anita/projects/maps/trainworld/notes/T-6804-split.md). Undo built master 395 vs live 227 ms; the gap is in the worker before the page: buffers +62, queued +38, state +36, apply +27 ms; master's n.* laps show lines.slots 47.5 and lines.loop 21.5. Build Fix A as briefed; in your report say which of those legs Fix A should shrink and name the rest as left (the plan's state/buffers branch).

**Call made mid-build, 12-17 09:21 (orchestrator, to t6804):** Diagnosis (report r-c3bdcf3e): Fix A is right and changes nothing else; the failure is a master bug: on a matched restore, services_settle still re-places the direct lines (place_departures) and put_phases only restores lines in rates_moved, so another line's phase moves on undo. That gets its own task (T-6816). Keep Fix A as is. Change your new test to keep the Scan::TotalCost == 0 and non-phase state assertions and drop the phase equality (say so in your report). Then run the full Rust suite (agent_cargo.py test --full); ask before changing any other test's expected result. Report Code written.

Written 12-17 against master 53d57e1d3, read only (nothing run). Live is bench/v0.4.7.4 (882d5358c, base 0.4.7.1 of 11-26 plus
the 0.4.7.x app fixes). Paths are under `trainworld/` unless they start with `sim/` or `app/` (then under `trainworld/`).

## What reading found, and what it did not

The bench's undo (`tools/edit_bench.mjs`, "undo after stop click") presses Ctrl+Z after a quiet stop click on the long line in
Edit stops; "built" is the first frame after the first `r.setNetwork` that follows the undo's word. Master 300/278 ms, live
195/188 (samples 276-336 against 172-197, so the gap is real, about 90-100 ms). "Shows" is even: the undo is drawn ahead at
its click on both (game/pending.ts `undoGuess`), so nothing before the post waits (world.ts `afterStopEdits`/`afterClicks`).

The path from post to "built" is the same shape on both: worker `handleEdit` (clock.worker.ts) -> `apply` -> wasm
`TrackApi::step` (wasm/edits.rs) -> `pay_owed`, `TrackWorld::step_paid` -> `step` -> `restore` -> `commit_recorded`
-> `commit_with` (world/history.rs) -> `services_after`; then word, `mapPatch` (misses: the stops changed), `later` ->
`followSteps` (clockFollowUp.ts): boarding `editSteps`, then `stateSteps` (clockMain.ts) in pieces, trips; the page holds the
state for its trips (clockClient.ts `applyState`) and `onState` calls `renderer.setNetwork` (main.ts).

Compared step by step, live against master:
- `TrackApi::step`, `step_paid`, `step`, `restore`, `found`: the same logic. Master adds `note_run_undo` (only for a run's
  later click, `Rates.unknown`) and the T-3528 `keep` split; neither runs here. The stop click itself is now answered first
  (master `commit_line_in` -> `run_line_turnbacks_core` -> `run_answered` -> `commit_local`, live went the whole way), but
  `owed_worked` writes the click's undo entry with known rates once its train work runs, so the undo still puts rates back
  (`found`) and does not settle afresh.
- `services_begin/_settle/_time` against live's `services_after`: the same steps. `retime` now runs `gap_and_time` and
  T-3931's `own_ends` rounds (not in live), but T-6454 measured NYC `tw.retime` at 0.3 ms native (no shared hops on NYC).
- **`commit_with` prices the whole network twice** (`Network::total_and_built_cost`, before and after) and master's tally
  is heavier than live's: per built piece `built_edge_cost` (`planned_cost`), per built station `station_price` and
  `station_price_built` (`spread_split`), passages twice, bus parts and halls. T-6454 measured NYC's `tw.reads` 7.0 ms and
  `tw.costs_after` 6.9 ms native (two thirds of a 21 ms line edit). **An undo, redo or rollback reads none of it**:
  `step_paid` sets the charge to 0 ("never the track"), `trial_with` and `commit_edit`'s refusal keep only `is_ok()`. Master
  already follows this rule for `commit_local` ("no cost sums: it charges nothing"); `restore` does not.
- Worker: word (`clockWord.ts`), patch (`clockPatch.ts`, `clockPatchLines.ts`), `tidyLineFares`, `masksFor` (nothing for an
  undo), `rowsFirst` (not an undo on either): nothing undo-specific got heavier.
- Page: nothing undo-specific got heavier (`aheadShow.ts` is simpler). The state take carries rows and network together; the
  rows take is slower on master in general (T-6805, panel rows +35-109%), which an undo pays once.

So the one step master made slower that the undo pays for nothing is the two whole-network price tallies in `restore`.
By T-6454's native figures that is about 14 ms native, likely 20-35 ms in WASM: a third of the gap at most. **Reading did
not find a single step that explains all 90-100 ms.** The rest is in a leg reading cannot size: the worker queue (work the
stop click's owed settle left, its demand snapshot's results), the state build, or the page's rows take (T-6805).

## Simplest model and invariant
- **Invariant: a step that puts back what an edit took prices nothing.** `restore` is the only way an undo, redo or rollback
  applies, and its result's prices are read by no one, so `restore` skips both tallies and the cost reads around them
  (`held_spreads`, `move_plan_before`, `flat_crossings_of`, `held_refund`, `move_plan_adjust`), returning zero prices and
  charge, as `commit_local` does.
- One owner: `commit_with` takes the choice from its caller (the restore path asks for no prices), not a second flag beside
  `checked`. Unchecked already means "a restore" everywhere `commit_recorded` is called with `back` set; the builder uses
  `back.is_some()` (or a `Pricing` enum replacing `bill`), not a new boolean that must agree with it.
- Nothing simpler: the tallies cannot be made incremental here without a stored running total kept through every edit (a
  derived figure to repair). Not pricing what nobody reads stores nothing.
- Track rules: 0 rows added, 0 removed. Undo and save rows awaiting her OK (T-6768) are not touched: what an undo puts back
  is unchanged, only an unread price is no longer worked out.

## The landing (one, two parts in one builder run)
1. **Split first (no code).** Builder runs `edit_bench --only undo --steps --runs 3` on dist `m-<master sha>` and
   `dist/v0474-bench` under `tools/ops/bench_hold.ps1 -Cores 4`, and pastes per sample: post, word, rowsIn, netIn, netTake,
   built, and the answer's `work` (queued, behind:*, forced:*, apply, patch, state, buffers, n.*, board). The leg with the
   largest master-minus-live median names where the rest of the gap is.
2. **Fix A (above).** Then one `edit_bench --only undo --steps` on the new build beside master's in the same hold.
   Stop rule: undo built within 20% of live's figure from step 1's run; if not, the task stays open (`finish --left`) with
   its Goal rewritten to the leg step 1 named:
   - `queued`/`behind:` grew: the undo waits behind the stop click's leftover work (demand results, boarding) -> new plan.
   - `state`/`buffers`/`n.*` grew: a network build regression shared by all full states -> new plan.
   - netTake -> built grew (page): same cause as T-6805's rows; fold into T-6805, not here.

## Places that change
- `sim/src/track/world/history.rs`: `commit_recorded` (passes "no prices" when `back` is set), `commit_with` (skips the two
  tallies and the cost reads when asked; zero `EditResult` prices), `restore` (unchanged signature).
- No app/ change. No WASM interface change.

## Readers of what moves (the restore's `EditResult` prices)
Found by grep for `.cost_before|.cost_after|.built_before|.built_after|.rise` and `restore(` in sim/src (tests excluded):
- `sim/src/track/world/history.rs:154` `commit_edit` refusal: `let _ = self.restore(inv)` (discarded)
- `sim/src/track/world/history.rs:165-177` `step_paid`: `r.charge = 0.0` (prices unread)
- `sim/src/track/world/history.rs:202, :216` `step`: `merge_results(&mut all, r)` into the step's result
- `sim/src/track/world/history.rs:385` `trial_with_bill`: `self.restore(inv).is_ok()` (discarded)
- `sim/src/track/world/ops.rs:109-111` `merge_results`: copies `cost_after`, `built_after`, adds `charge`
- `sim/src/track/wasm/snapshot.rs:16` `last_charge`: reads `charge` (0 after `step_paid`)
- `sim/src/track/wasm/crossings.rs:52, :479`, `wasm/edits.rs:757, :1090, :1106`, `wasm/stations.rs:395`,
  `net/costs.rs:90`: trials and previews (`trial`, `trial_light`, `trial_check`), never a restore's result
- `sim/src/track/world/history.rs:23` `replacement_charge` reads `rise`: only on `commit_edit`'s forward commit
One owner: `commit_with`. After a restore, `step`'s `all` may hold zero prices where a `make_again` commit merged after it;
`step_paid` zeroes the charge either way and no reader reads the rest.

## Deletes
- Nothing deleted. (If the builder replaces `bill: Option<&mut ConstructionBill>` with a `Pricing` enum of None, Whole and
  Bill, the `Option` goes.)

## What the player will see
Undo shows up sooner on big saves (by about 20-35 ms on New York if WASM matches the native figures; the bench says how
much). A Construct quote that rolls back (`trial_with`) and a refused paid edit also skip one whole-network pricing. No
figure, price, refusal or undo result changes. Changelog: one item only if the bench shows the undo within 20% of live
("Undo shows up faster on big games", area per `tools/changelog.py`); none otherwise.

## Not asked for
- Ask Anita: none.
- Idea: `commit_with`'s "before" tally could be skipped for every edit priced by `bill` or a fixed price too
  (`EditPrice::Fixed`, `FreeAll`: the charge is the closure's, not the rise). That touches paid edits' charge path, so it is
  its own task if wanted, not this one.

## Edit time
Removes two whole-network scans from every undo, redo and rollback; adds no scan, skips no cache, adds no per-edit save work.

## Derived state
None.

## Production files
- `trainworld/sim/src/track/world/history.rs#commit_recorded#commit_with#restore`
- `trainworld/sim/src/track/world_tests.rs#*` only if a test is added (see below)

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (sim change; nothing moves routes or capacity, so not `--full`).
- One test, only if a cheap one fits (her 11-28): an undo of a line edit and a rollback in `trial_with` leave the same
  network, rates and undo stack as before the change. Copy the fixture of an existing undo test in
  `sim/src/track/world_tests.rs` (a line on built track, its stops edited, `undo`). Pin with the scan counter
  `crate::track::scans::Scan::TotalCost`: zero `TotalCost` scans inside `restore` (the scan note is already in
  `Network::tally`).
- `node trainworld/checks/gates.mjs --change fix`.
- Bench (orchestrator's builder, Sonnet, `builder.py new`): step 1's split and step 2's after run, as above.

## Goals
No refusal, rollback or "edit is undone" is added. Serves P2 (edit speed). No goal is made less true.

## Estimate and builder
- Split run: Sonnet builder, about 15 min (two `edit_bench --only undo` runs of 3, about 5 min each, plus reading).
- Fix A: Gemini Neon, about 30-40 min (one function pair in history.rs, cargo tests, one optional test), from small sim
  perf landings in notes/landings.jsonl. After-run: Sonnet builder, about 10 min.

## Sibling tasks
T-6807 (group panel end-stop drop, a whole-path line edit) pays the same two tallies in `commit_with`, but as a forward
edit whose charge is read, and 3.3x is far more than two tallies; T-6806 (station built) goes through `commit_local`, which
already skips them. No shared cause found.

VERDICT: simplest for the part it fixes; it does not close the gap alone by the native figures. Run step 1's split first:
if it puts most of the gap outside the worker's apply, Fix A still lands (it is free) but the task stays open for that leg.
