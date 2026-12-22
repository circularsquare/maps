# T-6567 plan: Construct, New line and Delete line use the change set (landing 12 of 12)

**Call made mid-build, 12-20 09:50 (orchestrator, to t6567):** the Opus review's PLAN CHANGE is accepted: take_back_local returns None for a click whose inverse sets a line's service, so undoing such a click goes the whole way. Correct before fast; undo speed for these stays with T-6804. Fix the review's other finding as written.

**Call made mid-build, 12-20 09:39 (orchestrator, to t6567):** Opus review: artifacts/trainworld/claude-reviews/t6567-review.md, FIX 2. Finding 1's PLAN CHANGE is accepted (see the call at the top of notes/T-6567-plan.md): take_back_local returns None when the click's inverse sets a line's service. Fix both findings, then run agent_cargo.py test --full and node trainworld/checks/held-saves.mjs (you changed save loading), gates --change feature, and report Fate: done. Ask before you change a test's expected result, loosen a check or change a rule.

**Call made mid-build, 12-20 10:28 (orchestrator, answering t6567's question 1):** Orchestrator 10: (C), as a name only. T-6565 has landed, so v6565 is no longer editing track-rules.md. Add t6567_line_delete_and_new_are_answered to the code/tests column of the row it checks (R102 if that is the one), with no change to any rule's wording; the landing's rebase handles the rest. Keep the test where the plan puts it, then carry on and report. Question: "gates.mjs refuses new test t6567_line_delete_and_new_are_answered in wasm/tests/answer_tests.rs because no docs/track-rules.md row names it. R102 already has 5 tests, v6565 is editing docs/track-rules.md, and the plan names wasm/tests/answer_tests.rs#t6567_line_delete_and_new_are_answered with 0 track rule rows touched. Options: (A) keep the test in answer_tests.rs and report Fate: done so orchestrator overrides the gate or adds it after v6565, (B) move the test to an exempt service test file, or (C) edit docs/track-rules.md. I would pick A to match the plan and avoid conflicting with v6565."

**Call made mid-build, 12-20 10:31 (orchestrator, answering t6567's question 2):** Orchestrator 10: (A), as a mid-build call: in-place stop edits that change a line's settings stay answered at the click, as the plan says. But no swap-and-restore of net.line_tph: give before_edit the rates it should judge by (Owed.pre) as an argument, so it never reads the network's already-edited rates. Old rates have one owner then, the owed record. If that touches more than before_edit and its callers, keep your current form and say why in the report. Run the full suite again after. Question: "Close check flagged before_edit_owed (temporarily restoring Owed.pre rates around svc.before_edit in pay_owed_step) as not in the plan. Why it was needed: dropping sets_rates from commit_local makes in-place line service edits (like set_line_with_trains in a_stop_added_at_an_end_moves_no_train or train-to-tram stop edits) overwrite net.line_tph before pay_owed_step calls svc.before_edit, causing before_edit to read post-edit rates and drop in-flight trains (a_stop_added_at_an_end_moves_no_train fails 1 vs 2 trains without it). Options: (A) accept before_edit_owed as a mid-build fix (keeps plan"

**Call made mid-build, 12-20 10:37 (orchestrator, to t6567):** Orchestrator 10: landing stopped on a rebase conflict in trainworld/sim/src/track/wasm/tests/answer_tests.rs (the rebase is in progress in your tree; master gained T-5802 and others). Resolve it keeping both sides' tests, then node trainworld/checks/agent-tree.mjs continue t6567 (git add is refused). Then agent_cargo.py test --full, held-saves.mjs, gates.mjs --change feature, and report Fate: done. A failing test: fix your own code; ask (question.py) before changing an expected result, loosening a check or changing a rule.

**Call made mid-build, 12-20 22:42 (orchestrator, to t7238):** t7286 (deletes the old left and right side joins) also changes struct Network in sim/src/track/net.rs and new() in net/store.rs, and it lands first. Keep your changes there as small as they are and carry on; you rebase onto it after you report. If you are adding stored state to Network, say in your report what keeps it in step with edits and why working it out isn't simpler.

**Call made mid-build, 12-20 22:42 (orchestrator, to t7238):** Design call: no new stored state on Network. Take out ground_edges, line_names, group_maxima and changed_badges. Each would have to be kept right through every edit, undo, redo and load, and what they save is small. One pass over the lines that reads one small field (a name, a badge) is fine, about a microsecond per hundred lines; what must go is building whole tables per edit, such as edges_info() for every piece, or one worker call per line. So: next_line_name and the copy name are one pass in Rust; the ground wait asks Rust for blueprint pieces only, found by one pass over pieces testing their blueprint flag; tidyLineFares gets the changed or deleted line ids from the edit's own answer if it already has them, otherwise one pass. copy_line as one answered edit stays as planned. If a pass turns out slow on the Asia save, report the number instead of adding a cache.

**Call made mid-build, 12-20 23:11 (orchestrator, to t7238):** Heads-up, no change to your work now: t7289 (the old map frames deleted) also changes the imports in app/src/workers/clockGround.ts and lands before you. When it has landed you will be asked to rebase: keep both sides' import changes. Carry on and report as planned.

**Call made mid-build, 12-20 23:25 (orchestrator, to t7238):** Two things. (1) The refusal was not your sandbox: another job was deleting the core list's lock file at that moment (T-7321 fixes the message). Run the same agent_cargo.py command again; if it ever stops with that message, repeat it up to three times before asking. (2) Review findings: C:\Users\anita\projects\maps\artifacts\trainworld\review\t7238-neon-review.md. Check each against the code first. Construct must wait for all the ground its price or build reads: a rebuild's already built pieces, a station constructed alone (its water mask), and pieces a move plan pulls in. Take that list from one place, the same selection the construct or rebuild itself will act on, not a second rule for what counts. For any case where master did not wait either, say so and still include it if the same selection covers it. Add a focused test for the rebuild and station-alone cases. Take the minor points too: the dev log, line_badges' sorted input, the test-only terrain_blocks_under form, and copyLine's leftover buys. t7289 and t7286 land before you; both share files with yours (clockGround.ts imports; net.rs, net/store.rs), so expect a rebase at landing. Then run the closing steps and report.

**Call made mid-build, 12-21 01:07 (orchestrator, to t7238):** T-7286 has landed (the Left/Right join model is gone, net.rs and net/store.rs changed; T-7289 removed the old map frames your clockGround.ts imports, and T-7307 touched edit_fuzz.rs). Rebase your tree onto master, settle the conflicts keeping both changes, build the WASM, run your closing steps and report. The NYC edit benchmark is run after your report on the rebased tree; don't wait for it. If the rebase shows that part of your change no longer holds, stop and say which.

Written 12-20 against master 8d6678300 by p6567 (Opus, read-only). Paths are under `trainworld/sim/src/track/` unless they
start with `app/` or `docs/`. Design: notes/edit-independent-of-save-size-2026-12-14.md sections 2, 4 and 5; guard:
notes/edit-speed-guard-plan.md; landings 5 and 10-11 as planned: notes/T-6560-plan.md, T-6565-plan.md, T-6566-plan.md. Nothing run.

**Differs from the task as filed (her 12-19 rule). Read this first.**
**Plan check** (Neon, notes/T-6567-check.md, PASS WITH FIXES): both gaps and the overclaim are folded in. `settle_kept`
is unsorted after loading a 4- or 5-slot save, so 12a sorts it at load. Copy line is dropped from 12a: the worker's
copy is three edits (`copy_line`, then `set_line_badge` and `set_line_row_headways`, clockEdits.ts copyLine case), and the
next two pay the owed work at once. So it moves to 12d, which makes the copy one edit.

- **Too big for one run: four landings plus the guard.** T-6567 becomes 12a (Delete line answered, below).
  12b to 12d are new tasks (titles at the end).
- **Construct and New line wait for her answer on money (12b).** Answering them at the click means the trains they need
  are bought after the answer, once worked out. Today both are refused if construction plus trains is more than the cash
  (docs/track-and-service.md "Trains"). Her 11-25 rule ("thats fine to make money go negative") covers edits that
  build nothing; Construct builds. There is no version that answers first and keeps today's refusal: the train cost is
  the train work itself. So 12b is planned below but not launched until she says yes ("Not asked for" 1).
- **"The guard lists nothing growing with the save" cannot be checked yet.** The guard is T-6558 (landing 3), still
  open: master has no checks/reach-known.json. The last step is T-6558 landing, then its list read.
- **What still grows with the save on these three edits, after landings 1-11,** is mostly not theirs: the owed train
  work every built edit runs after its answer reads every line (`Service::before_edit` and `note_changes`,
  `line_rates_all` twice, `ahead`, `demand_view`, the two walks over every capacity resource, `cars_needed`). That is 12c.
- No goal gets less true (see Goals).

## Simplest model and invariant
**Every edit is answered from what it touches; the train work it owes follows and reads what the edit changed.** Landings
4-5 made that true for blueprint clicks, stations and deletes (`commit_local`). These three still take the whole path
(`TrackApi::commit` -> `commit_edit` -> `commit_recorded`), so the click waits for all of it.

**I-12a: an answered edit's owed run reads, for each line the edit sets, the rates and the `Ahead` row it had before the
apply; so it settles exactly as the whole path, and Delete line needs no whole path.**
- Today `commit_local` sends any edit whose inverse sets a line's service (`sets_rates`) the whole way, because the owed
  run reads `line_rates_all()` and `ahead(None)` after the apply: a deleted line reads as never there, a new line as
  having run before (`Ahead::none_at` then settles too few levels), and its undo misses the line's rates.
- **Store once:** before the apply, `commit_local` reads those two things for the op's own lines only (the ids its
  `Op::Line` and `Op::RestoreLine` name, at any depth of Batches) into `Owed.pre`. The first value per line in a run
  wins. At the run's first begin (`settle_owed_step`, the branch that reads `before` and `ahead`), `pre` is laid over
  both, a None included. A restarted run keeps `Part.before` as now: that is already from before the run.
- Every other line's rates and `Ahead` row read the same before and after an apply (`fleet_key`, `rest_auto` read only
  the line's own record), which is why the overlay covers the op's lines alone.
- **Why nothing simpler:** keeping the exception leaves every line edit on the whole path. Reading every line's rates
  before each click is the whole-save read this removes. Marking such edits "rates unknown" settles them afresh, which
  on shared track can end a train up or down (architecture.md's "Lie").
- The undo mark stays exact: `Rates::local` becomes `!trains && !sets_rates`, so `step_local` (T-6560) never sees a
  line-setting step and its debug assertion still holds.
- **Track rules: 0 rows added, 0 removed, 0 rewritten.** No track rule is touched.

## 12a, T-6567: Delete line is answered (about 75 min, Gemini Neon)
- **world.rs** `Owed`: `pre`, per line its `Option<LineRates>` and its `Ahead` row (had, keys, keys_rest).
- **save/blocks/early.rs** `read_lpd1`: sorts `settle_kept` and `settle_kept_rest` after it appends the extra slots'
  entries, so both are in line order after every load, as `put_rates` and `settle_counts` already leave them.
- **world/history.rs**
  - `line_rates_of(l)`, the per-line body of `line_rates_all`, which calls it. One line's `settle_kept` entries are a
    binary-searched range, not a scan (needs the sort above).
  - `ahead_row(l)`, the per-line part of `ahead`, which calls it.
  - `commit_local`: reads `pre` before `apply_checked`; drops `sets_rates` from the Whole test (schedules and weekend
    stay); `local: !trains && !sets_rates(..)`; merges `pre` first-wins into a joined run.
  - `settle_owed_step`: the overlay, at the first begin only.
- **wasm/lines.rs** `remove_line`: rail, ferry and unbuilt bus lines through `run_answered`; a constructed bus route
  stays final and whole (12b's path). `copy_line` unchanged here (12d).
- **wasm/crossovers.rs** `run_remove_line_turnbacks`: its `run` and `commit(.., free(false))` become `run_answered`.
- **docs/architecture.md**, paragraph "Blueprint track, stations and track deletes are applied from what they touch":
  line deletes too [T-6567]; an answered edit carries its own lines' rates from before its apply.
- **docs/track-and-service.md** "Trains": "deleting a line" joins the edits never refused for money.

## Readers, from a search (owner)
- `sets_rates` (world/ops.rs:137): history.rs:690 `commit_local`, :755 `step_local`.
- `line_rates_all` (history.rs:1057): history.rs:669, :675 `commit_recorded`; :865 `put_back_run`; :933
  `settle_owed_step`; :960 `owed_worked`; world_tests.rs:8, :534, :580.
- `ahead` (history.rs:1367): history.rs:1328 `commit_with`, :933 `settle_owed_step`. `Ahead::none_at`, `reshare_at`
  (world.rs:324, :330): read in `services_settle`.
- `Owed` (world.rs:235; owner `commit_local`, `step_local`): history.rs:715, :779, :904-955, :959-981.
- `commit_local` (history.rs:687): wasm/edits.rs:169 `run_answered`; wasm/loop_tests.rs:204; world_tests.rs:564-583.
- `run_answered` (wasm/edits.rs:154): crossovers.rs:1151, draw.rs:755, links.rs:827, platforms.rs:1078, :1219,
  stations.rs:379; now also lines.rs `remove_line`, crossovers.rs `run_remove_line_turnbacks`.
- `settle_kept` / `settle_kept_rest` order (owner: whoever writes them sorts): history.rs `put_rates` (:1106-1107),
  world/settle.rs `settle_counts` (:1166-1167), save/blocks/early.rs `read_lpd1` (:1287-1291, unsorted today).
- `remove_line`: app/src/workers/clockEdits.ts:576; tests in about 15 files (with `copy_line`, 40 calls: bus_tests 8,
  t1071_tests 7, line_tests 3, the rest 1-2), bins edit_fuzz.rs.
- Worker side, unchanged: removeLine is sent as "click" (LineInspector.tsx:630, BusInspector.tsx:484, editTraits.ts:166);
  `movedPaths` (clockPatchLines.ts:26) sends a gone line as `goneLines` without settling; the follow-up settles owed
  work and books trains (clockFollowUp.ts:111-145).
- Why Copy line waits: clockEdits.ts copyLine case calls `copy_line`, then `set_line_badge` (lines.rs:247, `run` pays
  owed first) and `set_line_row_headways` (schedule.rs:321, `commit`), and `movedPaths` asks a settle for a new line
  while owed (clockPatchLines.ts:49).

## Deletes
- The `sets_rates` exception in `commit_local`'s Whole test. Nothing else.

## What the player will see
Deleting a line shows up at the click on big saves: it leaves the map, the lists and its panel at once, and the lines
that shared its track get their trains worked out just after, as after a station click. Copying a line is as today
(12d). A stop edit that also changes a line's settings (one that makes a train line a tram line) is answered at once too.
A line delete is never refused for money: in the rare case that a line sharing its track then runs more trains, they
are bought after and the cash may go below zero, as after a track delete (her 11-25). That is a money rule a player
reasons about, so the orchestrator files an ack; the work doesn't wait. No new player text. Changelog (area lines):
"Deleting a line shows up faster on big saves".

## Not asked for
1. **Ask Anita (blocks 12b):** "Construct and New line would show up at the click, with their trains bought a moment
   later. If you have the cash for the track but not for the new trains, Construct would go ahead and the cash would
   go below zero, as a station click can now. Today it's refused. OK?" I'd say yes: the quote and the Construct button
   already show the train cost first.
2. Idea: other paid edits on built track (a built junction's flyover switch, a built platform's side, Add a track on
   built track, upgrades) could take 12b's answered path too. Each its own small task if wanted.

## Edit time and derived state
- **Edit time ok.** Taken off a line delete's answer: `before_edit`, `line_rates_all` twice, `ahead`, the
  services pass, `trains_to_buy`, `note_changes`, `cars_needed`; they move to the owed follow-up, which still reads
  every line (12c). Added: one rates read and one `Ahead` row per line the op names; one sort of the kept lists at
  load. No scan inside a loop, no cache
  skipped, no whole-save work added per edit or preview.
- **Derived state:** `Owed.pre` lives one run, written once per line (first wins), read once at the first begin. No
  repair. The twin test below is its check.

## Production files (12a)
- trainworld/sim/src/track/world.rs#Owed
- trainworld/sim/src/track/world/history.rs#commit_local#settle_owed_step#line_rates_all#line_rates_of#ahead#ahead_row
- trainworld/sim/src/track/save/blocks/early.rs#read_lpd1
- trainworld/sim/src/track/wasm/lines.rs#remove_line
- trainworld/sim/src/track/wasm/crossovers.rs#run_remove_line_turnbacks
- trainworld/sim/src/track/wasm/tests/answer_tests.rs#t6567_line_delete_and_new_are_answered
- trainworld/docs/architecture.md, trainworld/docs/track-and-service.md ("Trains" paragraph)
- Test setup only: `settle_owed()` after a delete where a test reads services next (listed in the report)

## Tests and done (12a)
- **Fixture:** `line_and_blueprint()` (wasm/tests/answer_tests.rs:21), plus a second running line set on the same
  two stations with `set_line_with_trains`, so a delete moves its neighbour's settle. Twin `b` with
  `set_answer_first(false)`, as `t6560_blueprint_undo_and_redo_are_answered` does.
- **`t6567_line_delete_and_new_are_answered` must show:**
  1. Delete the first line on both: right after on `a`, `owes()` and `owes_trains()` true; after `settle_owed`,
     `save()`, `cash()`, `fleet()` and the second line's `line_summary` equal `b`'s.
  2. Undo and redo the delete on both: saves equal after each (the undo goes the whole way, its mark not local).
  3. A new running line by `commit_local` of an `Op::Line` (as loop_tests.rs:204 does) against `run` of the same op
     on the twin: equal saves after settle. This is the case `none_at` got wrong without `pre`.
- **Stop rules:** no existing test's expected result changes (any: stop and report it). Setup changes are only
  `settle_owed()` after the edit, as the game's follow-up does; if the `step_local` debug assertion fires anywhere,
  stop and report.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `agent_cargo.py wasm`;
  `node trainworld/checks/held-saves.mjs` (early.rs is on the load path; no route may move); one `play.mjs` game run
  on NYC: delete a line,
  undo, redo, no error; `node trainworld/checks/gates.mjs --change refactor`.
- **Bench (budget row Edit speed, builder under the core hold):** `edit_bench.mjs --only delete --save nyc`, tree and
  master back to back: "delete a line: shows" below master's, "gone" no worse than master's. And a Node timing on the
  WASM on her North America save, as T-6560's: 7 deletes of a running line, call to return, tree median below master's.

## The rest, by landing (each its own task)
- **12b "Construct and New line are answered" (about 90 min, Neon; after her yes and 12a; after t7230 lands).**
  `commit_local`'s core gains a final, priced kind: undo and redo cleared, priced as the whole path (one pricing
  helper pulled out of `commit_with`, used by both), refused only when the construction is more than the cash,
  owed from a new `OwedFrom::Final`, which never rejoins. Files: world.rs#OwedFrom, world/history.rs#commit_local
  #commit_with, wasm/edits.rs (a `construct_answered`), wasm/links.rs#construct_run_ops, wasm/move_plan.rs
  #construct_move_group, wasm/crossovers.rs:1151 and wasm/platforms.rs:1219 (the `Priced` branch). Risk: 398 Construct
  calls in 84 test files; settle in shared fixtures (wasm/tests/scenes.rs, test_util) first.
- **12c "Owed train work reads the lines the edit reached" (60 min read-only Opus plan, then about two Neon
  landings).** `Service::before_edit`, `note_changes` (service/eras.rs), `line_rates_all` in the owed run and
  `owed_worked`, `ahead`, `demand_view`, the resource walks in `services_begin` and `services_time`, `cars_needed`
  (wasm/money.rs), `line_car_value` (wasm/edits.rs). Its plan must show the settle moves no line outside
  `settle_scope`, or say what does.
- **12d "Copy line answers at the click, and Construct waits only for the ground it builds on" (about 60 min, Astra).**
  The copy becomes one edit: `copy_line` takes the badge and row headways the worker now sets after it, and goes
  through `run_answered` (12a's `pre` covers it). app/src/workers clockGround.ts#groundForBlueprint#blueprintPolylines
  read `edges_info()` for every piece; clockFares.ts#tidyLineFares, the copyLine name loop in clockEdits.ts and
  lines.rs#next_line_name read every line.
- **Then T-6558 (the guard) lands and its list is read.** Whatever is still on it is filed by name.

## Overlap and order
- **Running trees:** t6565 adds a test to wasm/tests/answer_tests.rs: rebase only. t7230: no shared file. 12a needs
  neither to land first. T-6566 (after T-7230) edits docs/track-and-service.md "Stations", a different section: rebase.
- T-7226 (10b) edits wasm/crossovers.rs `busy_spans`, another function. 12b shares wasm/links.rs with T-7229 (10e) and
  T-7231 (11b) and wasm/move_plan.rs with t7230, so 12b launches after t7230 lands.

## Goals
- No refusal, rollback or "edit is undone" added; one money refusal goes for line deletes (Track 4 and 9 list only
  drawing and placing, so neither changes). Performance 1 gets truer. 12b's money change goes to her first.

## Estimate and builder
Gemini Neon. Nearest: T-6560 took 43 min (+122/-16, launches.jsonl 12:30, landings.jsonl 13:13), same functions. 12a is
about +130/-15 plus test setup in up to 15 files and one held-saves run: **about 75 min**.

VERDICT: simplest
edit time ok
derived state: `Owed.pre`, one run's before-image of the lines the edits set, first write wins
visible: line delete answers at the click; Copy line is 12d's; Construct and New line wait for her money answer
