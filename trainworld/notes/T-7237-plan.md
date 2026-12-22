# T-7237 plan: train work after an edit reads only the lines it reached (landing 12c)

**T-7462 at landing (orchestrator, 12-22 14:40):** approved, beyond the plan: loading a save sets every daily-timetable line's weekend rate from its timetable (`note_weekend_pace`), as it already does for weekdays. Before, the first edit after a load corrected a stale saved rate on every line; now that an edit works only its own lines, the load has to. `reach-known.json` and one doc sentence are fine too. The first weekend settle after a load still works every line: T-7313.

**Landing 3b (T-7462) after its review (orchestrator, 12-22 14:00):** approved: the first weekend settle after a load walks only the list when a saved weekend rate exists; `reshare_full` asks for the limits of the lines in question only; files outside the plan's list are capacity/places.rs, net.rs and capacity/limits.rs's reader.

**Call made mid-build, 12-22 (orchestrator, to t7313), landing 2:** `resources_of_lines` sorts and dedups the asked lines' own resources; the bits go, since each call then costs with the save's size. `shared_caps_of` asks for paired limits only when some line is paired. `follow_targets` and `line_occ` had the same fault and are part of this landing.

**Call made mid-build, 12-20 23:28 (orchestrator, to t7318):** Review: PASS, C:\Users\anita\projects\maps\artifacts\trainworld\review\t7318-opus-review.md. Two small things first. (1) The blank LineRates for a line created in the run (history.rs about 929-933) can't be reached today: keep it only if notes/T-7237-plan.md needs it, with a one-line comment naming that task; otherwise delete it. (2) In part 1 of your test, after the two undos compare save() and cash() with the twin as well as the train count, and drop part 3 if it passes without your fix. No changelog item: the review found nothing a player can see. Then run the closing steps and report. If agent_cargo.py stops saying it cannot create cores.json.lock from inside the sandbox, two jobs met at the lock: run the same command again.

**Call made mid-build, 12-21 06:44 (orchestrator, answering t7237's question 1):** Neither: move the test to sim/src/track/wasm/scope_tests.rs. That file holds the tests of how far an edit's train work reaches, which is what yours checks, and the gate already exempts it (track-rules.mjs UNKEYED), so no rule row, no exemption and no override is needed. Delete owed_tests.rs and its mod line; make line_and_blueprint visible to it the same narrow way (pub(super) or pub(crate), one word). Then rerun the test and gates. Question: "gates.mjs fails with New track tests no rule row names: trainworld/sim/src/track/wasm/tests/owed_tests.rs t7237_open_ground_click_does_no_train_work. The brief put the test in wasm/tests/owed_tests.rs, the plan says 0 track rule rows, and t7326 and t7329 are editing docs/track-rules.md. Options: (1) leave docs/track-rules.md untouched and report this gate failure for orchestrator override at landing, or (2) move/exempt the test. I would pick (1) so we do not touch docs/track-rules.md or weaken gates.mjs."

**Call made mid-build, 12-21 06:48 (orchestrator, answering t7237's question 2):** Rebase first (agent-tree.mjs rebase t7237): it commits your work, so the old test file becomes tracked. Then use the delete command workers are allowed, described in trainworld/tools/git_rm_guard.py. The exact steps are in artifacts/trainworld/scratch/t7237/answer.txt. Question: "I moved the test to scope_tests.rs and removed mod owed_tests, but I have no delete tool and Remove-Item is not in my command allowlist, so untracked trainworld/sim/src/track/wasm/tests/owed_tests.rs still triggers gates.mjs. How should I delete that untracked file?"

**Call made mid-build, 12-21 07:01 (orchestrator, answering t7237's question 3):** Neither: report now with the New York check named as left. An Opus review of your diff comes first; when I resume you with its findings the run opens a fresh game for you, and you do the stop click, line delete and undo check there. Load trainworld/T-007-real-nyc.save in it as your first call. Question: "The pre-opened play.mjs game on :6172 closed (30m idle / bad reload path before I found trainworld/T-007-real-nyc.save) and workers cannot run play.mjs start. Everything else is green after rebase (agent_cargo.py test --full 1230 passed, agent_cargo.py wasm built, gates.mjs --change refactor ok). Options: (1) report Fate: done without the play.mjs NYC check since the builder will run edit_bench on NYC anyway, or (2) reopen :6172 on trainworld/T-007-real-nyc.save for me to run the stop click, line delete, undo check. I would pick (2) if quick, else (1)."

**Call made mid-build, 12-21 07:05 (orchestrator, to t7237):** Review PASS WITH FIXES (Opus): artifacts/trainworld/review/t7237-opus-review.md. Calls: - 1: accepted as better behaviour. Change the clamp_moves comment (move_train.rs) to 'the next edit that reaches a line' and name the exception in notes/T-7237.md with the player's case. - 2: timing::take moves the timetables out again, on lines.make_mut(l) after its has-variants read; in update_from call it before old is cloned. - 3: the early end leaves resources empty and resources_at goes back to pub(super). Dirty.resources has no reader at all: delete the field with its join in world/ops.rs if nothing else needs it, and say so. - 4 and answer 6: the test runs on a fixture with a passing pair and weekend trains, gap_on set; after the early end run retime() and assert that variants, moves, phases and line_end_k don't change. If they do change, stop and report which. - 5: not here. Write one line in the notes for T-7316: undo and redo of an open-ground click still take the full run. - 6 and 7: fix the stale file name and the doc comment; delete the wrapper methods with no caller, keep one of arc and get_arc. Then the game check left over, in the game this run opens for you (trainworld/T-007-real-nyc.save first): stop click, line delete, undo, no error. Then the closing steps and your report.

**Call made mid-build, 12-21 07:21 (orchestrator, answering t7237's question 1):** The game is open again on :6140 with the real New York save loaded (it stays 60 min). Don't reload it: do the stop click, the line delete and the undo there, with --timeout 150 on any wait for final trips. Question: "On :6140, play.mjs reload trainworld/T-007-real-nyc.save timed out at the default 60s, leaving the daemon with null page/ctx (subsequent reload/sim fail with Cannot read properties of null reading close/page). Workers cannot run play.mjs start/stop. Options: (1) restart :6140 with trainworld/T-007-real-nyc.save so I can run the stop click, line delete, undo check, or (2) let me finish after held-saves and test --full without play.mjs. I would pick (1) if quick."

**Call made mid-build, 12-21 08:26 (orchestrator, to t7316):** Opus review: PASS WITH FIXES, artifacts/trainworld/review/t7316-opus-review.md. Read it whole, then do its five fixes in order: 1. The Helium read's finding is real and new in your diff: swap_into leaves out period_slot, slot_list, line_mix, line_offset_rest and line_hold_rest. The snapshot holds and exchanges all five, the first three as one SlotTables in net/service.rs. Write its test first and run it once before the fix: it should stop at the comparison in history.rs. If it doesn't, stop and tell me why. 2. One Before, one before_edit(net, now, lines), one note_changes, read line by line; ScopedBefore and the _lines twins go. This also undoes the slowdown of the whole path the review names (eras.rs:183). 3. The check against the whole reading in test builds runs whenever full_before is None; at NaN game time compare at a fixed weekday midday and put eras and shifts back. If any existing test then shows a difference, stop and report it with the numbers; change no expected result. 4. One with_old(w, f) for the swap, the reading and the swap back, for both callers. 5. The stale comments, the unused label at clockFollowUp.ts:89 with the '1 +' in owed_piece, and move instead of clone at history.rs:1029. Not in this landing: one struct for the per-line tables, and whole-path edits using the snapshot (I file those). Rebase first (agent-tree.mjs rebase t7316): T-7326 and T-7335 landed in stubturn.rs, runrows.rs, kept.rs and near them. Then full suite, wasm, app typecheck, gates --change refactor, one New York game run with a stop toggle, a line deletion with a different timetable, undo; notes and report.

**Call made mid-build, 12-21 09:12 (orchestrator, answering t7316's question 1):** Option 1: a fresh game on the real New York save is open again on :6186, served from your tree as it is now after the rebase (I restarted its Vite, so there is no stale cache). Use play.mjs do, sim and edits as before; run the stop toggle, the five-period line delete and the undo check once each, then report. If the page still can't load, don't wait for another: report Fate: done with what you have and name the three checks as not run. Question: "The pre-opened game on :6186 closed after reload hit a stale pre-rebase Vite module cache error (buildingMembers from buildings.ts), and workers cannot run play.mjs start. Everything else is green after all 5 review fixes and rebase (test --full 1242 passed with Fix 3 active on all runs, wasm built, app tsc ok, held-saves --landing 10 saves 382 lines 0 failures, gates --change refactor ok). Options: (1) reopen a fresh game on trainworld/T-007-real-nyc.save for me to run the stop toggle, 5-period line delete, and undo check, or (2) let me report Fate: done now. I would pick (1) if quick, else ("

**Call made mid-build, 12-21 10:05 (orchestrator, to t7316bench):** Good, clear table. One more measurement decides whether T-7316 lands: are 'construct a line: built' (149 to 366, one sample) and 'click run: confirm/answer, later clicks' (58 to 131, three samples) real, or noise? A known trap: the first click of a click run read 177 ms once on plain master and 53-68 otherwise (notes/plan-0.5.1.md). Read the top of edit_bench.mjs for --only and --steps, then on New York run only the construct-a-line and click-run steps, the two dists you already have, in turns: master, tree, master, tree, master, tree, one bench_hold at a time. Add --steps to the last pair so worker train work is split out. No builds, no code or note edits, no Asia. Report every sample for both builds, the medians, and one verdict line: 'real: <which step and which part of it>' or 'noise'. If real, name the changed function in the tree's diff most likely behind it, from reading only.

**Call made mid-build, 12-21 12:17 (orchestrator, to t7316):** The repeated speed test shows a small real slowdown (construct a line 155 to 193 ms, later quick clicks 92 to 155 ms). Diagnosis: artifacts/trainworld/review/t7316-capture-diagnosis.md. Not capture itself: while the snapshot holds a line, Arc::make_mut copies the whole line, every timetable variant included. Build its section 3: Run.vars becomes shared slots ([Arc<Vec<Variant>>; SLOTS]), touching Run in service.rs and clear, floor, install in timing.rs, with the snapshot and the goal unchanged. First rebase (agent-tree.mjs rebase t7316): master now has T-7329, T-7334 and T-7348. Prove it with node trainworld/checks/edit-work.mjs t7316 (new on master, about 30 s, the tree against master: instructions and copied bytes per function; build the WASM with agent_cargo.py wasm first): the bytes copied for timetable variants on an edit to a running line should go. Put its verdict and the functions that changed in the report. No timed runs (her 12-21 rule). If prof or free still copy much, report that as a follow-up, do not widen.

**Calls from the second plan check (12-20, orchestrator 21); each belongs to its landing:**
- Landing 1: capacity/tests.rs:485 also writes `g.lines[l].trains` directly. The early exit in `settle_owed_step` also needs `begun.restored.is_none()`, so an undo that brings back `rest_solved` still runs `clear_weekend_if_shared`.
- Landing 1b: `settle_owed_step` drops `Owed` before `pay_owed_step` runs `note_changes` and `by_rise`. Run `note_changes` inside the TrackWorld finish call before `Owed` is dropped, not through a second store beside `owed_done`.
- Landing 1b: keep `line_ok` with the flat tables, so a new or deleted line isn't taken for a broken one.

Written 12-20 against master 41c26fe54 by a read-only planner, revised the same day after the plan check (notes/T-7237-check.md). Nothing
was built, run or timed; every cost marked "est." is read off the code. Paths are under `trainworld/sim/src/track/` unless they start with
`trainworld/`. Background: notes/edit-independent-of-save-size-2026-12-14.md sections 2, 4, 5; notes/T-6567-plan.md "12c"; notes/T-4133.md.

**Differs from the task as filed. Read first.**
- **Six landings, not two.** The seven loops the task names are only the before and after readings. A search finds as many again in the
  settle, the capacity walks and the timing. T-7237 is landing 1; T-7313, T-7314 and T-7315 are 2, 3 and 4. Two new tasks come from splits: 1b and 3b.
- **A few light passes stay** ("Stays" below): one pointer and a few numbers per line. They grow with the save, at an est. cost far under a millisecond.
- **Schedule edits, undo of built edits and Construct still note every train**: they take the whole path (`TrackApi::commit`,
  `step_paid`), not the owed one. T-7236 moves Construct and New line onto it. The rest gain only from landings 2-4.
- No goal gets less true, no refusal added. Performance 1 gets truer and is not finished by this.

## Simplest model and invariant
**I-12c: a line's built service is shared and never changed in place. The run keeps the old ones, so what an edit moved is found by comparing
old with new, and only those lines' trains are worked out.**
- `Service::lines` becomes a list of `Arc<LineSvc>`. At a run's first click, before its apply, the run copies the list of pointers, the moves (already `Arc`)
  and the flat per-line rate tables. No line's profiles are read or copied.
- A writer gets a line only through `Arc::make_mut`, which copies that line first when the run still holds the old one. **`Arc` gives no other way to write, so
  a missed writer does not compile.** Rates need no guard: the whole flat tables are kept, so any writer's change shows in the comparison.
- At the end of the run: a line changed if its pointer, its moves or one of its table rows differs, or every line if `rest_solved` or the slots changed. For those lines
  only, the old service and tables are read for patterns, trips, trip lengths and running trains, at the game time the train work began.
- **Chosen over a longer list of writers, and over one function that holds a line first.** The check found six writers the first plan's list missed; a list like that can always miss
  the next one. A hold function would have to read a line's old trains in the middle of the settle, where the weekend pass has swapped other rates into the network, so it could read the wrong ones. Here
  the reading happens once, after everything is put back.
- **What it costs:** one landing to change the type (about 24 signatures in capacity.rs take `&[LineSvc]`). Per run, one pointer per line and the flat tables (est. well under
  0.1 ms at 250 lines). Per changed line, one copy of its service at its first write (est. 10-20 us; about 150 lines share her Asia trunk, so est. 2-3 ms there, against
  about 5 ms today for noting every train, notes/T-4133.md). A write that changes nothing costs a copy, never a wrong answer, so writers compare before they write.
- **Does the settle move a line outside `settle_scope`?** Its stepped loops don't (T-4785). `pace_merges`, `trains_from_counts`, `sync_daily_rates` and turning
  `rest_solved` on or off can, and the gap pass and timing reach lines that share only a stop-to-stop hop or an overtake plan. Comparing old with new covers all of them.
- **Why nothing simpler:** a reach worked out at the start misses the gap pass's lines and the sharing a rebuild creates. Cloning the service whole copies every profile.
- Track rules: 0 rows added, removed or rewritten.

## Every whole-save loop on the path, from a search
Path: `pay_owed_step` (wasm/edits.rs:189) -> `settle_owed_step` (world/history.rs:948) -> `services_begin`, `_weekend`, `_settle`, `_time`.

| Loop | file:line | Landing |
|---|---|---|
| place and retime run for an edit that reached no line | world/history.rs:1780, :1801 | 1 |
| `before_edit`: patterns, trips, lengths, moves of all lines | service/eras.rs:180, :184 (service.rs:1248), :203, :206 | 1b |
| `note_changes` over all lines | service/eras.rs:251 | 1b |
| `line_rates_all`: at begin, `put_back_run`, `owed_worked` | world/history.rs:984, :915, :1029 (body :1155) | 1b |
| `ahead` | world/history.rs:985 (body :1464) | 1b |
| `demand_view` | world/history.rs:1650 (body :1882) | 1b |
| `line_car_value`, before and after | wasm/edits.rs:201, :1336 (body :1329) | 1b |
| who shared track before the edit | world/history.rs:1641 | 2 |
| `sharing_closure`, every resource per pass | world/settle.rs:286 | 2 |
| resources the edit touched | world/history.rs:1805 | 2 |
| `bottlenecks`, `line_limits_at`, `fill_pass` | capacity.rs:207, :247; capacity/fill.rs:22 | 2 |
| `probe`: every resource, and a copy of every delay | capacity.rs:1961, :1953 | 2 |
| `sharing_mates`, `reshare_full`'s group walk | world/settle.rs:1187, :1258 | 2 |
| `passing_timed`; `place`, `place_pass` | overtake.rs:303; spacing.rs:148, :298 | 2 |
| `crossover_diamonds`' pairs in `Capacity::update` | capacity.rs:1868 (body :881) | 2 |
| settle's per-line loops | world/settle.rs:526, :535, :585, :625, :659, :942, :1278-1332 | 3 |
| `pace_merges` | world/settle.rs:318-358 | 3 |
| `sync_daily_rates` (three calls a settle) | world/load.rs:773 | 3 |
| weekend: `weekend_own`, `settle_weekend`, `place_weekend` | world/settle.rs:760, :828-924; world/load.rs:640-681 | 3b |
| lines touched, worked out a second time | world/history.rs:1076, :1849, :1856; net/paths.rs:321, :346, :362 | 3b |
| a line's timing key, for every timed line | timing.rs:441, :443 (`cluster_key` :201), :345 | 4 |
| a line's gap key, for every line on a shared hop | gap_pass.rs:457 (`comp_key`, `line_words` :534) | 4 |
| `own_ends`; `tail_follow` | timing.rs:571; :1360 | 4 |

T-6558's guard list (tree t6558) names these functions independently, for running stops, deletes and line deletes. It also shows the largest growth on a
click is in the apply and the row reads (`net.rs#at`, `node_platforms`), which none of these landings touch.

**Stays, and why.** No index is added for these: each would have to follow every edit, to save a pass that reads one or two numbers per item.
- The pointer list and flat rate tables at a run's start, and their comparison at its end.
- `cars_needed` (wasm/money.rs:619), `refresh_slots`, `refresh_mix` (net/service.rs:34, :47), `limits_kept`'s rate check (capacity/limits.rs:149: it catches a caller that changed rates without saying so): one small stored read per line.
- Flat crossings at hot pieces (capacity.rs:1865): `net.crossings` is sorted by `e1` only, so finding them by `e2` needs this pass. Two flag reads per crossing, est. a few us.
- The search for crossover pieces inside `crossover_diamonds`: one test per piece, est. under 0.5 ms. Its pairing of every two crossovers goes (landing 2).
- `note_moved`'s pass over lines not rebuilt (service/build.rs:1096), only when rails moved: est. up to 0.5 ms on her Asia save. **3b reads the existing `svc.note_moved` lap** there; if it is over a tenth of the owed run, report it for its own task.
- `timing::clusters`, `components`, `shared_lines`, `shared_hops`, `occ_table`: forming the groups is light and must see every line (landing 4 says why).
- `Rates.out` (world/history.rs:1030), only for a run of several clicks: its undo must know that no other line moved since.
- `reslot` and game hours: every line by nature. A line stopping at a one-way platform is rebuilt after every edit anywhere (T-3348): its own rule.
- `lines_moved` in the kept money (wasm/kept.rs:986) runs when rows are read, after this path.

## T-7267: done by landing 1b, all but the exchange itself
Old rates get one owner, the run's kept tables, and `before_edit_owed`'s line-by-line put and restore goes. The reading still needs the old tables in the network, because about ten functions
(`lattice`, `spare`, `reach_over`, `trip_len_var`) read them there: one function exchanges whole tables in, reads, and exchanges them back, in one place, after the train work. I suggest closing T-7267 with 1b; passing
rates through those ten functions would buy nothing more.

## Landing 1 (T-7237): a line's service is shared, and an edit that reached no line stops early. 60 min, Gemini Neon
- `Service::lines` holds `Arc<LineSvc>` behind a type that lends lines for reading and gives one for writing only by `make_mut`. Functions taking `&[LineSvc]` take the shared form. Writers that loop
  (`update_from`, `own_ends`, `sync_daily_rates`, `reshift`) decide from a read first.
- `settle_owed_step` ends the run after `services_begin` when nothing settles and no weekend row or nudge is set: no placing, no timing.
- No other behaviour changes. The weekend copy and trials that clone the service get cheaper as a side effect.

**Production files**
- trainworld/sim/src/track/service.rs#Service#reshift
- trainworld/sim/src/track/service/build.rs#update_from#note_moved#probe_trips#same_build
- trainworld/sim/src/track/capacity.rs#build#update#probe#holds#holds_for#holds_with (and the private builders taking `&[LineSvc]`: signature only)
- trainworld/sim/src/track/timing.rs#retime#spaced_pairs#own_ends#take#put_back#clear#floor#install
- trainworld/sim/src/track/world/load.rs#sync_daily_rates
- trainworld/sim/src/track/world/settle.rs#trains_from_counts
- trainworld/sim/src/track/world/history.rs#settle_owed_step
- trainworld/sim/src/track/wasm/tests/answer_tests.rs#t7237_open_ground_click_does_no_train_work
- Test setup only: boarding/tests.rs, timing/tests.rs, transition_tests.rs write a line's field directly (four places)

**Tests.** The new test, on `line_and_blueprint()` (wasm/tests/answer_tests.rs:21), must show that an open-ground blueprint click runs no gap pass and no timing (`scans` count `rt.gap_rounds` stays 0) and saves the
same as its whole-path twin. **Done when** `agent_cargo.py test --full` passes with no expected result changed, `agent_cargo.py wasm` builds, one `play.mjs` run on NYC (stop click, line delete, undo) has no error, and
`gates.mjs --change refactor` passes. For the builder: her North America save, seven open-ground clicks, `settle_owed` median below master's in the same session.
**Stop if** any figure moves: this landing changes none.

## Landing 1b (new task, after T-7237): the before reading is only for changed lines. 90 min, Neon, Opus review
- **world.rs, world/history.rs:** `Owed` keeps the pointers, moves and tables, taken by `commit_local` and `step_local` before the first apply of a run and kept through later clicks. They replace `Owed.pre`,
  `PreLine`, `Part.before`, the per-line tables of `Part.ahead` and the overlay. `none_at`, `reshare_at`, `demand_moved`, `rates_moved` and `found` read a line's old row from them when asked about that line.
- **Kept tables:** every one `LineRates` holds, plus `line_auto`, `line_x` and `line_weekend`, which `Ahead` reads; and `rest_solved`.
- **service/eras.rs:** `note_changes` takes the changed lines and their `Before`. `before_edit` stays as the reading of every line for its whole-path callers (wasm/edits.rs:107, :1199; wasm/rebuild.rs:1949) and 14 test calls.
- **wasm.rs, wasm/edits.rs:** `owed_from` keeps only the game time and the run; the old cars value comes from the kept lines.
- **service/check.rs:** unchanged in meaning; it asks for the reading of every line.
- **Check first (10 min), a possible bug on master:** `put_back_run` puts every line back to `Part.before`, which since T-6567 holds the edit's own lines as they were *before* the edit. A stop edit that also changes the line's trains, then a second click after the
  settle, looks as if it would lose the new count. Write that test. If it fails on master, the run also keeps the rates each edit left on its own lines, and a restart puts those back for them. Report it either way.

**Production files**
- trainworld/sim/src/track/world.rs#Owed#PreLine#Part#Begun#Ahead
- trainworld/sim/src/track/world/history.rs#commit_local#step_local#take_back_local#before_edit_owed#put_back_run#settle_owed_step#owed_worked#found#line_rates_of#ahead#ahead_row#services_begin#services_settle#demand_view#demand_moved
- trainworld/sim/src/track/world/ops.rs#rates_moved
- trainworld/sim/src/track/service/eras.rs#Before#before_edit#note_changes#touched_since
- trainworld/sim/src/track/service/check.rs#after
- trainworld/sim/src/track/wasm.rs#TrackApi (`owed_from`)
- trainworld/sim/src/track/wasm/edits.rs#pay_owed_step#owed_piece#take_back#line_car_value#by_rise
- trainworld/sim/src/track/wasm/tests/answer_tests.rs#t7237b_owed_work_reads_only_changed_lines
- trainworld/docs/architecture.md (the "Blueprint track, stations..." paragraph)

**Tests.** In test builds a one-click run also takes today's reading of every line where master takes it, and asserts at the end that the late reading gives the same for every line. The new test, on `copied_city`
(wasm/tests/util.rs:708), must show that one stop click and one line delete read the same number of lines at one and two copies. Unchanged: the T-4442 run test in world_tests.rs, `a_stop_added_at_an_end_moves_no_train`,
`t6567_line_delete_and_new_are_answered`, `t6560_blueprint_undo_and_redo_are_answered`. **Done when** those and the full suite pass, and for the builder a stop click on her Asia trunk (edge 1482) has an owed total no worse than master's in the same session.
**Stop if** that trunk click is slower: the line copies cost more than estimated; report the split (sharing each run inside a line is the next step, not a guess now).

## Landing 2 (T-7313): capacity is read by the lines' own resources. 85 min, Neon
**Invariant: a capacity question about some lines reads only the resources those lines use** (`Capacity::resources_of_lines`, kept by `update` since T-4444). No new index.
- `sharing_closure` spreads through it. `bottlenecks`, `line_limits_at`, `fill_pass`, `sharing_mates`, `passing_timed` and `place` get the lines they are asked about. The all-lines forms keep their names and signatures and pass every line, so the other callers
  (wasm/service.rs:511-543, world/settle.rs `weekend_limits`, tests) don't change. Resources are visited in ascending order, as now, so ties resolve the same.
- **`probe`** returns only the delays that moved, as a short sorted list; `holds_with` reads a resource's delay from that list, else the capacity's own. No copy of the whole. Its walk for lines no longer running goes: `update` has already dropped those resources.
- `services_begin`'s and `services_time`'s scans become the lookup plus `resources_at` for touched pieces and nodes.
- **Crossings:** the pass over `net.crossings` stays, which finds a hot piece as `e1` or `e2` alike. `crossover_diamonds` takes the hot pieces: a crossover is paired only if it or its partner is hot, and its host tracks looked at only if it or the host is hot. A build from nothing passes no filter.

**Production files**
- trainworld/sim/src/track/capacity.rs#bottlenecks#line_limits_at#each_limit#update#probe#holds_with#holds_for#crossover_diamonds
- trainworld/sim/src/track/capacity/fill.rs#fill#fill_pass
- trainworld/sim/src/track/capacity/places.rs#resources_at#resources_of_lines
- trainworld/sim/src/track/service/build.rs#probe_trips
- trainworld/sim/src/track/world/settle.rs#sharing_closure#sharing_mates#reshare_full#settle_counts#trim_auto#auto_counts#fill_rates
- trainworld/sim/src/track/world/history.rs#services_begin#services_time
- trainworld/sim/src/track/overtake.rs#passing_timed
- trainworld/sim/src/track/spacing.rs#place#place_pass

**Tests.** `update_is_whole` (capacity/places.rs) passes unchanged. In test builds each scoped answer, `probe` included, is compared with the whole pass, as `line_limits` already does. New `t7313_capacity_reads_follow_the_edit`: resources read by one stop click are equal at one and two copies.
**Done when** those and the full suite pass with no figure changed.

## Landing 3 (T-7314): the weekday settle loops over its scope. 80 min, Neon, Opus review

**Call made 12-22 (orchestrator, replacing one an hour older):** the weekend start stays as built: after a load, lines the edit reaches start from the weekday pace as on master, and lines it doesn't reach keep their saved weekend pace. The review's one rule (every line starts from the saved weekend pace) isn't taken here: the save doesn't hold what that pace was worked out from, so merges held together by `PACE_HOLD` would split at the first edit. Landing 3b replaces the special case.
**Calls before it starts, 12-22 (orchestrator, on landing 2's questions):** (1) A weekend service made in this run gets its trains from counts for every line, once, when it is made (`trains_from_counts`); after that the scope rules. `settle_counts` keeps stepping the edit's scope there, as today: the sentence in 3b saying "every line, as today" was wrong about it. (2) Scoping `pace_merges` inside the weekend pass before 3b is fine. (3) Figures on New York may move by up to 0.1% in total and 1% for any one line without asking; more, or a line that loses its trains: stop and report. (4) `update_scoped`'s loop over lines and `holds_with`'s row per line join landing 4's list.

**Invariant: during an edit the settle reads and writes only lines in `settle_scope`; a load's scope is every line.** The scope becomes a sorted list with its flags, set once, and is what every settle loop walks.
- `pace_merges` groups and re-paces in-scope lines only: a merge's lines share it, so a group is wholly in or out. Lines outside keep their pace. `sync_daily_rates` and `trains_from_counts` walk the scope.
- **May move a figure:** master can finish an unrelated line's leftover pacing on any edit; after this it waits for an edit that reaches it. That is goal P1 and matches T-4785, but the orchestrator's NYC figure run at landing must show the shift. An existing test that changes: stop and ask.

**Production files**
- trainworld/sim/src/track/world/settle.rs#settle_train_counts#settle_unpaced#settle_counts#reshare_full#pace_merges#trains_from_counts#over_cap_counts#auto_counts#trim_auto#in_scope#sharing_closure
- trainworld/sim/src/track/world/load.rs#sync_daily_rates#retime
- trainworld/sim/src/track/world/history.rs#services_settle
- trainworld/sim/src/track/world.rs#TrackWorld

**Tests.** New `t7314_settle_leaves_other_lines_alone`: two unconnected networks, one with a paced merge; editing the other leaves its rates, pace and phases the same to the bit, and lines stepped are equal at one and two copies. **Done when** it and the full suite pass, and the NYC shift is reported.

## Landing 3b (new task, after T-7314): the weekend settle's scope, and touched lines found once. 70 min, Neon, Opus review

**Added 12-22 (orchestrator, from landing 3's builder):** the load also notes what the saved weekend pacing goes with, as `pace_merges(true)` does for weekdays, with the weekend trains and pace swapped in, filling `pace_in_rest`. Then a new weekend service starts from the saved weekend pace for every line and landing 3's special case goes. It also mends an older fault: today the first edit after a load ignores the saved weekend pace of the lines it reaches where weekend trains differ from weekday ones. Settle first: whether a merge is full on weekends must be read from the weekend, not the weekday, service; and count the extra pass on a New York load. The example to test: two lines paced together at 600 and 583 s, the second then edited to 581 s, stay together on weekends after a load.
- **Weekend:** `weekend_own`, the daily lines and `place_weekend` walk the scope. Flat tables are still copied and swapped whole.
- **When `rest_solved` clears:** only when no line *anywhere* runs its own weekend. The scope having none is not enough: then, and only while `rest_solved` is set, the lines outside are asked, stopping at the first that does. If one does, the scope is settled for weekends as on master and
  `svc_rest` stays. The first weekend line of a save still settles every line's weekend, as today.
- **Touched lines are found once.** The apply already runs `lines_touched_with` (its stations, return-path and end-platform scans, with `back_over`, `back_watch` and `lines_ending_over` inside) through `note_lines_with`. The run keeps that list, joined over its clicks, and `services_begin` uses it. So the owed path runs none of
  those scans, and no index is added. One pass stays in the apply, which is not this path. An index from a piece to the lines returning over it, or from a node to the lines ending there, would have to follow every line, split and derive; not worth it for one pass (est. under 0.5 ms).
- A joined list is each click's own answer. A line that a later click no longer touches is rebuilt once more than needed, never missed.

**Production files**
- trainworld/sim/src/track/world/settle.rs#weekend_own#swap_in_weekend#settle_weekend#settle_weekend_for#mirror_weekend
- trainworld/sim/src/track/world/load.rs#place_weekend
- trainworld/sim/src/track/world/history.rs#commit_local#step_local#services_begin#lines_touched_with#note_lines_with
- trainworld/sim/src/track/world/reroute.rs (the two calls that note lines, at :18 and :24)
- trainworld/sim/src/track/world.rs#Owed

**Tests.** New `t7314b_weekend_elsewhere_stays`: two unconnected networks, one with weekend trains; a stop click and a line delete on the other leave `rest_solved` set and the weekend rates, pace and phases the same to the bit; removing the last weekend line clears it. In test builds the kept list is compared with a fresh `lines_touched`
(every line of the fresh one is in it). **Done when** they and the full suite pass, and the `svc.note_moved` lap on her Asia save is reported.

## Landing 4 (T-7315, after 3b and T-7192): timing and gap keys only for changed lines. 90 min, Neon
**Invariant: a timing cluster or gap component stands if it has the same lines as last time, none of them changed in this run, and its waits read the same.**
- Forming the groups stays one light pass over every line. That is what finds a line's former group: when a held line is deleted or moved off, its old mates turn up in a group whose list of lines differs from the stored one, or in none, which already clears their variants. Working outwards from the changed lines would miss them, or need a second index.
- `timing_keys`, `spaced` and `gap_cache` entries store their lines, written with the key they already hold. **The key splits in two:** the group's waits and plans, read every time (small), and its lines' patterns and profiles, folded only for changed lines. The second part is nearly all of the cost.
- "Changed" is 1b's comparison, taken again at each round of `retime`. With no run open (a load, a whole-path edit) every line counts as changed. A kept component keeps its count of pairs left.
- `own_ends` and `tail_follow` look only at the lines timed again.
- T-7192 rewrites `own_ends`, `retime`, `passing_waits` and `TrackWorld::retime`. Re-read this section against it before launch.

**Production files**
- trainworld/sim/src/track/timing.rs#cluster_key#res_key#retime#spaced_pairs#own_ends#tail_follow
- trainworld/sim/src/track/service.rs#Service (`timing_keys`, `spaced`)
- trainworld/sim/src/track/gap_pass.rs#gap_moves#comp_key#line_words#GapEntry
- trainworld/sim/src/track/world/load.rs#retime#gap_and_time

**Tests.** `gap_pass::CHECK` and timing/check.rs already compare with a whole pass: on for this landing's new tests. `t7315_former_mates_are_timed_again`: an express that overtakes a local is deleted, then instead rerouted off the shared track; the local's own timetable and gap moves come out as a whole pass gives them.
`t7315_groups_read_follow_the_edit`: line keys worked out by one stop click are equal at one and two copies. **Done when** they and the full suite pass. The T-6558 guard is not run for this landing.

## Files shared with trees yet to land (from their diffs, 12-20)
| Tree | Shared files | Meets |
|---|---|---|
| t7192b (T-7192) | world/history.rs (`line_rates_of`, `put_rates`, `services_begin`, `services_time`), world.rs, world/load.rs `retime`, world/settle.rs `settle_weekend`, service.rs, service/build.rs `update_from`, timing.rs, capacity/limits.rs, world_tests.rs, docs/architecture.md | all |
| t7192 (older tree of T-7192) | service.rs, service/build.rs, service/lattice.rs, timing.rs, capacity.rs, capacity/limits.rs, world/load.rs, world_tests.rs | superseded by t7192b |
| t4485 | wasm/edits.rs (`pay_owed_step`, `line_car_value`), wasm/money.rs `cars_needed`, wasm.rs, capacity.rs, world/history.rs (`recheck_issues`), world/ops.rs | 1, 1b, 2 |
| t4484 | capacity.rs (`Tag`, `push_crossing_tracks`), wasm.rs, world/history.rs (`recheck_issues`), world/ops.rs | 1, 1b, 2: rebase |
| t7288 | wasm/edits.rs (other functions), wasm.rs | 1b: rebase only |
| t7219, t7287 | world/load.rs (`reload_with`; `merge_old_stations`) | 1, 3, 3b, 4: rebase only |
| t7294 | wasm.rs, boarding/tests.rs, wasm/tests/answer_tests.rs | 1, 1b: rebase only |
| t7286 | none | |

**Order:** T-7192 and T-4485 first, then 1, 1b, 2 (T-7313), 3 (T-7314), 3b, 4 (T-7315). Landing 1 changes how every service writer looks, so written before T-7192 one of the two is redone. T-7236 also edits `commit_local`: not beside 1b or 3b.

## Deletes
- 1b: `Owed.pre`, `PreLine`, `before_edit_owed`, `Part.before`, the per-line tables of `Ahead`, the overlay in `settle_owed_step`; `line_rates_all` and `demand_view` on the owed path.
- 2, 3, 3b: the whole-resource and whole-line loops in the table, the second working-out of touched lines, `probe`'s copy of every delay. No old path is kept as a fallback; whole callers pass every line to the same code.

## What the player will see
Nothing new to look at. On big saves the catching up after a station, a delete or a blueprint click ends sooner, so the next click waits less and new train times show up faster. Trains keep their places and the same trains are bought.
From landing 3, an edit no longer nudges a line elsewhere that an earlier edit had left half settled. Landing 1 helps only track laid without touching a line; a stop on a busy trunk still waits for the settle and timing until 2-4 land. No player text, no changelog item until a bench shows a difference a player would notice.

## Edit time and derived state
- Edit time: takes work off, and adds one copy of each line a run writes (1b's stop rule measures it) and the pointer list and flat tables at a run's first click. No scan added inside a loop, no cache skipped.
- Derived state: none that must follow edits. The run's kept lines and tables and its list of touched lines are thrown away with the run. Landing 4 adds the lines to three existing cache entries, written with the key they belong to.

## Estimate
Nearest: T-6567 (same functions, +158/-48) took about 117 min from launch to landing with its review and questions; T-6560 (+122/-16) 43 min. 60 + 90 + 85 + 80 + 70 + 90, about 8 hours of one agent.

## For the orchestrator
- File 1b (after T-7237) and 3b (after T-7314), and chain T-7313 after 1b and T-7315 after 3b.
- T-7237's goal is landing 1's: an edit that reaches no line does no placing or timing, and a line's service has one way to be written.

VERDICT: simplest
