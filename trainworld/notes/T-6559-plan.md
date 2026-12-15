# T-6559 plan: blueprint track clicks do no train work (landing 4 of 12)

Written 12-15 against master 42ada2a77, waiting for T-6522 (tree t6522). Design: notes/edit-independent-of-save-size-2026-12-14.md
sections 2 and 4. Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`. No code was changed.

**Settled 12-15 mid-build (orchestrator 11, from diagnosis d6559, tree t6559 notes/T-6559.md "Diagnosis 12-15"):** gate false
never means "nothing is owed": the work is always owed, with `trains` false when the gate is false (as `moves_no_train`
did). The no-owe branch and `rebuild_planned`, `test_skipped_trains_clean` and the `Rates { unknown, rest_solved }` change
go. The flipped tests' asserts become `!owes_trains()` for `!owes()` and `take_settled_running()` false for "settle_owed()
false": same claim (a blueprint click owes no train work), stated on the thing the task changes. Approved.
**Settled 12-15 after Neon's review (artifacts/trainworld/review/T-6559-review.md):** `Touch::busways` stays set for every
busway, built or planned, as before (planned bus lines rebuild from it), and `trains_read` drops `t.busways` (built
busway changes already reach `built_edges`). Line ownership: `Touch::built_lines` stays the one owner of "a line trains
read changed"; its compared view counts a line as built when it is running or constructed, so a running line whose
track is no longer fully built is still caught, by comparison and never by "was written". Findings 1, 2, 4 and 6 are
fixes inside the plan's model, each with a test where the review asks for one.

## Measured first (her North America save, master's WASM of 06:49, Node, 1 core, 9 of 14 cores claimed elsewhere, medians of 7)
- Blueprint clicks on the whole path (today): open ground 428 ms, on from a built dead end 438, across built track 387. Hover 21.
- Whole path against answered + its owed work: blueprint station on blueprint track 289 against 19 + 19; blueprint delete 290 against
  17 + 15; station on built track (owes trains) answered 28 + 19.
- **The click's wait is the whole path, not train work**: about 255 ms of `commit_with`'s save-wide reads (`ahead`,
  `total_and_built_cost` twice, `line_rates_all` twice, `before_edit`, `note_changes`, `cars_needed`). Owed train work is 15-19 ms.
- What a click keeps is its apply: route planning (about the hover's 21 ms) and mending broken lines it may reach (most of the other
  ~140 ms; landing 7). Estimate: open ground 428 to about 170 ms, about 60% off; the bench measures it. Scripts (scratch, may be gone):
  `C:/Users/anita/AppData/Local/Temp/claude/s/810353253579/scratchpad/t6559/click.mjs`, `split2.mjs`, `split3.mjs`.

## Simplest model and invariant
- **A blueprint click is a map click like a station or a delete: applied from what it touches, answered at once (`commit_local`).**
  Moving `add_route` onto that path takes the 255 ms of save-wide reads off every blueprint click.
- **Invariant (I-T4): an edit owes train work only when it changed something running trains read; one that changed nothing they
  read leaves every running line's service, rates, trains and capacity as a whole rebuild would, and owes nothing.**
- Why the second half can't wait: on the answered path a click that owes trains makes the follow-up rebuild trips and the boarding
  account (`settleOwed`: `take_settled_running`). Today's `moves_no_train` says "owes trains" for anything touching a running line's
  piece or node, or making any crossing. So a click on from a built end or across built track would pay for trips and boarding it
  doesn't pay today (T-1780). The decision has to see what trains read, not what was touched.
- **What trains read is decided by comparing, not by listing reasons** (design section 2):
  - Every setter compares its old and new record as trains see them: an unbuilt record is nothing; a built one with its planned parts
    blanked. Blanked on a piece: planned track recs (`TrackRec::planned`), every rec's `end` ids, `bundle`, `day`, `off`, `thru`. A node
    counts when `built_ports(id) > 0 || station_built(id)` (anchor, port and BRT stations have no built ends), a station when it is
    built (before or after), a spread's pushes on built pieces, a node's conns between built, unplanned track ends. A line counts when
    `line_constructed(id)` holds for the old record (read before the write) or the new one: `Network` has no `Service`, so "ran
    before" is the gate's (below). Different: the id goes on the touch record's built lists. A busway sets `Touch::busways` only
    through this compare.
  - `derive_with` already compares ends, shape and time, and ways. It adds `Derived::built_moved`: the built pieces among `t.built`
    pieces, `refit`, `d.ways`, recut, spread and follower pieces, plus the built ends at each touched node whose built-only `ends_seen`
    changed (only ends on built pieces and unplanned tracks; ranks taken among those ends only; `whole` when the built count or a
    built station changed). `moved` stays as it is: planned lines read all ends.
  - A crossing counts when both its pieces are built (`build_crossings` loads nothing on a blueprint crossing, capacity.rs:868-871).
- **One gate, `TrackWorld::trains_read(t, der)`**, replaces `moves_no_train`: true when any built list or `built_moved` is non-empty,
  a built crossing came or went, `t.keeps`/`t.bus_routes` are non-empty or a `station_places` entry is built, T-6522's end cover hits,
  or a line in `t.lines` was running before (`self.svc.lines[l].running`). If that last reason fires on a click that changed no running
  line (test 1 fails on it), the fix is that `set_line` writing a record equal to the old one touches nothing; the check stays.
- **Gate true: today's path, unchanged.** The coarse `lines_touched` and everything after it (`Owed`, `trains: true`).
  Gate false: owed with `trains` false, as today (settled at the top; the rest of this bullet is replaced). Was: if an earlier click owes work, join it with `trains` false (`Owed.later`). Else nothing is owed:
  - the planned lines in `lines_touched` are built again at once (`rebuild_planned`): `update_scoped(net, planned, &[], false,
    Some((&[], &[], &der.rails)))`, never `None` (that runs a whole `capacity::build` and `solve`, build.rs:785-794), and the weekend copy;
  - its `ServiceDirty` goes into the answer's `dirty.service`, and the planned lines into `dirty.lines`, so `dirty_lines()`,
    `dirty_demand_lines()` and the worker redraw a mended or rerouted planned line (history.rs:578, wasm/edits.rs:386);
  - the undo entry gets `Rates { lines: [], unknown: false, rest_solved: (self.net.rest_solved, self.net.rest_solved), run, out: [] }`
    with a run of its own; without `rest_solved` set so, `found()` (history.rs:808) misses on any save with weekend schedules.
- **Why nothing simpler works.** Switching `add_route` alone makes built-end and across clicks recalculate trips and boarding after
  each click. A list of fields that matter (a signature) is what the design rejects: a new field must count by itself.
- **T-6522 dependency.** Its `end_short` reads unbuilt track under a running line's end platform (`built_past`), so there trains *do*
  read an unbuilt record. Its `lines_touched_with` block (`anchors_covering(&der.moved)`, lines ending at those anchors) must read
  `moved`, the unbuilt pieces included. This plan moves that block into a helper (`lines_ending_over`) that both `lines_touched_with`
  and the gate call. If T-6522 lands reading built pieces only, the gate misses blueprint drawn under an end platform: stop and report.
- **Cousins:** stations on blueprint track, blueprint deletes and planned-line stop edits already take `commit_local`; they owe nothing
  too from now on. A branch that splits a built piece is a built change: answered, then owed as a station on running track is.

## Changes
- **net.rs:** `Touch` gets `built_edges`, `built_nodes`, `built_lines` (sorted in `take_touch`). `Derived` gets `built_moved`
  (sorted) and `built_crossings: bool`.
- **net/edit.rs:** `set_edge` (busway flag included), `set_node`, `set_line` compare as above. One helper per record kind,
  `built_view`, each destructuring its record with no `..`, so a new field fails to compile until someone decides.
- **net/stations.rs:** `set_station`, `set_station_spread`. **net/conns.rs:** `set_conns`.
- **net/derive.rs:** `Touch::is_empty` and `take_touch` list the new fields; `derive_with` fills `built_moved` and `built_crossings`;
  a built-only `ends_seen` beside the existing one, compared with `same_end`.
- **world/reroute.rs:** `merge_derived` merges the new Touch and Derived fields.
- **world/history.rs:** `commit_local` uses the gate and the no-owe branch; new `trains_read`, `rebuild_planned`, `lines_ending_over`;
  `lines_touched_with` calls `lines_ending_over`; `moves_no_train` goes.
- **wasm/draw.rs:** `add_route` calls `run_answered` instead of `run`. `run_answered` itself needs no change.
- **service/build.rs:** `same_build` takes `LineSvc` and `Run` apart with no `..` (each field compared or named as ignored).
- **invariants_tests.rs:** `test_skipped_trains_clean` (cfg test), called from `commit_local` where nothing is owed: every running line
  in the coarse `lines_touched` is `laid_afresh`, and the capacity's resources and users (`canonical()`, not rho or delay) equal
  `capacity::build` from the running services. If that capacity compare fails where the gate's reasons are all empty, check first
  whether master's whole path leaves the same capacity for that edit (drift from before), then report.
- **docs/architecture.md:** the paragraph "A station or a track delete is applied from what it touches": blueprint track too, and the
  rule that an edit changing nothing running trains read owes nothing.

## Readers, from a search (owner of each thing)
- `moves_no_train` (owner: history.rs, deleted): history.rs:568 only.
- `Touch` (owner: the setters; cleared by `take_touch`): net.rs:1068; derive.rs:10, :42; reroute.rs:718-727; store.rs:199; load.rs:286.
- `Derived` (owner: `derive_with`): net.rs:1100; derive.rs:76, :247, :355; reroute.rs:718; load.rs:287; history.rs:1480, :1491, :1495.
- `Owed.trains` / `owes_trains` (owner: `commit_local`): history.rs:582, :588, :600, :682; wasm/edits.rs:193, :271;
  app/src/workers/clockFollowUp.ts:90; tests answer_tests.rs:343, :500, :517; runrows_tests.rs:134; world_tests.rs:491.
- `take_settled_running`: wasm/edits.rs:292; answer_tests.rs:435-460; app clockFollowUp.ts:127, clock.worker.ts:777.
- `commit_local` callers: wasm/edits.rs:172; loop_tests.rs:204; stop_pass_tests.rs:431; world_tests.rs:490-509.
- `run_answered` callers: crossovers.rs:1687; links.rs:826; platforms.rs:904, :920; stations.rs:338; and now draw.rs `add_route`.
- `add_route` outside tests: app/src/workers/clockEdits.ts:196; bins branch_bench.rs:69, edit_fuzz.rs:288, frontier.rs:159,
  lanes_parity.rs:78-92. 1,803 calls in 125 files in all, mostly tests.
- `same_build`: build.rs:626, :638 (`laid_afresh`), :759; `laid_afresh`: service.rs:32, world_tests.rs:341.
- `anchors_covering`: stations.rs:1351; impact.rs:117; T-6522's `lines_touched_with` block.
- Setter call sites: world/ops.rs:521, :563, :569, :592, :630, :664, :723, :788, :875, :877 (`apply_raw`); load.rs, remap.rs.

## Deletes
- `TrackWorld::moves_no_train` (history.rs), its doc comment, and the claim in it that capacity is shared only along touched track.

## What the player will see
Drawing blueprint track shows up sooner on big saves: on her North America save the simulation's part of the click goes from about
430 ms to about 170 (an estimate; the bench gives the figure), the same for drawing on from a dead end or across a running line.
Nothing else changes for those clicks: the trains and trips stay as they were, since they read no blueprint. A branch off a running
line also answers at once and its trains follow right after, as a station on a running line's track already does. Following her
11-25 decision (DECISIONS.md, T-4272), such a click is never refused for money, the trains it needs are bought after it even below
zero, and the re-pricing of a split built piece (cents to $220) is not charged. Placing a station on blueprint track and deleting
blueprint track no longer do any work after their answer. No new player text. Changelog: one item, area track, "Drawing blueprint
track shows up faster on big saves".

## Not asked for
Nothing in the build needs her answer. One idea for her: with this landed, mending broken lines is most of what a blueprint click
still costs (about 120 of 170 ms on her North America save, 20 broken lines). Landing 7 covers it; it could go before landing 5.

## Edit time and derived state
- No whole-save scan added: setter compares are per record, the built-only ends compare runs on nodes derive already touches, the gate
  reads the touch lists, `rebuild_planned` builds only the planned lines touched. Gone: `moves_no_train`'s walk over every running
  line's path, and the whole path's 255 ms. Left for landing 7: `back_watch`'s `any_one_way` scan, `bus::lines_touched`.
- Derived state: none kept between edits. The built lists live in one edit's `Touch` and `Derived`; `merge_derived` carries them
  across an edit's batches and clicks owed together.

## Production files
- trainworld/sim/src/track/net.rs#Touch#Derived
- trainworld/sim/src/track/net/edit.rs#set_edge#set_node#set_line
- trainworld/sim/src/track/net/stations.rs#set_station#set_station_spread
- trainworld/sim/src/track/net/conns.rs#set_conns
- trainworld/sim/src/track/net/derive.rs#is_empty#take_touch#derive_with#ends_seen
- trainworld/sim/src/track/world/reroute.rs#merge_derived
- trainworld/sim/src/track/world/history.rs#commit_local#moves_no_train#lines_touched_with#trains_read#rebuild_planned#lines_ending_over
- trainworld/sim/src/track/wasm/draw.rs#add_route
- trainworld/sim/src/track/service/build.rs#same_build
- trainworld/sim/src/track/invariants_tests.rs#test_skipped_trains_clean#t5540_no_i0_dead_derived_across_edits_and_previews
- trainworld/sim/src/track/wasm/tests/answer_tests.rs#answered_edits_end_as_the_whole_path_does#the_next_edit_works_out_what_is_owed_first#a_shortfall_from_before_a_click_is_charged_as_on_the_whole_path#what_a_refused_edit_or_a_trial_worked_out_still_reaches_settle_owed#delete_station_track_answered_matches_whole_path (+ new tests)
- trainworld/sim/src/track/wasm/bus_tests.rs#buses_bought_after_a_click_are_named_as_buses
- trainworld/sim/src/track/wasm/t5466_tests.rs#track_click_queries_on_stale_runs_do_not_panic
- trainworld/docs/architecture.md

## Tests (what each must show)
Fixture: `line_and_blueprint()` in wasm/tests/answer_tests.rs (a running line on built track, blueprint 3 km north), twin `b` with
`set_answer_first(false)` and compared through `seen`, as T-4272's tests do. Built end: the West end of its line's track, past the
station. T-6522: copy `t6522_train_at_line_end_stands_only_on_built_track`'s fixture from wasm/tests/blueprint_tests.rs.
1. Open ground, on from a built dead end, across the running line: `owes()` is false right after each click, `seen` equals the twin's,
   and so after undo and redo of all three.
2. A click that mends a broken planned line: nothing owed, the line's rows equal the twin's.
3. A branch splitting the running line's built piece: `owes_trains()` true; after `settle_owed`, `seen` equals the twin's except the
   cash, which differs by exactly the twin's charge.
4. Blueprint drawn on under a running line's end platform (T-6522's shape): `owes_trains()` true and the stand moves back after
   `settle_owed`, equal to the twin.
- **Expected results this plan changes (decided here, for the orchestrator's yes in the launch).** Seven tests assert owed work on
  blueprint-only edits. Where the test is about owed-work mechanics, its click moves onto built track so it still owes; where it is
  about the blueprint edit itself, it flips to the new rule. Every `seen` compare with the twin stays.
  - answer_tests.rs `answered_edits_end_as_the_whole_path_does`: flip. Its stations and delete owe nothing: `!owes()`, `settle_owed()` false.
  - answer_tests.rs `the_next_edit_works_out_what_is_owed_first`: move the station onto the running line's track (2000, 0).
  - answer_tests.rs `a_shortfall_from_before_a_click_is_charged_as_on_the_whole_path`: rewrite to the new rule. The blueprint station
    buys nothing (`!owes()`, cash unchanged); a second click, a station on the running line (2000, 0), owes work and buys the shortfall
    with it; after both, cash, fleet and `seen` equal the twin's. The booking assert keeps the shortfall's -1 row, beside any rise of the line's.
  - answer_tests.rs `what_a_refused_edit_or_a_trial_worked_out_still_reaches_settle_owed`: move the click onto the running line's track
    (2000, 0), and read that line where it read `planned`. Add: the same station on the planned line's track owes nothing, and
    `dirty_lines()` holds the planned line right after the click.
  - answer_tests.rs `delete_station_track_answered_matches_whole_path`: `owes()` and `settle_owed()` are true for `run_edge`, false for `blue`.
  - bus_tests.rs `buses_bought_after_a_click_are_named_as_buses`: `construct_all()` after the route, then shorten the fleet, then the
    station on the now built piece (a recut built piece owes work), so the bus is still bought by owed work.
  - invariants_tests.rs `t5540_no_i0_dead_derived_across_edits_and_previews` (delete of blueprint `tail` under planned L2): flip. The delete owes nothing, and the same queries
    straight after it read no dead ids and L2 is not stale (this covers the no-owe branch's reads).
  - t5466_tests.rs `track_click_queries_on_stale_runs_do_not_panic`: `construct_all()` before the delete, so the runs are stale while owed
    as in her crash; the rest unchanged.
  - Any other test whose expected result changes: stop and report it.
- Tests that read services straight after a route click on running track may now see them owed: add `settle_owed()` after that
  click, as the game does (a setup change). If that spreads past answer_tests.rs and a few files, stop and send the list.
- Done command: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (the proof hook runs in every sim test),
  `npm run check --prefix trainworld/app`, `agent_cargo.py wasm` then `node trainworld/checks/boot-smoke.mjs --city nyc`,
  `node trainworld/checks/gates.mjs --change refactor`.
- **Stop rule (bench, by a builder under the core hold, tree and master back to back in one session):** on her North America save,
  7 clicks each of open ground, on from a built dead end and across built track (the timing script's shape): each kind's tree median
  below master's of the same session, and `owes()` false after every tree click. `edit_bench.mjs --only track --save nyc` and on her
  North America save: "track piece: shows" no worse than master's run of the same session. Budget row: Edit speed.

## Estimate and builder
About 95 min, Astra (gpt-6.3-astra; all of it is track code). Similar: T-6557 36.7 min (+178 lines, Astra), T-6462 20.8 min (+196,
Astra), T-6460 (+133, the stop clicks onto this path). This is about +300 lines over 12 files, the seven test changes above, and
the test setups after route clicks. If it runs long, split by landing: 4a the gate and the no-owe branch (stations and deletes gain at once), then 4b `add_route`
onto the answered path. Never 4b first: alone it adds trips and boarding work to built-end and across clicks.
Overlaps: t6522 (history.rs, build.rs: lands first), t6481 (conns.rs `clicked_ends`, draw.rs `branch_end`), t6518 (net.rs, reroute.rs
other items): compile risk only.

VERDICT: simplest
edit time ok
derived state: none
visible: blueprint clicks answer sooner; branches off running lines answer before their trains, as stations do

**Settled 12-15 mid-build (orchestrator 8):** test 1 uses a plain built end past an anchor station (line_and_blueprint's West node station splits built track on purpose); test 4 draws a blueprint extension of T-6522's far planned piece the player's way, not an Op::Edge replacement.
