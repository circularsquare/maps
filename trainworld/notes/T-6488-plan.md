# T-6488 plan: a waypoint is on one run, on the track clicked (goal Track 6)

**Call made mid-build, 12-18 20:55 (orchestrator, to t6488):** Design round done after the Opus review failed (artifacts/trainworld/claude-reviews/t6488-code-written.md): read the 'Design round 12-18' block at the top of notes/T-6488-plan.md; it overrides older sections. Make those changes (side switch rekeys waypoints in flip_right_hand's loop, vias_to_passing_run dropped there; one-way loops convert onto the partner run 0 passes; the both-ways test's new setup and expectation; the new side-switch test), and take the review's other findings that the block doesn't overrule. Then agent_cargo.py test --full, agent_cargo.py wasm, node trainworld/checks/held-saves.mjs, gates.mjs --change fix, and report. A failing test: fix your own code; ask before changing any other test's expected result or loosening a check.

**Call made mid-build, 12-18 21:31 (orchestrator, to t6488):** T-6485 is landing now and touched two helpers in wasm/vias_tests.rs (single_bypass_line, stop_twice_line_binds_waypoint_to_exact_hop_occurrence). Before your final test run, rebase: node trainworld/checks/agent-tree.mjs rebase t6488 (resolve conflicts, then agent-tree.mjs continue t6488).

**Call made mid-build, 12-18 21:58 (orchestrator, to t6488):** The landing's close check (Opus) refused T-6488: artifacts/trainworld/review/close-check-T-6488-2026-12-18.md. trackplat_tests.rs set_line got a 3-stop set_stops branch the plan didn't have, which works around the plan's stop rule for the t4035 tests. Take that branch out. The plan allows exactly one setup change for t4035: add a run-1 waypoint as setup. If that doesn't make them pass, stop and report what they expect and get, and your read of which is right; don't change the helper or the expected result. Then agent_cargo.py test --full, held-saves.mjs, gates.mjs --change fix, and report.

**Call made mid-build, 12-18 22:05 (orchestrator, to t6488):** Call made: read 'Mid-build call 12-18 (t4035)' at the top of notes/T-6488-plan.md. Keep set_line with only the run-1 waypoint setup (no set_stops branch). In both t4035 tests the second set_line now returns 0 and platforms_at(&a, m, id).1 == vec![true, true] (s for m in the anchor test), message 'a stop at M is made on a platform track, never the two-way one'; every other assert stays. Then agent_cargo.py test --full, gates.mjs --change fix, and report Fate: done (held saves passed on this production code already).

**Call made mid-build, 12-18 22:24 (orchestrator, answering t6488's question 1):** (2): the fault is in platforms_at reading the first pass-through. Make it read the occurrence where the run stops at n (not one where it passes), so both t4035 asserts stay exactly as the call wrote them. If platforms_at has readers outside tests, check each still means 'where it stops' and name them in your report. Question: "In t4035_anchor_on_three_tracks, the second set_line returned 0 as expected, and t4035_station_on_home_piece_on_three_tracks passed (1078 of 1079 tests passed), but platforms_at(&a, s, via_stop).1 returned [false, false] instead of [true, true]. Why: platforms_at uses run.nodes.iter().position(|&x| x == n), which inspects the FIRST pass-through of anchor s (on slot 0, the two-way track, before reversing to stop at s on slot 1/2). Options: (1) check platforms_at(&a, s, via_stop).0 == 2 in t4035_anchor_on_three_tracks (proves both platform resources at s are used, on slots 1 and 2, never slot 0)"

## Mid-build call 12-18 (t4035)
**The new route follows the rules and is not a regression. The old expectation rested on the removed return copy.**
- On master, one click on the two-way track (slot 0) bent both runs, through `hop_vias`'s copy. Neither run could then
  reach a platform at M, so the line was refused (`OneTrackStop`). Now each waypoint is on one run only. The second
  waypoint (run 1, hop after M) is a set stop, and M is a set stop. The router meets both with partway reversals: it
  stops at M on a platform track, then goes back to slot 0. A normal line may take a partway reversal when it is the
  quickest way (track-rules "What the player set stays" and its first bullet). The `no_partway` retry in
  `route_via_cand` is master's code. T-6488's only part is that the copy no longer pins run 1.
- What T-4035 tests is that a track with no platform has no stop at M, and that still holds: the accepted line stops
  at M only on slots 1 and 2. So the expectation changes to match the rule, by her 12-18 call (one waypoint, one run).
- **Setup:** `set_line` keeps the plan's one setup change, a run-1 waypoint on slot 0 when `slot == 0`. Don't add the
  three-stop `set_stops` branch.
- **New expectation, `t4035_station_on_home_piece_on_three_tracks`:** the second `set_line(&mut a, &[ns[0], m, ns[4]],
  ps[0], 0)` returns 0, and `platforms_at(&a, m, id).1 == vec![true, true]`. Each run stops at M at a stop point, which
  only slots 1 and 2 have there. The message becomes "a stop at M is made on a platform track, never the two-way one".
- **New expectation, `t4035_anchor_on_three_tracks`:** the same, with `s` for `m`.
- Every other assert in both tests stays, `past`'s `(0, vec![false, false])` included.
- Not reopened: whether a double-reversal detour is a route a player wants is the router's general question, not this
  task's. File it as a follow-up only if she asks.

## Design round 12-18 (after the code review, artifacts/trainworld/claude-reviews/t6488-code-written.md)
The built code in tree t6488 stays except for the three points below. These override the sections further down
wherever they disagree. R25 and R53 keep the wording she approved: nothing below changes what they say.
- **Side switch: a waypoint follows its run (review's change 1, accepted).** `flip_right_hand` no longer calls
  `vias_to_passing_run`. In its existing rekey loop, each waypoint on one-way track takes the key `Network::rekeyed`
  gives an entry on its track run the way that track ran before the switch (the opposite of its way now). It keeps
  its run, hop and order. Two-way and unpaired tracks keep their key, as path entries do.
  - Why: it is the mapping path entries already get (T-4033), so it is one rule. It needs no return run, which breaks
    the circle in findings 1 and 2: there, the return the waypoints blocked was used to pick their run. It covers lines
    that run once. Keeping the track would take two rules (switch the run, rekey the loops anyway).
  - How it fits her rule: the switch mirrors the whole world, so the line and its waypoint move together. Like an
    exact stop, the waypoint stays on its one run. Player-visible change from this plan's "What the player will see":
    after switching sides, a waypoint stays with its direction, on the track that direction now uses. Ack to her.
- **Load: a one-way loop's old waypoint takes the partner its run passes (review's change 2, accepted for loops only).**
  `vias_to_passing_run` keeps its first rule for two-run lines: the waypoint moves to the other run and keeps the
  clicked track. On a line that runs once there is no other run. There, a waypoint that run 0's stored path misses on
  its key, but passes on its key's partner in the same hop, takes the partner's key.
  - Why: the loop has one run and that run can't pass the clicked track against its way. The other choices are a line
    that breaks at its next edit, or a dropped waypoint. Taking the partner keeps the line running as the old save ran
    it (her 12-14: old saves test only conversion). On two-run lines the other run keeps the exact track, so they don't
    get the partner fallback.
- **`t6488_both_ways_pair_runs_on_the_clicked_track`: the test's expected result was wrong (review's point 3).** On
  master a both-ways track is its own partner, so master never passed it on the other track. Under R53 the code is
  right. New setup and expectation: take the clicked key from run 1's stored path on `main`, then free-click it.
  Expect `run` 1 and both runs' paths as before the click. On master the copy also sent run 0 through it, so the test
  still tells master from this change.
- **Tests added:**
  - `t6488_a_side_switch_keeps_each_waypoint_on_its_run`: `double_line` with one waypoint on each run's own track, then
    `flip_right_hand`. Expect each waypoint still on its run, on the key its run's path now uses, and the line running.
  - The old-save test gains a one-way loop case if `test_util::scenes` has a double-track loop to copy. If there is
    none, skip it and say so. The side-switch test already covers the partner mapping.
- **Unchanged:** every other expectation listed in "Tests". The `cycle_vias` assert in R53's test, the setup changes
  from `detour_slot`, the R25 and R53 rows, and the rest of the diff.
- **Production files change:** `world/load.rs#reload_with#flip_right_hand` (rekey waypoints in the loop, drop the
  call after it); `vias.rs#vias_to_passing_run` (the runs-once fallback, and its doc no longer names the side switch);
  `wasm/vias_tests.rs`. Docs: in track-and-service.md "Waypoints", the side switch sentence becomes "follows its run".

**Her OK 12-18 (a-2026-12-18-41):** "yup rules look fine": R25 and R53 as worded below. No direction arrow on waypoints ("dont think we need the waypoint arrows").

**Calls before build (orchestrator 19, 12-18 20:35), from notes/T-6488-check.md (PASS WITH FIXES); these override the plan below:**
1. `reload_with`: call `vias_to_passing_run` after `keep_backs` (before the writer pass), so pre-LBP1 saves and lines with no
   stored back run are covered.
2. `flip_right_hand`: call `vias_to_passing_run` after its `self.reload()`, outside `if rekeyed` (flipped one-way single-track
   bypasses too), and `self.reload()` again if it changed any line, before the broken-line re-route.

Replanned 12-18 on her call, which replaces the return-copy plan (and its check, notes/T-6488-check.md): "of course a
waypoint should use the exact rtack you clicked ... the waypoint is not supposed to affet the other direction. the
waypoint goes at a specific spot in the exact order, and only affects one run. it shouuld work just like an exact stop,
which also only goes on one run." Written against master 5bf670f98. Nothing here was run. One landing, Neon, 60-75 min.
No goal is made less true (below).

## What master does today
- A waypoint is stored once: `Via { piece, key, s, hop, hop_idx, run }` in `LineData::vias`. Three readers stretch it:
  - `Network::via_hits` counts a path entry on the waypoint's track **or its partner**, so a run can pass it on the
    other track of the pair (T-6689's requested 0/2 that became 3/1).
  - `Network::hop_vias` copies a run-0 waypoint with a partner onto run 1's mirror hop (the return copy), so one click
    bends both runs.
  - `via_slot` (wasm/vias.rs) tries run 0 first on a paired track and prices the return only if run 0 finds nothing. A
    click on the track run 1 uses was stored as run 0 and passed by run 0 on the partner. Old saves hold such waypoints.
- **Exact stops already work the way she wants.** A `RunStop` lives in one run's list (`LineData::runs[r]`), the router
  gets it as that run's `CycleInput::exact[r]` only (`append_layers`, net/cycle.rs), and it names its own platform.
  Waypoints already reach the router per run too (`CycleInput::vias[r]` from `cycle_vias`); only the copy and the
  partner hit make them leak.

## Simplest model and invariant
**Invariant: a waypoint belongs to its `run` alone, and only that run's path passing its own track (`key`), in its hop,
counts as passing it.** The direction follows from the track: on one-way track only the run going that way can pass it.
- `via_hits`: own key only.
- `hop_vias`: returns only the waypoints of the run asked for. The opposite-run branch (the return copy) goes.
- `via_has_partner` becomes `via_two_way`: the waypoint's own compiled track runs both ways. "Has a partner" only
  mattered for the partner hit. Its readers keep their meaning in the new terms: `hop_vias` flips a reversed hop within
  the run only on two-way track, and `set_via_runs` applies R52 to every one-way waypoint, a double's included (today
  only unpaired ones; a paired one leaned on the partner hit).
- `via_slot`: prices both runs' hops for every free click (`try_return` and `try_return3` become `!one_way_loop`; the
  `has_partner` gate goes). On one-way track only the run going the track's way can hit it, so that run is stored. On
  two-way track both can, and the quickest round trip wins, run 0 on ties (R53 as it reads). A waypoint row
  (`add_line_via_at`) keeps its row's run.
- **Old saves: a one-time fix on load.** `Network::vias_to_passing_run` (new, vias.rs): a waypoint its own run's stored
  path doesn't pass on its own track, while the other run's stored path does, moves to that run, at the hop that path
  passes it in. Called from `TrackWorld::reload_with` when `load`, before `keep_backs`, written with `set_line` like
  the load repairs beside it.
  - Why on load and not a read rule: which run passes a track is only known from the stored paths, and reading it on
    every edit would move a set stop on a broken line (her 12-09: nothing automatic moves a set stop).
  - Why no save level: on a save made on this build it finds nothing, since `via_slot` stores a waypoint only on a run
    whose routed path passes it on its own key, and a stored path keeps that key.
  - The loaded save runs its lines as before: the waypoint moves onto the run whose stored path already passes it, so
    no path changes. One whose two runs both passed only partners (T-6689's shape) stays, and its line's next route puts
    the run on the clicked track.
- **Running side switch.** `TrackWorld::flip_right_hand` turns every one-way track round, so a waypoint's track then
  carries the other run. It calls `vias_to_passing_run` after its rekey reload: the waypoint keeps its track and joins
  the run that now uses it. Without this, a side switch would break every line with a waypoint on double track.
- `vias_now`'s `resolve` closure is lifted into `Network::via_in_run` (where a run's stored path passes a waypoint), so
  `vias_now` and `vias_to_passing_run` share one reading.
- **Why nothing simpler works:** own key alone (no `via_slot` change, no load fix) breaks every old waypoint clicked on
  the return's track at its line's next edit, and a click on the return's track would still try run 0 first and be
  refused. Keeping the copy with direction-aware hits keeps one click on two runs, which she ruled out.
- **Precedence:** player act (the clicked track, the clicked row's run) over the quickest automatic choice.
- **Track rules: 0 rows added, 0 removed, 2 rewritten (R25, R53).** R52 keeps its words; its "one-way waypoint" now
  covers a double's tracks too, the only reading once a waypoint has no partner.
  - R25 old (12 words): "A train passes each waypoint in order, on the waypoint's own track."
  - R25 new (21 words): "A waypoint is on one run; that run passes it in order on the waypoint's own track, like an exact stop."
    Code column adds `via_hits`, `hop_vias`; Check column adds the two t6488 click tests below (4 named).
  - R53 old (28): "A free click picks the quickest round trip (run 0 wins double-track ties), but a waypoint added from a waypoint row goes right after it in that hop."
  - R53 new (27): "A free click picks the quickest round trip (run 0 wins ties), but a waypoint added from a waypoint row goes right after it in that hop."
    On one-way double track there is no tie left: only one run can pass a track.

## Changes (paths under trainworld/sim/src/track/)
1. **vias.rs** `via_hits` (own key; doc comment states the rule), `via_has_partner` renamed `via_two_way` (own
   track's way holds both bits), `hop_vias` (opposite-run branch and its doc lines go; reversed flip on `via_two_way`),
   `set_via_runs` (`!via_two_way` for R52; the runs-once move onto run 0 for two-way ones), `vias_now` (calls
   `via_in_run`), new `via_in_run`, new `vias_to_passing_run`. Module doc: no "or its partner".
2. **wasm/vias.rs** `via_slot`: the two return gates and `has_partner` go; its doc says both runs are priced.
3. **world/load.rs** `reload_with` (call on load), `flip_right_hand` (call after the rekey reload).
4. **capacity/tests.rs** `a_flat_crossing_is_held_per_track_on_a_wide_piece`: the comment "Even an exact hop can match a
   waypoint's partner track" goes (no longer true; its asserts are what the fix makes true).
5. **docs/track-rules.md** R25, R53 as above. **docs/track-and-service.md** "Waypoints": drop "or that track's
   partner", the flip onto the return's mirror hop, and "trying run 0 first ... move both ways together"; say a
   waypoint is passed by its own run on its own track, both runs are priced for a free click, and old saves and a side
   switch move a waypoint onto the run whose path passes its track.

## Readers, from a search (owner first)
- `via_hits` (vias.rs:104, owner vias.rs): net/cycle.rs:449 (`past_vias`, the router's layers), perdir.rs:585
  (`partner_back`'s explicit run-1 waypoints), runs.rs:140 (`serve_walk`), vias.rs:127 (`path_hits_vias_in_hop`, used
  by `via_slot`), vias.rs:305 (`vias_now`). All pass a stored target; none needs editing.
- `hop_vias` (vias.rs:163, owner vias.rs) through `cycle_vias` (net/cycle.rs:1302): net/cycle.rs:127
  (`CycleInput::of`), net/cycle.rs:1074, runs.rs:835 (`settle_auto`), wasm/platforms.rs:616. All want one run's
  targets; they get fewer, none needs editing. Never stored.
- `via_has_partner` (vias.rs:79): vias.rs:193 and :214 (`hop_vias`), :265 (`set_via_runs`), wasm/vias.rs:247
  (`via_slot`), wasm/vias_tests.rs:288 and :585 (renamed call; asserts stay true: a one-way bypass is not two-way, a
  two-way single track is).
- `Via::run` (owner `LineData::vias`, written by `via_slot`, `set_via_runs`, now `vias_to_passing_run`): perdir.rs:568,
  :578; save/blocks/mid.rs:850, :896 (`LRW1`), :1309, :1320, :1376 (`LRW2`); wasm/lines.rs:949;
  wasm/platforms.rs:509, :512 (`split_via_hop`); wasm/vias.rs:137, :145, :152 (`line_vias` for the app). They read a
  run that is now always the run passing it; no edit. The app reads `line_vias` rows as before: no app change.
- Unchanged: `partner_entry` / `partner_back` (the joined return is still the return's automatic choice when it holds
  no waypoint), world/remap.rs:358 and wasm/copy.rs:358 (carry piece and key, not run).

## Deletes
- The partner clause in `via_hits`; the opposite-run branch of `hop_vias`; `has_partner` and the gates on it in
  `via_slot`; `via_has_partner` (renamed); the stale comment in the capacity test; the doc text listed in change 5.
- No rows; no switches or probes added.

## What the player will see
A waypoint is one direction's, like an exact stop. Click the track the trains coming back use and the waypoint is the
return's: the outward trains keep their own way. Before, that click also pulled the outward trains through, on the
other track of the pair. On single track or a passing loop, only the waypoint's direction is sent over it; the other
direction takes its quickest way, where before both were sent through. In the Exact Stops panel the waypoint sits in
its own direction's list. In an old save, a waypoint clicked on the return's track shows in the return's list from the
first load, and the line runs as before. After switching the running side, a waypoint stays on its track and belongs
to the direction that now uses it. Reversing a line's stops on double track moves a waypoint to the direction that
passes it the right way, as on one-way single track.

## Not asked for
None in the build. Idea for her: a small arrow on a waypoint's dot showing which direction it belongs to, since one
click no longer bends both. Out of the build unless she says yes.

## Goals
- **Track 6:** truer: a waypoint keeps the track picked through edits, a side switch included.
- **Track 3, 4, 9 and Lines 2:** untouched. No new refusal of track or stations. A waypoint row's click on track
  running against its run is refused where no route passes it, as today for one-way single track.

## Edit time and derived state
- A free click or hover (`via_path` runs `via_slot` dry) on paired track now prices the return's hops too, as a click
  on unpaired one-way track already does, bounded by the best found so far (`ub`). No scan in a loop, no cache skipped.
- Load and side switch: one `via_in_run` per waypoint on lines with waypoints, the same reads `vias_now` does after
  an edit. Nothing per edit.
- **Derived state: none.** `run` is stored; `cycle_vias` is made fresh per route, now without copies.

## Tests (wasm/vias_tests.rs; fixture `test_util::scenes::double_line()`)
Write the first before the fix and show it failing on master.
- **`t6488_a_click_on_the_return_track_is_the_returns`:** free click (`add_line_via`) on the track of `main` run 1's
  stored path uses (key from `back_path`, `slot_of`). Expect `run` 1 with run 1's hop, run 0's path as before the click,
  run 1 passing `main` on that key. Then reverse the stops (`set_stops`): expect it on run 0, the line running and run 0
  on that key. On master it is stored as run 0.
- **`t6488_both_ways_pair_runs_on_the_clicked_track`:** both tracks of `main` set both ways (`set_tracks_way`, as the
  T-4034 fixture does). Click the track run 0 doesn't use: expect run 0 on it in `main`. On master run 0 stays.
- **`t6488_an_old_return_track_waypoint_loads_on_the_return`:** conversion only. Click as in the first test, then
  rewrite the stored waypoint as an old build stored it (run 0, hop reversed, mirror `hop_idx`), save, load. Expect the
  loaded waypoint equal to the run-1 one and both paths as saved.
- **R53's `a_waypoint_on_double_track_stores_a_joined_return`:** its five asserts stay (it clicks run 0's own track, so
  run 0 and the joined return still hold). By her word it gains one: run 1 holds no target for it (`cycle_vias` of the
  return's stops is empty). That is the copy going.
- **Expected to need a setup change:** on master's default ways (right-hand, two tracks: slot 0 runs b to a,
  `compile::default_way`) slot 0 of `detour_line`'s pieces is the track run 1 uses, and these tests click it for run 0:
  `waypoint_row_insertion` (run 0 pass), `waypoint_row_keeps_plain_stop_order`,
  `a_waypoint_moves_the_route_and_the_save_keeps_it` (also E5's test). Each clicks the slot running its run's way
  (`slot_ways`); the slot number the last one reads back follows. That is setup, not a changed result.
- **May move, check:** `t6910_via_path_is_the_click`; trackdraw_tests.rs `t4034_the_app_is_told_each_entrys_track`
  (L0 and L1 returns on their two-way track); trackplat_tests.rs `t4035_station_on_home_piece_on_three_tracks` and
  `t4035_anchor_on_three_tracks` (`past` on the two-way track); her_cases_tests.rs `her_r5_a_taken_waypoint_is_placed`;
  `t6022_one_way_by_track_loop_with_forward_via_stays_running` (two-way click, run 0 by tie). Where a test meant one
  waypoint to pin both runs, it adds a return-run waypoint on the same track (`add_line_via_at`, run 1), as a player
  now would.
- **Stop rules:** any other test whose expected result changes, or one above that a setup change doesn't fix: stop
  and report expected, got and your read. A held-saves line that changes: stop, name the save, line and waypoint.

## Done command and budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (moves routes)
- `node trainworld/checks/held-saves.mjs` (touches the load path; expect no change)
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim". No WASM build, no app change. One changelog item (lines, `--fix`): a waypoint is one
  direction's; trains going the other way take their own quickest way.

## Production files
```
trainworld/sim/src/track/vias.rs#via_hits#via_has_partner#via_two_way#hop_vias#set_via_runs#vias_now#via_in_run#vias_to_passing_run
trainworld/sim/src/track/wasm/vias.rs#via_slot
trainworld/sim/src/track/world/load.rs#reload_with#flip_right_hand
trainworld/sim/src/track/wasm/vias_tests.rs
trainworld/sim/src/track/capacity/tests.rs#a_flat_crossing_is_held_per_track_on_a_wide_piece
trainworld/sim/src/track/wasm/trackdraw_tests.rs#four_tracks
trainworld/sim/src/track/wasm/trackplat_tests.rs#set_line
trainworld/sim/src/track/her_cases_tests.rs#her_r5_a_taken_waypoint_is_placed
trainworld/docs/track-rules.md
trainworld/docs/track-and-service.md
```
- The last three test files only if they move. **Clashes:** world/load.rs and vias.rs are shared with nothing running
  per the launch list; T-6485 edits two helper calls in wasm/vias_tests.rs (text rebase, either order). No save.rs.

## Estimate
T-6486 (a stored-pick reader fix, +26/-25) took 22 min Astra; T-6040's waypoint run fix was +164/-71. This is about
60 production lines in three files, three tests and a few setup fixes, plus a held-saves run: **60-75 min, Neon.**

VERDICT: simplest
