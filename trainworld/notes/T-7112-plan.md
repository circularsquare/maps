# T-7112 plan: lines turn back on a crossover between split singles (Berlin, Friesenstrasse)

Planner p7112, 12-19, read-only, against master af8f0a26b. Cause: notes/T-7112-diagnosis.md (both rounds). Probes: artifacts/trainworld/scratch/d7112/, d7112b/, p7112/ (`mark56.json`: neither her drawn crossover 318 on day-56 nor 294 on day-55 carries the stored crossover mark, so the code knows them only by shape). Revised after Neon's check (notes/T-7112-check.md, PASS WITH FIXES): both gaps are real, fixed under "Simplest model" (1) and (2), with a scene test each. Paths are under `trainworld/sim/src/track/` unless they start otherwise.

**Differs from the diagnosis's proposal (1):** it said "a crossover single casts no vote in `link_vote`". That is not enough. At the crossover's node the through track's own halves (316 and 290 on day-56) end their runs too, and each votes "both ways" because the other half is a single (`link_vote` reads every linked single as two-way). So the fix is one level up: the crossover's node no longer ends the run.

## Simplest model and invariant
- **Invariant:** turning back through a crossover depends only on the tracks the train runs against, and laying or deleting a crossover changes no other track's way.
- **(1) Ways (`ways.rs`).** A single's automatic way comes from the ends of its run. Today a run ends at any node with 3 track ends, so a crossover cuts the run under it in two. Each half's crossover end votes "both ways", and the chain flips two-way. New: where a node has exactly one crossover end and the two other ends lie across from each other, the run carries on through it. The crossover is a run of its own, two-way as now.
  - **What counts as a crossover here:** `stub_crossover(s, 0)` (stubturn.rs, already the identity for line cleanup in wasm/turns.rs `path_crossover`), plus one test: the crossover's two ends lie on different tracks. At end X0, take the other single that leaves X0 on the crossover's own side (on day-56 at 355 that is 316 beside 318), and follow it through nodes with 2 ends (a station on it included) to the first node that doesn't have 2. If that node is the crossover's other end X1, it is a leg of a loop, not a crossover.
    - This catches a passing loop of one piece a side (the other leg reaches X1 at once) and a bypass beside a side platform, the T-3672 shape (the other leg runs through its station node to X1). Both legs of either stay as today, one-way where the line is (Neon check, gap 2; the first wording, "the pairs share no piece", missed the bypass).
    - Remaining shape it misreads: a loop whose other leg has its own branch partway, where the walk stops at that branch. With a bare siding there, the ways come out as today (today's `group_ways` already gives up on a bare end). With anything else there, the loop may turn two-way. That shape is rare, and `held-saves.mjs` shows it if a held save has it.
    - Cost: one walk per crossover check, along the single to its next node with other than 2 ends.
    - The stored mark (`Tracks::is_crossover`) can't be used: her drawn crossovers don't carry it, and tail merges do.
  - Any other node (a 4-way node, two crossovers at one node, a real branch) is handled exactly as today.
- **(2) Stub turns (`stubturn.rs`).** `stub_track` lets a single into a stub turn only when it runs one way. So a wrong-way leg that passes a two-way single (her 293) is never built. New: any track lines run on (`line_slots` count above 0) can be walked. `stub_for_walk` already counts only the one-way pieces as wrong-way legs, as its comment says. `stubs_use_single` must then not mistake a two-way single on the leg for the crossover, in either direction (Neon check, gap 1). It walks the path backwards, as pairs (p, q) where q follows p:
  - **The move between W and its crossover** (`stub_w(p, q)`, or a shunt) decides, whether or not p is itself a single. Going backwards into it from the crossover side, with q the crossover and p a two-way piece of W (arrival flavour), it sets `HasSingle`. Today the `if single` branch catches that pair first and resets the walk to `Normal`, then the turn at R finds `NeedsSingle` and the path is refused. Reached from a wrong-way leg (far flavour), it clears `NeedsSingle`, as now.
  - **A move along W** (`stub_move_ok(p, q)`, other than that move and other than the turn at R, `turns_back`) keeps the state, `NeedsSingle` or `HasSingle`, whatever the pieces' track count. That way the two-way singles on W (293, 296) neither end a leg nor stand in for its crossover.
- **Why nothing simpler works:**
  - Fix (2) alone may well make her clicks work: once the chain flips two-way, the stub walk could pass it. But laying the crossover would still flip her one-way side tracks to two-way. That breaks R12 and goal T2, and it is what she saw on day-56.
  - Pinning the old ways when a crossover is laid repairs derived state, needs undo bookkeeping, and breaks "Use automatic way".
  - The simplest model in principle is "no branch ever changes a track's way; wrong-way moves are stub turns". That would re-derive every junction in every save, and which leg carries on at an unlinked junction is not stored. Too big for a P1 fix (see "Not asked for").
- **Planner side:** no change. `plan_crossovers_for_edit_inner` checks the line on a sketch after laying its crossover. With (1) the lay no longer flips ways, so the `LinePath` masking on day-56 has nothing left to show. `turn_room`'s `mate` stays blind to crossovers between singles. `split` (T-6889's `lay_past_split`) is the path that lays one there, and with (2) its cycle closes.

## The general fault and where else it bites
Whether a train could turn back depended on the stored way of single pieces, and laying a crossover changed those ways. Every shape below is covered by the same two changes, with no case code:
- a double splitting into singles at a terminus, the singles two-way (day-55) or one-way by the automatic way (day-56): (2), (1);
- a two-way single branch into a one-way double's end station: (2);
- a two-way single between a crossover and a platform: (2);
- any crossover, the player's or the planner's, laid across two automatic one-way singles, or from a double's track to a single: (1).

## Track rules (docs/track-rules.md): 0 added, 0 removed, 0 reworded
R12 already says no track's direction changes to let a train turn, and precedence 2 keeps existing tracks as they are. So "a crossover is not an end" in R55 is the only sane reading of rules already there (her 12-16). The code read R55 wrongly. Only the Code and Check columns change:
- **R12** (wording unchanged: "Setting a track's direction changes only its direction without re-laying track or changing its joins; no track's direction changes to let a train turn."). Check: + `wasm/mend_tests.rs` `t7112_her_day56_crossover_changes_no_way`.
- **R55** (unchanged: "Track direction is player-set or automatic: singles follow their ends, and 2+ tracks keep their laid direction."). Code: + `ways.rs` `run_through`, `crossover_across`. Check: + `wasm/turns_tests.rs` `t7112_crossover_keeps_automatic_leg_ways`; `wasm/oneway_tests.rs` `t7112_passing_loop_keeps_its_ways`, `t7112_bypass_keeps_its_ways`.
- **R73** (unchanged: "A train running against its track's way goes at most 40 km/h once more than 450 m from where it turns back."). Its one-way-single limit lived only in code and goes. Check: + `t7112_her_day55_turns_at_her_crossover`, `t7112_two_way_legs_turn_at_the_end`.
- **R80** (unchanged). Check: + `t7112_her_day55_lays_a_crossover`, `t7112_her_day56_gets_an_auto_crossover`.
- **R27, R1**: wording and columns unchanged. Both already say turning depends on tracks.

## Why the old her-save tests missed it, and the practice fix
- `t6822_her_friesenstrasse_turns_at_her_crossover` and `t6889_her_friesenstrasse_gets_an_auto_crossover` rewrote her day-48 save before testing (`set_edges_oneway`, the five singles pinned one-way). Her save has them two-way. No player can pin ways piece by piece: the game sets a way on the double or quad, and singles follow automatically. So both tests checked a layout she never had, and the pinning hid the flip in (1).
- Both are `#[ignore]`d because the save sat in `artifacts/`, which git ignores. The T-6822 plan check flagged this and settled for "run by name". About 19 track landings since never ran them. T-6668 then removed v0.4 turning, which had been carrying two-way singles, and nothing tested them.
- **Fix:** her saves are checked in under `trainworld/checks/fixtures/` (tracked, and already left out of the open-source copy, export.py EXCLUDE). Her-save tests load them as stored, change nothing before the act under test, and are not ignored, so the full suite and every landing run them. One line saying so goes at the top of "Her saves" in docs/test-scenes.md, and both saves are listed there.

## Goals (GOALS.md)
- Serves **T2** "Laying or deleting a track only affects that track." (a crossover no longer flips the ways of the tracks it joins) and **T3** "Trains run only on the track you can see, and turn back only where that track lets them."
- **T8** (fewer rules): no row added. A hidden limit in code is gone.
- **Performance 1** "The wait after an edit grows with what the edit touches": see Edit time. No goal is made less true.

## Changes
- **ways.rs**
  - New `Network::crossover_across(s)`: as in the model, built on `stub_crossover(s, 0)` plus the shared-piece test.
  - New `Network::past_crossover(n, here)`: at a node with 3 ends, exactly one of them a `crossover_across` single other than `here`, and the other two on opposite sides, the end `here` carries on to. None otherwise.
  - `run_through`: steps where a node has 2 ends (as now) or `past_crossover` gives the next end. A `crossover_across` piece takes no step and is never stepped onto: it is a run of one.
  - `single_junction`: false where `past_crossover` applies, so `run_group`, `group_ways` and `merged_leg` see one run.
  - `flip_reversals`: its union steps through the same nodes, so the set-way run it reverses is `run_through`'s.
  - Doc comments: `derive_ways` ("both ways where it meets ... a crossover"), `run_through`. `track_trace` is unchanged. Its comment "on single track it is `run_through`'s run" becomes "the run between branch points, crossovers included".
- **stubturn.rs**
  - `stub_track` goes. `stub_at` and `stub_walk` test `count > 0` (busways still out, as the T-6822 check required).
  - `stubs_use_single`: the change described in (2).
  - Module doc: "W follows a track, including a one-way single" becomes "W follows a track, any single included".
- **wasm/tests/scenes.rs**: `one_way_legs` becomes a call of a new `legs(a, west, east, x, gap, ways)`. Way 0 leaves a leg automatic, as the game does when the player sets none. The existing callers are unchanged.

## Tests (each says what it must show)
- **mend_tests.rs**: `t6822_*` and `t6889_*` are replaced by four tests on her fixtures, loaded as stored. A shared helper loads a fixture and finds Friesenstrasse and Golssener Strasse by name.
  - `t7112_her_day55_turns_at_her_crossover`: auto off. The new line Friesenstrasse then Golssener Strasse is added and not broken. Its path uses her crossover 294 and a wrong-way leg on 292. Every track's way is unchanged (`all_ways`).
  - `t7112_her_day55_lays_a_crossover`: after deleting 294, auto on. Added, one new crossover on the path, every way unchanged.
  - `t7112_her_day56_gets_an_auto_crossover`: auto on, added with an automatic crossover, every way unchanged. Auto off: an offer (`NeedCrossovers`), not `LinePath`.
  - `t7112_her_day56_crossover_changes_no_way`: draw 354 to 355 by `add_route` as the probe does. Every way is unchanged, and with auto off the click is accepted over the drawn crossover.
- **turns_tests.rs**, on `scenes::legs` laid as in `t6889_turnback_laid_across_split_singles`:
  - `t7112_crossover_keeps_automatic_leg_ways`: legs automatic. Laying the crossover keeps both legs one-way, and the line turns.
  - `t7112_two_way_legs_turn_at_the_end`: legs set both ways. The line turns back over a crossover through them into the one-way double's end platform, with a wrong-way leg only on the double.
  - `t7112_arrival_turn_over_a_two_way_single`: the same scene, with the crossover behind the platform, so the turn is arrival flavour. The train comes in on the platform track's own way, turns, and runs wrong-way back over the double, then over a two-way single, onto the crossover. The stub table holds that turn, `stubs_use_single` accepts the line's path, and `check_line` passes. Pin the shape by the stop's arrival side, so the router can't choose the far flavour instead.
- **wasm/oneway_tests.rs**, scenes drawn the game's way, with a one-way double at each end so the singles take their way automatically:
  - `t7112_passing_loop_keeps_its_ways`: a single line with a passing loop, one single piece a side. Both legs are one-way along the line, the same as today (assert the values), and neither reads as `crossover_across`.
  - `t7112_bypass_keeps_its_ways`: the T-3672 shape, a bypass single beside a side platform whose other leg runs through the station node. The bypass is one-way, the same as today, and is not `crossover_across`.
- **Stop rules:**
  - A day-55 test still refused after both changes: stop and report the refusal kind and the check that decides it. Don't widen into `turn_room`, `mate` or propose.rs.
  - An existing test's expected result changes (passing loops, `group_ways`, stub tests): stop and ask, per CLAUDE.md.
  - `held-saves.mjs` reports a line or way change: stop and report the save, the lines and the pieces whose way changed. No re-pin.

## Readers, from a search
- `stub_crossover` (owner stubturn.rs): stubturn.rs:82 (def), :123; pair_walk.rs:16; wasm/turns.rs:19; wasm/mend_tests.rs:107; wasm/turns_tests.rs:746. It gains ways.rs as a reader and its own behaviour is unchanged.
- `stub_track` (stubturn.rs:193, deleted): :201 `stub_at`, :313 `stub_walk`.
- `run_through` (ways.rs:352, owner ways.rs): ways.rs:503, :521, :534. wasm/beside.rs:363 is a separate function of the same name and is untouched.
- `single_junction` (ways.rs:513): ways.rs:493, :529, :572. `run_group`: bundle_ways.rs:213 (old-save step `store_old_votes`), ways.rs:252 (`pin_station_runs`), :417. `run_ends`: bundle_ways.rs:222; ways.rs:451, :507, :527, :566, :568, :591.
- `flip_reversals`: world/load.rs:749.
- Derived single ways (`edge_infer`, read through `edge_way` everywhere): same owner and pass, so only the values change. Not stored in saves (ways.rs, net.rs, net/store.rs, net/edit.rs, bundle_ways.rs, wasm/oneway.rs), so old saves re-derive at load: `held-saves.mjs` is required.

## Deletes
- `stubturn.rs` `stub_track` and its rule "a single joins a stub turn only when it runs one way".
- `mend_tests.rs` `t6822_her_friesenstrasse_turns_at_her_crossover` and `t6889_her_friesenstrasse_gets_an_auto_crossover`: their `set_edges_oneway` rewrite, `#[ignore]`, and the artifacts/ day-48 path with its `T6822_SAVE`/`T6179_SAVE` override. Day-55 has the same shape.

## What the player will see
On her Berlin save, a line from Friesenstrasse to Golssener Strasse turns back over her crossover between the two singles, whether they run both ways or one way. With the crossover deleted, the game lays one itself, or offers it with automatic crossovers off. Drawing or deleting a crossover no longer changes the way of the tracks it joins: one-way side tracks keep their arrows. At Golssener Strasse the line still turns with a long wrong-way stretch (about 430 m in the probe), because the crossover there joins the outer eastbound track to an inner track that leads south-west, not to the westbound single. That is her layout, unchanged by this task. An old save where a crossover had flipped automatic singles to two-way gets them one-way again on load. `held-saves.mjs` shows whether any held save has one. No new player text. Changelog, one raw fix item: "A crossover between two single tracks is used for turning back, and drawing one no longer turns one-way tracks two-way."

## Not asked for
- Setting a way on a single spreads "to the junctions at both ends" (wiki tracks.md). A crossover on it still stops that spread (`track_trace`), while the automatic way now runs through it. Should setting a way also spread past a crossover? I'd say yes, as a small follow-up. Out of this build.
- Idea: one rule for every branch, "a branch never changes the way of the track it leaves; trains back into it with a stub turn". It would remove the junction-voting code (`group_ways`, `merged_leg`), but it changes ways in many saves. Worth a design task?
- If she wants R55 to say it in words: "Track direction is player-set or automatic: singles follow their ends, and 2+ tracks keep their laid direction; a crossover is not an end." (23 words; goal T8 would count it as one more rule.)
- For the orchestrator, not her: her two saves join checks/fixtures, which the open-source copy leaves out, so that copy's `cargo test` would miss two files. Also, other her-save tests are still `#[ignore]`d on artifacts/ paths (`t6551_her_berlin_save_node1`, `t6431_boblovespi_joins_meet`, ...). Moving the small ones into fixtures is a worthwhile follow-up.

## Edit time
- No whole-world scan in a loop over stops, pairs or lines, and no cache skipped.
- (1): `past_crossover` reads the stored links at nodes with 3 ends that a run walk reaches, a few lookups each. Each crossover check also walks one single to its next node with other than 2 ends. A long run with many crossovers walks a little more, and nothing grows with the size of the save.
- (2): stub walks now continue along two-way singles from a crossover or branch end to the next station, track end or fork, as they already do on one-way track. T-6822 kept two-way singles out partly for edit time. The walks are bounded the same way and are rebuilt only for the singles an edit reaches (`update_stub_turns`). Loading builds them once. No benchmark is in this budget row. If the landing's perf ledger shows load or edit time up on a two-way single-track save (the Melbourne sandbox), these walks are the first suspect.

## Derived state
None new. Single ways and `StubTurns` stay derived, recomputed by the existing passes (`derive_ways`, `update_stub_turns`, and the test-build equality check at net/derive.rs). Only the rule they derive by changes.

## Production files
- `trainworld/sim/src/track/ways.rs#run_through#single_junction#flip_reversals#crossover_across#past_crossover#derive_ways#track_trace`
- `trainworld/sim/src/track/stubturn.rs#stub_track#stub_at#stub_walk#stubs_use_single`
- `trainworld/sim/src/track/wasm/tests/scenes.rs#one_way_legs#legs`
- `trainworld/sim/src/track/wasm/mend_tests.rs#t6822_her_friesenstrasse_turns_at_her_crossover#t6889_her_friesenstrasse_gets_an_auto_crossover#t7112_her_day55_turns_at_her_crossover#t7112_her_day55_lays_a_crossover#t7112_her_day56_gets_an_auto_crossover#t7112_her_day56_crossover_changes_no_way`
- `trainworld/sim/src/track/wasm/turns_tests.rs#t7112_crossover_keeps_automatic_leg_ways#t7112_two_way_legs_turn_at_the_end#t7112_arrival_turn_over_a_two_way_single`
- `trainworld/sim/src/track/wasm/oneway_tests.rs#t7112_passing_loop_keeps_its_ways#t7112_bypass_keeps_its_ways`
- `trainworld/checks/fixtures/t7112-berlin-day-55.save`, `trainworld/checks/fixtures/t7112-berlin-day-56.save` (copied from artifacts/trainworld/scratch/p7112/, her Downloads files unchanged)
- `trainworld/docs/track-rules.md` (R12, R55, R73, R80 Code and Check columns), `trainworld/docs/test-scenes.md` (Her saves)
- Read only: stubturn_tests.rs (`all_ways`, `wrong_way`), tests/scenes.rs (`station_named`, `piece_near`), wasm/turns.rs, net/propose.rs.
- Overlap: tree t6366 has mend_tests.rs modified (uncommitted), and t6477 changes docs/track-rules.md. Rebase on whichever lands first. Nothing open touches ways.rs or stubturn.rs.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes move: her 12-08)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7112`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs --new <tree>/trainworld/app/src/wasm/track`
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim". The orchestrator's NYC figure diff at landing: NYC is mostly doubles, so a move there would be a surprise worth reporting.

## Estimate and builder
About 170 lines (ways.rs about 50, stubturn.rs about 25, tests about 110 with the fixture helper and three scene tests, docs). Similar landings: T-6822 (+36/-18, the same stub code and the same her-save shape) took 93 minutes launch to landing, with three failed runs of its her-save test. T-6889 (+920/-529) took 115. **About 80-100 minutes, one landing, no split** (a little over the 90-minute guide, so splitting is reasonable if the queue is long). If it has to split, (2) with the day-55 tests can land first and (1) with day-56 after: they share only the fixtures. Builder: Gemini Neon (track work).

VERDICT: simplest
