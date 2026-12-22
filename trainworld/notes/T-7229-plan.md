# T-7229 and T-7422 plan: automatic turnback crossovers wait as planned junctions

**Call made mid-build, 12-22 07:05 (orchestrator, to t7229):** the refused shunt is an older fault (T-7435, notes/T-7435.md), fixed on its own. The scene `third_crossover_refused` comes out of this landing; T-7435 uses it. Point 3 is proven in the existing fixture by the round count of the real-split twin.

**Calls made mid-build, 12-22 06:20 (orchestrator, to t7229), after its review:**
- One bound for a cut's room: `split_point_ok` and `plan_manual_crossover` both read the place from `split_plan_at` and enforce the same `SPLIT_ROOM` as `cut_vertices`. The 1 mm slack goes; a spot the bound refuses is never offered. A spot that snaps under 1 mm short and has no other room is lost against master, which checked the place before the snap; accepted, since the finder slides to another spot otherwise.
- `lay_input` keeps the crossovers it kept on master after a refusal: a refused spot counts as on track laid since the last closed cycle when its host holds a junction laid since then. A stop click that worked on master must not be refused, nor take more laying rounds. This replaces the plan's "left as it is if the tests agree".

**Plan check 12-22 (notes/T-7229-check.md): pass with one fix.** R13 already names 5 tests, the most a rule row may: `t7422_a_joint_keeps_planned_junctions_planned` replaces one of them there (that test stays in the suite), and the "Four tracks" and "Terminal" tests are folded into existing tests, or each gets a rule row with room.

Written against master 9038b6dd1 plus tree t7404 as it stands. Read only: nothing was run. Short paths are under `trainworld/sim/src/track/`.

**At the top**
- **What a player loses today (T-7422):** the trains don't stop. The cut renames the line's path onto two built halves, and the line stays constructed. The edit is answered at once and marks train work owed. Trains keep their old service until it is worked out again (`wasm/runrows_tests.rs:143`). The cost is the wait: every line over that track is reworked, and the next Construct or New line waits for it first.
  - T-7422's goal line "so trains there keep running" should read "so no line there is worked out again". T2 ("Laying or deleting a track only affects that track") fits it better than T4.
- **Two landings, not one.** Together it is about 160 min; the nearest tasks took 93-120. **T-7422 lands first and T-7229 second. Each closes its own task.** Neither leaves an old way beside a new one.
- No refusal, rollback or undone edit is added, and no goal gets less true.

## The rule
**A planned junction becomes real when a piece that ends at it is built: by Construct, or by leaving Edit stops for a line's own turnback. Everything else leaves it planned.**
- One place enforces it: `apply_host_edit` in `world/ops.rs`. Construct's own copy of the rule goes.
- A Terminal upgrade bought on a built station builds its crossovers at once, so the same rule makes those junctions real at once.
- **Why nothing simpler works:**
  - Letting `finalize_line_crossovers` and the Terminal purchase each add their own splits, as Construct does, gives three copies of the rule.
  - Keeping today's "make the throat's junctions real before laying the second leg" cuts the trunk on every Terminal, which is the case this task is for.
- **Still cut at once, outside this plan:** an edit to the built piece itself (reshape, add a track, move a station), and a 16th junction on one piece (`cut_at`'s limit, same as drawn crossovers today).
- **Rule rows: 0 added, 0 removed.** The rule follows from R33 and R13. Only code and check columns change.

## Old block 10e, checked against master
- **Done already:** `plan_crossover_ex` is gone; the host walks; `turn_room` counts a planned stretch; keep-clear distances; node deletion.
- **No longer true:** `finalize_line_crossovers` needs no own code. `reconstruct_turnback_record` needs none either: it returns an empty record on a planned host, which is right because automatic crossovers no longer change track directions.
- **Left:** everything below.

## Landing 1: T-7422, "Planned crossovers leave built track whole, second legs included"
1. **`net/edit.rs`, `EdgeData::built_view`:** leave joins out, as end ids already are. Today a link written at a real joint counts as a change to the built piece. That makes its planned junctions real and owes train work. Real effects of a join still show in `built_moved` (moves, directions, refit).
2. **`world/ops.rs`, `apply_host_edit`:** when an op makes a piece built, collect the piece's two end nodes from the op's data. Do this even when no planned junction exists before the op, since one batch can create both.
3. **`wasm/links.rs`, `construct_ops_with_plan`:** its `planned_splits` block goes. **`wasm/lines.rs`, `line_plan_info`:** its allowance for `Op::Split` goes.
4. **Crossover stretch.** One new helper in `shunt.rs` gives a piece's crossover stretches (from, to, two nodes): the whole piece for a real host, the part between the two nodes for a planned one.
   - Readers moved onto it: `parallel_host_slot_free`, `host_room`, `spot_on_side`, `far_cand`, `turn_walk_fits`, `lay_turn`.
   - `far_cand` and `spot_on_side` offer the stretch's own chainages, not 0 to the piece's length.
   - A plain free spot still wins over a stretch, as today.
5. **`wasm/turns.rs`, `lay_alongside`:** lays the leg through `plan_manual_crossover` with both ends from `NodeEnd::of`. The request gains direction (two-way for automatic, automatic for drawn) and fit.
6. **`wasm/turns.rs`, `drop_turnback_ops`:** rejoin pieces only at junctions that were real. On a planned one the linked end is the host itself, so today's code would try to join the host to its neighbour at the host's own end.
7. **`lay_input`, `ensure_terminal_scissors`:** the split-then-roll-back steps go. Check `lay_input`'s test "is the refused candidate on a piece laid since": it reads new piece ids, which a whole host no longer makes. It then takes back more and lays it again next round. Keep it if the tests agree.

**Tests** (`wasm/tests/answer_tests.rs`)
- **New `t7422_a_joint_keeps_planned_junctions_planned`.** Fixtures: `t7227_crossover_from_joint_to_mid_piece_both_orders` and `t7228_merge_and_flyover_on_a_running_line_owe_nothing`, with a running line.
  - A crossover from a joint, and a merge onto a loose end, leave another planned junction planned and owe no train work, with and without that junction there.
  - A change that alters built moves still owes.
  - If a normally drawn joint still owes, look at `set_conns` (ends with no id yet) and report.
- **Extend `t7227_one_drawn_leg_gets_its_x`:** the host is whole after the second leg, and Construct equals the split twin.
- **Extend `t7227_undo_auto_x_keeps_other_blueprint_node`:** all three junctions stay planned after the line. Dropping the automatic leg leaves the drawn leg and the host's length as before.
- **Extend `t7227_no_room_leaves_the_host_whole`:** same results; its comments about splitting go.
- **Four tracks:** copy `scenes::four_track`. A leg on the other pair shares the drawn crossover's two nodes, equal to the twin. If it doesn't reproduce in 2 runs, stop and report the shape you need.
- **Terminal bought on a built station with one drawn leg:** no planned junction is left under a built crossover.

Landing 1's files are in notes/T-7422-plan.md; it landed 12-22 (426361bf2).

## Landing 2: T-7229, "Automatic turnback crossovers wait as planned junctions"
1. **`plan_crossover`:** keeps `crossover_span`'s checks, then asks `plan_manual_crossover` with two mid-piece ends. Its own two splits, sketch and wiring go.
2. **`plan_crossover_across`** (two single tracks): cuts through `cut_at` and wires with `wire_crossover_end`. Its curve stays.
3. **`lay_join`:** its `split_planned` call goes, and `split_planned` with it.
4. **`finalize_line_crossovers`: no change.** It marks the crossovers built, and landing 1's rule makes the junctions real in the same charged edit.
5. **`checks/lib/edit-steps.mjs`, `runCity`:** a new step `busy-turnback` under `busyStop`. It adds a planned line from the busiest line's first stop to a middle stop, taking the first middle stop where `droppable_crossovers` isn't empty, and throws if none is.

**Tests**
- **New `t7229_auto_turnback_waits_for_edit_stops`** (answer_tests.rs, from `built_terminal_corridor`, with a running line and a planned one):
  - the planned line's turnback leaves the host whole and owes no train work;
  - save and load in between keeps both, and leaving Edit stops still builds it;
  - after leaving Edit stops, routes, runs and cash equal a twin whose junctions were real from the start;
  - with too little cash, the junctions stay planned.
- **New `t7229_dropping_a_planned_turnback_restores_the_host`** (turns_tests.rs, from `t5834_a_dropped_crossover_is_not_laid_again`): drop, cleanup and undo each give the host's record back, not joined to its neighbour.
- **Extend `t6889_turnback_laid_across_split_singles`:** both singles stay whole until built.
- **Approved setup change:** tests that use `plan_crossover` as the really split twin commit it, then commit `planned_splits`, through one helper beside `split_twin`. `lay_test_turnback` and `oneleg_tests.rs` read the halves after the commit. Expected results stay. Stop and report any other that changes.

## Production files
- trainworld/sim/src/track/wasm/crossovers.rs#plan_crossover#plan_crossover_across#PlannedCrossover#lay_test_turnback#assemble_crossover
- trainworld/sim/src/track/wasm/manual_crossover.rs#plan_manual_crossover#wire_crossover_end
- trainworld/sim/src/track/wasm/turns.rs#lay_join#split_planned
- trainworld/sim/src/track/wasm/tests/answer_tests.rs
- trainworld/sim/src/track/wasm/turns_tests.rs
- trainworld/sim/src/track/wasm/oneleg_tests.rs
- trainworld/sim/src/track/wasm/plats_tests.rs
- trainworld/sim/src/track/tests.rs
- trainworld/checks/lib/edit-steps.mjs
- trainworld/docs/track-rules.md
- trainworld/docs/ui-building.md

In docs/track-rules.md, R63 has 4 tests, so the drop test fits. R80 has 5: the first new test replaces `t7227_no_room_leaves_the_host_whole` there, which stays in the suite. docs/ui-building.md changes only if its `finalize_line_crossovers` line says the track is cut earlier.

## Readers (grep on master; owner = landing)
| Thing | Where | Owner |
|---|---|---|
| edge `built_view` | net/edit.rs:6, :418, :419; world/ops.rs:615 | 1 |
| `apply_host_edit` | world/ops.rs:602; world/reroute.rs:30 | 1 |
| `planned_splits` | world/ops.rs:5, :648; wasm/links.rs:483 (goes, 1); wasm/turns.rs:630 (goes, 2); wasm/addtrack_tests.rs:815 | 1, 2 |
| `Op::Split` in Construct's ops | wasm/lines.rs:625; world/history.rs:1310; world/impact.rs:168. The last two also follow the edit's own cuts (history.rs:1448, `follow_cuts`) | 1 |
| `parallel_host_slot_free` | net/propose.rs:324; net/xo_room.rs:626; wasm/crossovers.rs:800, :969 | 1 |
| `host_room` | net/xo_room.rs:627, :672; wasm/crossovers.rs:801; wasm/turns.rs:545 | 1 |
| `only_host` | compile.rs:1099; wasm/crossovers.rs:835; wasm/turns.rs:545, :1193; tests polylines:906, answer:318-415, turns:204, :219 | 1 |
| `lay_alongside`, `plan_parallel_crossover` | wasm/turns.rs:549, :560, :585 | 1 |
| `bp_parallel_fits` | net/xo_room.rs:623 | 1 |
| `realize_*`, `pending_split` | wasm/turns.rs:604, :639, :652, :666-769, :728, :1124 | 1 |
| `plan_manual_crossover` | wasm/turns.rs:459; wasm/route.rs:633 | 1, 2 |
| `plan_crossover` | wasm/turns.rs:439, :566; wasm/crossovers.rs:1677, :1854; tests.rs:1568; oneleg_tests:60; plats_tests:263; answer_tests:307, :385, :389, :405, :546, :646, :746, :749, :796, :800, :1187, :1264, :1268 | 2 |
| `plan_crossover_across` | wasm/turns.rs:577; wasm/crossovers.rs:1679 | 2 |
| `halves`, `halves_data` | wasm/crossovers.rs:52-54, :169-180, :1856-1859; wasm/manual_crossover.rs:680-681; oneleg_tests:61-64 | 2 |
| `finalize_line_crossovers` (unchanged) | app/src/workers/clock.worker.ts:655, clockEdits.ts:495; tests mend, stubturn, reach, tram, turns | 2 |

## Deletes
- **Landing 1:** `plan_parallel_crossover`, `bp_parallel_fits`, `realize_throat_blueprint_crossovers`, `realize_candidate_throat`, `lay_input`'s `pending_split`, Construct's copy of the rule, `line_plan_info`'s split case.
- **Landing 2:** `plan_crossover`'s and `plan_crossover_across`'s own splits and sketches, `assemble_crossover`, `halves`, `halves_data`, `split_planned`.
- **Old saves:** nothing to convert. An unbuilt automatic crossover on track that was really split is an ordinary joint.

## What the player will see
Adding a stop or line that needs a crossover on busy built track no longer makes the other lines there recalculate. That happens once, when you leave Edit stops and the crossover is built. If you undo, or remove the crossover first, it never happens. Trains, routes, prices and the look of the track stay the same. No new in-game text. One changelog item with landing 2, area track, draft: "Adding a stop or line that needs a crossover no longer recalculates other lines on that track until you leave Edit stops."

## Not asked for
Nothing.

## Edit time (P1) and derived state
- **What the edit stops doing:** reworking the other lines over the cut piece. The edited line is still reworked if it runs. Leaving Edit stops costs what it does today.
- **How it is counted:** `edit-work.mjs` on New York, tree against master in the same run. Landing 2's `busy-turnback` step must do less work than master's, and no other step more. Report the step and the train-work functions under it.
- No scan over all stops, pairs or lines is added. The stretch helper reads one piece's junctions, at most 15.
- **Derived state: none.** Stretches are read from the stored junctions each time.

## Done commands, budget, risks
- **Both landings** (budget rows "Edit speed" and "Trip figures, sim"):
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
  - `node trainworld/checks/edit-work.mjs <tree>`
  - `npm run check --prefix trainworld/app`
  - `node trainworld/checks/gates.mjs --change fix` (landing 1) or `feature` (landing 2)
- **Landing 2 also:** `node trainworld/checks/held-saves.mjs`, because loading can lay crossovers. Compare with master: handoff.md lists five lines already failing there.
- I read `worker_allowlist.py` but couldn't run it. Check these forms with it before launch.
- The orchestrator runs the New York figure diff at each landing. No timed runs.
- **Main risk, landing 1:** Construct's splits move from its own ops to after them. Station clearing in `construct_batch` then sees whole hosts, and planned track moves (`MovePlan`) are written before the split. The Construct and move-plan tests in the full suite cover this. If one changes, stop and report.

## Order and estimate
- **After t7404 lands.** It changes `apply_host_edit`, `links.rs` and `draw.rs` in a few lines; its `op_cuts` and `drawn_xos` stay as they are. Not beside T-7339.
- **T-7244** can reuse `cut_at`'s planned junctions, `built_view`, and the rule in `apply_host_edit`. It still needs its own answer for planned tracks on a built piece, which this rule doesn't cover.
- **Similar work:** T-7411 93 min, T-7401 103, T-7228 120, T-7400 53.
- **Landing 1: about 90 min. Landing 2: about 70 min.** One Opus builder, the same agent for both.
- If landing 1 runs over, stop after step 3 with its test. That alone closes T-7422 (about 40 min), and steps 4-7 move to the front of T-7229.

VERDICT: simplest
