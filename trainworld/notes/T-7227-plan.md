# T-7227 plan: drawn crossovers wait as blueprint nodes, and turning trains see them

**Call made mid-build, 12-21 06:43 (orchestrator, to t7326):** Review FAIL (Opus): artifacts/trainworld/review/t7326-opus-review.md. All six findings are accepted; read it in full first. What to do: - One cause sits under 1, 3 and the doubled code of answer 9: fix it there. Let Stretch carry the path entry (or entries) it stands for, made in one function, so no reader rebuilds one. Under AsBuilt a step past an unbuilt station gives one entry per station part, as the run's own path has, so the last one ends at the real node. One stretch function takes a start chainage and an index; stretch_from_s and the second entry builder go. - 3: where a stretch ends its entry, read the arriving path's own offset after it (seg_off[k + 1]), in dep_throat_m and join_off alike, so lines that reverse partway keep master's figures. - 2: alt_ends_in compares like with like: the ways are cut with stretches too. - 6: the distance test before is_host. - Tests, each shown to fail on your present code before the fix: the t7319 second platform scene with an X (both legs on the same two nodes) and a blueprint station between; the running Terminal test also compares terminal_alt_ends, with a blueprint branch between its two crossovers; a line with a shunt turn whose throat length equals master's; the loop test uses a lap that must cross over the blueprint single and asserts it is in the first lap; the branch test asserts a real junction on the split twin instead of skipping. - T-7227 will restore 'no crossover at all, then both drawn with the real tool'; write that line in notes/T-7326.md under what is left for T-7227, and that a split moves a line to the nearer leg where blueprint nodes leave it. Run only the filtered tests and agent_cargo.py check, then stop with 'Code written' once more: a second review follows before the closing steps.

**Call made mid-build, 12-21 07:13 (orchestrator, to t7326):** Don't chase the four test scenes any further. Run agent_cargo.py check, write in notes/T-7326.md for each of the four what the scene does instead of what you want (one or two lines each), and stop with 'Code written'. The reviewer reads your fixes next and gives you exact scenes for the four. One question to answer in the report: why does terminal_alt_ends now need contiguous rows merged; is one row per stretch wrong for its reader, or only different from the test's snapshot?

**Call made mid-build, 12-21 07:26 (orchestrator, to t7326):** Second review PASS WITH FIXES: artifacts/trainworld/review/t7326-opus-review2.md. Your fixes hold. What is left: - Section 2: restore master's stop at an obstacle where the stretch ends at a piece's real end (throat_walk_dfs in net/xo_room.rs); the distance comparison only where it ends at a blueprint node. - Section 3 gives the exact scene for each of the four tests. Use them as written, also where they replace what the first review asked for: the first review's finding 5 was wrong, and the loop test goes back to its first form beside a new hand-written lap test. Run them one at a time by name. - If the plan's Construct comparison in t7227_running_terminal_keeps_its_built_scissors still differs, stop and report both routes; don't change what it expects. Then all closing steps: full Rust suite, wasm, held saves --landing, gates --change refactor, one game run on New York if your budget row asks for it, notes, and the report. No changelog item: nothing a player sees changes in this landing.

**Call made mid-build, 12-21 07:57 (orchestrator, to t7326):** On t7326_shunt_turn_keeps_throat_length: your diagnostic settles it, and the code is right. The reviewer's scene is wrong in one respect. got 2500 = len - seg_off[1]: the double track before stop W's far side, path[0] = (edge 2, key 0), is the same piece as path[5] and path[6] = (edge 2, key 1), so dep_throat_m rightly answers there before the shunt matters. Keep the pieces before the shunt's own stretch out by giving the run a stop after its first piece, which moves arr_lo to 1: let mut arr = a.w.svc.lines[l as usize].runs[0].clone(); (take path and k from it first) arr.stop_idx.insert(1, 1); and pass &path[k + 1..] as the departing path. Then entries 6, 5 and 4 match, entry 3 (the shunt) is the first not shared, and got must be len - seg_off[4] = 2070; the old sum gives about 1,270 m less or more, so the test fails without the fix. Say in one comment why the stop is there. Expected value and tolerance stay. If it still differs, stop and send me the numbers. After it: the full Rust suite, wasm, held saves --landing, gates --change refactor, notes, report.

Written 12-21 by a read-only planner against master a0aea821c, tree t7227 (uncommitted) and tree t7319's diff. Nothing was built or run; minutes and line counts are
estimates. Paths are under `trainworld/sim/src/track/`. Replaces 10c in notes/T-6565-plan.md and takes the turning readers out of 10e (T-7229).
Revised the same day after the plan check (notes/T-7227-check.md, PASS WITH FIXES) and three Helium reads (notes/T-7227-read-*.md): all four gaps and all three findings held up against the code and are folded in.

## 1. The premise that failed
**10c assumed a reader that misses a blueprint crossover only costs something in rare places, but Terminal turning walks whole pieces from end to end, and most crossovers are drawn in front of a platform.**

## 2. The model
**I-T11: turning code walks from node to node. One function gives the stretch from a node to the next one, real or blueprint, and says who is asking: a running line gets built track only.**
- **The view exists already, inside `host_run`** (compile.rs, closure `step_from`): from node n into a piece, it returns the far node and the window. Lift it out as `Network::stretch_from(n, c, built_only)`; `host_run` calls it.
- **A stretch has a name already:** a path entry with a span (`with_span`), whose nodes, window, length and time every reader can ask for (`path_nodes`, `path_window`, `entry_len`). So a throat step and a Terminal's
  branch step become path entries, and `AltStep` goes. Nothing new is stored in a save.
- **Two small companions:** `linked_ends_at(n, c, slot)` (`linked_ends` for a named node; today's function calls it with the piece's own end), and `stretches(path)` (a path cut at its blueprint nodes, each part with its index in the path and metres into that entry), for code that asks where two paths meet.
- **At a blueprint node the walk goes straight on, same piece and slots,** as trains do (`bp_through`). It never stops there, so a blueprint branch in a throat takes nothing from a line.
- **`built_only`** gives whole pieces and skips unbuilt crossover singles. Needed, not extra: a host's lines have their service rebuilt when a node is added (`Derived::moved`, `lines_touched`), so without it a running
  Terminal line could swap its built scissors for a nearer unbuilt pair and lose its second platform (`end_turn` drops ways that aren't built).
- Track rules: 0 rows added or removed. No refusal added. No goal gets less true; P1 gets truer.

### Against the opposite: keep splitting, avoid the train rework another way
| | Landings | Lines | What it leaves |
|---|---|---|---|
| **Stretch view (picked)** | 2, then 10d and a smaller 10e | about +330/-240 besides 10c's written code | one stepping function; 10e, T-7244 reuse it |
| Keep the split, rename pieces in every store | 3 or more, not designed | unknown; runs, capacity keys, timetables, train places | cost grows with lines on the trunk; a missed store is a silent bug; a split click measured 319 ms against 211 (T-6564 step 0); 10a, 10b and 10c's code wasted for crossovers |
| Split only near platforms, nodes elsewhere | 1 | about +15 | the common case still reworks trains; two behaviours to keep |
| A fix in each reader | 1-2 | about +200 | what has failed twice |

## 3. Every reader, from a search
Searched: `linked_ends`, `end_node`, `only_host`, `is_crossover_host`, `crossovers_on`, `pair_on`, `any_steps`, `track_on_past_crossover`, `corridor_step`, `throat_*`, `walk_turnback_side`, `way_in`, `.alt`. L1 = T-7326, L2 = T-7227.

**Fixed**
| Reader | What it misses on an unsplit host | Landing |
|---|---|---|
| stubturn.rs:268 `stub_for_walk` | the platform turn is stored for one window only (t7227 has the fix) | L1 |
| net/xo_room.rs:330 `crossover_at_node_info` | reads only the piece's end node | L1 |
| net/xo_room.rs:400 `throat_walk_dfs` (`throat_walk`, `crossover_on_side_info`) | steps whole pieces | L1 |
| net/turn_end.rs:182 `throat_scissors`, :242 `throat_branch` | looks for whole host pieces; links at piece ends | L1 |
| net/turn_end.rs:276 `build_alt_way`, :378 `end_turn` | whole-piece entries; the arriving path is one long entry, so nothing starts at the node | L1 |
| wasm/runrows.rs:66 `way_in_join`, :91 `way_out_join`, :115 `dep_throat_m`, :144 `way_windows`, and `arr_dist` in `line_run_rows` (:293) | same; `dep_throat_m` also reads "same piece, other track" as the parting point at once | L1 |
| wasm/crossovers.rs:1281 `alt_ends_in` | "already on the run" is asked by piece and track, windows are 0 to 1 | L1 |
| spacing.rs:826 (test) | adds up whole piece lengths | L1 |
| net/cycle.rs:1327 `mirror_of`, shunt.rs:46 `FarTurn::barred` | a loop's second lap may not follow the first (L6): the crossover's whole piece counts as shared, so none of it is barred; and `barred` compares end nodes, so a train passing straight on never matches a barred stretch | L1 |
| net/xo_room.rs:539 `turn_room` (`mate`), wasm/turns.rs:482 `lay_turn` (`x_host`), shunt.rs:142 `parallel_host_slot_free` | `only_host` is None, so the second scissors leg is laid elsewhere instead of as an X | L2 |
| wasm/stations.rs:1411 `reached_crossovers` | a platform lengthened over a blueprint crossover keeps it, and Construct then has to split inside the platform | L2 |
| wasm/turns.rs:864 `drop_turnback_ops` | asks `port_count == 1`, which counts the host as two, so the crossover's node would be left behind | L2 |
| wasm/lines.rs:599 `line_plan_info` | wants every Construct op to be a crossover piece, but a drawn one now brings `Op::Split` too: the button would say "Construct required track" | L2 |
| wasm/draw.rs:14 `route_ops`, t7227's `plan_manual_crossover` | one end a node, the other a real split: the renamed line is read before the split and written after it, which puts the old path back | L2 |

**Right already**
- compile.rs `host_run`, `linked_target`; capacity.rs `crossover_diamonds`; drawn.rs; polylines.rs `crossover_spans`; net/edit.rs `s_cap`; conns.rs `pair_window` (10a).
- `busy_spans`, `busy_spans_aggressive`, `xo_room`, `spot_on_piece_ex`, `turn_walk_fits`, `walk_turnback_side`, propose.rs: they place on the whole piece and keep clear of blueprint stretches (10b).
- shunt.rs `far_turn_run`, `shunt_next`, `shunt_walk`: a shunt runs straight past the node, as trains do. pair_walk.rs `turn_step_clear`: asked at real ends only.
- world/impact.rs `corridor_slots` (`Bridged`): on one piece both tracks are found at once.
- net/stations.rs:1243 `check_anchor`: placing or moving a station makes the host's nodes real first (`apply_host_edit`).
- Price (the single's own), deletion (`Op::DeleteEdge` takes the node off the host), links.rs `unlink_ops` (skips two ends of one piece), throat.rs:87 (running lines only).

**Can't be reached before 10e, because only automatic crossovers get there and those still split the host**
- wasm/crossovers.rs `reconstruct_turnback_record`, `mid_slot_for`, `finalize_line_crossovers`, `drop_auto_crossover`; `sketch_cleanup_turnbacks`; `orphan_host`; `plan_crossover_ex`, `plan_crossover_across`, `lay_past_split`, `single_chain`.

**Not opened one by one:** the other `end_node` readers (spread, ways, gap, loops, addtrack, bundle_ways, wasm/draw, wasm/rebuild). By name they are drawing, spreading and laying, covered by T-6702's port audit, not turning. The twin tests below are the check on them.

## 4. Landing 1, T-7326: turning reads track node to node (about 115 min, Neon)
Own tree from master **after t7319**; copy `stub_for_walk`'s three lines from t7227. No tool makes a blueprint crossover on built track yet, so it is safe alone.
- `stretch_from`, `linked_ends_at`, `stretches`; `throat_walk` and everything under it take `built_only`. `end_turn` passes its own; the placers pass false.
- **The walk's first step starts at a chainage, not a node** (`arrival_side`: the platform's edge, for a station in the middle of a piece). Its stretch runs from the station's own cut to the next node ahead, in part `blueprint_part(edge, start_s)`; without that part the entry names no window.
- **`mirror_of` works on `stretches(lap)`**: shared means the crossover and the host stretches beside it (`HostStep` lo to hi), not the piece. `barred` asks about each stretch of the entry, only where the ban list isn't empty and the piece has blueprint nodes.
- `crossover_at_node_info` follows stretches from the step's node to the single's far node. `EndAlt::legs` keeps the two singles only (nothing outside turn_end.rs reads the host piece).
- **`AltWay` stores where it joins its run** (index in the path, metres into that entry), worked out once in `build_alt_way`. runrows.rs reads it instead of searching again.
- `missing_crossover` means what it does now: false where an unbuilt crossover would do. So where the `built_only` look finds none, ask once more for any.
- On t7319: it keeps `stub_walk`'s parts apart by `part_field`, and our `with_span(last, [0, 0])` keeps the part, so both hold at an unbuilt station's cut. `merge_stub_parts` and `stub_at` are not touched here.

**Tests** (wasm/tests/answer_tests.rs, with master's `add_blueprint_crossover` builder; the twin is really split)
- `t7227_terminal_end_turns_over_blueprint_scissors`, moved here from t7227: 3 crossovers on both, host unsplit with 4 nodes, both Terminal ends turn on two platforms, `line_summary` equal, and after Construct cash and summary equal. Add: `line_run_rows`' ways and throats equal the twin's within 0.5 m, and `terminal_alt_ends` covers the same metres.
- Same scene, **line planned first, scissors after**: it turns on two platforms at once.
- `t7227_running_terminal_keeps_its_built_scissors`: a running line on built scissors, an unbuilt pair added nearer the platform. Its `ends`, runs and row data stay equal, also after an unrelated edit that rebuilds it; after Construct they equal the twin's.
- A blueprint branch between platform and scissors: the planned Terminal line still turns on two platforms.
- The Terminal scene again with E in the middle of a piece, track running on past it: two platforms, as the twin.
- `t7326_loop_keeps_off_its_first_lap`: a two-way loop line whose first lap uses a blueprint crossover in the middle of a piece. `mirror_of` bars the same metres and directions as on the twin, a whole-piece entry over a barred stretch is refused, and both laps' routes equal the twin's.
- No existing expected result changes. **Stop and report** if one does, or if a held save's figures move.

**Production files**
- trainworld/sim/src/track/compile.rs#host_run#stretch_from
- trainworld/sim/src/track/net/conns.rs#linked_ends#linked_ends_at
- trainworld/sim/src/track/derived.rs#stretches
- trainworld/sim/src/track/net.rs (the `turn_end` re-export: `AltStep` goes)
- trainworld/sim/src/track/net/cycle.rs#mirror_of; trainworld/sim/src/track/shunt.rs#barred
- trainworld/sim/src/track/net/xo_room.rs#ThroatStep#crossover_at_node_info#throat_walk#throat_walk_dfs#crossover_on_side_info#turn_room
- trainworld/sim/src/track/net/turn_end.rs#AltWay#AltStep#EndAlt#alt_steps#throat_crossover#throat_scissors#throat_branch#build_alt_way#end_turn
- trainworld/sim/src/track/stubturn.rs#stub_for_walk
- trainworld/sim/src/track/wasm/runrows.rs#way_in_join#way_out_join#dep_throat_m#way_windows#line_run_rows
- trainworld/sim/src/track/wasm/crossovers.rs#alt_ends_in
- trainworld/sim/src/track/wasm/turns.rs#lay_turn#cycle_has_terminal_scissors#ensure_terminal_scissors#line_scissors (call signatures)
- trainworld/sim/src/track/spacing.rs (test), trainworld/sim/src/track/wasm/crossover_tests.rs (call signatures), trainworld/sim/src/track/wasm/tests/answer_tests.rs
- trainworld/docs/track-rules.md (D2 and E30 check column)

## 5. Landing 2, T-7227: the crossover tool makes blueprint nodes (about 100 min more, Neon, tree t7227 rebased)
Under 150 for what is left, so no further split. The time t7227 has already used is not in that figure.
- 10c's code as written (`cut_at`, `plan_manual_crossover`, `wire_crossover_end`, `drawn_crossover`), minus what landing 1 took.
- **Before the game lays a crossover in a throat that holds a blueprint one, it makes those nodes real** (`planned_splits`, in the same sketch), then plans again on the new pieces. One helper in turns.rs, called from `ensure_terminal_scissors` and, in `lay_input`, followed by another round. The X, the parallel crossover on
  four tracks and the tight fits then come out as today. It costs train work only where the game lays its own crossover, which splits the host today too.
- **Taking that split back is the helper's own job.** `lay_input` rolls back only when a single was added (`out.singles.len() > mark_closed[5]`), so a split alone would stay and rework trains for nothing. The helper keeps the mark from before it; if that round lays no single, `unlay_to` it and disable the candidate as it was named before the split.
- **One order for cuts, shared by `route_ops` and `plan_manual_crossover`:** blueprint cuts, then `carry_lines` for them, then real splits, which rename lines themselves as they apply. Master has this fault already for a route drawn between a built and an unbuilt piece.
- **`line_plan_info`:** crossovers only means at least one crossover piece, and nothing else but splits at blueprint nodes. The button keeps saying "Construct required crossovers for {price}".
- `turn_room` counts a blueprint stretch as a possible X host. `reached_crossovers` adds crossovers whose blueprint node lies under the longer platform; `drop_turnback_ops` deletes a node with no other real track.
- **Tests:** `t6565_drawn_crossover_on_running_line_owes_nothing` as it passes now. `add_blueprint_crossover`'s callers in answer_tests.rs (:347, :435, :436, :545) and T-7326's new tests draw with the tool instead, same expected results. New `t7227_one_drawn_leg_gets_its_x`: one leg drawn at a Terminal, then a line: the second leg shares its two nodes, as on the twin, equal cash after Construct. New `t7227_longer_platform_drops_blueprint_crossover`: same result as the twin, no node left, Construct succeeds.
- **Tests for the revision:** `t7227_cut_and_split_keep_a_planned_line`: a planned line leaves a branch on built track and runs on over an unbuilt piece; a crossover, then a route, drawn from before the branch to the unbuilt piece leaves its route and `line_broken` as on the twin; undo and redo give the same saves.
  In wasm/lines.rs `plan_info_tests`: a line with only its drawn crossovers left gives `line_plan_info(l)[1] == 1.0`, and 0.0 after Construct; with a blueprint branch also left, 0.0. `t7227_no_room_leaves_the_host_whole`: a leg that finds no room gives the twin's answer, with the host unsplit and both nodes still there.
- **Production files:** wasm/draw.rs#resolve#cut_at#route_ops; wasm/lines.rs#line_plan_info; wasm/manual_crossover.rs#plan_manual_crossover#wire_crossover_end; wasm/route.rs#drawn_crossover; wasm/turns.rs#lay_turn#lay_input#ensure_terminal_scissors#drop_turnback_ops; net/xo_room.rs#turn_room; wasm/stations.rs#reached_crossovers; wasm/tests/answer_tests.rs; trainworld/docs/track-rules.md (R13 check column).

**Both landings, done when:** `agent_cargo.py test --full`, `agent_cargo.py wasm`, `held-saves.mjs`, `npm run check --prefix trainworld/app`, `gates.mjs --change refactor` (L1) or `feature` (L2).

## Deletes
- L1: `way_in_join`, `way_out_join`, `AltStep`, the host piece in `EndAlt::legs`, `throat_scissors`' second walk by whole pieces, `host_run`'s private `step_from`.
- L2: the crossover tool's own split and its sketch, `resolve`'s inline cut rule, the test builder `add_blueprint_crossover`.

## What is left
- **T-7228 (10d): no change in code or minutes.** It gains `throat_branch` at a merge's blueprint node, so add one check to its test: a Terminal line sharing the merged single turns on two platforms. Still after T-7227.
- **T-7229 (10e), about 75 min instead of 90:** automatic crossovers cut through `cut_at`; an X laid on a stretch, which deletes L2's make-real helper; `reconstruct_turnback_record`; `finalize_line_crossovers`. The host-side walks are done.
- **To check in L2, may be its own task:** `affected_lines` (`Bridged`) moves a line onto a drawn crossover that saves it a second, with no test for whether the line is running. That is master's behaviour, seen by reading only. It goes against her 12-20 words that a running line waits, and such a draw would still owe train work.

## Edit time and derived state
- Edit time: a throat walk visits at most the blueprint nodes within 450 m. No scan over lines, stops or pairs. Drawing a crossover loses its split, the line pass and the owed train work.
- Derived state: the join stored in `AltWay` is made with the service and lives and dies with it. Nothing else.

## What the player will see
T-7326: almost nothing. A running line at a Terminal keeps turning on both platforms when an unbuilt crossover is placed closer to the station than its built ones. T-7227: drawing a crossover on a busy line no longer
makes the game rework that line's trains, so the next edits don't wait. New and planned lines turn over the drawn crossover right away, on both platforms at a Terminal, and the game adds no extra crossovers beside it.
Constructing it works as today. Price and look don't change. No new text on screen. Changelog (L2, track): "Drawing a blueprint crossover on a running line no longer redoes the trains on that line".

VERDICT: simplest
