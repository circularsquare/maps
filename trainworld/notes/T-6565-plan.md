# T-6565 plan: crossovers and merges meet built track at blueprint nodes (landing 10 of 12)

**Call made mid-build, 12-20 08:37 (orchestrator, to t6565):** The watch saw t6565_blueprint_crossover_reads_as_its_split_twin fail three runs in a row. Before the next run, write in notes/T-6565.md under a new "## Before rerun N" heading which assertion fails, what it expected and got, and what you change. If it fails the same way after that change, stop and report it with your read of whether the test setup or the code is wrong; no further variations. Never change the test's expected result without asking (question.py).

**Call made mid-build, 12-20 08:48 (orchestrator, to t6565):** Heads-up: tree t7232 (T-7232, deleting dead outer-parting code) also changes sim/src/track/wasm/route.rs bundle_ends. It will likely land before you. When I tell you it has landed, rebase with node trainworld/checks/agent-tree.mjs rebase t6565 (resolve, then agent-tree.mjs continue t6565). Keep going meanwhile.

**Call made mid-build, 12-20 09:13 (orchestrator, to t6565):** Opus review findings: artifacts/trainworld/claude-reviews/t6565-review.md (FIX, 3 findings: a crossover or tail merge stops being recognised once a blueprint branch is drawn off its host toward the far end; the test; the R13 docs row). Check each against the code first, fix the real ones, run your full Rust tests (agent_cargo.py test --full) and report. Ask before you change a test's expected result, loosen a check or change a rule.

**Call made mid-build, 12-20 13:55 (orchestrator, to t7226):** review: trainworld/notes/T-7226-review.md (Opus) passed with no findings. Finish the remaining steps: fix your own test's window if it still fails, the full agent_cargo.py test --full, and gates.mjs --change fix, then report. A failing test: fix your own code and keep going; ask before you change an existing test's expected result, loosen a check or change a rule. It lands after the 0.5.0.5 cut.

**Call made mid-build, 12-20 23:48 (orchestrator, to t7227):** Please don't run t6565_drawn_crossover_on_running_line_owes_nothing again yet. The first two failures were the test's own expectations and are explained; the third (part 3: the planned line doesn't turn over the blueprint crossover) may be the real thing, and each run costs 5 to 30 minutes tonight. Opus is reading it now. Write what you already know about the third failure in notes/T-7227.md, leave the tree as it is, and report as 'Code written, part 3 open'. You'll be resumed with the answer. Good work on narrowing the first two.

**Call made mid-build, 12-20 23:55 (orchestrator, to t7227):** Heads-up, nothing to stop for: t7319 (the beta bug fix) also changes stubturn.rs, including its use lines, and lands before you. Keep your change there to stub_for_walk and the use lines it needs; at landing you'll be asked to rebase, keeping both sides' imports.

**Call made mid-build, 12-21 12:44 (orchestrator, to t7227d):** T-7316 is finished and lands first, within about half an hour. It changes sim/src/track/world/history.rs, which you also changed: RunSnap and before_edit replace the per-line before tables. Keep your change there as small as you can and go on with the review fixes. When I tell you it is on master, run node trainworld/checks/agent-tree.mjs rebase t7227, and agent-tree.mjs continue t7227 after settling any conflict, then rerun the full suite once on the rebased tree.

**Call made mid-build, 12-21 12:57 (orchestrator, to t7227d):** T-7316 is on master now. When your last failing test is fixed, rebase: node trainworld/checks/agent-tree.mjs rebase t7227 (continue t7227 after settling conflicts), then the full suite once. If t7227_branch_construct_keeps_auto_joins still fails after two more runs, stop and report what it prints.

**Call made mid-build, 12-21 13:25 (orchestrator, to t7227d):** Second Opus review: artifacts/trainworld/review/t7227-opus-review-1316.md. Your four fixes hold and undo through apply_raw is sound; two new blocking faults and six small ones are left. Check each against the code, write the failing test first for 1 and 2, then fix all eight, keeping to the smallest fix named. Finding 1: a single rule for which host record the wiring starts from, not one more branch. Finding 2: the refusal must be the existing PlatformCrossing and read the same as on the split twin; if a case would refuse something the twin allows, stop and report it. Finding 6: one rule, called from both places. Then the full suite, gates, notes, and a report whose first line is Code written: only what changed since this review will be read again. master has moved (T-7354, soon T-7344 and T-7368): rebase at the end.

**Call made mid-build, 12-21 14:09 (orchestrator, answering t7227d's question 1):** A, for the (true, false) case only. The old number described how the track was stored, and T-7227 changes that on purpose; what T-7345 and T-7354 promise the player is that adding a track leaves the crossover as it was, uncharged, with its marks and partners right, so every one of those checks stays and runs on the pieces after add_track. Check also that edge_crossover still marks a constructed crossover, since the + in the app reads it. Name the changed expectation in your report. Question: "After rebasing onto master, t7345_crossovers_left_alone in addtrack_tests.rs:664 fails on case (built=true, built_xo=false) with main pieces split at crossovers because it asserts main.len() >= 3 immediately after drawing blueprint crossovers on built track, whereas T-7227 intentionally keeps built track unsplit with 4 blueprint nodes until add_track widens and splits it. Options: (A) update that test for (true, false) to assert main.len() == 1 with 4 blueprint nodes before add_track, then refresh main/all after add_track splits the host so all crossover-untouched and partner checks still run;"

**Call made mid-build, 12-21 14:55 (orchestrator, to t7227d):** Review findings in C:\Users\anita\projects\maps\artifacts\trainworld\review\t7227-T-7227-code-written-20261221144459750619-opus.md. Check each against the code, fix the real ones and name the others.

**Call made mid-build, 12-21 14:55 (orchestrator, to t7227d):** Change of plan from the orchestrator. Do not fix finding 1 of the 14:44 review yourself: it is the third fault from one cause (a note taken against the uncut piece is read after the cut), so it gets a short design round first, and the store_joins guard will probably go with it. Undo anything you have started for it. Only do finding 2: put t7329_prices_joined_passage_and_scissors back beside the new entry in row E32 of docs/track-rules.md, run gates.mjs, and report. In the report add one short list for the designer: every place you know of that notes something against a piece before apply_host_edit or an Op::Split and reads it after.

Written 12-20 against master ef134b8e2 by p6565 (Opus, read-only). Design: notes/edit-independent-of-save-size-2026-12-14.md section 2 "Planned cuts"; landing 9 as built: notes/T-6564-plan.md, notes/T-6703.md. Paths are under `trainworld/sim/src/track/`. No code changed or run.

**Plan check** (Neon, notes/T-6565-check.md, PASS WITH FIXES): all four gaps were right and are folded into 10a below (capacity's scissors alignment, the four `chain` readers, the multi-hop walk, three text slips); none disputed.

**Differs from the task as filed (her 12-19 rule).**
- **Flyover: no code.** Since 9c the flyover's J is a blueprint node, and J3 is cut on the new route (`build_flyover` splits `e3` from `walk(.., route_edges)`). 10d (T-7228) proves it with one test.
- **Unjoin: not here.** `join_within` refuses a piece holding blueprint nodes. Its callers that join pieces under station edits (wasm/stations.rs:1533, :1740; wasm/links.rs:788 `station_joins`) are T-6566's.
- **Too big for one run: five landings.** T-6565 is 10a; 10b to 10e are T-7226 to T-7229. Automatic turnback crossovers (`plan_crossover_ex`, `plan_crossover_across`) are 10e, last, because their Terminal scissors readers need a middle piece (`lay_turn`, `turn_room`) and `finalize_line_crossovers` builds them when the player leaves Edit stops.

## Split producers on master, and their fate
| Producer | Splits | Fate |
|---|---|---|
| wasm/manual_crossover.rs `plan_manual_crossover` (:270-334) | the built host at each `XoEnd::Split` | 10c (T-7227): blueprint nodes |
| wasm/route.rs `drawn_tail_merge` (:888) | the built single tail at the merge | 10d (T-7228): blueprint node |
| wasm/crossovers.rs `plan_crossover_ex` (:436), `plan_crossover_across` (:507-508) | the host, for auto turnbacks | 10e (T-7229) |
| wasm/flyover.rs `build_flyover` (:259), wasm/draw.rs `part_route` (:605) | the new route's own piece | nothing |

The rest keep their split: `resolve` (:130, a blueprint host or the 15-node cap; its rule moves into `cut_at`), Construct and host edits (links.rs:1210, ops.rs `planned_splits`), and player edits of that piece (edits.rs:461, rebuild.rs:1509/:1612, loops.rs:492; a planned part or loop on built track is the same fault, see "Not asked for").

## Simplest model and invariant
**I-T10: a blueprint crossover or merge leaves its built host's record as trains see it. It meets the host at blueprint nodes, which every reader treats as the junction a split made.**
- **Nothing new is stored.** `BlueprintNode` (tracks.rs) already holds the chainage, the node and each host track's end ids.
- **One owner per question:**
  - "where is the host stretch beside a single": `Network::host_run` (compile.rs), reading each end through the junction view (`ports_at`, `port_s`), so a real node and a blueprint node are read the same way;
  - "the end id of a track at a node": a new `Network::end_id_at` (net/edit.rs, beside `host_at`), replacing seven inline copies;
  - "cut a built piece for blueprint track": a new `cut_at` (wasm/draw.rs) holding `resolve`'s rule (built host, under `MAX_BLUEPRINT_NODES`, `SPLIT_ROOM` from other nodes, an exact hit reuses the node, else today's split);
  - "where may an automatic crossover go": `busy_spans` (wasm/crossovers.rs), which today clears `BRANCH_CLEAR` only at piece ends;
  - "the host stretch between two cuts, unapplied": a new `Network::stretch_plan(e, lo, hi)` (net/paths.rs), `split_plan_in`'s cut run twice on the vertex list, so no planner sketches a split.
- **Why nothing simpler:**
  - Keep the split: every click on a busy trunk owes train work (T-6564 step 0: 319 ms against 211 in open ground).
  - Change only the producers: `host_run` walks raw `node_ports` and needs a host piece ending at the single's other node. A blueprint crossover would lose its shared stroke (drawn.rs `shared_mid_ctx`), its no-badge rule (R58) and its X mark (goal Track 7).
  - Store the window on the single: a second copy of the node's chainage, which every host edit would have to rewrite.
  - A second cut rule for the tools would drift from `resolve`'s (cap, room, reuse).
- **Track rules: 0 rows added, 0 removed.** R13's code column gains `compile.rs` `host_run`, and its check column gains each landing's test (tests no row names get cut, T-6796).

## 10a, T-6565: a crossover's host can be a stretch of an unsplit piece (about 95 min)
Recognition only. No producer makes such a crossover yet, so the game plays as today.
- **compile.rs**
  - `HostRun`: each chain entry carries its window on its piece: the whole piece at a real node, from `port_s` at a blueprint node. Its direct readers take the new entry: drawn.rs `is_double_crossover`, net/cycle.rs `mirror_of`, net/derive.rs `crossover_pair_exempt`, wasm/turns_tests.rs:405.
  - `host_run` starts from `ports_at` at both ends. A port's far end is the next blueprint node of that piece in its direction, else its real end. `runs_beside` compares window lengths.
  - Its multi-hop walk reads each next node through `ports_at`, samples `starts_along` from the window's start (`port_s`), and may carry on along the same piece past another blueprint node (a branch or a scissors leg between `n_a` and `n_b`): its "not this piece, not already in the chain" filter compares windows, and windows that meet on one piece merge into one entry.
  - `HostRun::spans` returns window lengths. `HostSpan::to_host` adds the window's start and `to_single` subtracts it, so a whole-piece run maps as before.
- **capacity.rs** `crossover_diamonds`: two crossovers sharing a piece are lined up by each span's window start on that piece, and disjoint windows give no scissors crossing. Today's `c2_start` assumes both spans start at the piece's chainage 0, so two separate blueprint crossovers on one unsplit host would make a false scissors crossing.
  - `only_host` is Some only for a whole-piece window. So readers keyed to a middle piece see none on a blueprint crossover, and `drop_turnback_ops` doesn't rejoin the trunk. `crossovers_on` and `orphan_host` stay whole-piece.
  - `end_at` and `linked_target` call `end_id_at`.
- **net/edit.rs** `end_id_at(n, e, key, w)`: the blueprint node's id where `host_at(n, e)`, else the record's. Also called from net/conns.rs `node_ends_with`, wasm/rebuild.rs `pick_pairs` and wasm/route.rs `bundle_ends` (three places).
- **Test** `t6565_blueprint_crossover_reads_as_its_split_twin` (wasm/tests/answer_tests.rs, where `line_and_blueprint` and `split_twin` live):
  - Fixture: `line_and_blueprint()` (wasm/tests/answer_tests.rs:20), a built double under a running line. The twin is `plan_crossover(e, [lo, hi], slots, 3, false)`'s ops run as one edit.
  - A test-only builder lays the same crossover as two blueprint nodes (`BlueprintNode::fresh_ends`), the twin's single, and conns pairing it with the host track across. 10c (T-7227) deletes the builder.
  - It must show:
    - `host_run` maps each single chainage to the same world point on both;
    - the single's drawn rail points are equal within 1 mm;
    - `nodes_info_of`'s badge bits at both nodes are equal (R58, as `t6141_crossovers_show_no_unusable_badge`);
    - the blueprint copy leaves `owes_trains()` false;
    - after `construct_all` and `settle_owed`, routes, runs and cash are equal (as `t6710_planned_branch_matches_split`);
    - two separate blueprint crossovers on one host give the same `crossover_diamonds` as their split twins: no scissors crossing.

## 10b, T-7226: room and planning read blueprint nodes (about 70 min, after 10a)
- **wasm/crossovers.rs** `busy_spans` (and `busy_spans_aggressive`): each blueprint node clears `BRANCH_CLEAR` as a piece end does, and a blueprint crossover's stretch is busy, as its twin's middle piece is excluded by `is_crossover_host`. This also closes 9c's gap: today an automatic crossover may land on a blueprint branch's node.
- **net/paths.rs** `stretch_plan`, with `split_plan_in` as its wrapper.
- The host-side walks (`crossover_at_node_info`, `throat_walk_dfs`, `reached_crossovers`, `check_anchor`, shunt.rs) still find a crossover only at piece ends. A player meets that only with a blueprint crossover in a Terminal throat or a platform's reach on running track, before Construct; 10e takes them.
- Test (answer_tests.rs): on `line_and_blueprint` with 10a's builder, an automatic crossover placed beside the blueprint crossover lands where it lands beside the split twin.

## 10c, T-7227: the crossover tool makes blueprint nodes on built track (about 70 min, after 10b)
- **wasm/draw.rs**: `cut_at` holds `resolve`'s rule (:97-130), and `resolve` calls it. A second cut on one host extends the record the first wrote (as `resolve`'s `prior` does), and each insertion returns its `TrackRemap::Plan` for one `carry_lines` (as `Resolved::route_ops` does).
- **wasm/manual_crossover.rs** `plan_manual_crossover`:
  - `XoEnd::Split` on a built host goes through `cut_at`, and reads its geometry from `split_plan_at` and `stretch_plan`, never a sketch;
  - `snap_split` keeps `SPLIT_ROOM` from blueprint nodes;
  - `wire_crossover_end` at a blueprint node takes ids from `end_id_at` and writes nothing on the host;
  - an `XoEnd::Node` at a real built node writes joins as today: a built change, still owed (so `t7089`, which lays its leg between real nodes, is unchanged).
- **wasm/route.rs** `drawn_crossover`: a click at an existing blueprint node reuses it as `XoEnd::Node`.
- Delete 10a's builder. Test `t6565_drawn_crossover_on_running_line_owes_nothing` (answer_tests.rs), drawn the player's way on `line_and_blueprint`:
  - `owes_trains()` is false, and the hover's price equals the click's (R36);
  - a planned line turning over it (as `t6710_branch_line`) has the twin's routes and times;
  - Construct equals the twin, and deleting it gives back the host record.
- No test can see an undone sketch. The reviewer checks that the blueprint path calls no `sketch` or `sketch_partial`.

## 10d, T-7228: a tail merge makes a blueprint node, and the flyover is shown (about 50 min, after 10c)
- **wasm/route.rs** `drawn_tail_merge`: `TailTarget::Split` on a built tail goes through `cut_at` and reads `split_plan_at` (no sketch); `ensure_id` at the merge node reads `end_id_at`. A `Join::Loose` end at the bundle node still flips to Auto: a built change, as today.
- Tests (answer_tests.rs): a merge onto a running line's built tail owes nothing and Construct equals the twin; a flyover drawn off `line_and_blueprint`'s running double with the ramp switch on owes nothing.

## 10e, T-7229: automatic turnback crossovers wait as blueprint nodes (about 90 min, after 10d)
- `plan_crossover_ex` and `plan_crossover_across` go through `cut_at` when the crossover is unbuilt. The host-side walks above and the middle-piece readers (`lay_turn`, `turn_room`, `reconstruct_turnback_record`) read the stretch.
- `finalize_line_crossovers` makes their nodes real. That rule ("a piece made built makes the blueprint nodes at its ends real") moves from wasm/links.rs (:399-404) into world/ops.rs `apply_host_edit`, so Construct and finalize share it. T-6566 edits the same file (`apply_spread_updates`); whichever lands second rebases.
- What a player gets: a stop click on a busy trunk that lays a turnback no longer reworks the trains there until they leave Edit stops.

## Readers, from a search
**`host_run`, `crossover`, `only_host`, spans** (owner compile.rs `host_run`):
- compile.rs: :956 `is_crossover_single`, :973 `crossovers_on`, :1001 `linked_onto`
- capacity.rs: :875, :922 `crossover_diamonds`
- drawn.rs: :289 `is_double_crossover`, :329, :351 `shared_mid_ctx`
- net/: conns.rs:332 `pair_window`, corridor.rs:106 `track_step`, cycle.rs:1354 `mirror_of`, derive.rs:525/:529 `crossover_pair_exempt`, edit.rs:189 `s_cap`, xo_room.rs:315 `crossover_at_node_info`, xo_room.rs:517 `turn_room`
- world/impact.rs:267 `affected_lines`
- wasm/: crossings.rs:558 `drawn_added_track`, crossovers.rs:932 `reconstruct_turnback_record`, draw.rs:83 `resolve`, polylines.rs:452/:458 `crossover_spans`, route.rs:751 `drawn_tail_merge`, stations.rs:1423 `reached_crossovers`, turns.rs:491 `lay_turn`, turns.rs:886 `drop_turnback_ops`

**`is_crossover_host` / `crossovers_on`** (whole pieces, unchanged): xo_room.rs:168, :211, :386, :471; net/stations.rs:1242; shunt.rs:115, :149, :189; wasm/crossovers.rs:632, :1469.

**End id at a node** (new owner net/edit.rs `end_id_at`): compile.rs:150 `end_at`, :784 `linked_target`; net/conns.rs:295 `node_ends_with`; wasm/rebuild.rs:23 `pick_pairs`; wasm/route.rs:1997, :2157, :2308 `bundle_ends`.

## Deletes
- 10a: the seven inline end-id lookups above.
- 10b: none. 10c: `resolve`'s inline cut rule (moved into `cut_at`), 10a's test builder, and `plan_manual_crossover`'s sketch of its splits.
- 10d: `drawn_tail_merge`'s `Op::Split` and sketch for a built tail. 10e: the links.rs copy of the built-makes-real rule.

## What the player will see
- 10a, 10b: nothing (10b: automatic crossovers keep clear of blueprint branches, as of real ones).
- 10c: drawing a blueprint crossover on a running double no longer reworks the trains of the lines on it after the click, so later edits on a busy trunk stop queuing behind that work. Constructing it splits the track then, and its trains are worked out at Construct, as today. Price, look and what can be drawn are unchanged.
- 10d: the same for a single merging onto a running line's single track. 10e: see its block.
- No new player text. Changelog (10c, area track): "Drawing a blueprint crossover on a running line no longer redoes the trains on that line"; 10d adds "or a merge".

## Not asked for
Nothing in the build needs her answer. Ideas:
- Should a passing loop or a planned track added on part of a running piece work the same way (loops.rs `loop_splits`, wasm/rebuild.rs part cut-outs)? Today both split the built piece and rework its trains.

## Edit time and derived state
- **Edit time:**
  - 10a: `host_run` looks through its host's blueprint nodes (at most 15) per call. Its loops over every piece (`crossover_diamonds`, `mark_laid_crossovers`) are master's.
  - 10c and 10d: take out the click's split (its `carry_lines` pass over the lines) and its owed train work, and the planner's sketch, which did that pass twice per hover.
  - No world scan inside a loop over stops, pairs or lines, and no skipped cache.
- **Derived state: none new.** Windows are read from the stored chainages on each call. `bp_hosts` is 9a2's, rebuilt when the host is derived and proved against a fresh build in every sim test.

## Goals
- No refusal added (Track 4).
  - At the node cap the tool keeps today's real split.
  - `SPLIT_ROOM` from a blueprint node refuses only where today's crossover split already fails: that split makes the host's nodes real (`apply_host_edit`), and `split_plan` then refuses the near cut.
- Tracks 1, 2 and 7 get truer: a blueprint crossover is still one selectable, deletable piece, and deleting it drops its nodes (`Op::DeleteEdge`, `TrackRemap::Unplan`).

## Production files
- **10a (T-6565):**
  - trainworld/sim/src/track/compile.rs#HostRun#HostSpan#to_host#to_single#spans#host_run#runs_beside#only_host#end_at#linked_target
  - trainworld/sim/src/track/capacity.rs#crossover_diamonds
  - trainworld/sim/src/track/drawn.rs#is_double_crossover
  - trainworld/sim/src/track/net/cycle.rs#mirror_of
  - trainworld/sim/src/track/net/derive.rs#crossover_pair_exempt
  - trainworld/sim/src/track/wasm/turns_tests.rs (the `chain` read at :405)
  - trainworld/sim/src/track/net/edit.rs#end_id_at
  - trainworld/sim/src/track/net/conns.rs#node_ends_with
  - trainworld/sim/src/track/wasm/rebuild.rs#pick_pairs
  - trainworld/sim/src/track/wasm/route.rs#bundle_ends
  - trainworld/sim/src/track/wasm/tests/answer_tests.rs (new test and builder)
  - trainworld/docs/track-rules.md (R13 code and check columns)
- **10b (T-7226):** wasm/crossovers.rs#busy_spans, net/xo_room.rs#busy_spans_aggressive, net/paths.rs#split_plan_in#stretch_plan, wasm/tests/answer_tests.rs.
- **10c (T-7227):** wasm/draw.rs#resolve#cut_at, wasm/manual_crossover.rs#plan_manual_crossover#wire_crossover_end, wasm/route.rs#drawn_crossover, wasm/tests/answer_tests.rs, docs/track-rules.md (R13 check column).
- **10d (T-7228):** wasm/route.rs#drawn_tail_merge, wasm/tests/answer_tests.rs, docs/track-rules.md (R13 check column).
- **Overlap:**
  - T-6566's design names derived.rs#recut, net/stations.rs#anchor_at, net/spread.rs, wasm/across.rs#spreads and links.rs Construct ops. None is here, so the two share no code. 10a and T-7226 to T-7228 go first (10 before 11; 11 waits for her answer). T-6566's plan (now written) edits wasm/move_plan.rs, wasm/stations.rs#attempt_with, world/ops.rs#apply_spread_updates, net/spread.rs, net/stations.rs and wasm/platpic.rs: no function here. 10e and T-6566 share only the file world/ops.rs.
  - t6479 (Astra) edits wasm/draw.rs `start_rows`, and 10c (T-7227) edits `resolve` in the same file: rebase only.
  - t6560 is on world/history.rs, which this plan doesn't edit.

## Done, tests, budget
- **Worker, each landing, in order:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
  - `node trainworld/checks/held-saves.mjs` (10a's `host_run` runs at load through `mark_laid_crossovers`)
  - `npm run check --prefix trainworld/app`
  - `node trainworld/checks/gates.mjs --change refactor` (10a, 10b; then `feature`)
- **Orchestrator:** `node trainworld/checks/boot-smoke.mjs --city nyc`.
- **Stop rules:**
  - 10a: its test passes, no held save's route moves, and no existing test's expected result changes (any change: stop and report).
  - 10b: its placement twin passes. 10c, 10d: their owes-nothing test passes. No bench pair: T-6703 found no bench action for such a click.
- **Budget:** "Trip figures, sim". NYC figures should be identical, since no save holds a blueprint crossover.

## Estimate and builder
Gemini Neon, as for landing 9.
- **10a, about 95 min:** a reader refactor plus one twin test. T-6702 took 80 min for +557/-466 lines and T-6710 94 min for +412/-127 (launches.jsonl 12-16 against landings.jsonl).
- **T-7226 (10b) about 70, T-7227 (10c) about 70, T-7228 (10d) about 50, T-7229 (10e) about 90 min.** T-6703, the nearest kind to 10c, took 147 min with a design stop.

VERDICT: simplest
edit time ok: no new whole-save work; 10c and 10d take the split's line pass, the sketch's two and the owed train work out of each crossover or merge click and hover
derived state: none new (windows read from stored chainages; `bp_hosts` is 9a2's)
visible: nothing until 10c; then a blueprint crossover (10c) or merge (10d) on a running line no longer reworks its trains until Construct
