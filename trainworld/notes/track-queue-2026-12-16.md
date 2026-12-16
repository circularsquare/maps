# Track queue, 2026-12-16 (read-only survey for the orchestrator)

## Proposal

Held files (do not start anything that touches them until the tree lands):
- t6564 (T-6564, 9a1): tracks.rs, derived.rs, compile.rs, ends.rs, lateral.rs, save.rs + save/blocks/late.rs, net/{conns,corridor,derive,edit,stations}.rs, world/{join,ops}.rs, wasm/{draw,flyover,lines}.rs, track-rules.md. It holds `Network` and save.rs.
- t6603: service.rs, service/build.rs, wasm/mend.rs, wasm/saves.rs, world/load.rs (plus mend tests).
- t4442 (T-6717): app/src/workers/{clockMain,clockDemand,clockPanic,stateRows}.ts, tools/edit_bench.mjs, docs/architecture.md.
- t6689 (T-6685 L3): test files only (plats_tests.rs quad_stations, flat-crossing test, t4024), plus the raw-write gate. t6720: pipeline only, no track files.

Run together first (3 now, the 4th the moment t6564 lands):
1. T-6570 (P1, Neon 75): net/spread.rs#spread_group, spread/parting.rs, net/stations.rs#anchor_stretch, passing.rs, loops.rs. Disjoint from t6564 by function (stations.rs is shared as a file, `anchor_stretch` is not in its list; watch the merge).
2. T-6482 (Astra 40): app-only, app/src/map/trackSnap.ts and trackDraw.ts. No sim file, so no overlap with 1 or with any held tree. Must land before T-6702 (which reads trackSnap).
3. T-6558 (Neon 120): new reach_tests.rs, edit-reach.mjs, reach-known.json, agent_cargo.py, one line in track/mod.rs. No model files. Only risk: gates.mjs, which t6689's raw-write gate may also edit (different gate). Its plan is a section of the design doc, not a separate check: one-line check by the orchestrator before launch.
4. T-6710 (Astra 110, 9a2) as soon as t6564 lands: derive.rs#derive_with, paths.rs#track_part, derived.rs, compile.rs, net.rs, store.rs. Does not touch spread.rs, stations.rs, loops.rs or passing.rs, so it can sit beside 1.

As each lands:
- T-6482 done: if t6603 has landed, T-6625 (Astra 50; ends.rs, reroute.rs, history.rs, ops.rs#apply_spread_updates, load.rs, mend.rs). Else T-6495 (look, app only) or T-6456 (app tools code health) as fillers.
- T-6625 done: T-6491 (Neon 75; crossings.rs#add_track/segment_ops, ends.rs#LaidEnds, reroute.rs#apply_rerouted_inner). Same functions as T-6625, so never together. Then T-6366 (load/mend/saves; same files as T-6625, so serial too).
- t6603 landed: T-6545 (service/build.rs#build_line, lattice.rs, gap_pass; no overlap with T-6625's files) in its own slot; T-6705 follows it in that slot once she answers a-2026-12-16-7 (also service/build.rs, validate.rs, cycle.rs). Then T-6477 (note_moved, span_of in the same file).
- T-6570 done: T-6534 (net/spread.rs#room_out; same file as T-6570, so after it, never beside it). Then T-6661 L1a if she answers a-11/12/13 (net/spread/lanes.rs only), L1, L2 in that slot.
- T-6710 done: T-6702 (65 port-count readers across net/*, app snapping), but only when the stations/spread slot is between landings (it reads stations.rs, spread.rs). Then T-6703. T-6702 and T-6703 and T-6710 are one serial chain (all change `Network`'s node tables).

Start planners now (Opus, read-only; nothing else waits on more):
a. T-6565 + T-6566 (edit-speed landings 10, 11; both after T-6564; crossover/flyover tools, unbuilt station). One planner, two plans.
b. T-6567 + T-6560 (landings 12, 5; Construct/New line/Delete line on the change set; blueprint undo/redo). Replaces T-4451, which can close into T-6567.
c. T-6485, T-6486, T-6487, T-6488 (picks as hints, goal T6; T-6487 mostly deletes). Four tasks wait on one survey-to-plan pass.
d. T-6516 + T-6517 (broken-routes design landings 2, 3). Next after these: T-6668 landing 2 with T-6632 (D6 retries and riders staying on a looping train), T-4442 landing 2 after the T-6717 Asia bench, T-6492 after T-6661 L1.

Asks that hold work: a-2026-12-16-11/-12/-13 (T-6661, four landings), -14 (T-6618), -15 (T-6718+T-6612, and the R66 merge inside T-6483), -7 (T-6705). Note T-6661 L1 deletes `Shift`/`Kind`: T-6647 and T-6497 close or shrink there, so do not plan them separately.

## Table

Plan hashes are the last commit of the file. Check = verdict lines (VERDICT / CHECK). All checks quoted say "VERDICT: simplest", "edit time ok", "visible: as asked" unless noted. "PWF" = CHECK: PASS WITH FIXES (fixes go in the brief). Section: A ready now, B ready after something lands, C needs a plan, D waits on Anita, H held/running.

| Task | Line | P | Plan (commit) | Check | Production files (as written in plan) | After | Waits on | Min / model | Sec |
|---|---|---|---|---|---|---|---|---|---|
| T-6564 (9a1) | edit-speed | 2 | T-6564-plan (6ad0c4cc1) | simplest, PWF | tracks.rs#BlueprintNode, net/edit.rs#built_view, lateral.rs#slice_lateral, net/corridor.rs#join_across, world/join.rs#join_within, world/ops.rs#apply_raw | - | - | 80 Astra | H |
| T-6717 (T-4442 L1) | edit-speed | 2 | T-4442-plan-next3 (888a1e34b) | simplest, PWF | clockMain.ts#buildState#ROWS_PIECES, stateRows.ts, clockPanic.ts#quiet, clockDemand.ts#scheduleSnapshot, edit_bench.mjs, architecture.md | - | Asia bench | 30+40 Astra | H |
| T-6603 | track-simplify | 1 | T-6603-plan (2bdf4fc46) | simplest, PASS | service.rs, service/build.rs, wasm/mend.rs, wasm/saves.rs, world/load.rs | - | perf compare | 45 | H |
| T-6689 | checks | 2 | T-6685-plan (d25ae1d4c) | simplest, PWF | wasm/plats_tests.rs#quad_stations, flat-crossing test, t4024, raw-write gate | T-6688 | - | 90 Neon | H |
| T-6720 | world-rebuild | 2 | - | - | pipeline/parts_run.py, plan_sources.py | - | - | - | H (no track files) |
| T-6570 | track-rework | 1 | T-6570-plan (98c4392c6) | simplest, PWF (2 builder notes) | net/spread.rs#spread_group, net/spread/parting.rs#Leaving, net/stations.rs#anchor_stretch, passing.rs#passing_windows, loops.rs#anchors_reaching#station_pieces, 2 docs | T-6501 (landed) | - | 75 Neon (tree t6570 stale: fresh worker) | A |
| T-6482 | track-rework | 2 | T-6476-plan landing 3 (5c5b983af) | simplest, PWF (6 fixes) | app/src/map/trackSnap.ts#pointerJoin#pickNodeTrack, trackDraw.ts#joinReq | - | - | 40 Astra | A |
| T-6558 | edit-speed | 2 | edit-speed-guard-plan (5984a64d2) | simplest (inside the design doc, no own check) | track/reach_tests.rs (new), mod.rs, tools/agent_cargo.py#reach, checks/edit-reach.mjs, reach-known.json, gates.mjs | - | - | 120 Neon | A |
| T-6534 | track-rework | 2 | T-6534-plan (cf776e96a) | simplest, PASS | net/spread.rs#room_out, wasm/spread_tests.rs, i18n/context.json, track-and-service.md (tree t6534 stale) | - | - | 40 Neon | A (after T-6570: same file) |
| T-6491 | track-rework | 2 | T-6491-plan (5984a64d2) | simplest, PWF; visible "pending her answer on direction" (plan text records her "keep what we do today") | wasm/crossings.rs#add_track#add_track_plan#added_pick#segment_ops#roomier_left, ends.rs#LaidEnds#opened_spreads, world/reroute.rs#apply_rerouted_inner | - | verify direction answer | 75 Neon | A (not beside T-6625/T-6718) |
| T-6495 | track-drawing | 2 | T-6495-plan (eec562b73) | simplest, PWF (4 fixes, T-6201 overlap) | app/src/map/ribbonSlots.ts, networkLines.ts, networkEdges.ts, lineBands.ts, bandConstants.ts + 3 tests | - | - | 90 Astra | A (look; filler) |
| T-6456 | code-health | 2 | T-6456-plan (2536a8316) | simplest; check3 PWF (c18f7c1ed) | app drawing tools (tools.ts), findings 5, 6, 9 | - | - | not given | A (filler) |
| T-6606 | checks | 2 | T-6573-plan L2 (a426053b5) | simplest, PWF (4 fixes) | wasm/edit_table_tests.rs, invariants_tests.rs, spread_tests.rs (test files; L2 list not shown separately) | - | - | 70 Astra | A (test files overlap t6689's; low) |
| T-6607 | checks | 2 | T-6573-plan L3 (a426053b5) | as above | allocator to crate root, one table row | - | - | 50 Astra | A (filler) |
| T-6609 | track-rework | 2 | T-6609-plan (fcd0ec787) | simplest, PWF (4 fixes) | docs/track-rules.md, gates tests (docs only) | - | - | not given | A (late: track-rules.md edited by every landing) |
| T-6710 (9a2) | edit-speed | 2 | T-6564-plan 9a2 (6ad0c4cc1) | simplest, PWF | net.rs#path_part#PathEntry, net/store.rs#path_nodes, derived.rs#DerivedEdges..., compile.rs#compile_node..., net/derive.rs#derive_with, net/paths.rs#track_part | T-6564 (open) | - | 110 Astra | B |
| T-6702 (9b) | edit-speed | 2 | T-6564-plan 9b | as above | one port-count accessor; ~65 readers across net/*, app snapping | T-6564, then after T-6710; after T-6482 | stations/spread slot quiet | 120 Astra | B |
| T-6703 (9c) | edit-speed | 2 | T-6564-plan 9c | as above | wasm/draw.rs, drawing tool and preview, selection | T-6702 | - | 90 Astra | B |
| T-6625 (+T-6628) | track-simplify | 3 | T-6625-plan (b8edc0774) | simplest, PASS | ends.rs#EndFrame#end_off#end_target#end_eases, world/reroute.rs#end_ops#apply_rerouted_inner, world/history.rs#sketch_ended, world/ops.rs#apply_spread_updates, world/load.rs#store_missing_ends, wasm/mend.rs#mend_one | T-6603 | - | 50 Astra | B |
| T-6366 | track-rework | 2 | T-6366-plan (debade1d7) | simplest, PWF (2 details) | world.rs#TrackWorld, world/load.rs, wasm/mend.rs#MendOut, wasm/saves.rs, mend_tests, ToolNotes.tsx, i18n en.json | T-6603 (and T-6625: same files) | handoff says its tree is "paused (hers)": confirm | 60 | B |
| T-6545 | track-simplify | 2 | T-5456-L3b-plan (ad1f271ac) | simplest, PWF (4 fixes) | service.rs#LineSvc, service/build.rs#build_line, service/lattice.rs, span/gaps.rs, gap_pass.rs, gap_pass/auto.rs, demand/kernel/search.rs#even_classes | T-6603 | - | 70 | B |
| T-6477 | map-look | 2 | T-6477-plan (03b155209) | simplest, PWF | wasm/service.rs#run_samples, polylines.rs, runrows.rs, service/build.rs#note_moved#span_of, then app | T-6603 | - | 45 Neon + 60 Astra | B |
| T-6483 | track-rework | 3 | T-6476-plan landing 4 (5c5b983af) | simplest | wasm/route.rs#carry_pick_across#link_ends, wasm/draw.rs#link_pick, net/conns.rs#bundle_pick, trackSnap.ts | T-6482 | a-15 for the R57/R66/R69 merge (90 min) | 40 Neon (+90) | B/D |
| T-6661 (L1a) | track-rework | 2 | T-6661-plan (17521cac1) | simplest, PWF (4 gaps) | net/spread/lanes.rs#lane_shifts#solve_shifts#narrowest_gaps (L1: net/stations.rs#continues_across, net.rs#Meets, wasm/snapshot.rs, stationSnap.ts, issues.ts; L2: wasm/stations.rs#end_kept_op; L3: net/corridor.rs, net/spread.rs) | order: 9a1, L1a, L1, L2, T-6702, T-6610, L3, T-6492 | a-11, a-12, a-13 | 60/85/50/90 Astra | D |
| T-6718 + T-6612 | track-rework / simplify | 2 | T-6718-plan (58fb43cee) | simplest, PWF | net/conns.rs#pair_window#non_meeting_multi_joins#co_located_fan_in, invariants.rs#after, wasm/crossings.rs#segment_ops, wasm/rebuild.rs#edge_ops_strip | T-6564 (conns.rs) | a-15 | 60 Astra | D |
| T-6618 | track-simplify | 2 | T-6618-plan (f8f1626c9) | simplest; CHECK: FAIL (Track 1 vs Track 3 goal conflict) | ends.rs#meet_old_leads, save.rs#MEETING_JOINS_LEVEL, save/decode.rs, net.rs#Network, net/store.rs, wasm/saves.rs | T-6564 (save.rs, Network), T-6603 | a-14 | 60 Astra | D |
| T-6705 | track-rework | 2 | T-6705-plan (b494a3387) | simplest, PWF (5 fixes) | net/validate.rs, net/cycle.rs, perdir.rs, runs.rs#reversals_ok, service/build.rs#build_run#rail_line, turns_tests, balloon_tests | T-6603; T-6545 same file | a-7 (R27/D6 wording) | 95 Neon + 15 step 0 | D |
| T-6615 | track-simplify | 3 | none | - | refusal strings | - | wording goes to Anita first | - | D |
| T-6565 | edit-speed | 2 | none (design doc landing 10) | - | crossover, flyover, merge, unjoin tools (wasm/flyover.rs is in t6564) | T-6564 | plan | 110 Neon | C |
| T-6566 | edit-speed | 2 | none (landing 11) | - | station on built track (stations.rs, spread) | T-6564 | plan | 110 Neon | C |
| T-6567 | edit-speed | 2 | none (landing 12; replaces T-4451) | - | Construct, New line, Delete line | T-6703 | plan | 120 Neon+Astra | C |
| T-6560 | edit-speed | 2 | none (landing 5) | - | blueprint undo/redo | after 9c | plan | 70 Neon | C |
| T-6485, T-6486, T-6487, T-6488 | track-rework | 2 | none (picks-as-hints survey, 8dc155a1a) | - | station at joint; picked platforms on loop edits (~50 lines); reverse (mostly deletes); waypoint track | - | plan | not given | C |
| T-6516, T-6517 | track-rework | 2 | none (loose-ends-design, f3f580baf) | - | broken-route marking, turn-back ring | - | plan | 60, 75 | C |
| T-6492 | track-rework | 2 | needs its own plan (T-6362-plan L2) | - | net/stations.rs#continues_across etc. | T-6661 L1-L3 | plan | 90 Neon | C |
| T-6632 | track-rework | 2 | none ("needs a plan") | - | kernel/search.rs, boarding.rs, demandPack.ts | - | plan | 60-90 | C |
| T-6668 (L2-3) | track-rework | 2 | outline only in T-6668-plan | L1 landed | D6 retries and v0.4 turning | with T-6705 | plan | 45 | C |
| T-4442 (L2) | edit-speed | 2 | "plan it then" | - | chosen by the Asia bench line | T-6717 | bench | 60-90 | C |
| T-6647 | track-simplify | 2 | none | - | `Shift` refusal in net/stations.rs | T-6661 L1 may close it | - | - | C (fold) |
| T-6497 | track-rework | 2 | folded into T-6661 L1 | - | closes at L1 | T-6661 | - | - | D |
| T-6574 | track-rework | 2 | none | - | loop ends past platform | T-6570 | plan | 30 Neon | C |
| T-6626 | track-rework | 3 | none | - | Korea day 1737 joint | - | plan | - | C |
| T-6455 | code-health | 2 | T-6455-plan (2223c8e66) | check3 uncommitted: "simpler exists" | reroute.rs RerouteOpts | - | re-plan | - | C |
| T-6690, T-6691 | checks | 2/3 | T-6685-plan L4, L5 | PWF | test helpers across wasm tests | T-6689 | serial | 60, 90 Neon | B |
| T-6195, T-6318, T-6621, T-6195 | track-rework/simplify | 3 | none (T-6318 has plans) | - | P3, 20-30 min cleanups | - | - | - | C (later) |
| T-6334 | track-rework | 2 | T-6609-plan | - | docs/track-rules.md | T-6609 and the rework | - | 40 Opus | C (late) |
| T-6593, T-6479, T-6513, T-6187, T-6592, T-6568, T-6212 | drawing / look | 2-3 | none | - | app drawing / map-look | - | - | - | C (look; low) |
| T-5456, T-6338, T-6704, T-6660 (P4) | - | - | design / script | - | not on the track model | - | - | - | out |
| T-3550, T-5506, T-5873, T-4153, T-6275, T-6311, T-6345 (bench only now), T-4451 (replaced by T-6567) | edit-speed | 1-3 | - | - | benches and page-side work, no track model files | - | - | - | out |
