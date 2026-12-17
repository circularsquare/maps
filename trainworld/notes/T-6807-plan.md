# T-6807 plan (rewrite 3): an end drop's changed set says only what changed

Read-only plan against master, after Step 0 (notes/T-6807-probe.md) and Neon's check (notes/T-6807-check.md). Nothing run.
Goals: serves Performance 2 (and 1); makes no goal less true.

**Changed from rewrite 2 (the check's item 5):** the model stands, but its `track_changes` clause is split off. Fix C as
written leaks on three paths and has no single owner to put it in this landing (see "Split off"). The invariant below
covers Dirty and the noted lines; `track_changes` stays a superset, which the worker already filters (`patchTrackSets`).

## What the probe settled

- The sim edit is not the gap: native end drop 126 ms against the middle drop's 120; in the browser `apply` is 88 vs 94.
- The gap is the worker's `buffers` lap (clockMain.ts `stateSteps` -> map/network.ts `networkSteps`): 530 ms on the end
  drop, 62 on the middle drop, 33 on live. Master end drop: nEdges 129-133, nNodes 172, nLines 21; middle drop 0 / 31-33
  / 1; live end drop 2 edges, 1 line. The track barely changes (one turnback crossover; 1647 edges before and after).

## Where the changed set comes from (reading)

The end drop commits one `Op::Batch` (crossovers.rs `run_line_turnbacks_core`). `world/reroute.rs#apply_rerouted_inner`
applies it as a chain, each link with its own derive, folded by `world/reroute.rs#merge_derived`: (1) the batch;
(2) `lay_joins`; (3) `home_ops`, `anchor_follow_ops`, spreads, `rekey_ops`; (4) `affected_lines` -> `rederive_ops`, then
`outer_plat_ops`, `via_ops`. Each link calls `note_lines_with` (reroute.rs:24), which notes lines for the page.

- **A. Dirty names the re-derived set.** `derive_with` returns `edges` (touched edges, every port end at touched nodes,
  ways, recuts) and `nodes` (touched nodes, both ends and every anchor of each re-fitted piece). It already knows which
  edges came out otherwise: `Derived.moved` (T-4249: touched, `refit` shape or time, ways, recuts, `changed_ends`). Yet
  five Dirty builders copy `der.edges`/`der.nodes`, and two terminal throat junctions fan out to anchors on NYC's long
  pieces: the likely 172 nodes and 130 edges.
- **B. The lines noted read the wide set or no-op ops.** `lines_touched_with` already reads `der.moved` for lines on
  track, but `back_watch(&der.edges)` / `back_over(&der.edges)` read the wide set, once per link. And `rederive_ops`
  pushes `Op::Line` unconditionally in two arms: `Why::Kept` when `resplit_routed` finds a split (impact.rs, the
  `path_changed` arm), and the bottom arm after `route_once`. Each such op puts the line in `t.lines`, so it is noted and
  its service rebuilt even when its data comes out equal: the likely 21 lines.

Which holds most of the counts is not pinned by reading; Step 1 pins it. The middle drop pays none of it (one `Op::Line`,
no track op). History agrees: 155-360 ms became 705 ms between 11-30 and 12-06 (T-4798 turnbacks, T-5417 `rederive_ops`).

## Simplest model and invariant

**Invariant: an applied edit's Dirty edges and nodes, and the lines it notes as changed (Dirty.lines and
`svc.note_changed`), hold the records its ops wrote and the records whose derived output differs from before. A record
derive worked out again and found the same is not named. No link emits an op that writes a record as it already is.**

Store once, not repair: derive already compares old and new (shape, time, ends), and `rederive_ops` has the stored line
to compare with. `Derived` keeps two sets with one meaning each: `edges`/`nodes` are the work scope (what was re-derived,
what to validate, re-anchor, re-key, rebuild capacity on); `moved` plus a new `moved_nodes` are the changed set. Every
reader that reports reads the changed set; every reader that works or checks keeps the work scope. Filtering in the worker
is not simpler: it still pays the reads, the services rebuilt and the strokes for lines that did not move.
Touched records stay named whatever they hold (the check's no-op point): derive cannot see a no-op write after
`apply_op`, so no-op writes are stopped where they are made (fix B), not guessed at in derive.
Track rules: 0 rows added, 0 removed.

## Build

**Step 1, attribution (about 15 min, scratch, removed before landing).** Native probe as in T-6807-probe.md,
`drop_stop(1, 0)` on `T-007-real-nyc.save`. Per link of `apply_rerouted_inner` and for the final Dirty, print: edges and
nodes named, and how many of them have unchanged edge data, shape and ends; lines from `back_watch(der.edges)` against
`back_watch(der.moved)`; `rederive_ops` ops by `Why`, and how many equal the stored `LineData`; how many ops of any link
write a record as it already is; and `take_track_changes`' size and how many of its ids have changed track rows (the
`rows` read in track_changes_tests.rs). Stop rule: if A and B together explain less than half of the 130 edges or 21
lines, stop and report.

**Fix (small, at the source):**
- **A.** `net/derive.rs#derive_with` fills `Derived.moved_nodes`: touched nodes and stations, nodes where the `seen` loop
  finds ends or built ports changed (the compare that feeds `changed_ends`), and the end nodes and anchors
  (`piece_nodes`, `stops_cut_on`) of each refit, way or recut piece. `world.rs#Dirty` gets one constructor from a
  `Derived` (moved, moved_nodes, crossings), and all five builders use it: `world/history.rs#trial_light`,
  `#commit_local`, `#take_back_local`, `#services_begin` (the reslot branch) and `#services_time`.
  `world/reroute.rs#merge_derived` carries `moved_nodes`.
- **B.** `world/history.rs#lines_touched_with` reads `der.moved` for `back_watch`/`back_over`, as it does for
  `lines_on_edge` (T-4249's rule). `world/impact.rs#rederive_ops` ends each line with at most one op: the last data it
  worked out, emitted only if it differs from `net.line_data(l)`. This replaces the three push sites (the settle arm
  already compares runs); the settle-then-route case keeps the later data, as "its ops, coming later, win" says now.

If Step 1 shows A or B carries all of it, land that one and leave the other. Not changed, on purpose: the `lay_joins`
seed (it writes only ends with no id, a real change), `affected_lines`' pool (it also scopes `diff_impact`'s rows; with B
a wide pool costs native time only), capacity scope and Dirty.resources (resources are renumbered by the scoped rebuild).

## Readers, from a search (master)

| Thing | Owner | Readers, and what this plan does |
|---|---|---|
| Dirty edges/nodes | world.rs `Dirty` (new constructor) | built at history.rs:326 `trial_light`, :628 `commit_local`, :688 `take_back_local`, :1335 `services_begin`, :1554 `services_time` (all switch); read by wasm/edits.rs:80 -> kept.rs:501, :515 `Kept::note` (prices), touched.rs:74-75 `Touched::note` -> stateRows.ts:334; snapshot.rs:20 `dirty_edges` -> clockMain.ts:152-153 (edge speed, mercator, platforms, `railStale`); world/ops.rs:121-122 `merge_dirty`; bench.rs:329 |
| `Derived.edges/nodes` (work scope, kept) | net/derive.rs `derive_with` | history.rs:331, :334 `trial_cost_scope`; :538 `roll_back` (test); :1234 `EditProbe`; :1343, :1347, :1395 `services_begin` capacity; :1415 `services_weekend`; :1538-1539 `services_time` resources; reroute.rs:141-142 `lay_joins` seed; :152 `home_ops`; :162, :287 `anchor_follow_ops`; :185, :318 `rekey_ops`; :235 apart; :378-379, :410-411 `check`; impact.rs:208 `affected_lines`; history.rs:508, ops.rs:229 `anchor_follow_ops` |
| `Derived.edges` in line notes (switch) | history.rs `lines_touched_with` | :1572 `back_watch`, :1574 `back_over`; called by :1563 `lines_touched` (`services_begin` :1337) and :1640 `note_lines_with` <- reroute.rs:24, history.rs:1255 |
| `Derived.moved` (already narrow) | derive.rs:259, :362 | history.rs:866 `trains_read`; :1568, :1579-1585 `lines_touched_with`; reroute.rs:775 `merge_derived` |
| `Derived.moved_nodes` (new) | derive.rs `derive_with` | the Dirty constructor; reroute.rs:775 `merge_derived` |
| `rederive_ops` ops | impact.rs:306 (pushes :336, :353, :366, :382) | reroute.rs:198-201 (applied, noted, merged) |

Kept money re-prices Dirty's edges and nodes. An unchanged re-fit gives the same price (fit, ground and road crossings
come from the same shape); `TrackApi::kept_check` in the suite is the check. `railStale`: a piece's rails change only
with its compile or spread, which `moved` names (`changed_ends`, `t.spread_edges`); the new test checks rails too.

## Deletes

- The probe and its prints.
- `rederive_ops`' three separate `Op::Line` pushes (one emit per line instead).
- The five hand-built Dirty literals in history.rs (one constructor).

## What the player will see

Dropping an end stop from the group panel (or clicking off a line's end stop) shows up about as fast as dropping a
middle stop. Edits that lay or remove a turnback crossover near busy stations get the same. Nothing drawn, routed or
charged changes.

## Not asked for

None.

## Edit time and derived state

Removes work: fewer records read, services rebuilt and strokes rebuilt. No scan in a loop, no whole-save work: the
compares are ones derive and `rederive_ops` already make. Derived state: `moved_nodes`, kept beside `moved` in
`Derived` and merged in `merge_derived`; nothing stored on `Network`. The risk is a changed record left unnamed (a stale
row): covered by `?patch=check`, `kept_check` and the tests below.

## Split off (file as a new task if Step 1 shows unchanged ids in `take_track_changes` on the end drop)

"A sketch or trial taken back names no track change." Gating `derive_with` on `LineChecks::Watch` misses three paths:
`set_bundle_of` (net/store.rs:613, from net/edit.rs:282, :362, :385, outside derive), `allow_mend` trials that derive with
Watch (reroute.rs:88), and refused edits rolled back after a Watch derive (history.rs:1251-1255). Sketches are taken back
at 118 call sites with no shared end. Design for that task: derive is the one writer (the bundle-only `set_edge` path
notes its edge in the touch); a TrackWorld flag set by `apply_rerouted_inner` when `trial` stops recording; and
`apply_checked_core`'s rollback and `trial_with_bill` (beside its `svc.moved` restore) put the set back as it was. Its
test: a sketch plus unsketch, an `allow_mend` trial and a refused edit each leave `take_track_changes` empty.

## Production files

- `trainworld/sim/src/track/net.rs#Derived`
- `trainworld/sim/src/track/net/derive.rs#derive_with`
- `trainworld/sim/src/track/world.rs#Dirty`
- `trainworld/sim/src/track/world/history.rs#trial_light#commit_local#take_back_local#services_begin#services_time#lines_touched_with`
- `trainworld/sim/src/track/world/reroute.rs#merge_derived`
- `trainworld/sim/src/track/world/impact.rs#rederive_ops`
- `trainworld/sim/src/track/wasm/touched/track_changes_tests.rs#t6807_end_drop_names_only_changes`
- No app change, no docs change (no rule moves). Changelog: "Removing a line's end stop shows up faster", area lines.

None of t6804's (`commit_recorded`, `commit_with`, `restore`) or T-6816's (`services_settle`) functions are edited.

## Done command, tests, stop rules

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then
  `node trainworld/checks/gates.mjs --change fix`. Must keep passing: world/impact_tests.rs (with
  `t5496_removal_report_parity`), `t6556_track_changes_match_whole_reads`, the `kept_check` tests, quad_edit_tests.rs
  `drop_stop_end_line_and_stop_passed_keep_the_path`, and the `lines_touched` debug assert in `services_begin`.
- New test, the invariant's own, fixture copied from crossover_tests.rs `t5348_nearby_crossover_turnback_invariant`
  (auto crossovers on): an end drop that lays a turnback. Read edge rows, node rows and rail polylines before and after.
  It shows every record that differs is in Dirty, every Dirty edge and node outside the ops' own records differs, and
  every line noted has a changed path, runs or service.
- Probe after the fix, same run: same laid ops, runs and paths as before; Dirty counts down from about 130/172/21.
- Builder: one `edit_bench --only order --steps` NYC run, tree beside master and live 0.4.7.4 in one session. Stop rule:
  the end drop's network within 20% of live's, and `buffers` within 20% of the middle drop's. If not, report the split.
- `held-saves.mjs` not needed (no load path change).

## Estimate and builder

About 70 min: 15 for Step 1, 30 for A and B, 25 for the suite, gates and the new test. Builder: Opus. The change sits in
the chain every track edit uses, and a missed name is a quiet stale row; it is not Neon track-rule work.

## Shared with the sibling tasks

- **T-6806 (station built, 3x): likely shared.** Placing a station runs the same chain, and derive's fan-out to anchors
  and lines is what A and B narrow. Its planner should read nEdges, nNodes and nLines in its `--steps` split.
- **T-6804 (undo after a stop click, buffers +62): not this cause.** That undo puts back one `Op::Line` with
  `rerouted = false`. Undoing an end drop would share this cause; B shrinks that inverse too.

VERDICT: simplest (name only what changed, from compares the code already makes); Step 1 decides which of A and B land.
