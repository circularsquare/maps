# T-6617 plan: old saves get back every drawn passing loop

**Call made mid-build, 12-16 05:33 (orchestrator, to t6617):** Design round 3 is done: rebase your tree onto master (node trainworld/checks/agent-tree.mjs rebase t6617 from the maps root), then build trainworld/notes/T-6617-plan.md as rewritten (commit 9754244e1): entries on a piece the edit widened from one track are rekeyed by track_of and never read as stub legs; lay_old_loops stays as on master; your earlier step 1 log stays in notes. Start with step 1b. Fold in the plan check's two gaps (trainworld/notes/T-6617-check.md item 5): step 1b logs both line_path and line_back entries (check_line validates both), and op_info tracks pieces cut from 1-track pieces in the same batch so chained splits count as widened too. Any test whose expected result would change: ask with question.py before changing it. Then the full suite, the Polska test (save in artifacts/trainworld/scratch/t6617/fetched/), held-saves.mjs. A failing test otherwise: fix your own code and keep going.

Written 12-16 against master e047171d3 by a read-only planner. Third version: Neon's check of the second
(notes/T-6617-check.md, FAIL) is right, checked against the code below; the batching and shared-builder plan is
dropped. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`. One landing, builder Astra.

## What the step 1 log showed (.tw-trees/t6617/trainworld/notes/T-6617.md)
- Polska day 15922 is save level 39 (`cycle_lenient`, `conns_old`). No split or doubling was refused.
- At the 13 stations that keep one side, the side lost is the first tried (lower piece id); 539 loses both (piece
  547 is 581's first side too). Each lost piece was undone because line 12 or 53 failed `check_line` with LinePath.
- Master: total rail 6,549,372.6 m; the 14 nodes' second-track metres and the 60 running lines are in that log.

## The cause
- `world/reroute.rs` `apply_rerouted_inner` applies the edit (which derives the stub turns) and only later runs
  `rekey_ops`, which moves each line entry on a re-laid piece onto the track that now runs its way (`rekey_edges`,
  `compile.rs` `Network::rekeyed`).
- `rekeyed` refuses any entry with `entry_track(p).is_some()`. `entry_track` (stubturn.rs) is `track_of(p)` or, for
  a wrong-way entry, the stub leg it lies on. The refusal is right for a line already using a stub leg (stubturn_tests
  `t5415_stub_entry_d_slot`: "never rekeyed onto its partner").
- Doubling a single under a line: on the double, one track runs each way, so the line's entries one way no longer
  run (`track_of` None) and should be rekeyed. But since T-6551, where the doubled part is a passing loop's end
  (`loops.rs` `passing_loop_end`) and its joins are stored in the same edit, `compile_stub_turns` makes a Y there and
  its wrong-way legs cover exactly those entries. `rekeyed` then reads them as stub legs and leaves them, the path
  fails at the station (`steps_on_at`, or `stubs_use_single`), and the load undoes the piece.
- Why only the first side: with one side single, `passing_loop_end` holds only by its "through station, loop only on
  its approach" branch, which needs the doubled part to be the station's home piece; `home_pick` picks the lower
  piece id (net/stations.rs). The other side alone makes no Y, so its rekey works and it is kept.
- Why not before T-6551: on an old save an Auto end with no id had no `linked_ends`, so no Y and no legs formed during
  the load (notes/T-6604.md).
- Why laying both sides in one edit doesn't help (my second plan): then `on_loop(n)` holds, `passing_loop_end` is
  true for both parts, both get legs before `rekey_ops`, and both are refused.
- The fault is general: any edit that widens a single a line runs on, where the result is a passing loop end (the
  station tool's loop, Add a track, a rebuild to double, a loop lengthened), leaves those entries on wrong-way legs.
  In a player's network the line is then routed again (`rederive_ops`), which hides it; an old lenient path can't be.

## Simplest model and invariant
- **Invariant: widening a single never turns a line's running entry into a stub leg.** A piece that had one track
  before the edit can hold no stub leg (`stub_at` and `stub_walk` skip pieces under 2 tracks), so on such a piece
  every entry that no longer runs its way is moved onto the track that does, legs or not. Entries on pieces that were
  already 2+ tracks keep today's rule, so a line already on a leg stays there.
- One fact is new: which pieces of an edit were widened from one track. `world/impact.rs` `op_info` already walks
  the op before it applies and already compares each Op::Edge with the piece as it is (`laid`); it records these too.
- Nothing is repaired after the fact and lay_old_loops is unchanged: its per-piece check now passes, so both sides
  are kept. No batching, no `loop_ops`, no change to `with_loops`: **none of the one-builder change earns its place.**
- **Why nothing simpler works.**
  - Rekey before deriving stub turns: stub turns are derived inside the apply; reordering would split derive.
  - Drop the leg check in `rekeyed`: breaks the stub-leg rule (t5415_stub_entry_d_slot) for lines on real stubs.
  - Exempt only load or only loops: the same fault hits every widening edit; one rule for all is simpler.
  - Narrow `passing_loop_end`: changes which stub turns exist for player networks.
- **Track rules: 0 rows added, 0 changed, 0 removed.** No row states the rekey rule (T-4033 is code-level); the stub
  leg rule stands as it is.

## Changes
1. **Step 1b, confirm (about 10 min, one run, before any code).** In the worker's Polska test, a temporary log for the
   first lost plan of each line (piece 3588, line 12; piece 2338, line 53), after its edge apply and before the undo:
   for each of that line's entries on the doubled part, `track_of(p)`, `entry_track(p)`, `rekeyed(p)`; plus
   `passing_loop_end` for the part and the first failing step in `path_runs`. **Neon's cause holds** if some entry has
   `track_of` None, `entry_track` Some and `rekeyed` None. **Stop rule:** if every entry on the part has `track_of`
   Some, or the failing entry has `entry_track` None, or rekeying it by hand in the log (`rekeyed` without the leg
   check) still leaves `path_runs` false, stop and report the log: the plan is wrong. The log goes before landing.
2. **world/impact.rs `op_info`**: `OpInfo` gains `widened`: each Op::Edge giving two or more tracks to a piece that
   has one now, or to a piece an Op::Split earlier in the same op cut from a one-track piece (the station tool's loop
   sends splits and doubling in one batch).
3. **compile.rs `Network::rekeyed`**: its body moves into `rekeyed_on(p, widened: bool)`, where `widened` skips the
   stub-leg refusal (`track_of` instead of `entry_track`). `rekeyed(p)` stays as `rekeyed_on(p, false)`, so its other
   readers don't change.
4. **world/reroute.rs `rekey_edges(edges, widened)`**: entries on a piece in `widened` use `rekeyed_on(p, true)`.
   `rekey_ops` passes the pre-edit `info.widened` (from `pre`; empty where `!rerouted`).
5. **wasm/stations.rs `extend_loop_op`**: its `rekey_edges` call passes the parts as `widened` (each is a single
   doubled by `extend_tracks`).
6. **lay_old_loops, docs**: no change. `docs/track-and-service.md` already says the loop is laid unless a line would
   break, which is now true.

## Readers, from a search (owner of each in brackets)
- **`rekeyed` [compile.rs:378]:** reroute.rs:313 and :320 (`rekey_edges`, move to `rekeyed_on`), world/load.rs:747
  (`flip_right_hand`, unchanged: a flip widens nothing), stubturn_tests.rs:286 (unchanged, leg kept),
  trackflip_tests.rs:785 (unchanged: a quad, not widened).
- **`rekey_edges` [reroute.rs:302]:** reroute.rs:298 (`rekey_ops`), stations.rs:1787 (`extend_loop_op`).
- **`entry_track` [stubturn.rs:400], unchanged; its readers are untouched:** compile.rs:380, :905; derived.rs:303,
  :333; invariants.rs:259; net/paths.rs:283, :402; net/propose.rs:113, :167; net/stations.rs:848, :862, :876-877;
  net/validate.rs:645; platgoal.rs:143, :181, :211; runs.rs:78; service/build.rs:146; shunt.rs:274, :276;
  wasm/platforms.rs:399, :417; wasm/polylines.rs:195, :235, :688; wasm/saves.rs:99; tests balloon_tests.rs:573,
  conns_tests.rs:1967, cycle_price_tests.rs:66, mend_tests.rs:1738, :1921, stubturn_tests.rs:74, :284-285,
  trackpaths_tests.rs:135, :139.
- **`OpInfo` [impact.rs:85]:** built by `op_info` (impact.rs:88), read in reroute.rs `apply_rerouted_inner`
  (`pre`) and impact.rs `affected_lines`; the new field is read only by `rekey_ops`.
- **Tests that could move:** any that widens a single under a running line where the double ends a passing loop:
  wasm/passloop_tests.rs (station tool loops with a line, `t4932_*`), wasm/lanes_tests.rs `t5602_*`,
  wasm/offset_tests.rs `t5578_*` (loop lengthening), wasm/rebuild_tests.rs and addtrack_tests.rs (single to double),
  wasm/conns_tests.rs `t6551_*`, wasm/edit_table_tests.rs (274 edits that must match master). Today such a line is
  routed again after the edit; now it keeps its path on the right track. A changed expected result is asked before
  it is changed (CLAUDE.md "A failing test"), with the old and new route.

## Deletes
- The step 1 and 1b logs. Nothing else: no batching or shared builder is added, so nothing is moved.

## What the player will see
An old save with passing loops only drawn on single track loads with every loop laid, both sides. On the Polska day
15922 save, 14 stations get back their second track (1,242.7 m in all), and lines 12 and 53 run as before. In a new
game, adding a second track, a station loop or a rebuild under a running line keeps the line on the track that runs
its way, instead of rerouting it after the edit (the route should come out the same). T-6551 shipped in 0.5.0.3: one
changelog fix item (area track, `--fix`, `--note "fixes T-6551 old-save loops"`), no new strings.

## Not asked for
- held-saves.mjs compares lines only, so 1,242.7 m of lost track passed it. Should it also compare each save's total
  rail metres against its pin?

## Edit time and derived state
- **Edit time ok.** `op_info` already visits each Op::Edge and Op::Split and reads the piece's current tracks; the new
  list is one more push there. `rekey_edges` does a lookup per entry it already visits. No scan over the world, no
  per-preview work.
- **Derived state: none.** `widened` lives in one edit's `OpInfo` and is gone after it.

## Production files
- trainworld/sim/src/track/compile.rs#rekeyed#rekeyed_on
- trainworld/sim/src/track/world/reroute.rs#rekey_ops#rekey_edges
- trainworld/sim/src/track/world/impact.rs#OpInfo#op_info
- trainworld/sim/src/track/wasm/stations.rs#extend_loop_op

## Tests, done command, fixture
- **Held saves:** only `trainsworld-polska-day-15922.save`, already in artifacts/trainworld/scratch/t6617/fetched/
  (passed with `--save`). held-saves.mjs reads its own folder for the rest.
- **Real case (ignored), wasm/passloop_tests.rs `t6617_polska_drawn_loops_laid_on_load`** (step 1's test as asserts):
  the 14 nodes' second-track metres equal the "Before T-6551" column of notes/T-6604.md to 0.1 m; total rail equals
  6,549,372.6 m plus 1,242.7 m to 0.1 m; no `off_track_pairs` or `non_meeting_multi_joins` at those nodes; the 60
  lines running in step 1 still run.
- **Default suite, wasm/passloop_tests.rs `t6617_widened_single_rekeys_off_stub_legs`:** the shape of
  `t4932_node_station_both_sides_loop_pairs_straight_through_only` (a Polska-like node station) with its line laid
  first, then only the home side doubled through the station tool's path. Must show the line's entries on the doubled
  part all have `track_of` Some after the edit and its path unchanged except for keys. It must fail on master first;
  if it passes there in 2 tries, drop it and report.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (the change moves routes after
  widening edits); the Polska test with `--ignored --nocapture`; `agent_cargo.py wasm`, then
  `node trainworld/checks/held-saves.mjs --new <tree wasm dir>`, which must show no failure on a save master passes in
  the same run and Polska no worse than master (any new failure reported with save and line, never pinned by the
  worker); `node trainworld/checks/gates.mjs --change fix`.
- **Budget:** "Trip figures, sim" with `--full`; the orchestrator's NYC figure diff at landing (widening edits only
  touch routes at edit time, so NYC should not move).

## Overlap
T-6603 edits world/load.rs and wasm/saves.rs, T-6610 world/ops.rs `apply_spread_updates`: no shared production file.
reroute.rs is next to ops.rs in the same edit path; T-6610 rebases if both land the same day.

## Estimate
Similar: T-6604 (load-time turns, Astra) 82 min; T-6580 (old-save ends, Astra) 31 min for +135/-110. About +40/-10
here, plus step 1b, the full suite and held-saves.mjs: **about 50-65 min** if no expected result moves; a moved
edit-table outcome adds a question round.

VERDICT: simplest
