# T-6111 rest plan: a crossover preview moves a rail (t6013, I3)

Written against master 9301610ec, read only. Nothing was run (no cargo for planners). Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`. The T-6111 worker's logs
(`artifacts/trainworld/gemini/agents/t6111-20261211-001806/agy-2.log`, `agy-3.log`) hold only the panic message, no
backtrace, so the writer is narrowed to the lay path below, not named. Step 1 names it in one run.

## What is known
- The break: `Break { inv: "I3", node: 3, detail: "piece 4 track 0 rail moved 27.2 cm at (3512.6, 261.7) (preview)" }`,
  raised by `test_noted_clean` (invariants_tests.rs:24) right after the offending apply, so a backtrace names the caller.
- "(preview)" means `EditProbe` ran with `trial` set: `TrackWorld::trial`/`trial_light`/`dry_apply`. In this test the
  only previews are the dry runs `rows_match_clicks` makes through `platform_reach` -> `can_platform_stop`
  (platforms.rs:795, `TrackApi::dry`, edits.rs:1200): every commit inside a dry `platform_stop` is a `dry_apply`. So the
  op is a whole platform-click batch: `pre_ops` (D5 way flips, `flex_way_ops_for`), the crossover lay ops, `Op::Line`,
  `lay_line`'s turnbacks and `sketch_cleanup_turnbacks`' drops, committed by `run_line_turnbacks_core`
  (crossovers.rs:1796) or `apply_offer_inner` (:2354).
- Why it showed with T-6111: on the balloon (`turn_tests::teardrop`, loop doubles meeting the stem at the 3-port
  junction), a click on the loop platform the line does not use was reached through the hidden junction switch. Now it
  needs a crossover between Mid and K, so the dry click lays one near the loop. Piece 4 is the loop quarter from node 3
  (north end of the loop, `edge_a` of piece 4) toward K; the point is its first rail sample (`len / 6`, about 128 m in).
- What I3 forgives (invariants.rs `rails_kept`): an unsplit piece may move only by its push and E16 change
  (`off_at - laid_at`); a split piece only by its push. So a 27 cm gap is a real change of `laid_at` (own offset or stored
  `TrackEase` records) or of the centre line, on piece 4 or the part holding the point.
- Ruled out by reading: the split itself. `Op::Split` (world/ops.rs) slices the records with `slice_lateral` /
  `TrackEase::split_at` (sum kept everywhere, lateral.rs header) and `split_plan_in` (net/paths.rs) moves the centre line
  only by millimetre PI rounding. Station pushes are forgiven. `end_ops` (world/reroute.rs) re-eases only the ends an
  edit marks laid, and a crossover marks only its single (`Op::lay`, world.rs:119).

## Simplest model and invariant
- **I3 (track-rules R3, R36): laying a crossover never moves an existing rail.** A crossover's ops may change, on track
  that was there, only (a) the cut of its host (`Op::Split`, which keeps every rail), (b) joins, end ids and pairs at its
  two new nodes, (c) nothing else. Its single is the only new rail.
- **Store once:** every lay path today writes whole `EdgeData` for pieces it touches, copied from a sketch or from
  `edge_data` before the batch's other ops run: `plan_crossover_ex` the three halves (crossovers.rs:833, read in the
  split sketch at :785-798), `plan_manual_crossover` every outer and host piece it wires (:1193-1196, `emap` read at
  :1130), the turnback restore (turns.rs:591), D5's way flip (platforms.rs:1198). A copy taken before an earlier op of
  the same batch (a way flip, a dropped turnback's rejoin, an earlier crossover on the same piece) puts that piece back
  as it was, its records included. That is the likeliest writer: candidate A below. The fix is to stop copying: the op
  that needs a join or an end id sets just that on the piece as it stands when the op runs.
- **Why nothing simpler works:** forgiving the move in I3 hides a rail that really moves on the map (R3); re-easing the
  piece afterward repairs derived state each edit; ignoring the test leaves every auto-laid crossover near a station
  with spread or eased track exposed.

## Steps
1. **Trace (10 min).** Remove the `#[ignore]` on `exact_tests::t6013_circle_on_turned_exact_line_picks_its_leg`, run it
   with `RUST_BACKTRACE=1`. Read the frames between `dry_apply` and the test: which commit (`run_line_turnbacks_core`
   or `apply_offer_inner`), which station row. In the scratch only (not committed), print the batch's top-level op
   kinds and piece 4's records and own offsets before and after (`edge_recs[4].eases()`, `track_own`). Note the result
   in notes/T-6111.md. Match it to one candidate:
   - **A. A stale whole-piece copy** (piece 4's records or offsets after the batch equal what a copy read before an
     earlier op in the batch held). Fix: add a narrow op, `Op::Joins { edge, ends: Vec<(slot, end, Join, id)> }` (or a
     field on `Op::Split` for the two new ends), applied in world/ops.rs to the piece as it is, with its inverse; make
     `plan_crossover_ex` and `wire_crossover_end`/`plan_manual_crossover` emit it in place of `Op::Edge` for host and
     outer pieces. Same fault, same fix, at both (they are the two crossover writers; turns.rs:591 and
     platforms.rs:1198 keep `Op::Edge` unless the trace names them, then they get the same narrow op for ways).
   - **B. `end_ops` re-easing piece 4** (its key in `Network::end_eases`' `owed`): a lay path marks a host end laid.
     Fix at the `Op::Laid` that marks it; the host's ends are never laid by a crossover.
   - **C. Something else** (a spread step, `Tracks::repair` re-pairing on a way change, a rejoin's `concat`): stop and
     report the frame, the op and piece 4's before/after records; the orchestrator re-plans. Do not loosen I3.
2. **Fix** per the matched candidate, in the one writer and its named cousin. No change to I3, `split_plan` or
   `slice_lateral`.
3. **Test:** t6013 unignored and passing is the done test. Add no new test unless candidate A: then one in
   `crossover_tests.rs` (`t6111_crossover_keeps_a_way_flipped_neighbour`): on `turn_tests::teardrop`'s loop, a batch
   of a way flip on the loop (as `flex_way_ops_for` makes) then `plan_crossover`'s ops on the same piece leaves every
   rail of the loop where the way flip left it (I3 on, nothing noted) and the flip's way kept.

## Readers (grep, master 9301610ec)
| Thing | Readers | Owner |
|---|---|---|
| `plan_crossover_ex` / `plan_crossover` | crossovers.rs:771, :2331 (`apply_offer_inner`), :2517 (test turnback); turns.rs:187 (`lay_candidate`), :231 (`lay_turn`) | wasm/crossovers.rs |
| `plan_manual_crossover` | route.rs:668 (`crossover_ops`, drawn crossover) | wasm/crossovers.rs |
| `wire_crossover_end` | crossovers.rs:1186, :1187 | wasm/crossovers.rs |
| `plan_parallel_crossover` | turns.rs:239 | wasm/crossovers.rs |
| whole-piece `Op::Edge` in lay paths | crossovers.rs:833, :1195, :2454 (single only); turns.rs:591; platforms.rs:1198 | each caller |
| `Op::Split` / `split_plan` | world/ops.rs:804 (the op); crossovers.rs:696, :777, :914, :1296; draw.rs:47, :52, :90; edits.rs:445; flyover.rs:710; links.rs:1372, :1384 | net/paths.rs |
| `end_eases` | world/reroute.rs:392 (`end_ops`); ends.rs:249 (`store_all_ends`) | ends.rs |
| dry runs (preview I3) | platforms.rs:795 (`can_platform_stop`); lines.rs:309, :461; links.rs:638; oneway.rs:82, :246 | wasm/edits.rs `dry` |
| I3 | invariants.rs `EditProbe::before`/`after`/`rails_kept`, from world/history.rs:1079-1081 | invariants.rs |

## Deletes
- The `#[ignore = "crossover preview moves piece 4 track 0 rail 27.2 cm (I3)"]` on t6013.
- Candidate A: the halves' `Op::Edge` writes at crossovers.rs:833 and the dirty-piece `Op::Edge` loop at :1193-1196
  (replaced by the narrow op); `PlannedCrossover::halves_data` if nothing else reads it (grep first).

## What the player will see
When the game lays a crossover for a line (a platform click, a stop added, the platform circles' reach check), the
track beside it no longer shifts sideways by up to about a quarter metre, and the preview matches what is built. If
the trace shows the real edit moved it too (not only the preview), one changelog item, area track, `--fix`, note
"fixes T-6111's left part": "Laying a crossover no longer shifts the track next to it". If only previews moved it, no
item. No new player text.

## Edit time
Nothing new per edit or preview: the narrow op touches the pieces the old `Op::Edge` did, with less data. No scan.

## Derived state
None new. Candidate A removes a copy (the sketched halves' `EdgeData`) that had to match the live piece.

## Production files
- trainworld/sim/src/track/wasm/crossovers.rs#plan_crossover_ex#plan_manual_crossover#wire_crossover_end
- trainworld/sim/src/track/world.rs#Op (candidate A: the narrow op)
- trainworld/sim/src/track/world/ops.rs#apply_raw (candidate A: apply and inverse)
- trainworld/sim/src/track/invariants.rs#op_names (candidate A: the new op names its piece, so I3 checks it)
- trainworld/sim/src/track/wasm/exact_tests.rs#t6013_circle_on_turned_exact_line_picks_its_leg (un-ignore)
- trainworld/sim/src/track/wasm/crossover_tests.rs#t6111_crossover_keeps_a_way_flipped_neighbour (candidate A)
- Candidate B instead: the one `Op::Laid` writer the trace names. No docs change (R3 already says it).

## Done command and tests
- Fixture: the test's own scene, `turn_tests::teardrop` (scenes.rs `teardrop`, compact shape) with the branch, Stem
  and Tail stations it adds. No new save.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6013_circle_on_turned_exact_line_picks_its_leg`
  (step 1 with `-- --nocapture`, `RUST_BACKTRACE=1`).
- `agent_cargo.py test crossover_` , `turn_tests`, `exact_tests`, `offset_tests` (rails-unchanged asserts),
  `invariants_tests`, then `agent_cargo.py test --full` (crossover laying moves routes: her 12-08 "Trip figures, sim"
  row).
- `node trainworld/checks/gates.mjs --change fix`.
- Stop rule: candidate C, or any other test newly failing on I3/I6, or t6013 failing on an assert after the I3 one:
  stop at the first and report the test, expected, got.

## Overlap with open trees
- t6070 (ends.rs `store_all_ends` / ramped ends, world/load.rs, save): none for candidate A. Candidate B would edit
  ends.rs's lay side (`end_eases` callers), a different function from t6070's, but the same file: land after t6070.
- t6127 (app only): none.

## Estimate and builder
About 55 min: trace 10, fix 15 (candidate A: one op, its apply and inverse, two call sites), tests and gates 30. Similar
size to T-6118 and T-6115's single-writer fixes. If step 1 lands on candidate C: about 15, then a fresh plan.
Builder: Gemini Neon (track work).

VERDICT: simplest for the part that is known (I3 holds, the crossover writes only joins and its single, no copy of a
live piece), but the writer is not yet proven: step 1's one backtrace run decides between A and B before any edit.
