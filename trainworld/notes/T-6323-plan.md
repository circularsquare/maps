**Mid-build call (orchestrator 15, 12-12, from notes/T-6323-diag.md):** the fixture's line runs on master by turning at
the far track end (T-3595), so "fails before the change for the planned reason" means "no turn at B", not "line broken".
Platform 160 m (20 m steps).
**Second mid-build call (12-12, from notes/T-6323-diag2.md):** Korea 143/153 break because the load's trial loop takes the
first turn set whose runs join, and `keeps_mend` then refuses it with no next try. First a Korea probe (prints in
`mend_one` for 143 and 153: set taken, crossovers laid, which `keeps_mend` part refuses); if `check_line` refuses a cycle
the router found, fix the forked stub moves first. Then `try_turns` takes an acceptance test: `mend_one` and
`retry_legacy` pass `keeps_mend`, ordinary edits keep `runs_join`. Rule row ids: R80 (E35 for an exception).
**Third mid-build call (orchestrator 0, 12-13):** the forked stub walk stops 450 m from the crossover (`THROAT_MAX_M`,
stubturn.rs), the same bound the turnback search uses, so a fork can't walk on into the next station's track and price a
short turn as a long one. Opus review passed it (artifacts/trainworld/claude-reviews/t6323-review.md).

# T-6323 plan: the turnback search walks on past a merge behind the platform

**Revised after Neon's check (notes/T-6323-check.md item 5, verified in the code):** a turn back on one-way
multi-track runs its wrong-way stretch only as a stub turn (`stubturn.rs`), and `stub_walk` stops at the node where the
double fans onto the station's 4 tracks (`track_step` with `Through::PastTurnout` and its heading fallback both want
the same track count across, stubturn.rs:228-273, corridor.rs:94-122). So the walk change below now covers both walks:
the placer passes that node outward, the stub walk passes it inward, one W per track it fans onto.

Written 12-12 against master 48c43f778 (T-6276 landed). Sources: notes/T-6313-survey.md (cause 1, task 1), notes/T-6276-plan.md, T-6276-diagnosis.md,
T-6276-diagnosis2.md, artifacts/trainworld/scratch/t6276/compare.txt, and the code. Nothing here was run. Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`. Rows enforced: D1 (the crossover the cycle needs gets
laid), R27 (the train turns back only at its stop), R31 (no track changes way), R59 (no turnout in a station's spread:
the new spot is off the station's piece), D2 (unchanged, see below), and one new row. It shrinks D6's no-room cases.

## Simplest model and invariant
- **Invariant: a turnback's two tracks are searched behind the platform for as long as they run side by side as a
  pair, and a pair runs on across a place where other tracks merge onto them; the search stops only where the pair
  parts, at another station's platform, or past the throat (450 m).** Today the pair stops at any turnout on either
  track (`net/conns.rs` `track_partner_inner`, the mutual check), so the merge where passing tracks end stops it.
- **Order, so nothing found today moves:** near the platform with the normal fit, near with the aggressive fit (both
  as today), then past the merge with the normal fit, then past the merge with the aggressive fit. The past-merge
  walk runs only where both of today's fits return nothing.
- **Where the pair may pass:** a node with exactly two pieces (the station's piece meets one other piece: a track-count
  change, which is what passing tracks and count rebuilds make), no platform on the node, each of the pair's tracks
  running onto exactly one track across (crossover singles aside, as today), and the two landing on two different
  tracks of the same piece. A merge of 4 onto 2 (A A B B onto A B) passes; 2 onto 1, a fan-out of 2 onto 4 and a
  junction of three or more pieces do not.
- **Why the cycle closes past the merge (T-6276's plan said it can't).** The crossover does not need to join the
  platform's own tracks; it needs to join the arrival track to a track that leads back from a platform. Past the merge
  A' carries every A-way track and B' every B-way track. The turn is a stub turn (stubturn.rs header): in the arrival
  flavour the train arrives on an A-way platform track, turns (R27), runs back against its way through the merge onto
  A' to the crossover and crosses to B'; in the far flavour (the other diagonal) it crosses A' to B' first and runs
  against B's way through the merge onto a B-way platform track. Today `stub_walk` makes neither, because it stops at
  the fan-out (above). **Stub walk invariant: W passes exactly the nodes the turnback search passes**, so a W from a
  crossover past the merge reaches every platform track its track fans onto, one W each.
- **Why only two-piece nodes:** `throat.rs` `throat` treats a wrong-way leg as terminal throat only by walking through
  two-piece nodes onto 2+ track (`reach_end`, throat.rs:93-127; Neon confirms it already holds here). Past a three-way
  junction the leg would count as single track ("delay from single track"), and W would run against trains joining
  from the branch (stubturn.rs:264-269). Junctions are a follow-up that changes all three together.
- **Why nothing simpler works.** Re-cutting beta saves' 20 m passing tracks at load is a save migration, moves laid
  track, and misses a platform lengthened after its passing tracks (a player path that still leaves 20 m after
  T-6276). Sharper or shorter crossovers: the survey shows 13.5 m needs a 12.4 m radius. Dropping the mutual check in
  `track_partner_inner` for everyone changes routing, spreads and the Terminal scissors finder (`throat_crossover`),
  which would then see crossovers past merges and lay none where it lays one today. Walking past the merge in today's
  two passes would let a normal fit past the merge beat an aggressive fit at the platform, moving spots T-6276 makes.
  Nothing new to store: the crossover is laid track, and stub turns are already worked out again at each compile
  (`compile_stub_turns`), so a walk change there is the whole fix; storing which platform tracks a crossover serves
  would be a second copy of what the walk finds.

## Changes
- **net/conns.rs:** split `track_partner_inner` in two: a new `pub fn tracks_into(e, end, slot)` returns every track
  across the node that this track runs onto (crossover singles aside, none at a node with a platform), whatever else
  merges onto them; `track_partner_inner` takes it, wants exactly one, and keeps its mutual check. No behaviour
  change for `track_partner`, `track_on`, `track_on_past_crossover`. One owner for "where a track runs across a node"
  for both new walks.
- **stubturn.rs:**
  - `stub_walk` returns every W from X (a list): where today's step (`track_step` PastTurnout, then the heading
    fallback) finds nothing, at a node of exactly two pieces with no platform whose piece ahead has more tracks, it
    forks onto each track `tracks_into` gives; each fork goes on by today's rules (the single-joining check, the stop
    at R by `stop_point`, `turn_end`). A fork that breaks drops alone, not the others.
  - `stub_at` runs today's body once per W. The shunt first-leg moves (`shunt_in`, `shunt_out`) stay before the walk,
    unchanged.
  - `compile_stub_turns`: `wrong` keeps one entry per key (the move between W and its crossover, shared by the
    forks): after its sort, dedup by key keeping the larger `slow_s` (forks share R and differ only on the station's
    piece, so this is at most a few metres of the 40 km/h cap). `moves`, `legs`, `slow`, `arrivals` already dedup.
  - The module comment's rule ("through inline nodes only ... a junction ... and there is none") gains the fan-out.
- **wasm/crossovers.rs:**
  - A two-value `Walk` (`Throat`, today's; `PastMerge`).
  - New `pair_past_merge(net, e, w, slots)`: `pair_on` first; else, at a two-piece node whose piece ahead has fewer
    tracks, each track by `tracks_into` onto exactly one track, both onto the same piece and end, on different slots.
  - `spot_on_side_ex` takes a `Walk`; with `PastMerge` it steps by `pair_past_merge` where it steps by `pair_on` now.
    Nothing else in the walk changes (obstacles, `THROAT_MAX_M`, `seen`, the parallel-host candidate).
  - `pair_on`, `crossover_on_side_info_net`, `crossover_at_node_info`, `parallel_host_slot_free`, `terminal_alt_ends`,
    `mid_slot_for`, `reconstruct_turnback_record`: unchanged.
- **wasm/turns.rs:** `lay_turn` takes the widest `Walk` it may use and tries (Throat, normal), (Throat, aggressive),
  then, where allowed, (PastMerge, normal), (PastMerge, aggressive). `lay_candidate` (both the arrival and the far
  flavour) passes `PastMerge`: the next search round confirms the cycle uses the crossover, as for any spot today.
  `ensure_terminal_scissors` passes `Throat`: D2's finder (`throat_crossover`) walks `pair_on` and would not see a leg
  past the merge, so it would lay another each load. D2 past a merge is a follow-up that changes finder and placer
  together.
- **Docs:** docs/track-rules.md, a new row under "Turnbacks and auto-laid crossovers", next free R number at landing:
  "A line's turnback crossover is laid past where a station's tracks merge onto fewer only when none fits before the
  merge." Code: `wasm/turns.rs` `lay_turn`; `wasm/crossovers.rs` `spot_on_side_ex`, `pair_past_merge`;
  `net/conns.rs` `tracks_into`; `stubturn.rs` `stub_walk`, `stub_at`. Check: the new test. R27's code cell already
  names `stubturn.rs` `stub_at`. docs/track-and-service.md "Crossovers" paragraph: one sentence saying the same.
  DECISIONS.md (track): the order, the two-piece limit, why D2 keeps today's walk, and the forks' larger `slow_s`.

## Readers, from a search
`git grep -n "spot_on_side_ex\|pair_on(\|lay_turn(\|track_on_past_crossover(\|track_partner_inner(\|stub_walk\|\.stub_w(\|stub_at(\|wrong_cost(\|stub_steps(\|stub_arrivals(" -- trainworld/sim/src`
on master 48c43f778, 12-12:

| Thing | Readers (file:line) | Owner |
|---|---|---|
| `track_partner_inner` (conns.rs:993) | conns.rs:1034 `track_partner`, :1121 `track_on`, :1134 `track_on_past_crossover` | net/conns.rs |
| `track_on_past_crossover` (conns.rs:1126), unchanged | corridor.rs:85 `track_step`, :149 `corridor_step`; crossovers.rs:419-420 `pair_on`, :632 `mid_slot_for`, :1626 `reconstruct_turnback_record`, :1993 `terminal_alt_ends`; conns_tests.rs:1228 | net/conns.rs |
| `tracks_into` (new) | conns.rs `track_partner_inner`; crossovers.rs `pair_past_merge`; stubturn.rs `stub_walk` | net/conns.rs |
| `pair_on` (crossovers.rs:418), unchanged | crossovers.rs:464-465 `parallel_host_slot_free`, :526, :537 `crossover_at_node_info`, :610 `crossover_on_side_info_net`, :1459 `spot_on_side_ex`, :1981 `terminal_alt_ends` | wasm/crossovers.rs |
| `pair_past_merge` (new) | crossovers.rs `spot_on_side_ex` | wasm/crossovers.rs |
| `spot_on_side_ex` (crossovers.rs:1401) | turns.rs:286 `lay_turn` | wasm/crossovers.rs |
| `lay_turn` (turns.rs:271) | turns.rs:230 `lay_candidate`, :528 `ensure_terminal_scissors` | wasm/turns.rs |
| `stub_walk` (stubturn.rs:228) | stubturn.rs:167 `stub_at` | stubturn.rs |
| `stub_at` (stubturn.rs:117) | stubturn.rs:96 `compile_stub_turns` | stubturn.rs |
| `StubTurns::wrong` via `stub_w` (stubturn.rs:343) | stubturn.rs:322 `wrong_cost` (read by cycle.rs:1112-1113, :1150), :337 `stub_steps` (read by cycle.rs:638); tests cycle_tests.rs:256, stubturn_tests.rs:334, wrongway_tests.rs:13 (each reads `slow_s` by `r`, so the kept larger value is what they see) | stubturn.rs |
| `stub_arrivals` (stubturn.rs:369), one per fork | platgoal.rs:64 | stubturn.rs |
| `moves`, `legs`, `slow` (already deduped) | `stub_from`/`stub_move_ok`, `entry_track` (compile.rs, derived.rs, paths.rs, stations.rs, platgoal.rs, runs.rs, shunt.rs, propose.rs), `wrong_slow` (service/build.rs:108), `stub_leg_d` (throat.rs) | stubturn.rs |
| docs naming `lay_turn` | track-rules.md:154 R31, :155 D1 (unchanged) | docs |

## Deletes
- None. The mutual check stays for its three readers; `pair_on` stays for the six that read it; `stub_walk`'s two
  steps stay ahead of the fork.

## What the player will see
Where a station's extra tracks end close behind its platform, a line ending there now gets its turnback crossover on
the plain double track just past the point where the tracks merge, instead of showing broken with no room for a
crossover. This covers passing tracks laid in the 0.5 beta, which end 20 m past the platform, and a platform made
longer after its passing tracks were added. The crossover sits about 40 to 100 m past the platform's end. Trains
turning there run the short stretch between the platform and the crossover against the track's usual direction,
through the merge, the way they already do when the crossover is beside the station. Every crossover that fits
between the station's own tracks today still goes exactly where it goes today; the spot past the merge is tried only
when none fits there. A crossover already sitting just past such a merge can now be used to turn back too, so a line
may start using one the next time it is edited. Lines already running in a save keep their routes. Lines left broken
at load for this reason run again; the Korea community save's lines 66 and 129 will show whether that was their
problem. A branch leaving close behind the platform still stops the search, and those lines stay broken for now.

Changelog, area track, `--fix`: "Lines ending at a station whose extra tracks end close to the platform get a turnback
crossover just past where the tracks merge." Ack (where automatic crossovers can go): the orchestrator files it.

## Edit time and derived state
- Edit time ok: the past-merge walk runs only after a refusal, over at most 16 pieces and 450 m, the same per-piece
  work as today's walk; no whole-world scan, no cache skipped, no per-preview work beyond today's turn placer. The
  stub walk forks only at fan-out nodes within one W (at most a track count's worth of extra walks per crossover end),
  inside `compile_stub_turns`'s existing loop over singles; no new loop over stops, pairs or lines. Loads that mend
  lines may get quicker (fewer refused rounds, as T-6276 saw).
- Derived state: none new. `StubTurns` is already rebuilt at every compile; the forks add entries to it.

## Test first: the fixture
`wasm/turns_tests.rs#t6323_a_line_turns_back_past_short_passing_tracks`, copying T-6276's regression test (Korea's
shape: an unfaced old-save station) by the player's path: `scenes::straight(2, 6000.0, &[(1500.0, "A"), (4500.0, "C")])`,
B by `add_station` at 3000 with a 120 m platform (no faces), Add passing tracks at B, then lengthen B's platform with
`set_station_props` to the passing piece's length minus 40 m, which leaves the 20 m of the beta's passing tracks each
side. Then auto crossovers on and a line A, B. The test shows:
1. before the line: B unfaced, its piece 4 tracks, each platform end 20 m from its cut (within `SNAP_SLACK_M`);
2. the line runs and its runs join; it turns back at B;
3. one new crossover single, its middle on the double between B's A-side cut and 450 m further out, none on B's
   4-track piece, and it is on the line's path;
4. the line's turn at B is a stub turn whose W crosses the merge node: `stub_moves()` holds a move between an entry on
   the double and one on B's piece at that node, and `stub_w` on its crossover move has `r` at B;
5. no single-track capacity resource covers the pieces between that crossover and B (as `mend_tests.rs` t6118 reads
   `cap.res` kinds);
6. the line checks (`check_invariants_lines`) are clean.
T-6276's `t6276_a_line_turns_back_at_a_passing_station` must still find its crossover between the cut and the platform:
that is the "nothing moves" check. Build the placer half first and run the fixture after each half: with only the
placer half it must fail at check 2 or 4 (Neon's finding, shown), with both halves it passes.

## Done command and stop rules
From the tree root:
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6323` (before the change, after the placer half, after both)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6276`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (moves routes where a refusal turns into a spot)
- `node trainworld/checks/gates.mjs --change fix`
- Orchestrator, under the core hold, master at the tree's base and the tree in the same session:
  `T6179_SECS=1800 agent_cargo.py [--tree t6323] test --save ../../artifacts/trainworld/scratch/t6243/fetched/trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save t6179_day324_loads_in_time -- --ignored --nocapture`, compared with `artifacts/trainworld/scratch/orchestrator/cmp_load.py`.

Stop rules:
1. The fixture passes on the untouched tree, or lengthening B's platform is refused: the shape is wrong. Stop and
   report; no test-only hooks to force a 20 m piece.
2. With both halves in, the crossover is laid past the merge but the line is broken, or check 4 or 5 fails: another
   step refuses the wrong-way run through the merge. Stop and report which, with the cycle search's result and
   `stub_moves()` at the merge node.
3. Any test other than the new one fails: stop and ask, with one exception: a stub-turn test whose figure is a count
   of stub moves or a `slow_s` (stubturn_tests.rs, wrongway_tests.rs) and whose network has a crossover just past a
   fan-out node may gain the new W; report each such change with the node, never a new literal.
4. Korea: any rail line running in master's run broken in the tree's, any I1/I2/I5 break, or a load at least twice
   master's time: stop and report the lists.
5. Korea lines 66 and 129: if either stays broken, not a stop for landing. The builder is resumed once: temporary
   prints in `spot_on_side_ex` while mending those two lines (the node the walk stopped at, its piece count, each
   piece's track count, and which test stopped it), one Korea load, prints removed, the cause written in
   notes/T-6323.md and filed as the follow-up.
- Line digests that differ between the two Korea runs on lines running in both are listed, not a stop (new stub turns
  at existing crossovers past a merge can change a mend's choice). The NYC figure diff at landing as usual: expected
  unchanged, since NYC lines keep their stored cycles at load (R32); any change goes to her.
- Budget: "Trip figures, sim".

## Production files
- trainworld/sim/src/track/net/conns.rs#track_partner_inner#tracks_into
- trainworld/sim/src/track/stubturn.rs#stub_walk#stub_at#compile_stub_turns
- trainworld/sim/src/track/wasm/crossovers.rs#Walk#pair_past_merge#spot_on_side_ex
- trainworld/sim/src/track/wasm/turns.rs#lay_turn#lay_candidate#ensure_terminal_scissors
- trainworld/sim/src/track/wasm/turns_tests.rs#t6323_a_line_turns_back_past_short_passing_tracks
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/DECISIONS.md
- Read only: throat.rs, capacity.rs, net/cycle.rs, compile.rs, platgoal.rs, passing.rs, wasm/mend.rs,
  wasm/mend_tests.rs (t6118's capacity read)

## Estimate and builder
Similar: T-6276 (Astra, same fixture shape, planned 65 min), T-6253's Astra runs 19 and 24 min, "Trip figures, sim"
median about 45 min. About 90 lines of code over four files (the stub walk returning a list is most of the new
part), one test run three times, the full suite with possible stub-turn figure moves, docs: **about 110 min of one
agent**, plus about 25 min if stop rule 5 needs its probe. One landing. **Builder: Astra** (`codex_agent.py`).

## Follow-ups (worth judged, for the orchestrator)
1. A junction behind the platform (three or more pieces; survey cause 1b): the placer must pick the leg the line
   arrives on, the stub walk must pass the junction, and `throat` must count that leg as throat. Worth it if stop
   rule 5 names it for 66 or 129.
2. D2 Terminal scissors past a merge: finder and placer move together. Unsure it is worth it: a Terminal at short
   passing tracks is rare.
3. T-6276 follow-up 1 (the proposer prices a turn's room as the placer does) can read this walk.

VERDICT: simplest
edit time ok
derived state: none new (stub turns are rebuilt each compile already)
visible: turnbacks at short passing tracks land just past the merge; every spot found today stays
gaps: junctions behind the platform and D2 past a merge (follow-ups 1, 2); whether 66 and 129 are this cause (stop rule 5)
