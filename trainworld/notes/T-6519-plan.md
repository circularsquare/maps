# T-6519 plan: any edit that moves placed track is reported

Read-only plan, 12-14, on master 22884335d (T-6554 in, T-6551 about to land); revised after Neon's check (notes/T-6519-check.md), each point read against master e326e9045. The rule: DECISIONS.md Track, 12-14 top entry. What changes: artifacts/trainworld/scratch/orchestrator/simplify-track/rework-plan.md section 3 (T-6519) and its Neon check (rework-plan-check.md, the E1 credit in `rails_kept`). Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`. Nothing was run.

## Plan check findings
- `op_pieces` misses a bare `Op::Spread`, a new anchor's `Op::Station` and a station's platforms past its home piece: folded (change 2; an anchor has no `node_ports`, `home_of` reads only the first `On` platform, so test 1 as first planned sampled nothing).
- Rule (b) fails deleting one of two seamed stations (t6443): folded. A seam sets the neighbour's `s` to the seam midpoint with `l` 0 (spread.rs:1208, :1259); the delete moves points inside the old `s`. Rule (b) now forgives a point unless it is inside the flat span both before and after.
- `own_station_edit` on several `Op::Station` for one node, and on platforms a split carried to a new part: folded (change 5: the last op wins, as `final_stations`; `along` compared on the same piece only, as `track_only_diff`).
- Edit time: folded (change 2 reads `net.stored_spread(owner)` for the hop; change 3 takes each share from the `Rail` already built, `push_at` minus `push_excluding`, not `spread_push_at` twice).

## Model and invariant
**Invariant (I3): after a checked edit, every sampled placed rail lies within 1 cm of where it was, except by (a) the change in push of a station this edit is that station's own edit of, (b) one neighbour's closing curve, inside that curve's window, in that same edit, and (c) a single following the track it joins (E16, until T-6580).**
- **Store once, don't re-derive.** The probe stores, before the edit, which stations the player's op edits as their own and each sampled point's push per station. After, it credits only those stations' change. Today it credits any push change (`rails_kept`, the E1 arm), and turns itself off for any batch holding `Op::Station`, `Op::Spread` or `Op::JoinSpread` (`moves_rails`), which is most station-side edits and every rename.
- **A station's own edit** is the batch's last `Op::Station` on one of its nodes (earlier ones for that node are overwritten, as `final_stations`, world/ops.rs:1060) that places or deletes it, or changes its platform length, its `one`, the station it belongs to, or a platform on a track the edit keeps (added, removed, moved along on the same piece, or its sides, held sides or built state changed). Construct counts (built and face bits). A platform gained on a track the edit adds (Add a track, Add passing tracks) or lost with a track it deletes (`through_station`) doesn't count, nor do name, fare or upgrades. "Kept" is resolved after the edit: the key is still on the platform's piece, or on a part a split cut it into. On a part, `along` is in that part's chainage, so it is not compared (as `track_only_diff`, ops.rs:1235): a split under a station is not its own edit.
- **Owners.** Pushes are filed under the spread owner (`Spreads::pushes`, a station's first node; a side-by-side group's under `stored_spread_group(..).0`). An edited station's owners are those of its nodes, read before the edit and again after (a group's owner may change).
- **The one neighbour curve** (rework section 2, "Two close stations, the one step kept"): another owner's push change is credited at a point only when that owner has a push, before or after, on a piece that holds an edited owner's push or an edited station's platform (so no chain), the point is not inside that owner's flat span (`s0` to `s1`) both before and after, and it lies inside the reach of its push (`s0 - l0` to `s1 + l1`) before or after. Its platforms lie inside both spans, so they never move; a seam opening or closing moves only the span's end (`hold`, spread.rs:1208).
- **Why nothing simpler works.**
  - Dropping the `moves_rails` arms alone: the E1 arm still forgives every push change, so a re-fit hides (Neon's point).
  - Removing the E1 credit alone: every lengthen and place fails I3.
  - Forgiving any `Op::Station`: renames, deleting a track at a station and Add passing tracks all carry one, so the gap closing after a delete (her 12-14 "gap stays for good") would hide again.
  - Reading the game's own planner (`plan_spread_edits` `laid_validate`) for "which station was edited": the check would trust the code it checks, and T-6577 rewrites that planner.
  - Reading the station after the edit instead of the op: steps the game adds (a split's or a delete's `station_ops`) would count as the player's.
- **Deviation from the rework plan.** "Ends joined at nodes inside those pushes" is not forgiven here. Master has no step that re-eases them (branches carry the station's push as its own, which (a) covers); T-6577 adds the re-ease and its credit together, with a test for both.
- **Change (4)** needs no code: master never forgave pieces whose track count changed (T-6500's proposed exclusion was not built). Keep it out.

## Changes
1. **invariants.rs `moves_rails`**: only `Op::MovePlan` (a move). `Op::Station`, `Op::Spread` and `Op::JoinSpread` are checked.
2. **invariants.rs `op_pieces`**: also, for each `Op::Station`, the pieces of its node's platforms before (`node_platforms`) and of its op's `data.at`, and its owner's stored pushes (`stored_spread(spread_node(node))`); for each `Op::Spread`, the pieces of its `pushes` and of `stored_spread(node)`. Then one hop: for each owner with a push on those pieces (`spread_all().on(e)`), the pieces of its `stored_spread(owner)`. That is all a station edit or its neighbour step can move.
3. **invariants.rs `rail_points`, `RailPoint`**: `push` becomes the push per owner at the point (owners from `spread_all().on(e)` for that key; each share is `rail.push_at(s) - rail.push_excluding(s, &[owner])` on the `Rail` already built there). `moved` stays. Each pushed track of a sampled piece is also sampled at the middle of each push's flat span, since 5 even points miss a 200 m platform on a 4 km piece.
4. **invariants.rs `EditProbe::before`**: keeps the edited stations (node, data before, the last op's data for that node), their owners before, and the stored pushes of every owner on the sampled pieces.
5. **invariants.rs `own_station_edit`** (new): the rule above for one node, given its data before, its last op's data and whether a key is kept; `along` compared only where the piece is the same.
6. **invariants.rs `EditProbe::after`, `rails_kept`**: resolve the edited stations and owners after; per point, the credit is the change of each credited owner's share (rules (a) and (b), reading the same `Rail` per point), plus, on an unsplit piece only, the change in `moved` minus the change in all pushes (E16, as today). The break's detail also names the owner whose push moved the rail, when one did.
7. **invariants.rs module doc**: I3's line says the above.
8. **invariants_tests.rs `TrackApi::moves_placed_rails`** (new, beside `unchecked`): runs one edit expecting I3 from a known fault a later task removes, and panics "T-xxxx no longer moves placed rails: remove this" when none comes. Used only by the stop rule below.
9. **docs/track-rules.md R3**: the Check cell adds the new tests. The rule text is unchanged; T-6334 rewords rows.

## Readers, from a search
```
moves_rails        invariants.rs:355 (owner)  :357 :448
op_pieces          invariants.rs:322 (owner)  :448
op_names           invariants.rs:343 (owner)  :324 :345 (unchanged)
RailPoint          invariants.rs:395 (owner)  :273 :280 :435 ; .push :529 ; .moved :531
rails_kept         invariants.rs:491 (owner)  :463
EditProbe          invariants.rs:428 (owner)  world/history.rs:1153 :1155 ; invariants_tests.rs:3 :231 :232 :234 :235 :248 :267 :376 :383 :402 :409 ; tests.rs:652 :656 ; wasm/mend_tests.rs:1443 :1449
test_noted_clean   invariants_tests.rs:16 (owner)  world/history.rs:1157 ; invariants_tests.rs:47
unchecked          invariants_tests.rs:46 (owner)  (new sibling moves_placed_rails)
spread_all, Spreads::on  net/spread.rs:1551, :212 (owner)  read only here
stored_spread      net/spread.rs:363 (owner)  read only here
stored_spread_group net/spread.rs:472 (owner)  read only here
spread_node        net/spread.rs:1610 (owner)  read only here
Rail::push_at, push_excluding  drawn.rs:141, :128 (owner)  read only here (spread_push_at, drawn.rs:260, no longer read)
node_platforms     net/stations.rs:128 (owner)  read only here (home_of no longer read)
station_data       net/stations.rs:276 (owner)  read only here
final_stations     world/ops.rs:1060 (in plan_spread_edits)  the game's "last Op::Station per node"
track_only_diff    world/ops.rs:1211 (closure in plan_spread_edits)  the game's statement of "platforms that only follow tracks"
```
- **One copy per rule:** `own_station_edit` states again what `track_only_diff`, `final_stations` and the `PendingTrackDrop` step decide for the game. Kept apart on purpose until T-6577, which rewrites `plan_spread_edits` around "the station's own edit" and should make it call `own_station_edit`. Add that to T-6577's files; name it in the report.
- **Callers that break:** none by signature (`before` and `after` keep theirs). Every test edit runs I3 (`test_noted_clean`), so any test whose edit moves placed track on master now fails: the stop rule below.

## Deletes
symbols: none
(also gone: the `Op::Station`, `Op::Spread` and `Op::JoinSpread` arms of `moves_rails`; the single `RailPoint::push` field, replaced by the per-owner shares; the E1 half of `rails_kept`'s credit and its comment)

## What the player will see
Nothing. Players' builds never run the checks (`on()` is off; the probe returns None). On 8800, an edit that moves placed track now shows an I3 row with the station whose curve moved it: a station curve changed outside that station's own edit, track added or deleted at a station, a rename, a stub run past a station end. Until T-6577 lands, rows may appear for the neighbour re-fits it removes. No player text, no changelog item.

## Not asked for
None of these is in the build.
- Should I3 send its spot and size (`at`, `size`), so its 8800 row jumps to the place like the drawn-gap rows do?
- Should the 32-break limit (`NOTED_MAX`) count per cause, so a flood of one kind can't crowd out an I3?
- Should the I3 row also say which edit moved the rail (add, delete, place, Construct), for sorting T-6573's table?

## Edit time
Off in players' builds. On 8800 and in tests: the station's own platforms and stored pushes, then one hop through the cached push index (`spread_all().on`) and each owner's `stored_spread` (no scan of every push), one more sample per pushed track's flat span, and per point one `Rail` with a sum over the few pushes on its own track. No scan of every station, no skipped cache, no whole-save work per edit or preview.

## Derived state
None. The edited stations and the pushes before are kept for one edit and dropped after it.

## Production files
```
trainworld/sim/src/track/invariants.rs#moves_rails#op_pieces#rail_points#RailPoint#EditProbe#EditProbe::before#EditProbe::after#EditProbe::rails_kept#own_station_edit
trainworld/sim/src/track/invariants_tests.rs#TrackApi::moves_placed_rails
trainworld/sim/src/track/wasm/spread_tests.rs#t6519_a_curve_change_outside_a_station_edit_is_noted#t6519_a_rename_forgives_nothing#t6519_a_station_edit_moves_only_its_own_tracks#t6519_the_probe_samples_every_piece_a_station_edit_names#t6519_only_a_real_change_is_a_station_own_edit
trainworld/docs/track-rules.md
trainworld/notes/T-6519.md
```
Read only: world/ops.rs, world/reroute.rs, world/history.rs, net/spread.rs, net/stations.rs, drawn.rs, lateral.rs, wasm/draw.rs, wasm/template_tests.rs.
**Overlap:** t6551 edits invariants.rs `after` (I6) and lands first: rebase. t6583 edits invariants_tests.rs `i3_on_split_then_delete_or_downgrade` and one-line sites in spread_tests.rs: either order, small conflicts.

## Tests (what each must show)
Fixture: spread_tests.rs `route` (:11), `place` (:16), `station` (:25): a 4-track island station at x = 2000. The probe pattern of invariants_tests.rs `i3_on_split_then_delete_or_downgrade` (:357-386): `EditProbe::before`, the raw op inside `unchecked`, `after` with the live pieces, `take_noted`.
- `t6519_a_curve_change_outside_a_station_edit_is_noted`: a batch holding only an `Op::Spread` for the (anchor) station with one track's `d` 1 m larger gives exactly one I3, naming that piece and the station. On master it gives none, and so would change 2 without the `Op::Spread` pieces.
- `t6519_a_rename_forgives_nothing`: the same `Op::Spread` batched with a name-only `Op::Station` gives one I3.
- `t6519_a_station_edit_moves_only_its_own_tracks`: lengthen to 220 m and switch island to side through the player's tools: nothing noted. Then a second station 1,500 m along; a batch of the first station's lengthen plus an `Op::Spread` moving the second's `d` 1 m gives one I3 on the second's piece (its flat part, sampled at the span's middle).
- `t6519_the_probe_samples_every_piece_a_station_edit_names`: the probe is built from one op and a different raw `Op::Spread` (one track's `d` 1 m larger) is applied under it; each arm gives one I3. (1) Probe from an `Op::Station` placing a new anchor on the piece (its data from a placement then undone, so `home_of` is None before), push change on the existing station there. (2) Probe from a rename of a station whose platforms lie on two parallel pieces (the station tool across the `t5062_single_template_across_parallel_pieces` layout, an island between them), push change on the piece that is not its home.
- `t6519_only_a_real_change_is_a_station_own_edit`: each arm, with an `Op::Spread` moving that station's `d` 1 m in the same batch, gives one I3. (1) A split of the piece at x = 1000 then a rename read after the split (its platforms now on the new part, `along` 1000 m less). (2) A lengthen to 220 m then a second `Op::Station` back to 200 m.
- Must pass unchanged with the check on: `t6443_tracks_between_two_stations_curve_in_all_or_none` (the one neighbour curve placed and removed; its `remove_station` of one seamed station shrinks the other's flat span back to its platforms, which rule (b) must forgive), `t6554_delete_track_at_station_keeps_old_rails_and_pushes` (platforms lost with a track, and the platform-only removal that is the station's own edit), `t6554_passing_tracks_keep_old_rails_and_quote_equals_charge`, `i3_catches_moved_rails`, `i3_on_split_then_delete_or_downgrade`, `i3_quiet_on_middle_window_split`, `i3_i4_quiet_on_valid_edits`.
- **Stop rule.** Run the full suite once the change compiles. Each failing test is a track edit that moves placed track on master; read the I3 detail (piece, owner) to find the step that moved it. If the rework plan names that step as one a later task removes (T-6576 carried pushes and the curve-carry step; T-6577 neighbour re-fits past one closing curve, the seamed waves, Construct's refresh of others; T-6579 passing bends; T-6580 E16), wrap only that edit in `moves_placed_rails("T-65xx", ..)` and list it in notes/T-6519.md with its rule row. Anything else, or more than about 5 failing tests in all (docs/orchestrator/agents.md), stop and report the list (test, edit, owner, step, rule row) without marking any. Never change an expected value, relax `RAIL_KEPT_M`, or add a credit not in this plan.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (the check runs after every test edit, so the whole suite).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6554_berlin_save_add_and_delete --ignored`: her Berlin save, 4 adds and 4 deletes at Berlin Central, clean.
- `node trainworld/checks/gates.mjs --change fix --deletes trainworld/notes/T-6519-plan.md`
- Budget: "Trip figures, sim" with no figure diff (the check moves nothing). No WASM, no game run, no benchmarks.

## Estimate and builder
- Similar: T-6439 (same function, +34/-15, Astra) 63 min launch to landing, 8.6 agent minutes; T-6571 (+61/-8) 121 min (launches.jsonl, landings.jsonl, agent-tokens.jsonl).
- T-6519, about +210/-25 with tests: rule and probe 30, tests 25, one full suite and sorting its failures 25-35: **about 85 min** of one worker, about 110-130 launch to landing. Over the rework plan's 50, for the station-edit rule, the neighbour window and the pieces a station edit names, none of which it spelled out.
- Builder: **Astra (GPT)**, per the brief.

edit time ok
derived state: none
visible: nothing for players; 8800 shows I3 rows for edits that move placed track, including re-fits T-6577 removes
gaps: joined ends re-eased inside a push are left to T-6577 with its re-ease; `own_station_edit` mirrors `track_only_diff` and `final_stations` until T-6577 folds them; how many suite tests master's faults fail is unknown until the run
VERDICT: simplest
