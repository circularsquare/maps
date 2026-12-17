# T-6762 plan: lengthening onto track drawn off the curve refuses nothing with room, and lays no ramp under the platform

**Call made mid-build, 12-16 21:00 (orchestrator, to t6762):** Neon review: FIX 1, 2, 3 (trainworld/notes/T-6762-review.md); no PLAN CHANGE findings. Check each finding against the code, fix the real ones, then run your remaining planned tests and the full Rust suite (agent_cargo.py test --full). On a failing test, fix your own code and carry on; stop and ask only before changing a test's expected result, loosening or skipping a check, or changing a rule. Report with Fate: done, naming what you did for each finding.

**Call made mid-build, 12-16 21:12 (orchestrator, answering t6762's question 1):** Approve option 1: keep I3 untouched and store the open ramp starting at the cover with the flat record's constant subtracted, same summed shape and blend past it. Don't change invariants.rs. Two connected draws for the 420 and 430 rows are fine (that's the player's path). Carry on to the full suite. Question: "T-6762 t5230 and t6647 break I3 at 100 m on the connector by 12.8 and 12.9 cm. invariants.rs end_ramps counts only records holding the joint, so misses the new ramp windowed from the platform tip. I would keep I3 untouched and use an open ramp starting at the cover (constant underneath by ease_value), subtract its constant from the flat record under cover, with the same summed shape and blend past it. Alternative teach I3 to attribute windowed ramps and the flat to the covered end. Which do you approve? Also one click makes no joint even with a bent tail per mid_cuts, so I plan two connected d"

**Call made mid-build, 12-16 21:22 (orchestrator, answering t6762's question 2):** Approved: that's the plan's own invariant (every covered end holds flat under the platform), so include zero-gap joined slots with stored eases on covered hops. Trace why mid changes before you change anything else. Limit: if one more case needs its own handling after this, stop and report with the cases you've hit instead of adding another; Anita asked tonight that we only add what makes the code simpler. Question: "T-6762 t5230 now clears I3 but at 5 m got [12.92751875,8.92751875,-1.966930,-5.966930] against mid [12.92751875,8.92751875,-2,-6]. Non-pushed slots already meet at the joint because an end ramp offsets off +3, so the gap-only path misses these ramps. I propose including zero-gap joined slots with stored eases on covered hops and marking them owed in end_eases for the same flat rule (uncovered final joint still requires movement). Approve? I will also trace why mid changes."

**Call made mid-build, 12-16 21:33 (orchestrator, answering t6762's question 3):** Yes, do the simpler single rule (per joint: if any joined rail has a laid gap over MEET_M, correct the whole joined group, else leave it alone; no stored-record check, no taper exception), and rerun the full suite. If anything still fails after that, stop and report with the failures; no further case handling. Question: "T-6762 report per your limit: t5230, t6647 including 420/430, t6762 and edit table pass after open ramp and including matching slots. Full 2200 passed, 2 I3 failures in t6661_island_crosses_taper_from_either_side (19 cm) and t6661_type_and_spacing_joints_never_refuse (1 cm preview). The stored ease condition catches ordinary tapers. I see a simpler single rule replacing the last condition: decide per joint, if any joined rail has laid gap over MEET_M then correct the whole joined group, else leave it alone. No check of stored records, no taper exception. Should I do that and rerun or stop here"

Read-only plan, 12-16, on master 2bc2059d7 (T-6647 landed as 21780b4c8, T-6625 as 63b2ceb0a). Revised after Neon's
check (notes/T-6762-check.md: three gaps in item 5, goal in item 6). Paths under `trainworld/sim/src/track/` unless
they start with `trainworld/`. Nothing here was run. **One landing, Astra, about 85 min, after T-6491 lands** (tree
t6491 adds a field to `LaidEnds` and edits its constructors in ends.rs; write against that).
**Goal: serves T9** (a station placed or lengthened is refused only when another track is really in the way), not
T4, which is about drawing track; the task's `{goal:T4}` tag should read T9. T1 holds: the rails that move are the
connector's under and just past the platform, in an edit of its own station.

## What master does now (read from code)
- Track drawn off a station's curve stores a copy of the station's push at the joint in its laid records: an end
  ramp (`TrackEase`, `end_ops` at lay time) and, for a lopsided spread, a stroke-wide `TrackRec::off` (`route_op_as`'s
  `cm`); a two-ended stroke also gets a whole-stroke blend whose far-end ramp runs the stroke's whole length (t5230:
  `off` +3 m, blend `d = [0, -3]` over 600 m). T-6647 lets `way_out` step across such a joint when the platform span
  crosses it (`over > 0`), solves, then eases the entered end in the drawn frame (`covered_shift_ends`).
- **Limit 1:** the solve still reads the copy, so `spread_clear` and `strips_clear` (`track_laid_at` + new push) see
  the connector pushed twice near the joint and can refuse (NoRoomToSpread) a parallel track that has room.
- **Limit 2:** `end_eases` cancels the end's own ramps but not `off`; the rest becomes a `min_ramp_len` ramp from the
  joint (`end_room` gives room 0 at a covered end), under the platform, against R89, and the track stays shifted past
  it. The blend's far-end ramp also still varies beneath the platform (about 22 mm at 30 m in t5230).

## Simplest model and invariant
**Invariant: before a station's spread is solved, every joint its platform covers meets in the laid frame
(`holds_own_shift` false there), and beneath a platform each track's laid offset is flat: no stored ramp, from either
end of any record, varies under it.** Both limits come from one fault: the copy is removed after the solve, in the
drawn frame, and only from end ramps. Removing it before the solve, in the laid frame, from whatever record holds it,
lets the solve, the walk and both clearance checks see one push (limit 1), and the flat covered stretch removes the
copy in `off` and keeps the blend from curving under the platform (limit 2).
1. `covered_shift_ends` runs before the solve and owes each entered end the laid move that makes the joint meet:
   the signed sum `shift_at` measures, in that end's own sense.
2. `end_eases` takes such moves directly (a new `LaidEnds` field). For any owed end a platform covers by `cover` m
   (`end_room` now reports it), the track's records on that piece become:
   a. the end's own ramps, ending on this piece, cancelled as today (they are the station's copy);
   b. every other record of the track (a whole-stroke blend, the far end's ramp) windowed out of the covered
      stretch, so it counts only past the cover and is unchanged there;
   c. one record holding the track flat beneath the cover at the moved offset (window: the covered stretch);
   d. one ease from the cover, starting at the moved offset and running onto what (b) gives there, within the room
      past the cover up to the next platform or the piece's end.
   So every piece the platform doesn't cover end to end keeps its far end exactly, and no other joint opens.
3. **A piece covered end to end** gets only (a)-(c), over its whole length; its far end moves, so the joint after
   it owes the next piece that move plus its own laid gap. The next piece is the walk's next hop when there is one;
   when the platform ends exactly at that joint (no next hop) it is the piece joined across it, uncovered, eased as
   an ordinary end from the joint. A loose end there owes nothing.
4. `way_out` loses T-6647's `over > 0` exception: with the invariant, `holds_own_shift` is false at covered joints.

**Why nothing simpler.** The flat-stretch rule alone with T-6647's post-solve ease fixes limit 2, not limit 1. A
second frame for covered pieces in the solve is the `EndFrame::Laid` T-6625 deleted. Laying drawn-off track without
the copy changes every draw from a station end (T-6576's stop, t5880, t6414), and old saves still hold copies.
Shortening the blend to stop at the cover would move the connector up to 120 mm far from the station (and break
multi-piece strokes); a window keeps it exactly. Windows are the records' existing bound (`TrackEase::win`, read
through `holds`), so no new record kind or save field.

**Track rules (goal T8): rows added 0, removed 0, wording unchanged.** The flat stretch is the only sane reading of
R89 ("only between a platform's end and the next platform, never beside one, unless the track kind's smallest radius
needs more room"). R59 ("later station edits ease only its end") holds: only the entered end moves. One column:
- R89 check column, old: "`wasm/offset_tests.rs` `t6647_lengthening_onto_track_drawn_off_the_curve`, `t6571_...`
  (four), `wasm/passloop_tests.rs` `t6571_passing_loop_keeps_spacing_along_platform`"; new: the same plus
  `t5230_spread_quad_extend_and_outer_delete_preserve_positions`, `t6762_a_track_beside_the_connector_is_not_refused`.

## Changes
0. **First run, before any edit (about 10 min):** write tests 1-3 below and run them on master. Expected: 1 fails
   (12.421 vs 12, or the under-platform check), 2 fails on the single-template row, 3 fails with NoRoomToSpread.
   Report what each gives. **Stop rule:** if test 3 is built on master, limit 1 is not real: build only step 2's
   flat-stretch rule with tests 1-2, keep T-6647's post-solve block and `over` exception, and report.
1. **net/spread/way.rs:** `shift_at` splits into `laid_gap` (the signed outward sum) and its `MEET_M` test.
   `covered_shift_ends(n)` fills the move field from `laid_gap`, over all joined pairs at each hop (non-platform
   tracks too, as now), carrying across end-to-end covered pieces as in model 3. `way_out`: the step filter is
   `!holds_own_shift` again.
2. **ends.rs:** `LaidEnds` gains `moves: Vec<(u32, u8, f64)>` (end `edge << 1 | end`, key, laid move m), counted in
   `is_empty`. `end_room` also returns `cover` per end. `end_eases` adds each move to `owed`; in its push-free branch
   an owed end with `cover > 0` gets model 2's records (a end ramps, b windows, c flat, d ease; d capped at the
   piece's end past the cover), an end-to-end covered piece model 3's; other ends as today.
3. **world/ops.rs `apply_spread_updates`:** once `laid` is known and before the solve loop, the union of
   `covered_shift_ends` over `laid`'s station nodes goes through `end_ops` and is applied as its own batch, outside
   `meetings` (it opens no joint, so `stale_ends` has nothing of it to see). When `spread_issues` is non-empty after
   the solve, that batch's inverse is applied at once, before `stale_ends`; `meetings` then holds only what the spread
   batch recorded, as master. Otherwise its inverse, touch and derived parts merge into `inv`, `t`, `der` as
   `apply_batch` does. T-6647's post-batch block goes.
4. **docs/track-rules.md:** R89 check column as above.

## Readers, from a search of master 2bc2059d7
```
way_out             net/spread/way.rs:382 (owner) 285  net/spread.rs:838 1270 1286 1297  net/spread/parting.rs:96
holds_own_shift     net/spread/way.rs:339 (owner) 176 357 401 415  net/spread.rs:1611 (room_out: unchanged)
shift_at            net/spread/way.rs:369 (owner) 307 (spread_siblings) 340 (holds_own_shift)
covered_shift_ends  net/spread/way.rs:345 (owner)  world/ops.rs:348
end_room            ends.rs:260 (owner) 302  wasm/offset_tests.rs:3329 3345 (t6571: take the new field, values same)
end_eases           ends.rs:287 (owner)  world/reroute.rs:416  world/load.rs:239  save/tests.rs:1977
                    wasm/offset_tests.rs:680 2416 2481 2514 2558  wasm/spread_tests.rs:1941 2021 2067 4173
end_ops             world/reroute.rs:405 (owner) 119  world/history.rs:468  world/ops.rs:351 388  wasm/mend.rs:253
LaidEnds            ends.rs:35 (owner) 59 289-290; merged world/reroute.rs:670 (moves never come by Op::Laid);
                    built addtrack.rs:623 wasm/route.rs:2452 world/load.rs:238 wasm/offset_tests.rs:679 (all ..Default)
TrackEase::win      lateral.rs:131 (owner) 162 (holds, read by ease_sum 219) 176 (normalised) 244 (concat)
meeting_pairs       ends.rs:107 (owner)  world/ops.rs:324 1127 (both unchanged; the new batch records none)
apply_spread_updates world/ops.rs:189 (owner)  world/reroute.rs:160  world/history.rs:483 499
```
Owners after: a track's shift, its `TrackRec` and `TrackEase`s; a push, `Station::spread`; which end moves and by how
much, `covered_shift_ends`; how far a platform covers an end, `end_room`. Nothing moves owner.

## Deletes
- way.rs `way_out`: the `over > 0.0 ||` exception in the step filter (`over` stays for `from`).
- ops.rs `apply_spread_updates`: the post-batch block that eases `covered_shift_ends` in the drawn frame.
- ends.rs `end_eases`: a covered end's `min_ramp_len` ramp starting at the end (replaced by model 2's records).
- t5230's comment "The longer platform reaches the connector's own shift." (step 8 now says what it shows).

## What the player will see
Lengthening or placing a station so its platform runs onto track drawn off its curve is built even with another
line running close beside that track, as long as the station's spacing fits. On track drawn shifted to one side (a
one-platform station on four tracks), the tracks keep the station's spacing along the whole platform, curve back
past its end, and end up where they were drawn; before, they curved under the platform and stayed about 0.4 m off.
No new or changed text. No new changelog item: T-6647's unreleased one ("Lengthening a station onto track drawn
off its curve is no longer refused") says it.

## Not asked for
Nothing.

## Edit time and derived state
Per edited station: T-6647's platform walk, now before the solve; `end_room` per moved piece (cached). No whole-world
scan in a loop, no cache skipped, no whole-save work per edit or preview (previews take this path and are undone).
Derived state: none; moves come from stored records and the walk.

## Production files
```
trainworld/sim/src/track/net/spread/way.rs#way_out#covered_shift_ends#shift_at#laid_gap
trainworld/sim/src/track/ends.rs#LaidEnds#end_room#end_eases
trainworld/sim/src/track/world/ops.rs#apply_spread_updates
trainworld/docs/track-rules.md
```
Tests:
```
trainworld/sim/src/track/wasm/offset_tests.rs#t5230_spread_quad_extend_and_outer_delete_preserve_positions#lengthen_onto_connector#t6647_lengthening_onto_track_drawn_off_the_curve#t6762_a_track_beside_the_connector_is_not_refused#t6571_no_platform_keeps_exact_stored_eases
```

## Tests
Fixture: t5230 step 7 and t6647's scene (`api()`, `add_route`, `add_station_as`, `node_near`, `at_node`,
`snapshot_rails`, `assert_rails_kept`, `lengthen_onto_connector`), all in wasm/offset_tests.rs.
- `lengthen_onto_connector` gains one check for every row: on the connector past the last point any ramp the edit
  laid, cancelled or windowed reaches (read from its records before and after), and past the push's S, every
  track's drawn offset equals a snapshot taken before the lengthen within 1 mm (no shift left behind; the blend kept).
1. **t5230, new step 8** (the known case, diagnosis r-f1f735b1): after step 7, `lengthen_onto_connector` to 280 m
   (single-template station on 4 tracks, two-ended connector with `off` and a blend: the under-platform check
   catches the blend's 22 mm). Steps 1-7 untouched.
2. **t6647:** the loop gains `TEMPLATE_SINGLE` on 4 tracks (free far end: `off` all along, no blend) and two island
   2-track rows whose connector has a click at (420, 0), then (430, 0), on its way to (1000, 0): the platform covers
   the first piece end to end, with a next hop and with none (ending exactly at the joint). Those rows check the
   first piece whole and the second piece's first 10 m and 0 m. If a click makes no joint, end at (1000, 20). Each
   row as today: built, meets, undo within 1 mm, redo, back to 200 meets.
3. **New `t6762_a_track_beside_the_connector_is_not_refused`:** t6647's island 2-track scene; read the stored push
   `d` and the outer track's drawn offset at the platform middle; lay a separate single from (410, y) to (1000, y) on
   the push side, `CLEAR_OTHER_M + |d| / 2` beyond that rail, joined to nothing. Lengthen to 280: built (0), and the
   `lengthen_onto_connector` checks hold.
- **Stop rule:** any other test whose expected result changes (t6571 eases, t5880, t6414, a station-end ramp),
  or `edit_table_tests` failures above master's in the same run: stop and report the test, expected, got.

## Done commands
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5230 t6647 t6762 t6571
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_table_tests
node trainworld/checks/gates.mjs --change fix
```
Budget: "Trip figures, sim"; no figure diff in the tree, no benchmarks, no game run (no app change).

## Order, overlap, estimate
- After T-6491 (LaidEnds field, ends.rs). T-6726 (joins left apart) also reads `end_eases`: records that don't `fit`
  (up to 2 more per covered end) leave the joint holding its shift, so the walk stops and the edit is refused (safe);
  report any row that hits it. A covered end whose ease past the cover is shorter than the radius floor before the
  piece's end is a known limit: report.
- About 85 worker min: step 0 10, way.rs 10, ends.rs 30, ops.rs 10, tests 10, full suite and edit table 15.
  Nearest (Astra, agent-tokens.jsonl): T-6647 about 45 launch to land, T-6625 38.5, T-6728 36.5, T-6578 54.
- **Least sure of:** model 2's records on a track that already holds several windowed records (a split piece); the
  carry across an end-to-end covered piece (test 2's corner rows).

VERDICT: simplest
