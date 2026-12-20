# T-7197 plan: a blueprint platform between new tracks pushes the outer track out at once

**Call made mid-build, 12-20 02:50 (orchestrator, to t7197):** Review findings: C:/Users/anita/projects/maps/trainworld/notes/T-7197-review.md (Opus, FAIL with two PLAN CHANGEs). Mid-build calls, decided by the orchestrator: (1) a blueprint face may keep laid sides that differ from its plan, the way a built face does (face_valid changes accordingly), so a held edit keeps the old laid sides and re-lays only when the check passes; an edit never drops a laid blueprint's room. (2) The laying check tests exactly what the edit commits: the laid solve (planned: false) with only the platform being added or edited laid, compared with the stored spread on built tracks; not the station-wide planned solve. Also cover finding 3's gaps: a use-only edit on a laid blueprint, the no-op check, a failed re-lay, and Construct of the piece alone while the blueprint holds a push (say where its price is charged). Then run your full tests (agent_cargo.py test), gates.mjs --change fix, and report. As always: ask before changing any test's expected result, loosening a check or changing a rule beyond these calls.

Written 12-20 by a read-only planner against master 4dab25106. **T-7207 is not on master yet**, so this plans against
notes/T-7207-plan.md (a station edit solves its spread around the stored spread's own middle) and launches only after
T-7207 lands. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`. Nothing here was run, and
her screenshot was not looked at: the shape below is read from the task text and the code.

**Differs from her ask (9c).** The outer track moves out at once only when making the room moves no built track (her
case: both new tracks are still blueprint). Where the room would move a track already built, it still waits for
Construct, as she asked on 11-29 ("click construct to finalize and shift the tracks"), and the box still overlaps until
then. See "Not asked for". **Goals (9b):** no refusal, rollback or undone edit is added. Track 1 holds: only tracks of
the station being edited move.

## Cause
- Add a track beside a constructed station lays blueprint tracks (planned records) with the station's push copied on.
- A platform added to a constructed station, from the platform picture (`add_station_platform`) or a station tool
  click joining it (`join_op`), always lands held: `FACE_BLUEPRINT` with its sides only in `face_plan`, none laid
  (T-5066). The laid spread skips it, so no track moves until Construct.
- The map draws its blueprint box over the slots it is on (`station_planned_slots`, then `platformSpans` from the
  drawn slot offsets). The two new tracks are still one Track spacing apart, so the box lies over the outer track.
  At Construct the spread moves the outer track out and the box fits.
- The hold is there so built track never moves before Construct. Here the only track that moves is itself blueprint.

## Simplest model and invariant
- **Invariant: on a constructed station, a platform's sides wait for Construct only if taking their room would move
  built track. Otherwise they are laid at the edit, and the stored spread holds their room from then on.**
- **Store once:** a face's laid sides already are the record that its room is in the stored spread (the laid solve
  reads them; `spread_before` hands them to the next solve). A blueprint platform that moves no built track simply
  gets its sides laid. It keeps `FACE_BLUEPRINT` (not built: trains don't stop, priced and built at Construct) and
  keeps `face_plan` equal to the laid sides, so Construct All, its Construct button, `station_planned`, the held
  quote and `face_planned` work as today, and Construct then moves nothing for it.
- **Why nothing simpler works.**
  - Drawing the box elsewhere, or drawing a planned copy of the rails, gives one track two drawn places. Snapping and
    hit tests read the sim's rails (R37), so they would disagree.
  - Storing the planned pushes on blueprint tracks while the sides stay held puts room in the store that no laid face
    asks for. The next solve works from the store plus the change (`spread_delta`), so Construct counts it twice.
  - Never holding blueprint platforms moves built track before Construct, against her 11-29 call.
- **Why T-7207 first:** without its fixed middle, a new face outside the station re-centres the solve and moves the
  station's built tracks, so the check below would always hold and nothing would change for her.
- **Track rules:** enforces R16 ("Platforms can move out tracks beside them so they don't overlap") and R3 (a placed
  rail moves in an edit of its own station). "Held until Construct" is a docs rule whose stated reason is built track,
  so blueprint track moving at once is its only sane reading (her 12-16). **Rows: 0 added, 0 removed, no rule text
  changed.** R16's Check cell gains the new test (T-7207 makes it 3 names; this makes 4, under the limit of 5).

## Changes
1. **net.rs**
   - New helper beside `face_blueprint`: whether a face's laid sides take room now (not a blueprint, or a blueprint
     with laid sides). For every face that exists today it gives the same answer as `!face_blueprint`.
   - `face_valid`: a blueprint face may have laid sides when they equal its `face_plan` (still none is valid).
2. **net/spread.rs**
   - `StationEdit::before`, `platform_spans` (when `held` is false), `station_plats_with` (laid mode), `spread_group`
     (the span widening over another station's platform) and `room_out` (`has_plat`): replace the
     `!face_blueprint(face)` test with the new helper. So a laid blueprint counts as a laid edit (I3 allows its moves,
     `apply_spread_updates` stores its room) and as a platform other spreads keep clear of.
   - New `Network` function, the one owner of the decision: given a stop node of a constructed station and its
     proposed platforms (held form), lay every blueprint platform's planned sides if the planned solve of that
     station with those platforms (`compute_station_spread` with `planned`, `relaid` set to the proposal, and `before`
     from `spread_before(sn, stored_spread_group(sn).0)`, the same `Before` the edit gets) succeeds and gives every
     built track (piece built, record not planned) the same push as the stored spread, within 1 mm, with no built track
     gaining or losing a push. Otherwise return the proposal unchanged.
3. **wasm/platpic.rs** `add_station_platform` (the `old.built` branch) and `edit_platform_edges` (after `hold` on a
   blueprint face, before running the op): pass the new platforms through that function.
4. **wasm/stations.rs** `join_op`: after the `old.built` loop sets the blueprint faces, the same.
5. **trainworld/docs/track-and-service.md**: in the `join_op` paragraph ("those added platforms land as blueprint")
   and in "Held until Construct", one sentence each: a platform added to a constructed station whose room moves no
   built track has its sides laid at once and its room taken then; it is still built and charged at Construct.
6. **trainworld/docs/track-rules.md** R16 Check: add the new test.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `!face_blueprint` as "takes room now" (becomes the helper) | net/spread.rs:361 (`StationEdit::before`), :713 (`platform_spans`), :824 (`station_plats_with`), :1110 (`spread_group`), :1507 (`room_out`) | net.rs helper |
| `face_blueprint` as "platform not built" (unchanged) | net/stations.rs:50, :186, :333, :360, :699, :816; net/spread/upgrade.rs:35, :59; wasm/platpic.rs:222, :314, :554; wasm/stations.rs:239, :1812; net.rs:473 (`face_planned`, already lays the plan) | net.rs |
| `face_valid` | save.rs:701 (load check) | net.rs |
| held blueprint faces written | wasm/platpic.rs:192 (`add_station_platform`), :285 (`edit_platform_edges`); wasm/stations.rs:1179 (`join_op`, called from :721) | the new spread.rs function |
| `station_planned` (meaning unchanged, plan kept) | compile.rs:385; net/spread.rs:630, :1751, :1755; net/spread/lanes.rs:383; net/store.rs:790; wasm/kept.rs:274; wasm/move_plan.rs:27; world/history.rs:365, :386, :1045; world/ops.rs:463, :487, :1219 | net/spread.rs |
| `StationEdit::before` | invariants.rs:492; world/ops.rs:1164 | net/spread.rs |
| `platform_spans(.., false)` | invariants.rs:506, :581; world/ops.rs:283, :421, :1187 | net/spread.rs |

## Deletes
```
None. The held path stays for edits that would move built track.
```

## What the player will see
After adding tracks beside a built station, a platform added between two of the new tracks pushes the outer new track
out straight away, so its blueprint box sits between the tracks the way it will after Construct. Construct then builds
it without moving any track. The quote is the same as before. If making room would move a track that is already built,
nothing moves until Construct, as now. No new text. Changelog, one item, track area, `--fix`: "A platform added between
new tracks beside a built station now moves the outer track out right away instead of being drawn over it until
Construct."

## Not asked for (out of the build)
- Where the room would move built track, should the map draw where that track will go, as a blueprint line, until
  Construct? I'd say no: one track drawn in two places.
- Moving an existing platform's edge across onto a track that is still blueprint is held the same way. Should it also
  take its room at once when no built track moves? I'd say yes, as its own small task with the same function.

## Gaps (for the report; not built here)
- The station tool's ghost for a click joining a built station solves as if the sides were laid. Where the click is
  still held, the ghost shows a push the click won't make (R36). Same today; a task only if the orchestrator wants it.
- A laid blueprint can shorten a neighbouring station's closing curve at the edit (R91) instead of at Construct.

## Edit time and derived state
- **Edit time ok.** One extra station solve per platform edit on a constructed station that adds or edits blueprint
  platforms, on that station's lanes only. No whole-world scan, no skipped cache (`spread_all` stays cached), no
  whole-save work per edit or preview.
- **Derived state: none.** The laid sides are the one record that the room is stored. `face_plan` equal to them is
  what Construct will leave, written by the same function, never kept in step afterwards.

## Tests and fixture
New `wasm/spread_tests.rs` `t7197_a_blueprint_platform_between_new_tracks_pushes_the_outer_one`. Copy the setup of
`station_join_tests.rs` `t5066_extra_platforms_beside_a_built_station_land_as_blueprint` (route, side platforms,
`construct_all`) and spread_tests.rs `add_quoted` (twice, same side), with `snapshot_rails` / `assert_rails_kept` from
offset_tests.rs. Add the platform the player's way: `add_station_platform` on the inner new track with its edge toward
the outer one. Each block must show:
1. **Both new tracks blueprint:** the add returns 0 and charges nothing; every built track's rails are kept (1 mm);
   the gap between the two new tracks is `TRACK_PITCH_M + PLATFORM_STRIP_M` along the platform; `station_planned`,
   `has_blueprint_platforms` and `station_planned_slots` are as in t5066; `blueprint_cost` equals the figure the same
   steps give on master (run the block once on master first and pin that number). Then `construct_all`: charged equals
   the quote, and every rail is kept across it (1 mm). Undo and redo restore `save()` to the byte.
2. **Built track would move:** the same steps with `construct_all` after the two `add_quoted`: the stored spread is
   unchanged by the add and every rail is kept, as t5066 asserts today.
3. **Station tool:** block 1 with the platform added by a station tool click joining the station (`join_op`). If the
   click places a separate station instead, report the click and drop the block; don't chase it.
- **Before the fix:** block 1 must fail on master on the gap check. If it passes, the cause above is wrong: stop and
  report what the add stored.
- **Stop rule:** all of `wasm/spread_tests.rs`, `wasm/station_join_tests.rs` (t5066 unchanged), `wasm/platpic_tests.rs`,
  `wasm/tests/blueprint_tests.rs` and `wasm/template_tests.rs` pass as on master. Any other expected result that would
  change is reported (test, expected, got), not edited.

## Plan check findings (notes/T-7197-check.md, build these)
- **platpic.rs `station_rows`** (the `laid` / `held` edge bits, about :554): a laid blueprint face has the same sides as
  `face_planned`, so `held` would go false and the station's Construct button, `.held` styling and `heldPlatformVersion`
  sync would vanish. Treat a blueprint face as laid-nothing there (`laid = 0` when `face_blueprint`). The new test also
  asserts the picture still marks the platform held (`edges >> 4 != 0`).
- **demand.rs `demand_islands`** and **wedge.rs `station_islands_list`** read `face & FACE_SIDES != 0` as "a built
  platform": skip `face_blueprint(face)` in both, so a laid blueprint forms no island or wedge before Construct.
- **platpic.rs `edit_platform_edges`** no-op check (`!moved_track && new == face`) runs before the laying: check after
  it, so a no-op edit on a laid blueprint face pushes nothing onto the undo stack.
- **The new spread.rs helper** compares `d`, `s` and `l` (each within 1 mm) on built tracks, not `d` alone, so a curve
  length change can't move built rail.

## Done command and budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim" without `--full` (spreads and faces only, no route or capacity change). No figure diff,
  no game run.

## Production files (for --files)
- trainworld/sim/src/track/net.rs#face_valid#face_blueprint
- trainworld/sim/src/track/net/spread.rs#before#platform_spans#station_plats_with#spread_group#room_out
- trainworld/sim/src/track/wasm/platpic.rs#add_station_platform#edit_platform_edges#station_rows
- trainworld/sim/src/track/wasm/stations.rs#join_op
- trainworld/sim/src/track/wasm/demand.rs#demand_islands
- trainworld/sim/src/track/wasm/wedge.rs#station_islands_list
- trainworld/sim/src/track/wasm/spread_tests.rs#t7197_a_blueprint_platform_between_new_tracks_pushes_the_outer_one
- trainworld/docs/track-and-service.md
- trainworld/docs/track-rules.md
- **Overlap:** T-7207 edits net/spread.rs (`spread_of_with_nodes`, `spread_shifts_with_nodes`), spread_tests.rs and
  track-rules.md R16: launch after it lands.

## Estimate and builder
Similar finished work: T-7175 (+297/-90) took 71 min from launch to landing, T-7114 (+23/-20) 71 min, T-6905
(+280/-243) 104 min. This one is about 40 lines of code over four files, about 110 test lines and three doc lines:
**about 75 min, Gemini Neon** (track work).

VERDICT: simplest
edit time ok
derived state: none
visible: a platform added between new blueprint tracks beside a built station pushes the outer one out at once
gaps: built-track case still waits for Construct (two questions for her); held-join ghost mismatch; neighbour curve at the edit
