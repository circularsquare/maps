# T-6554 + T-6555 plan: adding or deleting a track changes only that track

**Calls on the full test run after the T-6571 rebase (orchestrator, 12-14 18:55); these win over everything below:**
- **Longer parting only for the 10 m case.** Where a new passing track lies 4 m out (an island, an unfaced station), the stretch keeps master's length; unfaced stations get 4 m. Beside a platform edge (10 m out) the longer length is wanted, never required: where it doesn't fit, the most that fits and at least master's, so nothing master accepts is refused.
- **Quote equals charge:** the cut length is rounded once, where both read it.
- **Passing tracks carry the station's spacing to every part of the stretch** (`carry_platform_strip_all`), whatever each part's length: the review's "decide 4 or 10 m once from the station and use it for every part", so a part past a joint never falls back to 4 m and bends twice. Accepted 19:20.
- **`crowded`:** master's length is judged exactly as on master; the extra 1 m only shortens the wanted longer parting.
- **`keep_rebuild_conns` clears `r.end` as on master** until the rebase onto T-6551, whose own rule (only when widening a single) then replaces it. `t5220` must pass both times.
- **Changed on purpose:** `t5170` and `t4941`, now asserting that the tracks that stay don't move and the new one is clear of the platforms.

**Calls after the code review (orchestrator, 12-14 17:20; artifacts/trainworld/claude-reviews/t6554-code.md):**
- **Finding 1, a change to this plan:** a new track keeps the spacing of the piece it is added to (its own `pitch_m()`, 4 to 20 m), and at least 10 m beside an outward platform. "4 m" below means that spacing. `beside` says whether it widened; nobody guesses it from the gap.
- **Findings 2 to 6 are in this task:** one shared function carries the 10 m along a stretch, for Add a track and the panel; deletes at a station are tested with `delete_station_track`; the passing test checks the rails; the passing quote counts the pushes its new tracks copy (the charge is right), from the same function the edit uses; the Berlin test finds its save.
- **`PendingTrackDrop` stays** for now; whether a delete can skip its own station edit is a later question.
- **The rebase** onto T-6551, T-6571 and T-6570 merges the five shared functions as the review's "Merged functions, decided once" says.

**Build it with the gaps in item 5 of notes/T-6554-check.md fixed (Neon, PASS WITH FIXES, 12-14); where they differ from this plan, the check wins:** spread_covers_member reads the same way as the walk, the panel's widening marks only new tracks, all five lists leave out a station that only lost deleted tracks, and `marked` carries the new field.

**One landing for both tasks**, Gemini Neon, about 115 minutes. After T-6501, T-6551, T-6570 and T-6571 (the last two build beside T-6551), before T-6491.
Anita, 12-14: "i think adding track should just add the track"; "these really weird track shifts make the game pretty unplayable".
Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`. Read from T-6501's tree (70a0d0678), since it lands first.
Probes ran on 8800's simulation build and on T-6501's tree build (12-14 14:09, older than its last rebase). Nothing new was built, so the rule itself is tried on numbers only, not in the game.
Probes: `artifacts/trainworld/scratch/t6554plan/` (`why`, `push`, `del1`, `delst`, `add2`, `model`, `hers`, `single`, `ease`, each `.mjs`).

## Causes, traced
"Push" is how far a station holds a track aside (`Station::spread`, one entry per track and piece).

**T-6554, adding.** `apply_spread_updates` (world/ops.rs) works a station's pushes out again whenever its piece's number of tracks changes (`resized_edges`).
- First row: the new track lies 10 m out, past the platform. `lanes_around_in` (net/spread.rs) walks the tracks left to right and ends a group at a gap over 8.5 m.
  The new track is alone in the first group, and it is on the station's own piece, so the walk takes that group for the station's and stops.
  It has no platform, so the answer is "no pushes", and that is stored. On the last row the walk meets the old tracks first, so they are right and only the new track gets no push.
- Other moves (0.2 to 3 m, a fork past the platforms): the same working out, where the old curve was stored under other conditions.
- 17 of 90 adds move a placed track. In all 17 its push changed and its own stored shape did not. Her save, first row: 6.07 m.

**T-6554, deleting.** Deleting a track through the station (the delete tool there) also drops its platform, and that counts as the player changing platforms, so everything is worked out again.
**76 of 135 deletes move a track that stays, by up to 9 m, and 9 are refused** (`NoRoomToSpread`). Deletes that leave the platforms alone move none (135 of 135).

**T-6555.** Two faults:
1. The new track is laid from its neighbour's own place and gets no push, or another one than its neighbour. 8 of 90 under 3.9 m from placed track; her save 0.05 m.
2. The 10 m clearance ends at the platforms' piece, and `end_eases` takes it back to 4 m on that piece, under the platforms. With a joint 30 m past them: 6.2 m where the platform needs 10. 20 of 90 are too close to a platform edge, from this or from 1.

**T-6501 changes none of this**: same 17 moves and same 76 deletes on its build. It takes one-to-one extensions out of the working out, and leaves track counts and deletes in.

## Model and invariant
**A placed track's push changes only when the player changes a station or its platforms. An added track takes its neighbour's drawn shape, and a deleted track takes only its own away.**

A platform that comes with a new track, or goes with a deleted one, is part of that track, not a platform change. So **Add passing tracks is covered too**: it adds tracks and their platforms, and today it works the station out again and moves the line's own tracks (0.4 to 6 m at 8 of 16 stations on her save).

So the new rail = the neighbour's rail as drawn, plus a spacing: 4 m, or 10 m where a platform edge faces it. The spacing changes only past the platforms.

**Why not simpler**
- Mending only the walk over the gap (10 minutes) fixes the first row. Forks, deletes and refusals stay, since curves are still worked out again.
- Not working anything out on a track count change, alone: new tracks beside an island would lose the push they get today and overlap. That is why the two tasks are one landing.
- Working out, then storing only the new track's part: its curve can be shorter or longer than its neighbour's stored one, so they can still meet. It can also refuse.

**On numbers** (`model.mjs`, `hers.mjs`): under this rule 0 of 90 adds come under 4.0 m, 0 of 90 under 10 m beside a platform edge, and her save has 4.00 m or more on all three pieces.

## Changes
1. **world/ops.rs `apply_raw`, `Op::Edge`.** Where it already drops a gone track's pushes, a new track takes those of the nearest old track in the new order, for every station with pushes on that piece.
   The inverse stores the station's old list whenever the piece's set of tracks changes, not only when something was dropped. Otherwise undoing a delete would copy a push the track never had.
   One owner, so Add a track, the panel, loops and drawn added tracks (R70) all get it.
2. **world/ops.rs `plan_spread_edits`, `apply_spread_updates`.** `resized_edges` goes. A station edit whose only platform changes are ones lost with a track the edit deletes, or gained on a track it lays, is not a platform edit: no working out, no refusal, no neighbour refresh.
   Whether the track is gone is read after the edit, on the station's piece as it is then (a delete cuts pieces first).
   If the track is still there, the player removed a platform: as today.
3. **world/reroute.rs `apply_rerouted_inner`.** `followed_stations` leaves out stations that only lost platforms with their track (the panel's way of going from 4 tracks to 2).
4. **net/spread.rs `lanes_around_in`.** For spreads, a gap between two tracks of the station's own piece never ends the group. Needed for the player's next platform edit: today, lengthening the station after a first row add keeps the pushes at none (`add2.mjs`).
   The station tool's own reading (`lanes_around`) stays as it is.
5. **New `Network::beside` (net/stations.rs), from `station_clear_off`.** For new records beside placed ones it gives the spacing (4 or 10) and copies the neighbour's stored ramps. Called by `widen_piece` and by the panel's `widen`.
   The panel needs it: today the working out removed in change 2 is what keeps its new tracks clear of platforms at stations with pushes.
6. **wasm/crossings.rs `segment_ops`.** Where two pieces of the stretch have different spacing, T-6571 already puts the 6 m change on the side with room past the platforms.
   What is left here: a piece too short for that ramp keeps the 10 m, and the next one carries the change.
   **passing.rs `passing_tracks`, `spread_room`, `passing_windows`.** The new tracks take their spacing from `beside` and their push from change 1. `spread_room` no longer lays them to work the station out; the room is for the stored curve and for the parting (4 or 10 m).
7. **ends.rs `LaidEnds`.** It can name single tracks of a piece. `end_eases` and `opened_spreads` then skip the others. Add a track and drawn added tracks name theirs.
   So no placed track bends, and E29 ("can't join both tracks") can't be raised by an old one.
8. **Docs.** track-rules.md: R3 ("nor does adding or deleting a track beside it"), R8 ("only for platform changes the player makes, or older saves"), E29, and a new row for the invariant. track-and-service.md: the Add a track paragraph (T-5240) and the spread paragraphs. DECISIONS.md (Track): a deleted track's neighbours keep their places, gap included.

## Deletes
- `SpreadPlan::resized_edges`, its argument through `walk`, and `resized_refresh`.
- `station_clear_off` in wasm/crossings.rs (moved, not kept beside).
- `spread_room`'s trial laying of the passing tracks.
- `drawn_added_track`'s own copy of the neighbour's ramps (it would double).

## What T-6551 must do for this to hold (tell its builder now)
Its check says a new track joins only a free rail that lines up within 0.5 m. Beside a side platform the new track is 10 m out on one piece and 4 m out on the next, so **it would be cut in two at that joint**.
Two new tracks of one edit that follow the same neighbour across a joint must join each other, whatever their spacing. Test: a two track side platform station, a plain joint 30 m past it, one track added: one track through the joint.

## Writers and readers of the stored push (from a search of T-6501's tree; tests left out)
```
WRITERS
Op::Spread made      lateral.rs:303 (a cut)  wasm/move_plan.rs:619 626  world/ops.rs:161 163 285 (platform edit) 561 602 780 871 (inverses)  world/reroute.rs:106 (T-6501, new track off a curve)
Op::JoinSpread       world/join.rs:202  applied world/ops.rs:715
set_station_spread   net/stations.rs:999 (owner)  save/blocks/late.rs:145  world/ops.rs:560 714 779 868
.spread directly     net/spread.rs:1541 (old saves)  net/stations.rs:117 944 (station freed, joined)  save/frame.rs:126
works it out         compute_station_spread(_full)  net/spread.rs:562 567 568 571 1525  passing.rs:262  wasm/move_plan.rs:623  world/ops.rs:297 309 317 350 407 417 1222
                     refresh_stored_spread_s  net/spread.rs:595  world/ops.rs:294 459
carries it           carried_pushes  net/spread/way.rs:279  world/reroute.rs:100
READERS
stored_spread        net/spread.rs:361 366 367 379 387 472 512 522 548 597 610 1632  save/blocks/late.rs:75 88  wasm/move_plan.rs:617 618 626
                     world/ops.rs:160 163 189 248 282 308 577 1119  world/reroute.rs:104
station_spread       net/spread.rs:378 875  loops.rs:216 226  passing.rs:177  wasm/rebuild.rs:1438  wasm/stations.rs:1627  world/ops.rs:1144
spread_all           compile.rs:346 359  drawn.rs:230  ends.rs:325  net/spread/parting.rs:177  net/spread/way.rs:143 284  net/spread.rs:480 652 1021 1459 1600
                     wasm/across.rs:520  wasm/beside.rs:229  wasm/draw.rs:663  wasm/move_plan.rs:605  world/history.rs:295  world/load.rs:264 290
spread_push_at       drawn.rs:260  wasm/stations.rs:1112  world/load.rs:216
.spread directly     lateral.rs:286 287 288  net/spread.rs:362 1557 1566  world/ops.rs:495 502 527 531 532 540 545 550 718 722 723 773 774 813 857 861 862 1146
price                stored_subset_pushes  net/spread.rs:996 1643 1649 1652 1654 1661
opened_spreads       ends.rs:324  wasm/mend.rs:252  world/load.rs:269 280 293  world/reroute.rs:98
LaidEnds::of         bench.rs:381  loops.rs:461  passing.rs:281  wasm/crossings.rs:533  wasm/draw.rs:140  wasm/edits.rs:584 1083  wasm/links.rs:338  wasm/mend.rs:252 275  wasm/route.rs:2509  world/load.rs:221  world.rs:163
```
Readers need no change: a new track's push is an ordinary entry. `LaidEnds::of` callers keep whole pieces.

## Tests
In wasm/spread_tests.rs unless named. "Kept" is `assert_rails_kept`, 1 mm, on every track that stays, over the whole map.
- **First, failing today:** a side platform station with 4 and 6 tracks, one track added on the first row. Every old rail kept; new rail 10 m out beside the platform.
- **The 90 case table** (`table.mjs`: 2, 4, 6 tracks; side, island, outer platforms; straight through, a joint, a fork 30 or 220 m past; both sides). Expected: 0 refused, 0 placed tracks moved, 0 rails under 3.9 m, 0 under 9.9 m beside a platform edge. Undo puts back the same bytes, redo the same again.
- **The 135 deletes** (`delst.mjs`). Expected: 0 moved, 0 refused, and the pushes of the tracks that stay unchanged. Undo and redo to the byte.
- **Then a platform edit:** after a first row add, lengthen the station 20 m: pushes stay, the new track's equals its neighbour's, nothing moves sideways beside the platforms. After deleting the two middle tracks of six, the same edit still pushes both halves.
- **Removing only a platform** of a track that stays: as on master.
- **Short pieces:** a joint 10, 30 and 100 m past the platforms, then a 20 m piece. One track through, the 6 m ramp past the platforms.
- **The panel**, 4 to 6 at a side platform station and 6 to 4: kept; new tracks clear of the platforms.
- **Passing tracks:** T-6570's rebuilt station and her save's 16 stations that take them: every old rail kept over the whole map, the joined rails meet, gap 4 m (10 m beside a side platform) along the platforms. A station of two tracks running one way, where one passing track is added. Quote equals charge.
- **E29:** two pushed tracks merging into one just past the platforms, a track added beside that one: accepted.
- **Her Berlin save** (ignored test, `artifacts/trainworld/scratch/orchestrator/berlin/trainsworld-berlin-day-2.save`): "+" under the last row three times, "+" over the first row, then those deleted again. Old rails kept at each step, new rails never under 4.0 m, lines 1 to 3 run, invariants clean. The same with piece 50 (the crossover) removed first.
- **Stop rule:** an existing test that fails and states another rule. Expected to change on purpose: tests that pin a new push after an add by the station's own working out, and any that expect the tracks that stay to move after a delete. Report each, old and new line. `t5240` keeps its numbers.

## What the player will see
Add a track: the tracks already there stay exactly where they are, and the new one runs beside its neighbour around the platforms and through the station's curve, never over it.
Add passing tracks: the line's own tracks stay where they are.
Delete a track at a station: only that track goes, and it is no longer refused for lack of room. The gap it leaves stays until you next change the station's platforms; then the station closes up, as it does today.
Changelog (track, fix): "adding or deleting a track at a station no longer moves the tracks beside it", "an added track no longer overlaps the track beside it". No new in-game text.

## Saves
- No format change and no save level. Older saves open as they are, nothing moves on load.
- **A station whose pushes were already lost** stays that way until its platforms are next changed. Then its tracks move apart again, 3 to 6 m: the platforms need that room, but the player will see a jump then.
- Tracks already added on top of others stay there. Delete and add them again.
- The price of a new track beside a pushed one takes in its share of the push, as at island stations today.
- A track laid by itself where the new one goes is still overlapped (T-5240's rule, unchanged).

## Not asked for
Nothing.

## Edit time and derived state
`apply_raw` already walks the stations once for each piece laid; the copy happens in that walk. A station's working out is removed from every add and delete. No new derived state.

## Order
Beside T-6551 (no shared function): T-6570 and T-6571. Then **this**, then T-6491, which then finds the new track's real end.
This one waits for T-6551: both change `apply_rerouted_inner`, the panel's widening (rebuild.rs `edge_ops` and `widen`) and what happens at the joints inside a stretch.
It waits for T-6571 because both change `end_eases`, and the 10 m checks at a joint 30 m past the platforms need T-6571's ramp. If T-6571 is late, build this anyway and leave those checks to it.

## Done command
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, the ignored Berlin test, `node trainworld/checks/gates.mjs --change fix`, then `agent_cargo.py wasm` and one game run on her save: add a track at Berlin Central on each side, delete both.

## Production files
```
trainworld/sim/src/track/world/ops.rs#apply_raw#plan_spread_edits#apply_spread_updates#SpreadPlan
trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner
trainworld/sim/src/track/ends.rs#LaidEnds#end_eases#opened_spreads
trainworld/sim/src/track/net/spread.rs#lanes_around_in#lanes_around#expand_cluster#lane_shifts
trainworld/sim/src/track/net/stations.rs#beside
trainworld/sim/src/track/wasm/crossings.rs#segment_ops#widen_piece#drawn_added_track#station_clear_off
trainworld/sim/src/track/wasm/rebuild.rs#widen
trainworld/sim/src/track/passing.rs#passing_tracks#spread_room#passing_windows
trainworld/docs/track-rules.md
trainworld/docs/track-and-service.md
trainworld/DECISIONS.md
```
Plus wasm/spread_tests.rs, wasm/addtrack_tests.rs and overtake/tests.rs.

## Estimate
About 115 minutes, a guess: first tests 15, changes 1 to 4 30, changes 5 to 7 30, tables and the full suite 40.
If it runs over, cut after changes 1 to 4 with their tests (about 60 minutes): nothing placed moves any more and new tracks follow the curve. What is left is the spacing (panel, passing tracks, short pieces) and E29. Changes 1 and 2 can't be parted; if changes 5 and 6 are cut, platforms gained on new tracks stay a platform edit until they land, or passing tracks would lie on the platforms.

VERDICT: simplest
