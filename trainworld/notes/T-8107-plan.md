# T-8107 plan: trains turn where a two-way single joins one track of a double

Track lead, 12-28 night, from step 1's finding (`notes/T-8107.md`) and master's code; nothing run by me. One landing, under an hour, the same cloud builder. **After T-8099** (it changes `stubturn.rs` too, and
lets the circles be picked). Paths are under `trainworld/sim/src/track/`.

## The rule
**Where one track of a piece counts, `stub_track` asks that track's own direction.** One more track lying loose beside it changes nothing.

Today it asks `edge_way`, a single's direction, which is always 0 on a piece of two or more tracks. So a double with only one track joined counts as one two-way track, and the turn `stubturn.rs` promises at a two-way
single is lost. No simpler way: the count of 1 is right (`line_slots` leaves out loose track on purpose), only the direction is read from the wrong place.

## The change
`stub_track(e, slot, count)`: `count >= 2 || (count == 1 && slot_way(e, slot) is one way)`. On real single track that is the same answer as now. `stub_entry` has the slot; `stub_walk` finds it from the entry's key, so its
lookup moves above the check. Nothing else.

**Not in it: `loops.rs` `loop_joint_ports`.** It compares `edge_way` across a joint, so such a double can read as two-way there. It asks something else (does a loop run on across this joint), it doesn't lose this turn,
and changing it could move the route of a loop in an old save. Nobody has met a fault there: no task, this line is the record.

Track rule rows: 0 added, 0 changed (R12, R27 and R73 hold as they are). Goals: none less true.

## What the player will see
Where a two-way single joins just one track of a double, and that track is one-way, trains can turn at the station on it and run back to the single. Lines and picks there that were refused with "one-way track" now work. The way back
is at 40 km/h past the first 450 m, as at every such turn. Lines that run today keep their route until they are edited.
No new text. One raw changelog item (`tools/changelog.py add`, area `track`, `--fix`): "fixed trains not turning at stations where a two-way single track joins only one track of a double".

Waypoints: nothing separate. A turn is the track's, for stops and waypoints alike.

## Test
A second scene in `t7112_arrival_turn_over_a_two_way_single` (`wasm/turns_tests.rs`; R73 names it, and the gates refuse a new track test no rule row names): step 1's one-track scene, the single joined to the north track only, both tracks
of the double pointing at the station. The line runs, arrives on that track its own way, and leaves it the wrong way onto the single. It must fail on master.

## Done when
- That scene fails on master and passes; the rows of step 1's table with one joined track run.
- `agent_cargo.py test --full`: no other expected result changes. If one does, stop and report it.
- `edit-work.mjs` typical, then big: no step up by more than 1%.
- The two players' saves load with every line on the route it has on master. **Stop and report** if a line moves.
- One word in `notes/T-8107.md` that `loops.rs` was left, and why.

## Edit time and stored state
One lookup of a track's direction in place of another. More turns are found only where a track is joined this way. Nothing stored.

## Deletes
None.

## Production files
- `trainworld/sim/src/track/stubturn.rs#stub_track#stub_entry#stub_walk`
- `trainworld/sim/src/track/wasm/turns_tests.rs#t7112_arrival_turn_over_a_two_way_single`
- `trainworld/changelog/next.json`
- `trainworld/notes/T-8107.md`

VERDICT: simplest
