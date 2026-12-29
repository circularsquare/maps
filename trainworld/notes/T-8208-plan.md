# T-8208: track beside a platform can be deleted when a ramp starts there (track lead, 12-28)

Checked 12-28 (`T-8208-check.md`, PASS WITH FIXES); its four fixes are worked in. From reading master, and from trying the delete on saves with the built simulation, in memory only (`artifacts/trainworld/scratch/track-lead/e78.mjs`, `e80.mjs`, `e81.mjs`).

**Rule.** Deleting track keeps the platforms and up to 4 m past them, and takes the rest. A ramp there goes with the track that is deleted.
No track rule row changes (R88 says the delete tool stops at stations; R42, R11 hold). It should be in the update that carries T-8186: Anita has to delete her red piece at Tong Mi.

## Cause
1. `plan_removal` keeps each platform plus 4 m (`STATION_TRIM_MARGIN_M`), and a cut can't go within 1 m of a ramp (`net/paths.rs` `joint`, `SplitRamp`). A placed station may stand right up against a ramp
   (`net/stations/shift.rs`, 1 mm), and the docs promise track up or down straight from a station's end. `removal_bounds` tries up to 2.5 m further out only, which is further onto the ramp.
2. At Tong Mi the platform isn't even on the piece. It ends 2.99 m before the joint; the 4 m reach 1 m over it, that is widened to the 7 m a cut needs, and the red piece is a ramp from its first meter to its last.

It isn't only hers: In 26 save files from players the delete is refused for this on 84 pieces, 57 when the same game saved twice counts once, in saves from level 41 to 118. The cause is old, so I
expect the released game has it too (not tried there).
Sorted by cause in the first saves (49 pieces): about a fifth like Tong Mi, two fifths with 2 m or more between platform and ramp, a third with less, or with the platform partly on a ramp.

## The change
1. **Keep nothing on the next piece when the platform ends 1 m or more before the joint.** 1 m is what `Network::platform_clear` asks before a joint, so the station is fine with its track ending there.
   Both callers of `platforms_on(e, STATION_TRIM_MARGIN_M)` for a removal (`wasm/links.rs` `plan_removal`, `wasm/delete_stretches.rs`) pass 1 m. On the platform's own piece the 4 m stay.
   This also holds without a ramp: today a stub of 7 m stays on the next piece, which nobody asked for.
2. **A ramp at a cut moves onto the track that goes.** In `plan_removal`, before the splits: where every track goes on one side of a cut and a ramp comes within 1 m of it, the ramp is moved into the deleted
   stretch, 1 m clear of its cuts, as short as it has to be. It is deleted in the same edit, so its slope never matters. The kept end is level: the 4 m were at most 0.2 m off that.
   One `Op::Edge` with the changed ramps ahead of the piece's splits (a split later in the batch reads the piece as that op left it, `world/ops.rs` at `Op::Split`). Undo puts it back with the batch.
   The place for it: a small function beside `heights::slice`, given the ramps and the deleted stretches.
   - Clear of the cut **as `joint` places it**: it moves a cut up to 2 m onto the end of a curve before it looks for a ramp.
   - Only a ramp that reaches into the deleted stretch moves. One wholly on the kept side stays, and the cut is refused as today.
   - **`delete_stretches` asks the same function** before its own `split_joint` test (`wasm/delete_stretches.rs`), or the delete tool would go on saying it can't.
3. Where only some of the tracks go, both sides keep a piece of the ramp, so the ramp can't move. That stays as today: tried a little further out, else refused with today's text. No player has reported it.

**Not done:** letting a cut fall on a ramp. A node has one level, and every reader counts on whole or fifth steps.

## What a player sees
Track that starts up or down right at a station can be deleted like any other. The station keeps its platform. Where the platform's own piece ends just past it, nothing is left over on the next piece.

## Tests
- One table test in `wasm/pick_removal_tests.rs`, put into `t7260_delete_past_platform_across_joint` or named in a row with room (R11 has 4 tests; R88 is full): a platform with a ramp 0.001, 0.5, 1.5, 2.2, 3.9 and 4.5 m past its end on the same piece, and a joint 2, 3 and 4 m past it with a ramp from the joint on; delete the
  piece from each side, and the stretch between two such stations (a ramp with a cut at both ends). Each is accepted, the station keeps its whole platform, the kept end is level, `check` finds nothing, undo gives the
  same bytes back. It must fail on master. One more line: one of two tracks deleted with a ramp at the cut is still refused with `SplitRamp`.
- The red stretch the delete tool shows (`delete_stretches`) is what goes, in the same table.
- No existing expected result should change. If one does because a stub on the **next** piece goes from 7 m to none, that is approved; **stop and report** any other.
- One game run, on a copy of `C:\Users\anita\Downloads\trainsworld-hong-kong-day-1.save`: click the red piece (25, between nodes 37 and 35, north of Tong Mi) with the delete tool; it goes, Tong Mi keeps its four platform tracks, no mark is left; undo
  brings it back. One picture before, one after. If it doesn't work in 2 runs, stop and report.

Budget row: trip figures, sim (Rust tests), plus the game run. Docs: `track-and-service.md` "Track removal". One changelog item, no player text. Opus or Sonnet, about an hour. It touches `wasm/links.rs`.
**Stop and report** if step 2 needs a change in how splits are applied, or if the ramp op moves a kept track's rails.

## Production files
sim/src/track/wasm/links.rs, sim/src/track/wasm/delete_stretches.rs, sim/src/track/heights.rs, docs/track-and-service.md

VERDICT: simplest (one margin that was too wide, and one op that lets the ramp go with its track)
edit time: same
derived state: none
visible: as asked
goals: Track 2 truer (deleting a track only affects that track)
