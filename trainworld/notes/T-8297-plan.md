# T-8297: a line swells where its two tracks close in

January 1, read only. Builds on `notes/T-7855-plan.md`, which has the full diagnosis; nothing was run for this one.
**Recommendation: close it again with a note.** No player has reported it, the cause is still a guess, and the fix can move lines elsewhere.

**What a player sees.** One line about 7 px too thick for about 130 px at one station, near zoom 16.3, gone by zoom 16.7. The line is unbroken and on the right track.

**The place.** The task says "Boston Blue Line east of Washington". The recorded point is -77.0199, 38.9015, in the middle of Washington DC (line 219 of the save).
I did not find which save the 12-25 tester report used, so anyone who reopens this has to find it first.

**Cause, as far as it is known.** While lines are bundled, each of the line's two strokes is moved onto the bundle's middle. Here both are only partly moved for a stretch.
The likely reason is the gap filling in `find_bundles` (`sim/src/track/places/bundle.rs`, about lines 1183-1250). It goes through the bundle one chain of track at a time
and fills a gap only where that same chain is in the bundle on both sides. Where one track's chain ends in the closing stretch, nothing fills it.
[The code does work that way: read. That it is what happens at this station: not shown.]

**Still there?** By reading, yes. `bundle.rs` is the same, line for line, as in the build of the picture (cb51ccb9e). `places/near.rs`, `linePlace.ts` and `drawnJoins.ts` changed a little
since (cables, and T-7302 taking out the old drawing); neither was meant to change which tracks are bundled.

**The rule that should hold** (drawing, no row in `track-rules.md`): a line's two tracks stay in one bundle from where they first share it to where they last do, whichever pieces
they are made of.

**Smallest change, if it is ever built:** the gap filling asks for the same *line* on both sides of the gap, where it now asks for the same chain. About 20 lines in `bundle.rs`. Not proved to be
enough.

**What else could move:** every line whose two tracks part and come back within the fill length, on every save: loops round an island, a wide station, a flying junction. They would be
pulled onto one middle where they are now drawn apart. That is a wider change than the fault, and Anita's 12-23 limit on line drawing work still stands.

**Old saves:** nothing is stored; places are worked out on load.

**How to check it, if reopened.** In this order, and stop if the first fails:
1. On the save, line 219: print the zoom 15 bundle and the chain under each of the two tracks every 10 m, 200 m either side of the point. The guess holds if both tracks are in no
   bundle for a stretch and one chain changes there. It needs a Rust test build, so I did not do it today.
2. The `places_real_save_*` tests on the typical and big saves, comparing which places change. More than the handful like this one: drop it.
3. One `places_tests.rs` test extended (a 24 m station closing to 12 m), one picture.

**Reopen when** a player reports a line that swells, or the drawn gap check lists a second wide station.

**January 1:** do not build for 0.6. If it is ever built it needs a whole release cycle of looking at maps.

## Production files

None: no change is proposed.
(If reopened: trainworld/sim/src/track/places/bundle.rs and trainworld/sim/src/track/wasm/places_tests.rs.)
