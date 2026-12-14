# Adding tracks at Berlin Central from the platforms view (her 12-14, 8800 at f2c471673)

Read-only diagnosis. Her save (12-14 15:45) run on 8800's own simulation build in Node, one core. The save already has the six track
station (side platforms, 10 cars), lines 1 to 3, and six tracks meeting 4 + 2 at the fork south of it. It has no line 4 and no node 79, so
the last 20 minutes were rebuilt by her steps: "+" under the last row three times, then deletes. Not seen: shift4.png (it did not save; described
by the orchestrator). Scripts and outputs: `artifacts/trainworld/scratch/berlinadd/` (`lines.mjs`, `last.mjs`, `after.mjs`, `undo.mjs`, `table.mjs`).

## The two answers
**The refusal and the broken lines come from the joins guessed again after a delete (T-6551). The overlap does not.**
"Joins stored first" = a single drawn off each joint and deleted again, which makes the joint store its joins.

| On her save, after three adds | as today | joins stored first |
|---|---|---|
| delete all three beside the platforms only | line 2 breaks; "+" refused at top and bottom (`StationCurve`) | lines run, "+" works |
| delete two of them there | lines run; "+" refused (`StationCurve`) | "+" works |
| delete one on the stretch south of the station | line 2 breaks; "+" refused (`StationThroatRoom`) | lines run, "+" works |
| delete one beside the platforms | lines run, "+" works | same |
| delete the same tracks on every stretch they were added to | lines run, "+" works | same |
| undo instead of delete | lines run, "+" works | same |
| first added track's gap to the old outer track, past the platforms | 0.05 to 0.09 m at the worst spot, under 3.5 m for about 300 m | **the same** |

One "+" lays the track on every stretch out to the next junction (here three). A delete takes one stretch. The joint is then 9 tracks against 6, and the guess
centres the 6 on the 9, so old tracks are joined to the wrong ones or to two at once.

## 1. Why added tracks overlap
- `widen_piece` (`wasm/crossings.rs`) lays the new track beside its neighbour's **own** place on each piece. The neighbour is drawn elsewhere: the station
  pushes it 6 m out at the platforms and it curves back over about 200 m. The push is stored per track (`Station::spread`) and the new track gets none.
- On the piece with the platforms `station_clear_off` adds 10 m (4 track + 6 platform), also from the own place, so the track is 4 m from the drawn rail, where the platform edge needs 10.
  On the next piece it is at the plain 4 m, while the old rail is still almost 6 m out. The new one crosses it.
- It should follow its neighbour's rail **as drawn**, 4 m out (10 where a platform edge faces it), to the end of the stretch.
- It shows when a joint lies inside the station's curve (13 m past the platforms here). With the next joint 220 m off it doesn't.

**The step in the through tracks (shift4).** Reproduced with the crossover south of the station removed, so that "+" reaches the fork: the first "+" moves three of the six old tracks 4 m, one
track over, at the fork, along a 23 m piece. Deleting the added tracks leaves the step. Undoing the adds takes it out. Cause: `Op::lay` marks **every** track of the
widened piece as just laid (`LaidEnds::of`), so `end_eases` bends the old ones too, onto whatever the joint's guess says. That fork's joins were already wrong from the earlier delete.
Storing the joins as they stand does not help, since the wrong ones get stored. T-6551's plan repairs them on load.

## 2. The refusal
`opened_spreads` (`ends.rs`, rule E29) looks at every track marked as laid. If one joins two tracks that the station holds aside, the edit is refused, since it can't follow both. In plain words:
"this track would have to follow two tracks that are moving apart". Wrong here: the track it objects to is an **old** one, joined to two by the guess. The new track joins nothing.

## 3. Does "+" work at ordinary stations? Mostly, yes
90 hand-built cases: 2, 4, 6 tracks; side, island and outer platforms; straight through, a joint, or a fork 30 or 220 m past the platforms; first and last row.

| | Result |
|---|---|
| Refused on the first add | 0 of 90 |
| 2 tracks, and island or outer platforms at any width | no overlap. 6 of 70 move an old track: 3 m (2 track island, fork at 30 m), 2 m (6 track island, fork at 220 m), 0.2 m (4 track island, the same) |
| Side platforms, 4 or 6 tracks, **last row** | overlaps in 2 of 10: the joint at 30 m. One more moves an old track 3 m |
| Side platforms, 4 or 6 tracks, **first row** | **10 of 10: the station's spread disappears.** Old tracks move 3 m (4 tracks) or 6 m (6) and the platforms lose their room. Saved that way; undo restores it |

Her station is the third kind, which is why it is hit. The first-row fault is there on her save too (6 m) and no banner reports it. I read as far as
`refresh_stored_spread_s`, which is run because the piece's track count changed; why it comes back empty for the first row only is not traced.

## 4. The banners
- **I3, node 1**: an edit moved track already placed, on a piece starting at node 1, the fork. Reproduced exactly by the first "+" with the crossover gone. The banner reads 0.3 m because it samples inside the piece; the end moved 4 m.
- **I6, node 79**: at that joint a stored join leads to a track that isn't the one lined up with it. Node 79 is newer than the save, so I could not look at it or reproduce it. T-6551's family.

## 5. Which tasks cover it
| Task | Here |
|---|---|
| T-6551 (its plan, `T-6551-plan.md`, now takes in T-6552) | the refusal after a delete, the broken lines, I6, and the 4 m step: its load step repairs the fork's wrong joins, so old tracks are no longer bent. Its plan says the bends and the station's move are separate causes, as found here |
| T-6491 | joins the added track at the ends of its stretch. Not the overlap: its push is taken from the track it meets at the end, and the joints inside the stretch have none to pass on |
| T-6501 | nothing here. It keeps the station re-laying itself when its own piece changes track count, and keeps E29. Its tree's WASM (11:57, older than its last source commit) gives the same numbers |
| T-6476, T-6481, T-6485, T-6534 | nothing here |
| T-6519 | would report moved track, but must also count moves made by a station's spread, or the first-row fault stays silent |

## What is left: one new task, two landings
**Rule: adding or deleting a track touches that track only. The new one runs beside its neighbour's rail as drawn, from one end of the stretch to the other, and owns that shape.**

**Landing 1, about 60 min, after T-6551: only the new track counts as laid.** T-6551 takes away today's bends and refusal by making the joins right; this makes both impossible. If time is short, the station half alone is what a player sees.
- `LaidEnds` names tracks, not whole pieces. `end_eases`, `opened_spreads` and `carried_ways` skip the others. Then no placed track bends or can be the reason for E29.
- Adding or deleting a track never works out the station's pushes again for the tracks that stay (the `resized_edges` refresh in `world/ops.rs`). This also removes the first-row fault; find its cause first.
- Files: `ends.rs`, `world.rs` (`Op::lay`), `world/ops.rs`, `world/reroute.rs`, `wasm/crossings.rs`, `wasm/links.rs`, `wasm/rebuild.rs`, `wasm/route.rs`. Rows R8, E29.
- First tests, failing today: the first row of a 4 and a 6 track side platform station; her save without the crossover, first "+". Every old rail within 1 mm.

**Landing 2, about 60 min: the new track follows the drawn rail.**
- On each piece of the stretch it stores its neighbour's pushes as its own in the station's list, and its distance is measured from the drawn rail. Files: `wasm/crossings.rs` (`widen_piece`, `station_clear_off`, `segment_ops`), `net/spread/way.rs`.
- Before or with T-6491, which then finds the right rail at the stretch's end.
- Test: her save, three adds, never under 4 m apart up to the stretch's end; the same with a joint 10, 30, 100 m past the platforms.

Minutes are a guess.

Not covered by either: one "+" adds to every stretch while a delete takes one. That is how selecting works, and harmless once the joins are stored.

## 6. Wording until then
"Track can't join both tracks where a station is curving them apart." -> "A track here would have to join two tracks at once, too close to a station." It also serves drawing. It is still untrue for an old joint in her state, so it is a stopgap.

**Way out in her game now:** undo the adds; or delete the added tracks' leftovers on the stretches north and south of the station, after which "+" works and the lines run again. The 4 m step stays after a delete; only undo takes it out.
