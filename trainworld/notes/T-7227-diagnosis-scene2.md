**T-7227 scene 2: which track the line takes on the cut host vs the split twin**

I read only. I could not run the test, so I decoded the two paths from `PathEntry` (piece << 21 | part << 5 | key << 1 | dir). The piece numbering follows from how `scenes::straight` cuts the route at its stations:
- piece 0 is the west stub, where the line turns back
- piece 2 is W's station piece (parts 0 and 1 are either side of the platform)
- piece 1 is the host h1; piece 6 is its far half after the cut at the branch node (piece 5 is the branch)
- piece 4 is E's station piece

| piece | `a` (cut host) | twin |
|---|---|---|
| 2, westbound (leaving W) | key 1 | key 0 |
| 0, both ways (turn) | key 0 | key 0 |
| 2, eastbound, both parts | key 0 | key 1 |
| 1 and 6 (h1's halves), eastbound | key 0 | key 0 |
| 4, eastbound (into E) | key 0 | key 1 |

**1. The premise.** It is right that the line must match the twin. There is no free choice of track here:
- On 2+ tracks, each track's direction is its laid one, and by default it comes from its slot and the running side (R55, `tracks.rs` `Tracks::way` / `default_way`). The new track's ends take the way of what they join (R90).
- One router with a fixed tie order picks the route (R21), and a train stops only on a platform track that runs its way (R24).
- The design promises "the same result as on track already split there" (section 6).

So with equal rails, ways and platforms, the two paths have to be equal. A difference means something upstream differs.

**2. Where it differs.** The worker's reading is wrong on one point. Both worlds keep the line on key 0 along h1's two halves (pieces 1 and 6). The keys swap only on the two station pieces (2 and 4), which the cut never touches.
- `a`'s path is consistent: eastbound on key 0 throughout, westbound on key 1, which is right-hand running with the new track on the left.
- The twin's eastbound path goes key 1 → key 0 → key 0 → key 1, changing track at two plain joints with no crossover piece in the path. On a straight, that is only possible if the station pieces got their new track on the other side, or their joints were paired crosswise.

So none of the notes the design moves at the cut (`added`, `runs`, `ends`, `joints`, `OpInfo.widened` in `world/impact.rs`, `Frozen`) is what's missing: none of them names pieces 2 or 4. What the two worlds do differently is how Add track walks them:
- In `a` it is one segment through both stations.
- In the twin it is two segments meeting at the branch junction, sides carried by the port-side walk (`wasm/crossings.rs:208-233`), each laid with its own platform strip (`addtrack.rs:146`).

The twin may well be the wrong one (master behaviour), but I have not confirmed that.

Cheapest next check: in both worlds, after Add track, assert slot order, ways and platform tracks on pieces 2 and 4, plus whether pieces 1 and 6 were doubled at all. Add track returns 0 even when it skips a segment, and this scene never checks rails, unlike scene 1.

**3. What a player would see** if this landed as it is: doubling a built single that has a planned branch on it gives a different result through the two nearest stations than the same edit on track already split. Either the station track is laid on the other side, or the line runs the opposite track through W and E and switches tracks at the station ends. Neither shows up as an error, and the line still reads as running.

FAULT IN CODE: not in the cut path. Add track lays or pairs the station pieces (2 and 4) differently when the stretch is one segment through the cut (`a`) than when it is two segments meeting at the junction (twin, `wasm/crossings.rs` `add_track_plan` / `segment_ops`). Check slot order, ways and platform tracks on pieces 2 and 4 in both worlds before deciding which side is wrong.
