# T-8179: a planned branch partway along pushed track

**Cause (traced).** Construct cuts the track at a planned branch, so the branch leaves from a joint. The station's solve doesn't see that joint when the branch leaves partway along a piece:
- The clearance check excuses only pieces that share an end node. The branch counts as other track in the way.
- Toward the station the solve is refused (NoRoomToSpread), so there is no push to draw. Away from it the solve falls back to the 4 m platform strip: 2.0 m of push instead of 3.0 m.
- `way_out` and `meeting_pairs` look for joints only at a piece's ends too, so the branch gets no push and its end isn't laid again.

**Master has the same fault** (run on 41587867d, same scenes, same solves):
- Toward the station, partway: the solve is refused, and master's drawing leaves out the pushes of a refused solve (`planned_spreads`, read, not looked at in the game). Away from it: the smaller push.
- Construct refuses there too in the planned-track scene below.
- So T-8179 didn't bring it in.

**The refusal after an accepted click** is a second gap in the same solve. A branch facing the station leaves a joint, and another joint lies 30 m on. `spread_siblings` let an arm belong to its fork only if it was pushed or already stored its own shift. A planned arm stores none until Construct lays it.

**The rule now.** A planned branch is a joint to the solve, wherever it leaves the track. An arm belongs to its fork when the track it leaves is pushed there.
- `net/spread.rs` `clearance_neighbor`: pieces that share any node, planned joints included, are not neighbours.
- `net/spread/way.rs` `arms_partway`: the ways out carry the push into branches they pass partway. `spread_siblings` as above.
- `ends.rs` `meeting_pairs`, `rail_gap_at_join`: planned joints count. T-8235 makes the same change; where the two meet, take T-8235's side.

**The table after the fix.** A 200 m island planned at 900 m, a branch from 690 m; the left rail's distance from the middle there, metres.

| Branch | Click before | Click now | After Construct |
|---|---|---|---|
| partway, toward the station | 2.00, no blue rails | 2.38 | 2.38 |
| partway, away from it | 2.03 | 2.38 | 2.38 |
| from a joint, either way | 2.38 | 2.38 | 2.38 |
| on planned track up to a joint at 720 m, toward | 2.00, then Construct refuses | 2.38 | 2.38 |
| the same, away | 2.38 | 2.38 | 2.38 |

Also mended: constructing the station alone while such a branch stays planned was refused, and now goes through.

**Still accepted, then refused.** On the planned track above, a branch that runs on beside the platforms 9 m from the middle: the pushed rail would be 4 m from it, and the platform strip has no room. The same on master. The refusal is right, but it comes at Construct. For the click to give it, the preview would have to solve the station on every hover, so it isn't done.
From a joint or partway with no other joint near, Construct lays that same branch, as on master: pieces that share a joint are never checked against each other.

**Tests.** 13 rows in `t7230_held_rails_rows_are_constructs_rails` (R104): partway, from a joint, on planned track and carried on from an end. The rails beside and every point of the new track are where Construct builds them, within 1 mm.
