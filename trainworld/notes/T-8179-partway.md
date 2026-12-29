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
- `net/spread/way.rs` `leg`: a way out ends at the first planned joint of its track, as at a real one, for a branch facing either way. The rest of the piece and the arms are queued as branches (`legs_ahead`). The piece's own push still covers it past the joint (`pushed_legs`). `spread_siblings` as above.
- `net/spread.rs` `clearance_neighbor`: pieces that share any node, planned joints included, are not neighbours.
- `ends.rs` `meeting_pairs`, `rail_gap_at_join`, `follow_cut`: planned joints count, and follow the cut when the edit makes one. T-8235 has the same; where the two meet, take T-8235's side.

**The review** (`T-8179-partway-review.md`). Each scene was run before anything was changed; both faults were there.

| Scene | Before | Now |
|---|---|---|
| planned double from 1050 m, the double's loose end at 1110 m | built 1.33 m from the click | the same place |
| planned double midway between two islands 250 m apart | 2.74 m | the same place |
| station deleted, a planned branch partway on its curve | branch still starts 2.38 m aside | back on the track |

- Both scenes failed for a branch facing either way.
- Finding 4: the joints are looked at nearest first, and none past the one that ends the way.
- Finding 3 stays, as R87 is written: an arm that swings wide and comes back beside the pushed curve is not checked against it.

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

**A short planned link** that also ends partway along a second track: the push doesn't run on into that track until Construct cuts it. In the scene tried (a 100 m link to track 24 m away) that track is built 5 mm from where the click drew it.

**Tests.** In `t7230_held_rails_rows_are_constructs_rails` (R104), all within 1 mm:
- 13 rows: a branch partway, from a joint, on planned track, and track carried on from an end.
- 6 rows: a loose end past the branch, a second island past it, and two branches on one piece.
- A branch undone, and a station constructed alone and then deleted beside a planned branch.
