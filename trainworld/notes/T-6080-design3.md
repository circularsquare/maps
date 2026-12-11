# T-6080 design round 3: what a new track copies at a switch, junction or narrower piece (12-10)
**Rule.** Each unset track of a newly drawn stroke takes the way of the one track it meets one to one, at the end drawn
from, else at the end drawn to, read from the joins the network has once the stroke is laid; where its partner also
meets another track, or it meets none, it keeps its width's automatic way.

"One to one" is the existing `Network::track_partner` (net/conns.rs): one partner across, paired with nothing else (plain
joints by `Auto`'s rule). Track count never enters; singles store no way (pass 3) and `ways.rs` already tests them so.
The tree guesses joins from geometry (`end_copied_ways`, 3 branches) before `bundle_ends` makes them: finding 3.

**Where it lives.**
- `Network::carried_ways(run) -> Vec<u8>` (new, net/conns.rs beside `track_partner`), the one decision: per slot, the
  partner's way across the run's first a end, else its last b end, turned to the run's a-to-b sense (a held partner
  read as released); 0 where neither end is one to one.
- `push_pieces` (draw.rs) marks each stroke it lays as a run (`LaidEnds::runs`, pieces a to b). It alone knows which
  pieces are new: split halves are marked laid too and must never be rewritten (rank 2, I-R55b).
- `TrackWorld::end_ops` (world/reroute.rs) writes `carried_ways` into each run's unset tracks in the second batch it
  already applies, trials included, so preview arrows, price, undo and redo follow. Picked arrows still lay set.
  Deleted: `route_copied_ways`, `end_copied_ways`, `laid_tracks`' `copied` argument.

**Finding 3's cases.**
| Case | Result |
|---|---|
| Double branched off the middle of a set A A double (a split) | trunk track behind meets two: automatic, one each way |
| Double from a fork node behind an A A double | A A track meets two: automatic (A A if the node pairs it only with the new one) |
| Double off a one-way single's end | the single meets both new tracks: automatic |
| Triple or quad off a double's end | slots carried on one to one copy, extra leads none; 3+ then votes as today |
| Doubles off each pair of an A A B B quad, then continued | A A and B B, continued A A and B B |
| Double drawn onto an A A double's bare end | A A, turned to the new piece's sense |
| Both ends one to one, disagreeing | end drawn from wins; far joint shows the converging badge (T-6081) |

**Tests** (bundle_ways_tests.rs; each asserts `slot_ways` and `set` of the laid pieces):
- an A A double continued from its b end, from its a end, and drawn onto at its bare end: A A, unset;
- doubles off each pair of an A A B B quad, then continued: A A, B B; also an old save's two-pair quad (`old_quads`);
- a double branched mid-piece off a set A A double, from a fork behind one, and off a one-way single: one each way;
- both ends one to one and disagreeing: the drawn-from way; one arrow set in the picker: that slot set, the other copied;
- preview `route_slot_ways` equals what `add_route` lays, priced as A A; continued pieces and split halves unchanged;
  undo restores all; the run's ends join the same tracks (`track_partner`) before and after the copy.
Risk: an existing test drawing a double off a reversed double by the route tool expecting one each way: stop and ask.
