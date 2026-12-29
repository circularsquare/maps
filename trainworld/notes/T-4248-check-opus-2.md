**Are the 17 settled?**
- **Settled in the design:** 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15 and 16. Several of these rest on table rows not yet written.
- **Not fully settled:** 1 (point 4 below), 5 and 6 (points 5, 6 and 7), 7 (points 8 and 9), and 17 (point 1).

I read the code and ran nothing. Paths are under `trainworld/sim/src/track/` unless given in full.

**Would change something for a player in landing 1**

1. **`enter` sees only the points handed in, not the track the edit makes.**
   - Today's refusal reads the result: every vertex of a laid piece and every node (`net/validate.rs:281`, `:503`).
   - The plan cuts `merc_inside` to poles only and refuses in `enter`. A flyover, parallel track or passing loop whose inputs are all at 179.99 but which comes out past 180 would then be laid in the live game.
   - After landing 6 the same gap puts a piece across the seam unseen.
   - Fix: keep a crossing check in `check_edge` and `check_node_with` (consecutive vertices more than half a world apart after `home`). While asleep it refuses. Once awake it makes room and tries again.
   - Add a row for generated track that crosses from inputs on one side.

**Writes and undo**

2. **Homing in `set_line` misses every undo of a line.**
   - The inverse of a line edit is `Op::RestoreLine` (`world/ops.rs:823`). It goes through `put_line_with_service` (`net/edit.rs:584`), which never calls `set_line`.
   - Old bus points, held stops, crossover drops and ferry points would come back on the old side of the seam.
   - Fix: home in `write_line_with_service` (`net/edit.rs:589`), which both paths share.

3. **Ferry points need their own homing rule there.**
   - "Stored x is homed" point by point undoes "points run on from the first".
   - The ferry table names `route_from`, `without_ports` and the save reader, but not undo or the move, which goes through `each_xy`.
   - Simpler: one rule in that shared writer and in the move: home the first point, run the rest on.
   - The ferry table also has no landing numbers. The sim rows (`ferry.rs:140`, `:154`, `wasm/ferry.rs:9`) must be in landing 1. Otherwise its own proof fails for a New York to Lisbon ferry once the seam is in the Atlantic: one leg reads about 40,000 km.

**The seam and the load**

4. **"No gap keeps 180" can break a valid game on load.**
   - Example: track crosses 180 with the seam in the Atlantic. The player then builds up to both sides of the seam until under 6 km is free. Nothing crosses, so nothing is refused.
   - The seam isn't saved, so the load finds no 6 km gap and puts it back at 180, across the track. After landing 8 only `edge_vertices` can read that piece; projections, crossings and spreads cannot.
   - The invariant says nothing lay across the old seam, so a gap always exists at load.
   - Fix: a load takes the widest gap of any width, and 6 km applies only to moves during play. The load without a gap, and the loop kept for it, then go away.

**"To the bit"**

5. **`fold(home(x))` is not x.**
   - `WORLD_W` is 40,030,228.884 (`shared/frame.rs:66`), which a double can't hold exactly. Near 40 million, doubles step by 7.5e-9 m.
   - Example: x = -0.001 comes back as a multiple of 2^-27, which -0.001 is not. The error is up to about 4e-9 m, the size the plan says flips demand signatures.
   - This may also be part of the unexplained 3e-12 s in round trips.
   - Fix: `fold` and `home` of stored points must end in `quant` (`params.rs:1356`), as the save reader does (`save.rs:720`). Put that in the rule, with a test of there and back.

6. **Ferry and bus lengths are not covered by the `fit_line` fix.**
   - They are summed from raw x (`ferry.rs:146`, `bus.rs:398`), so a shift changes their last bits and then their times.
   - "`ground_cum` needs nothing" is right for crossing, wrong for lengths to the bit.
   - Fix: take each step from folded, quantised x, the short way. Add a bus and a ferry to the row on equal times.

7. **Demand has a third place with raw x.**
   - Besides the two station writes (`app/src/workers/clockDemand.ts:446`, `:795`), each bus stop's stretch of route goes out as world points (`clockDemand.ts:799-803`, from `wasm/bus.rs:414`).
   - It is packed as `catchXY` (`app/src/workers/demandPack.ts:215`) and is part of the signature (`demandClusters.ts:478`).
   - Unfolded, every bus cluster that moved solves again, with its corridor a world away from its stations.

**The move**

8. **Copying `reslot` whole changes trains.**
   - With no rates to restore, it marks every line for a new search of its end waits (`world/load.rs:771-772`). A changed wait then settles rates again (`load.rs:678-702`). A normal load doesn't do this.
   - Its `seed_slots` call has no use here either.
   - Fix: take only lines 774-779, and leave `end_k_owed` empty.
   - `reload()` can still settle weekends it judges stale (`load.rs:414-417`), so compare weekend rates and departures in the table too.

9. **`commit_recorded` is not the only way an undo or redo runs.**
   - `step_local` (`world/history.rs:802`) and `redo_click` (`world/put_back.rs:147`, through `history.rs:727`) apply directly.
   - Example: delete blueprint track over 180, let a preview elsewhere move the seam to 180, then undo. The track comes back across the seam.
   - Fix: make room at the top of `TrackApi::step`, after `pay_owed` (`wasm/edits.rs:1399`). `redo_click` returns before that line, so it needs the check as well.
   - If the move stays in `commit_recorded`, it must come before `before` and `restore_to` are read (`history.rs:696-698`), because `reslot` uses up `restore_to`.

10. **Quotes that take `&self` can't move the seam.**
    - `ferry_quote` (`wasm/ferry.rs:128`), `bus_quote` and `bus_stop_try` (`wasm/bus.rs:441`, `:217`) can only home their points.
    - Say what `enter` does for them: for a ferry, run on. For a bus, give the refusal the edit would give, until landing 7. Otherwise a quote and its edit disagree.

**What holds:** a plain x on `Network` is the simplest model. `save/frame.rs:51-106` already lists every kind of stored point I found. Eras hold times and no positions (`service/eras.rs:127`), so keeping them over a move is safe. With point 1 fixed, I found nothing else in landing 1 that a player would notice.

CHECK: PASS WITH FIXES
