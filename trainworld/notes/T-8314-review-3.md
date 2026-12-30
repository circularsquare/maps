I found one new fault. I traced it in the code and ran nothing.

1. **FAULT: adding a stop at the start of a loop line gives the outbound visit the return visit's stop time.** `sim/src/track/runs.rs:808` clears the departure copy's time only when the old line was open (`!old_closed && j == 0`).
   - **Player steps:** take a two-way line without picked platforms, turned at its far end only: A-B-M-K-M-B-A. Set B to 4 min outbound and 90 s on the return, take A off, then add A again.
   - **What they see:** outbound B now shows 90 s. That time was never set there, and the trains and fleet follow it. The same happens on the other lap.
   - **Cause:** without A, the lap starts at a copy of its closing B (90 s, `circuit.rs:126`). Adding A asks for A,B,M,K,M,B,A (`route_search.rs:330`), and `try_pick` (`runs.rs:826`) hands that copy to outbound B.
   - **Fix:** clear the copy's time on a closed lap too, when a later visit in the new order takes the closing stop. Clearing every `j == 0` would be wrong: an opened loop's slice (`:803`) starts at a real arrival. Add this case as a test.

**Review 2: PASS.** Lap 1 now reads its own visits first, and lap 0 is rotated before the fill. The test uses a different time per lap, an unset Mid and undo. The operation's own one-hour check is now tested too.
**(1) Other edits: PASS.** Turning either end, reopening, closing, taking off the first stop, and undo keep times on their own visits or drop them. One loss: if the new start is a stand-in station, `rotate_lap` finds no match (`t.stops[0]` is a node, compared with `serves`), so lap 0 loses that time. Its picked platform was already lost there on master.
**(2) Lines with no stop times: yes, in one case, and for the better.** When a loop's other end is turned, picked platforms can differ from master, and so can the route and trips. The new start keeps lap 0's pick (master took lap 1's, or none on a one-way loop), and lap 1 keeps its own where master copied lap 0's. Automatic platforms are settled from the route as before. Name this in the report. `reclose_laps` behaves as before.
**(3) Old saves: PASS.** They have no flag 64, and the other flags read the same. Only flags of 128 and up now refuse the load, and no old build wrote those.
**(4) Simpler way, leftovers: PASS.** Sharing `rotate_lap` is the simple choice, and I found no diagnostics left in the code.

VERDICT: FIX 1
