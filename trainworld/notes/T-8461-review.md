1. **Plus on one way, plus on the other, then minus on the first stops the line spacing its trains evenly.**
   - **Steps:**
     1. Switch a line from Simple to Exact, so its day isn't evenly spaced.
     2. Type 0 in both boxes, the documented way to start evenly again.
     3. Press + on way A, + on way B, then - on way A.
     4. Type 10 in either box.
   - **Expected:** 10 trains spaced evenly from 06:00 to 22:00, because nothing was placed, moved or removed by hand.
   - **What happens:** the trains are added one at a time into gaps, between about 08:00 and 20:00 and unevenly spaced. That lasts until both ways are emptied again, and the wrong state is saved.
   - **Cause:** `even` belongs to the whole day, but each way's history restores it (`trainworld/sim/src/track/daily.rs:158-161`). A's first + stores `(false, [])` because the day was empty. A's - puts `false` back while B still has its evenly spaced train. `spaces()` (`daily.rs:118`) then says no for both ways.
   - **Why the tests miss it:** the `step_both` helper undoes the two ways in reverse order, and its comment says this is to restore the empty day's spacing (`daily.rs:489-494`). A player can press them in any order.
   - **Simpler fix:** keep only the list in `steps` and leave `even` alone on a minus. A + only turns `even` on when every way is empty, and `spaces()` already covers an empty day. This reverses the "`steps` keeps its `(bool, Vec<u32>)`" line in the plan's "From the check". `t7587_plus_keeps_placed_trains_and_minus_takes_it_back` compares the flag in its "empty" case, so it should compare the lists there.

**Unproven, not counted:** `switch_day` protects moved trains when it picks one to remove (`daily.rs:386`), but not when it drops missed departures (`daily.rs:374-376`). If a removal just after a period change makes the other way miss a departure, a train the player moved could go. I found no real line that does this.

I found no other faults in your six areas. This was from reading the code only: I ran no tests and didn't open the game.

VERDICT: FIX 1
