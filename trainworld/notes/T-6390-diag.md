# T-6390 diagnosis: why the t6390 test fails at the crossover count, not at a broken line (12-13)

Read only, against master 56e12e60e and the t6390 tree's test (turns_tests.rs, worker notes T-6390.md). Nothing run.

1. **Premise the plan assumed:** with C's platform 20 m behind B and the double branch at 3500 stopping `far_cand`, no
   turn is left for line A-B, so on master `add_line` leaves it broken ("No room for crossovers").

2. **How master turns back in this shape: a tail turn at a track end beyond the fork, crossover laid near that end.**
   - At B: the near turn has 20 m (propose.rs:86-88, a part between two platforms gets its window minus both reaches),
     under the tight S, so none. A lane change onto the other track is skipped, it runs against that track's way
     (propose.rs:96). `far_cand` stops at the 3500 turnout (propose.rs:184, `Through::Plain` is inline joints only,
     corridor.rs:76-78). No cross-track reversal on one-way double at a station or bare end (compile.rs:583-585, 1013-1018).
   - But the search runs on past B through the turnout. Stopping at B without reversing sets FRESH (validate.rs:68-75);
     at a track end FRESH makes the reversal `Turn::RunEnd` (validate.rs:93-96), so `turn_at` is set and free
     (cycle.rs:847-855), and candidate turns are offered there (cycle.rs:741-746). The near candidate at a bare end
     sits on a part with no platform at its far end, so its room is the whole `corridor_run` (propose.rs:89-91), and
     it is placed just behind the end (propose.rs:110).
   - The fixture has two such ends past the fork: the branch's loose end at (5500, 900), about 2.2 km past 3500, and
     the main's end at 6000. The line turns at one of them (the test doesn't say which), with its crossover near
     x 5400-6000, outside `singles_in(3000, 3500)`. Hence zero singles there, while the line runs and `runs_join` passes.
   - Not v0.4 turning: the edit path calls `lay_line(.., None, ..)` (crossovers.rs:1752), so no legacy ends are
     written (only mend paths pass them, turns.rs:454). Not from T-6348: the old code also made a fresh reversal at a
     track end free (`bare = 0.0`, `turn_s = Some(0.0)`, `free`), and T-6348 kept that as `Turn::RunEnd`.

3. **Which is wrong: the plan's predicted failure, not the fixture.** The bug exists on master in this shape: the
   line runs kilometres past B to a track end and back, where after the fix it should turn on a crossover just past
   B's platform. The zero count at line 127 is that bug. The refusal the plan describes needs a different shape:
   nothing beyond B the search can turn on (no track end, loop, single or two-way stretch reachable), which is rare.
   Most often master gives this long tail turn, with no refusal and nothing a player would notice except the line's
   round trip.

4. **What changes next: a two-sentence plan change, no fixture change.** In "Test first", the expected first failure
   becomes: "on master the line runs, turning at a track end past the fork with its crossover there, so the count of
   crossovers between B and the fork is zero". In "What the player will see", the Before line names both shapes (a
   long tail turn where a track end is reachable; the refusal only where none is). The worker then goes on with the
   test as it stands. Optional, a line's work: give the count assertion the crossover centres in its message (t6323's
   `centres()`), so the first failure shows where the line turned.
