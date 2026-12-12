# T-6282 diagnosis: why the pinned search left "deriving the network" flat (12-12, read only)

Sources: artifacts/trainworld/scratch/t6282/*.log (hold summaries in master.log/tree.log), t6210/*-test.log, the t6282
tree diff. Line numbers are the tree's.

1. **Premise**: a doomed fill search costs mostly in run 0 (every start, every way out), so proving "no cycle has the
   saved run 0" with run 0 pinned would be much cheaper. Test: the pin runs on every open line the fill searches
   (cycle.rs:252 skips only untyped loops), yet derive went 7.60 -> 7.70 s. The proof costs what it saves, or rarely says no.
2. **The 5.4 s** (master -> tree): passing tracks per station 16.6 -> 12.2 (-4.3), passing one edit 12.00 -> 11.28,
   merging 0.65 -> 0.52, mending 19.74 -> 19.58, derive +0.10. Noise: the pin is reachable only from load.rs:69;
   passing_batch (passing.rs:490) and the mend use the unpinned search, which the tree makes a branch and a field
   heavier, never 26% faster, and the mend (also searches) is flat. T-6210's pair, with no search change, shows the same:
   second run's passing 3.8 s and derive 0.56 s faster. Master ran right after a 3 min compile in its hold window (280
   late arrivals, held cores 70% busy vs 51%), and master has 217bf2f6d and 28a113950 the tree's base lacks. Against that
   band the tree's derive may be about 0.5 s slower.
3. **Why derive didn't move** (code; no per-line table, the worker left the timer out):
   - Lines whose saved run 0 still closes (the 12 kept, likely most of the 53 "moved") pay the pin and then the full
     search: cycle.rs:257 skips only on an uncapped None, else cycle.rs:261 runs `on_track`, which may search twice
     (cycle.rs:229-241, no_partway retry). Pure added cost.
   - Only the 36 no-cycle lines can save, and only uncapped. Run 1 is free from the pin's end (cycle.rs:824 pins only
     ku <= k0), so a run-1 flood toward an unreachable hop costs about the same from one start as from all; if it hits
     the 200,000-state cap (params.rs:600) the pin caps too (cycle.rs:1131) and the full search follows. Which case
     holds was never measured (no settled counts or capped flags per line on day-324).
4. **Next**: close T-6282 with no gain and drop the tree: a second search mode and a State field for 0 s (maybe -0.5 s),
   and the whole fill is at most 7.6 of 58.6 s (13%) of an old save's first load. One cheap read first: the fill
   (load.rs:51-77) runs on every load, and a line saved broken (102 here) passes "run 0 alone" and is searched again. If a
   re-saved day-324 still fills about 100 lines, the fix is to not repeat a search the saved track already answered
   (store the verdict once), as a new task. Bigger steps on this load: passing tracks 28 s (48%), the mend 19.7 s (34%).
