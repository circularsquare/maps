# T-8386: the held-saves check counts trains (track lead, 2026-12-29)

**Call made mid-build, 12-29 21:54 (orchestrator, answering t8386's question 1):** Yes, keep that split. Write the comparison and its unit tests, including one that fails for a line falling from 25 to 15 trains an hour and one that passes at 2% less. Prepare the typical save as an added held save, but don't write reference rates: the landing writes them after landing 6. You may read stack94, stack95 and their WASM, never change, build or run a job in them. Under Left: the exact command that writes the reference, and the command that should show five lines of the typical save failing with landing 6's first version against stack94. Question: "T-8386 close check requires adding the typical held save, writing reference rates and verifying stack95 vs master. My brief reserves reference writes for landing after T-7911 landing 6, forbids touching stack94/95 and allows no game runs. I recommend keeping those restrictions, testing available recorded rates in my tree and leaving the actual reference and build verification to landing. Is that the intended split or is there an authorized alternative?"

Why: T-7911 landing 6 cut five lines of the typical save from about 25 to 15 trains an hour on opening, for good. Ways and rail were the same, so `checks/held-saves.mjs` could not see it (`T-7911-L6-held.md`).

1. `routes()` keeps each running line's trains an hour at the busiest time (`LINE_COL.tph`, first of its 3), and `compare()` fails a line that has over 2% fewer than the reference: "trains an hour 24.6 -> 15". Not the trains themselves: the comment there says why.
   More is never a failure. A new flag `--fewer-trains <save> <line>` approves one, with a reason, beside the ones there are.
2. The reference has no such figures yet: `pin` writes them for every save from the build on master, and a line without one is not compared. Add `player-typical.save` to the saves of `--landing` (12 s), since it is the one that showed this. Tests in `held-saves.test.mjs`: fewer
   fails, 1% fewer passes, more passes, no figure passes, approved passes.

Done when the check fails stack95 (5f2b463f9 as it was) on lines 5, 44, 45, 46 and 48 of the typical save, and passes master.
