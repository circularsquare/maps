Second look at T-8252: all three points are mended, and I found no new fault that needs a fix. I only read code. I ran nothing and did not rerun the builder's count over held saves.

**The three points** (paths under `.tw-trees/t8252/trainworld/sim/src/track/`)
1. Old lines marked too late: **mended**. `world/load.rs:195` and `:205-213` mark them after the runs are migrated and before `keep_backs` (221) and `settle_net` (316). The flag is set at `save/decode.rs:76`. A refused write is now skipped, where it used to panic.
2. Save level: **mended**. `save.rs:536` is 129, which matches 59 + the 70 level files in the tree. Recount if another task with a level file lands first; the test at `save/tests.rs:55` only checks the constant against this task's own file.
3. Texts about switching Exact off: **mended**, in the comment above `set_line_exact` (`wasm/lines.rs`) and "Exact stops" in `docs/track-and-service.md`.

**The load step**
- **Which lines change:** only rail and tram lines that are not on Exact, have two stored runs, and have a middle stop made one way only. The station must allow a one-way stop, and the track must not force it.
- **Stops gained or lost:** marking moves no train's calls. The line's stop list can gain stops made only on the way back. The builder's count is 12 marks over 41 saves, all in nine Helsinki saves (Line 50 Toompuiestee, Line 36 Kadaka). I found no line that loses a stop.
- **Marked twice, or at 129:** no. The flag is taken once, is false from 129 up, and a stop already marked is skipped. The second reload inside `open_save` finds it already false.
- **A live 0.5.2.1 save:** I did not confirm its exact level, only that it is below 129. This step leaves its routes as they were, and its stops too apart from the marks and added list rows. The settle that follows keeps a marked stop on its one run. Rates per time slot are kept, because that comparison ignores stops and runs (`net.rs:702-716`).
- **Exact switched off later:** Exact lines are skipped at load and marked at switch-off (`wasm/lines.rs:153`), even with no route, so their one-way stops stay one way. A stop the track forces one way stays unmarked, so it can become both ways once the track allows. That is by design.

**impact.rs**

Yes, one case can now go unreported.
- **What they do:** on an Exact line, the player makes an edit that removes a station's call on the way out while the way back still calls there.
- **What they see:** it used to say the stop was lost. Now nothing does, unless the route changes too (`world/impact.rs:615-619`; `stops_moved`, `runs.rs:322-339`, misses a plain drop).
- **How sure:** sure from the code, not tried in the game.
- **Why I don't count it:** the plan chose this (change 7), lines not on Exact already behave this way, and the first review's finding 5 was left as is.
- **Smallest fix, if wanted:** have `stops_moved` also report a station that one run drops and the other keeps.

A stop lost from both runs is still reported. Exact lines now also report losing a stop made only on the way back, which they did not before.

The mark is stored once on the stop, so I see no simpler model to redo this with.

VERDICT: PASS
