# edit-work.mjs t7447 on the big save, 2026-12-24: slow, not hung

**Cause.** Nothing is waited for. Both children were computing, in the steps after step 60, on a machine with no free core.
The game has no hang here.

**What the living children showed** (inspector on pid 16100, master's child, 20:17 to 20:19)
- Its main thread was inside the WASM: `add_line_via` (first read under `via_path`), `route_cycle_search`, `mirror_of`. `runCity`
  has no await in it, so there is no message that could go missing.
- 78 of 81 steps were done, step 79 (`loop-waypoint`) was running, and its count rose between reads (1.99 to 11.42 billion).
- `running-stop-undo` finished normally, at 3.06 billion instructions.
- pid 21040 (the tree's child) was not opened. It had used the same CPU time (477 s against 473 s) and was still using it.

**Why the log looked stuck.** A child prints on every 20th step only. After 60 the next line comes at 80, and the parent repeats the
last one each minute, so "still running step 60" stood for everything from step 61 on.

**Why it took so long**
1. c409ef0c9 (19:11, T-7735) added three waypoint trials to the player-save runs, 12 steps. On the big save those done so far are most
   of the run (billions of instructions): busy 95 + 99, long 380 + 447, loop hover 118. The whole run was about 330 to 375 before; it
   was 1,641 for t7735's own tree. The 18:23 run was that tree's, so it had these steps already: 574 s for the tree, 825 s for master.
   The typical save hardly notices (2 to 3 billion a step).
2. All 16 logical cores were at 99 to 100% at 20:19. The children run below normal priority on 3 cores (7, 8, 9) that normal-priority
   jobs may also use. They got 0.15 to 0.4 of a core each when sampled, and about 475 s of CPU in the first 28 minutes.

**The landings did not cause it.** Master's child holds the build from before b43f4e9a3: it still has `stop_every_pass`, which that
landing removed. The main tree's WASM was replaced about 19:55 (`built.json`), after both children had read theirs into memory at 19:49.
So the comparison is still with e4e107e9e, the master it names. (The file's own time, 19:48:51, is from before the landing and misleads.)
1c6553b25 and cef52bd09 change the app's save code, which this check does not bundle.

**What a player can meet: a long wait, already known.** The same waypoint search runs when the pointer is on a place for a waypoint.
On the big save's 166-stop line T-7727-plan.md gives about 60 s a hover before T-7735, which took 43% of the work off: about 35 s now by
that share, not timed. The loop of 63 stops is about 30 s (T-7744, open). The read runs in the clock worker, which takes messages in
order, so an edit made meanwhile waits for it, and then everything goes on. Only very long lines; the typical save's hover is 40 to 150
times less work.

**Suggested guard** (one line, not made): in `edit-work.mjs`, print the step's name before `fn()` for every step, not each 20th after it.
Also, CLAUDE.md's "2-3 minutes" for this check is no longer true with the big save: about 10 on a free machine.

**How the run ended.** At 20:23:45 all three processes went at once, exit code 127, with no error printed and the temp folder left
behind. That looks like a stop from outside; this diagnosis did not stop them, and who did is not known. No result for the big save.
A rerun (`--saves big` is enough) is refused until t7447 is rebased and its WASM rebuilt, since b43f4e9a3 changed sim/.

The orchestrator stopped the three processes at 20:23, to free their cores for the evening.
