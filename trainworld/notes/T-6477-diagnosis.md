# T-6477 diagnosis: `t6477_mirrored_line_run1_walk_on_run1_track` (d6477, 12-19)

**Premise the failed runs assumed:** a player can lay a `MIRROR` line whose two runs stand on different rails at a
turning end (run 0 arrives at B on one track of the double, run 1 leaves B from the other).

**Observation** (2 probe runs; one more was spent on a filter that matched no test):
- Game default, `straight(2, 2000, A 400, B 1600)`, auto crossovers on: `rc 0`, crossover pieces `6:1t 465-523` and
  `3:1t 1535-1477` laid *between* the stations, `flags 0`. Run 0 is `0 (track 1) -> 6 -> 5 (track 0) -> 1 -> 2 (track 0)`,
  run 1 is `2 (track 0) -> 3 -> 5 (track 1) -> 4 -> 0 (track 1)`. Both runs stand at B on track 0 (walks
  `r0 e1 first [1600, -2]` and `r1 e0 last [1600, -2]`), and both at A on track 1 (`[400, 2]`). The game's crossovers
  make every train turn on one platform, and each run takes a different crossover, so the two paths are not
  reverses of each other and `MIRROR` is off. A crossover past the platform puts the turn into run 1's path instead
  (`t6390_a_line_turns_back_past_the_platform` asserts `back_path` holds it), so the paths differ in length and
  `MIRROR` is off there too (read from that test, not probed).
- `single_loop()` (docs/test-scenes.md scene 2): `flags 1`, `back []`, run 0 on loop piece 2 track 0. Walks are sent
  for both runs at both ends: `r0 e1 5400..5430 [5700,0]->[5730,0]`, `r1 e0 -30..0 [5730,0]->[5700,0]`,
  `r1 e1 5400..5430 [300,0]->[270,0]`, `r0 e0 -30..0 [270,0]->[300,0]`.
- The worker's next idea, `conns_old = true` + `auto_off`: still `NeedCrossovers { line: 0 }` (rc 1).

**Answer:** yes, players still get `MIRROR` lines: any line that turns back on single track (single-track lines, and
single track with passing loops). So `MIRROR` is live code. But on every such line the turning ends are single
track, so run 1's walk lies on the same rail as run 0's. A `MIRROR` line where the two runs use different rails at an
end only came from v0.4 turning, which no player action creates (DECISIONS 2026-12-13) and old saves no longer
use (c781). Reject `conns_old = true`. It is a load flag for saves below `STORED_JOINS_LEVEL` (joins, not turning),
it lays track in a way the game doesn't, and it doesn't even produce the line.

**Next run:** build from `scenes::single_loop()`, with no auto or `conns_old` changes. Assert `MIRROR` with an empty
`back`. Assert run 1's own walks at both ends are half the platform long (30 m at `PLATFORM_MIN`), lie on the
station's rail (`dist_to_rail` < 0.1), are continuous with run 1's sampler at s = 0 and at its run length, and have
end 0 ordered from -walk to 0. Drop the "double tracks have distinct y" check and its v0.4 comment: no layout a
player can build meets it. That changes the new test's expected result, so it is the orchestrator's call.

**What depends on it:** plan L2 line 29 ("so a mirrored run 1 ... gets its own rail ..., not run 0's"). The keyed-by-run
reason still holds, because a `MIRROR` line sends no run 1 rows. "Not run 0's" goes. Done line 127 should read
"a mirrored line (`single_loop`): run 1's walks are sent at both ends, on the stop's rail". In code, `push_walk` in
runrows.rs never branches on `MIRROR`. The app's walk lookup by run (terminalBays `trainRowAt`, clockPatchLines)
needs run 1's walks on `MIRROR` lines, and the `single_loop` probe shows they are sent.
