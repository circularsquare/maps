**T-8370 at f0e3d6ca9: both old faults are mended in code, but I found five new faults.** I read the diffs and `.tw-trees/t8370c`, which matches the tip. Nothing was run. Paths are under `trainworld/sim/src/track/`.

**Faults**

1. **A run between two crossovers gets through at a junction between them** (`stubturn.rs:566`, `:592-593`).
   - Order on the main line: X, junction F, Y, R. Station N1 is on F's branch, within 450 m of Y, and nothing behind X blocks.
   - X to R passes Y, because the guard only looks behind X. Y to N1 passes no crossover, so it isn't checked.
   - The table then holds "enter at Y", the steps Y-F-X and "leave at X", with no turn. `stubs_use_single` (`:634`) accepts that path. The mirror image has the same hole.
   - My first review said forks hold. That was wrong.
2. **A station drawn between X and Y opens the same run for running lines** (`stubturn.rs:593-596`).
   - Y to the drawn station T gives an unmarked way in, and X to T an unmarked way out.
   - The step across T comes from X to R. It is marked `Station(T)`, but `View::AsBuilt` ignores that mark.
   - The old `turned` check caught this. It now applies on planned track only (`:618`). The test's own scene (T at 2597) has this shape and doesn't look for the run.
3. **Making a station a Terminal doesn't look after the other station's lines.**
   - `wasm/crossovers.rs:594` lays crossovers only for lines that end at the changed station. Take Anita's line on platform 0 with the extra crossovers built, and make Astoria a Terminal. Both walks now end, so platform 0 loses its turn. The line is only rerouted or left broken, and gets no crossover.
   - If the new Terminal is on a branch, the other line isn't checked at all. `net/derive.rs:351-367` takes only lines stopping there or running over its piece, so `line_broken` goes stale. `world/impact.rs:350-368` has the same limit.
   - **Fix:** check and re-lay every line whose stub steps changed.
4. **An unbuilt Terminal can count as built** (`stubturn.rs:527`, used at `:592`).
   - `now` is also true for an unbuilt station on the end node of built track. Drawn there as a Terminal, it stops a running turn at a built Terminal before Construct.
   - New clicks place stations just short of the end, so this needs a station stored on the node itself, as in older saves.
   - **Fix:** `terminal` should also require `station_built`.
5. **The tests for old fault 1 no longer test it** (`wasm/plats_tests.rs:1792-1818`).
   - In both scenes the line turns at a built Terminal and the drawn station is plain, so the new guard never bites, built or not.
   - **Fix:** make the drawn station a Terminal, or turn the line at a plain station on one platform.

**Your five questions**

- **(1) Old faults:** 
  - Drawn station: mended in code apart from fault 4, but its test is now empty (fault 5).
  - Crossovers laid again: PASS. `built` reaches every way of laying, each checks the track under it, and the test checks they are built and one fewer. It checks the count, not the cash.
- **(2) Guard:** FAIL on faults 1 and 2. These cases hold, since both walks measure the same distances:
  - three crossovers in a row without a junction
  - two Terminals
  - a Terminal behind with a plain station at 141 m, and the reverse
- **(3) Terminal on or off:** 
  - Stations near by are compiled again: PASS. `stub_reach` goes past the first built station, and test builds compare the whole table.
  - Undo: PASS, it goes through the same derive. The upgrade is paid at once on a built station, so a planned one exists only on an unbuilt station, which is marked (except fault 4).
  - Running lines: FAIL, fault 3.
- **(4) Anita's station:** PASS. The plain station at -141 is there with the extra crossovers built, each platform alone and all seven in three orders. Laid crossovers are compared exactly, and nothing runs past the station.
- **(5) Size:** on the edge. The guard is at about the 60-line limit and still leaks, because the table stores pairs of steps.
  - **Simpler model to try before whole turns:** the search remembers "came onto wrong-way track from a crossover, not turned yet" and refuses to leave by another crossover. `stubs_use_single` makes the same check on a finished path.
  - That removes `turns_behind`, the Terminal exception and faults 1 to 4. I haven't worked out its cost in `cycle.rs`, `hop_way.rs`, `order_table.rs` and `detour.rs`.

**For the track lead, not counted:** a throat still in blueprint gets none of this when a plain station is near (`stubturn.rs:618`, and `:592` needs a built Terminal). A player who draws the track, Terminal and line before Construct can still get the extra crossovers. The plan says "built Terminal", so the code follows it, but this is an ordinary way to build.

VERDICT: FIX 5
