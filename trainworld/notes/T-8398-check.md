I read this through search only and ran no command, `worker_allowlist.py` included. T-8337 is not on master yet, so line numbers are from `.tw-trees/t8337`.

**1. Simpler model**

VERDICT: simplest

- **The core is right.** It reads each line's stretch from its stored `runRows`, with no index and nothing kept in sync.
- **Step 2 and `hasLineOnEdge` should go (fix 1).** The branch it serves (`trackHover.ts:264`, `!w && ...`) can never be true:
  - The only network drawn before the world exists is the track-ahead one, and its lines are empty: `lines: strokesOfPieces("lines", [])` (`map/network.ts:432`, `clockClient.ts:1222-1223`).
  - Every later network comes after `world.value` is set (`clockClient.ts:1078`, then `:1087`), and nothing sets it back to null.
- **What deleting it leaves.** Line 264 becomes `return [...money, ...facts]`, `stretchLookup` goes with no replacement, and the string `trackHover.lineRuns` ("A line runs here") has no reader.

rule: the tag adds up the riders of every line on the piece under the pointer; exceptions: a line with no trains running there hides the row (keep, as today).

**2. Edit time**

edit time ok
- Nothing is added to edits. A hover reads only the rows of the lines on that piece.
- The "500-line save" cost figures have no source. The named big save has 336 lines (`checks/player-saves.json:12`).

**3. Derived state**

derived state: none. It uses `run0Stretch`, the function behind today's mapping, and `stretchMoney.ts:157-161` already reads the same rows.

**4. Visible**

visible: as the plan stands, a line that has stopped running can add its old riders to the tag (fix 2). With that fixed, a riders row can still appear in a few places where today's tag drops it (fix 3). That matches `docs/ui-map.md:1141-1142`, so I don't think it needs her yes.

**5. Limits**

limits: ok. There is no fixed speed or memory stop rule, no refusal is loosened and no track rule row is touched.

**6. Gaps**

gaps:
- **"Non-running lines have no `runRows` (`runrows.rs:178`)" is false.**
  - `line_run_rows` goes through `drawn_geom` and `svc_geom`, which test `ok`, not `running` (`wasm/service.rs:1023-1025, 1049-1051`). A planned line, or one in a deactivated city, is `ok` but not running (`service.rs:232-236`, `build.rs:496`), so it has rows.
  - Today its strokes are faded (`polylines.rs:1112-1142`), which gives -1 and no riders row.
  - Under the plan it gets a real stretch. Until the next trip result, `dailyRiders` can then return its last figures (`carryLoads.ts:79-92`). With recalculation while paused turned off, that lasts as long as the game is paused.
- **"Identical rider numbers" is too strict in two cases.** In both, today's tag drops the row and the plan would show one:
  - The line's first stroke on the piece is faded, but its trains use another track of that piece (a turn row, `polylines.rs:1155-1184`).
  - A crossover is folded into a pair and draws no stroke of its own (`networkLines.ts:908-912`).
- **No master results.** `crossoverPick.test.ts` is "unrun", and `pointerWork.test.ts` is only said to have passed. Having the worker record both first is acceptable.
- **The game run has no command.** It is missing from the Done commands, and the plan doesn't say how to count `n.lines.edge` reads in the page. It also doesn't mention building the tree's WASM first (`agent_cargo.py wasm`).
- **Wrong heading for the new test.** `stretchOnEdge` is about the tag's riders, so it should cite `docs/ui-map.md` "Hover tags on the network". "Picking" stays for the grid part.
- **Already wrong today, not caused by this plan.** On a piece with a station inside, both versions give the first stretch wherever the pointer is. The rows hold `w0` and `w1`, so a later task could fix it cheaply, as `stretchAt` does for Profit.
- **Checked and fine:**
  - Callers of `stretchLookup` are only `trackHover.ts` and the test.
  - The return-run mapping and its clamps match `run0StretchOf`.
  - Mirrored runs, loops and busways behave as the plan says.
  - The page's world never takes the made-up return rows in `applyLinePatch`.
  - By reading, the four commands match the allowlist. `agent_cargo.py check` is not needed, as no Rust changes.
  - No setting, priced edit or scene fixture is involved.

**Goals**

- The task's head tag names no `GOALS.md` goal.
- The task's own goal, "A hover's work depends on what is under the pointer, whatever the network's size", is still untrue after this plan. Line view zoomed far out still tests about 12,600 segments per move, held by nobody. `linesOn` also still filters every line in the save, which is small.

goals: none further away

**Fixes to make**
1. Drop step 2 and `hasLineOnEdge` with its test. Delete the dead branch at `trackHover.ts:264` and the unused string `trackHover.lineRuns`, and take `!w` out of the plan.
2. In `edgeRiders`, use -1 unless `w.lineStats[l.id]?.status === "running"`. Correct the false claim. Include a planned or deactivated line in the game run, hovered before the next trip result.
3. Change the game run's pass rule: the number is the same wherever master shows one, and any row that appears only after the change is listed with its cause.
4. Add the game run's command, how reads are counted, and the WASM build. Record both tests' results on the base tree first.
5. Cite "Hover tags on the network" for the `stretchOnEdge` test.
6. Keep T-8398 open for the Line view part, or have the orchestrator file it as its own task.

CHECK: PASS WITH FIXES
