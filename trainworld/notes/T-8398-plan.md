# T-8398: Hovering a new piece no longer walks the whole network

**Call made mid-build, 12-30 00:03 (orchestrator, answering t8398's question 1):** Neither: no faked statuses or strokes in the page. (1) The rule itself is a unit test on edgeRiders: a line with loads kept and status planned, inactive or running gives -1, -1 and its riders. That covers the inactive city, which a reload empties anyway: say so in the note. (2) In the game use what a player can do in one session: take a running line on player-big out of service with an ordinary edit (all its trains off, or a piece under it deleted), and hover the piece before the next trips are in, once with the change, compared with master's code by reading. If no ordinary edit keeps old loads beside a status other than running, then the case can't happen in play: write that down with the line that shows it, and keep the check in edgeRiders, it costs nothing. No cores in 10 minutes: as the brief says. Question: "City deactivation only takes effect on save and reload (game/pickCities.ts), losing prior trip figures. For the stale riders test I propose using the actual planned and inactive lineStatus outputs on two player-big lines with retained loads, temporarily fading their strokes as the renderer would for the baseline, in the same play.mjs page. Alternative is separate modified save reload with no stale figures. Which should I use? Also if no cores for 10 minutes I will follow the brief."

**Call made mid-build, 12-30 00:09 (orchestrator, to t8398):** The test setup is yours to fix: look at how other tests in app/src that reach the toolbar or the sounds stand in for the window's addEventListener and for sound files (grep vi.mock and stubGlobal beside sounds), and do the same; if pointerWork.test.ts now pulls in the sounds only through a new import, break that import rather than stand in for more. Changing the setup is no loosened test: you may repeat that run until the setup stands, each expectation stays. Then in this order: pointerWork.test.ts and crossoverPick.test.ts, the typecheck, the player-big comparison once cores are free (claim with --min 2 and wait up to 40 minutes, the computer is full tonight), counted reads, gates, report. If the cores don't come, put the exact game command under Left and a look agent runs it.

After T-8337 (line numbers from `.tw-trees/t8337`). Scope: riders on a hovered track piece only; `topSeg` is out of scope. No index over line strokes — read each line's stretch directly from its stored `runRows`.

## Why `runRows` matches today's riders and what it costs
- **Same stretch:** `n.lines.stretch` is built by `run0StretchOf` (`workers/railPolylines.ts:267-275`, `map/networkLines.ts:845-852`): run 0 first, clamping `stretch` to `stops.length - 2` (for turnbacks past a terminus), and run 1 mapped through `backStretches` (`game/lineRuns.ts:97-101`) / `run0Stretch` (`game/lineRuns.ts:92-95`). `line_run_rows` (`sim/src/track/wasm/runrows.rs:175-199`) emits the same live runs into `st.runRows.own` (run 0) and `st.runRows.back` (run 1, empty when mirrored or one-way), 7 numbers per row (`ROW = 7`, `map/runRows.ts:9`, piece at `i`, stretch at `i + 5`).
- **Return paths & loops:** Mirrored returns use `own`'s pieces so `own` matches first. Non-mirror return-only pieces match `back` and map `Math.min(s, Math.max(0, (st.backRun?.length ?? stops.length) - 2))` via `run0Stretch(stops, st.backRun, 1, j)` — identical to `backStretches` (`-1` outside shared spans). One-way loops have empty `back`; two-way loops use `run0Stop` (`game/lineRuns.ts:34-35`), which handles `stops[0] === stops[last]`.
- **Faded, alt, terminal & buses:** Non-running lines and unrun blueprint/faded extensions have no `runRows` (`runrows.rs:178`), returning `-1` (`dailyRiders` -> `null`), matching `LINE_FADED` (`networkLines.ts:850`). Pieces only on `LINE_ALT`/`LINE_TERMINAL` spurs are absent from `e.lines` (`workers/clockSnapshot.ts:113-116`), so `linesOn` never passes them. Street buses hover via `busRows` (`trackHover.ts:212-226`), never `edgeRiders`; on busways (`clockSnapshot.ts:115`), buses have empty `line_path` (no `n.lines` strokes) and no `runRows` (`runrows.rs:177`), so both give `-1` -> `null`.
- **Cost on a 500-line save:** `linesOn` (`trackHover.ts:338-341`) filters 500 `save.lines` by `e.lines.includes`. `edgeRiders` then scans `runRows` only for the `on` lines on that piece (~1-10 lines × ~20-100 rows = ~20-1,000 compares; a 20-line hub is ~2,000 reads, <0.05 ms), vs ~331,000 `n.lines.edge` reads today, with 0 B extra memory and 0 rebuild work on edits.

## Steps
1. `trainworld/app/src/map/runRows.ts:1, 184-186` — Import `run0Stretch` from `../game/lineRuns` and export `stretchOnEdge(stops: readonly string[], rr: RunRows | undefined, backRun: readonly string[] | undefined, edge: number): number`: return `-1` if `!rr || stops.length < 2`; scan `rr.own` (`i += ROW`) for `rr.own[i] === edge` returning `Math.min(rr.own[i + 5], stops.length - 2)`; else scan `rr.back` returning `run0Stretch(stops, backRun, 1, Math.min(rr.back[i + 5], Math.max(0, (backRun?.length ?? stops.length) - 2)))`; else `-1`.
2. `trainworld/app/src/map/pick.ts:40-57` — Replace `stretchLookup` with `export function hasLineOnEdge(lines: NetworkBuffers["lines"], edge: number): boolean` scanning `lines.edge[0..lines.count-1]` and returning `true` on the first match (no cache, no old-buffer retention).
3. `trainworld/app/src/map/trackHover.ts:38, 262-264, 428-445` — Replace `stretchLookup` import with `hasLineOnEdge` from `./pick` and `stretchOnEdge` from `./runRows`; delete `const stretchesOnEdge = stretchLookup()`. Update `edgeRiders(w, edge, on)` to call `stretchOnEdge(l.stops, w.lineStats[l.id]?.runRows, w.lineStats[l.id]?.backRun, edge)` (drop `n` param and `!n.lines.stretch` check). At `:262` pass `w!`; at `:264` check `!w && hasLineOnEdge(n.lines, hit.edge)`.

## Tests
- **Master baseline:** `src/map/pointerWork.test.ts` does not exist on `master` (added in `.tw-trees/t8337`; passed there). `src/map/crossoverPick.test.ts` exists on `master` (unrun in this read-only plan; run both on the base tree before editing to record baseline).
- `trainworld/app/src/map/pointerWork.test.ts:11, 14, 58-72` (cites `docs/ui-map.md "Picking"`): replace `stretchLookup` tests with `stretchOnEdge` (own first-match, turnback clamp, mirror, non-mirror `back` + `backRun`, one-way/two-way loops, missing `runRows`/bus -> `-1`) and `hasLineOnEdge` (stops at first match with `0` extra reads).
- **Game run on `player-big`:** Run one headless browser pass on `player-big.save` (`checks/player-saves.json`) in Speed, Profit and Level views, hovering 20 distinct track spots (multi-line hubs, return-only/asymmetric pieces, loops, and a busway if present) before and after; assert identical rider numbers at all 20 spots and `0` `n.lines.edge` reads per hovered piece with `w` present.

## Done
- Hovering any new track piece with `w` present reads `0` `n.lines.edge` segments; rider numbers match at all 20 `player-big` spots before vs after.
- Exact worker commands (all green; no Rust edits so `agent_cargo.py check` is a fast sanity check):
  - `npm run check --prefix trainworld/app`
  - `npm run test:ts --prefix trainworld/app src/map/pointerWork.test.ts`
  - `npm run test:ts --prefix trainworld/app src/map/crossoverPick.test.ts`
  - `python trainworld/tools/agent_cargo.py check`

## After the check (this wins over the steps)
notes/T-8398-check.md has file and line for each point; T-8398-check-1.md is about the first version.
1. Step 2 and `hasLineOnEdge` with its test are out. The dead branch at `trackHover.ts:264` and the unused string `trackHover.lineRuns` go; `!w` leaves the plan.
2. In `edgeRiders` a line counts only while `w.lineStats[l.id]?.status === "running"`, else -1. A planned line or one in a deactivated city does have run rows, so without this its old riders would show until the next trips.
3. The game run on player-big passes if the number is the same at every spot where master shows one. A row that appears only afterwards is listed with its cause (a crossover folded into a pair, a faded first stroke). One spot has a planned line and one a line in a deactivated city, both hovered before new trips are in.
4. First of all: WASM of the tree (`agent_cargo.py wasm`), then `pointerWork.test.ts` and `crossoverPick.test.ts` on the base, results in the report. The game run goes through `play.mjs`; reads of `n.lines.edge` are counted by wrapping that array in the page.
5. The test of `stretchOnEdge` cites "Hover tags on the network" in docs/ui-map.md.
6. The Line view part (12,600 segments a move at zoom 5.8) stays open in this task: land with `--left`.
7. After T-8337 is on master, whose code this changes.

## Production files
- `trainworld/app/src/map/pick.ts`
- `trainworld/app/src/map/runRows.ts`
- `trainworld/app/src/map/trackHover.ts`
- `trainworld/app/src/map/pointerWork.test.ts`
