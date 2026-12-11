VERDICT: simplest
- Normal return runs already carry `key >= BACK_KEY` in [bandRuns.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandRuns.ts#L11-L36), so no extra state is needed for the common case; only chained runs (balloon/loop terminals, [bandRuns.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandRuns.ts#L39-L47)) need a retrace range so the return stem turns without flipping the far half of the loop.
- One helper on `BandRun` fed to `compare`, `dirOn`, `ribbonAt`, and `record` in [lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L596-L603) is minimal and touches only the two map modules plus [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L256-L287).

2. edit time ok
- Outbound-way lookup is O(1) (`key >= BACK_KEY` or a range check); the retrace range is computed once per chained `BandLine` in [bandRuns.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandRuns.ts#L39-L52) (cached in `chained` WeakMap).
- No whole-world scan, no skipped cache, and `t4153-net` incremental order/ribbon memos stay intact.

3. derived state: chained run's retrace range in [bandRuns.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandRuns.ts#L39-L52)
- Derived from `l.path`, `l.back`, and `ends` when `expandRuns` builds a chained `BandRun`, cached in `chained`. It must be compared alongside `key`/`path`/`tracks` in `sameBandRun` ([lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L114)), `sameOrderLines` ([lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L466)), and the `from` mapping ([lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L671)), and reflected in `record` ([lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L841-L872)).

4. visible: as asked
- Side-by-side lines keep one order along a shared stretch (including return-only edges and separate-track out/back pairs) at every zoom, still crossing only where their routes part or meet.

4b. limits: ok
- No fixed speed or memory thresholds in any stop rule, and no penalties, rules, or test limits are removed.

5. gaps: three concrete gaps in [lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts) and [bandRuns.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandRuns.ts)
- **Missed reader (`walkNow` call sites):** [lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L690-L692) and [lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L719-L721) hardcode `fx = true` for `n1` (`walk1`), `fx = false` for `n2` (`walk2`), and `fy = (was.paths[j][kj] & 1) === (was.paths[i][ki] & 1)`. That assumes `compare` always walks the lead (`v[i]`) forwards in its path first; once `toB` uses the outbound way, a return-leg lead walks backwards first (`fx = false`, `fy` inverted). Both sites must compute `fx` from the lead's outbound way at `ki` (and `fy = ((was.paths[j][kj] & 1) === (was.paths[i][ki] & 1)) === fx`), or `walkNow` checks the wrong side of `ki`/`kj` on path edits and keeps stale pair signs.
- **Chained run order when `bp > pb` (`first === false`):** [bandRuns.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/bandRuns.ts#L42) puts `back` before `l.path` when `bp > pb`. The plan's retrace rule ("from the first entry of its return part that leaves a node its outbound part passed before the join") assumes `first === true` (stem is a suffix of `back`); when `first === false`, the retraced stem is a **prefix** of `back` before the loop's near half, so taking a suffix would turn the loop entries too. Handle both `first === true` (suffix of `back`) and `first === false` (prefix of `back`).
- **Minor line omission in `record`:** The plan lists `:843, 864, 869` but omits [lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L847) (`f.dirs![i]` comparison for `v.length > 30`), which must also use the outbound-way bit.
- Done commands, fixtures, `t1799-bands.mjs`, and `ribbonSlots.ts` check out; no deletes and no edit pricing touched.

CHECK: PASS WITH FIXES
