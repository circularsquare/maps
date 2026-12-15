VERDICT: simplest
The I-8 model (one `lineKept` predicate in [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1004-L1123), one `runTables` record keyed by input identity in [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L629-L661), and `BY_REFERENCE` in [clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L225)) avoids any second-source-of-truth "changed" flag. Note that `LineEntry.backAt` ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L603)) already stores `backAt` in `cache.lines`, so a separate `cache.backAt` map is redundant (`cache.plans` is still needed because `cache.slots.lines` is mutated before the last yield).

2. edit time ok
Removes per-line `planOf`/`backOffset` work and per-sample layout/copy/byte-compare on unchanged runs, replacing them with O(1) identity checks; no new scan inside a loop over stops, pairs or lines, and no cache skipped. On saves with split single-track stations (`splitEdge.size > 0`), `sampleSide` is still copied and `sameBytes`-compared, which is no worse than master.

3. derived state: `cache.plans` (and `cache.backAt` if kept) in `NetCache` ([network.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/network.ts#L81-L103)), and `runTables` in [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L629-L661); both are checked by input identity on every build and verified against a whole build under `?patch=check`.

4. visible: as asked
No map, figure, UI, or text change; only a slightly faster finished look on big saves.

4b. limits: ok
Stop rules compare the tree against master in the same bench pair with no fixed speed or memory threshold, and no penalty, rule, or test limit is removed.

5. gaps: three fixes needed in the plan before build:
- **Stop rules ([T-6563-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6563-plan.md#L139-L140))**:
  1. `n.lines.plans` is a new lap, so master has no `n.lines.plans` median (on master `planOf` is inside `n.lines.slots`); compare tree's `n.lines.plans + n.lines.slots` against master's `n.lines.slots`.
  2. `backAt` runs inside `n.lines.arrays` ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1004-L1011)), not `n.lines.bandRows` (`bandIn` already skips kept lines at [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1020)); compare `n.lines.arrays` instead of `n.lines.bandRows`.
  3. On the **stop click**, the edited line's samples change, so `runTables` misses (as noted at line 48); require `sSamples` and `pSame` below master's on the **track piece**, not the stop click.
- **`buildState(rowsOnly = true)` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L629-L661), called by `sendRows` at [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L827))**: guard `runTables` read/write with `if (!rowsOnly)` (returning `NO_PHASES` when `rowsOnly`), otherwise `sendRows` will overwrite `runTables` with empty arrays and force a cache miss on the next full state.
- **`sampleSide` copy ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1284-L1288), [network.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/network.ts#L407))**: return the copied `sampleSide` on `LinesBuildResult` rather than mutating `s.render.sampleSide` in place, since `clockMain.ts:935` passes the same `r` object to `?patch=check`'s scratch `networkFromState`.
- Readers, done command, callers/tests, fixture, and pricing all check out: grep confirms nothing on the page reads `state.render.samples` or `state.render.lineTable` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L900) and [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L432) read `phases` and `meta` only), and no pricing step is added.

6. goal P1 still untrue: edit wait still grows with save size in the page lists, hover/apply, broken-line retries, planned cuts, and Construct/New/Delete line; held by T-6673, T-6562, T-6657, T-6564, T-6565, T-6566, T-6567.
goals: none further away

CHECK: PASS WITH FIXES
