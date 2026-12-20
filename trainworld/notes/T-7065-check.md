VERDICT: simplest
Storing `localAt` once on `DemandClientPublish` and timing `refreshSoon` from `Math.max(this.editAt, this.localAt)` keeps `editAt` single-purpose for `demandAside.ts:127` (`asideSoon`), preserves T-1736's eventual whole refresh for refined zones, and avoids repairing or syncing state (`demandClientPublish.ts:84,117-121,446-454,481-485`).

2. edit time ok
One `performance.now()` write in `solveDone` / `noteCachedLocal` and one `Math.max` in `refreshSoon`; prevents a whole-save refresh from starting immediately after a level change and blocking subsequent edits (`demandClientPublish.ts:446-454,481-485`).

3. derived state: none
`localAt` is a primary stored timestamp read only by `refreshSoon`, with `Math.max(this.editAt, this.localAt)` computed on demand (`demandClientPublish.ts:484`).

4. visible: as asked
A level change after load no longer starts an immediate whole-save refresh; the refresh waits 2 minutes of quiet like an edit's, with no new UI or player strings.

4b. limits: ok
The stop rule compares master and tree in the same run (`REFRESH_IDLE_MS` is the functional timer constant under test, not a fixed perf/memory limit); no rule, penalty, or test limit is removed, and 0 track rule rows are added or rewritten.

5. gaps: none
All readers of `localEdits`, `editAt`, `refreshSoon`, `noteCachedLocal`, `REFRESH_IDLE_MS`, and `Solve.local` match a repo-wide search (minor: `editAt` is defined on `demandClientPublish.ts:84`, comment on `:83`). The done command matches the "App logic" budget row (`trainworld/CLAUDE.md:183`), and both the NA save (`artifacts/trainworld/scratch/orchestrator/na-1219/north-america-day-861.save`) and driver folder (`artifacts/trainworld/scratch/cityload/`) exist.

6. goal P3 still untrue: panning to a city that already got a rough estimate from `fillNewZones` still skips the quick path and waits on the whole save; held by T-7080 (`trainworld/TASKS.md:163-166`).
goals: none further away

CHECK: PASS
