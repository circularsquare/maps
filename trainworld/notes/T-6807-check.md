VERDICT: simplest
Comparing once in `putRails` (`trainworld/app/src/workers/clockMain.ts:434-436`) with `sameRails` (`trainworld/app/src/workers/railPolylines.ts:34`) upholds the invariant `ClockRender.edgeRails` already documents (`trainworld/app/src/workers/protocolState.ts:504-506`: "the same object while the piece's rails are"), matching `lineLists` right below it (`trainworld/app/src/workers/clockMain.ts:468-478`) instead of duplicating value checks across the four downstream identity readers (`edgeDiff`, `buildEdges`, `lineBands`, `ribbonSlots`).

2. edit time ok
Removes redundant edge/line/band/slot rebuilds on unchanged `railReach` neighbours; `sameRails` runs only on the pieces `railLists` already fetches and converts via `worldOf` (`trainworld/app/src/workers/clockMain.ts:434-466`), with no whole-world scan in a loop and no skipped cache.

3. derived state: none
`railMerc` (`trainworld/app/src/workers/clockMain.ts:74`) is already the single worker cache for piece rails; no new state or cache is added.

4. visible: as asked
Only speeds up end-stop drops (and other track-touching edits near busy stations); rendered output is unchanged.

4b. limits: ok
Both stop rules compare within the same run/session (Step 1: end drop vs middle drop `w.edges`/`n.edges*` in one DEV run; closing bench: end drop vs live `v0474-bench` and `buffers` vs the tree's own middle drop); no fixed ms/MB threshold and no penalty, rule, or test limit removed.

5. gaps: none
`git grep` confirms all `railMerc` (`trainworld/app/src/workers/clockMain.ts:74,131,435,442,459,465`) and `edgeRails` (`trainworld/app/src/map/network.ts:224,289`, `trainworld/app/src/map/networkEdges.ts:552`, `trainworld/app/src/map/networkStations.ts:384`, `trainworld/app/src/map/trackWorld.test.ts:23`, `trainworld/app/src/workers/clockMain.ts:465`, `trainworld/app/src/workers/protocolState.ts:506`) sites match the plan's table. Removing `railMerc.clear()` in `forget(true)` is safe because `railStale = null` (`clockMain.ts:132`) forces the whole-read delete-missing path before any read, and comparing post-`worldOf` values handles frame changes on load. `clockPost.ts:503` confirms `timing` is sent under `import.meta.env.DEV`, `edit_bench.mjs:300,845,1261` confirms `--only order --steps --no-ledger` and `stateTiming`, and `clockMain.ts:996` confirms `?patch=check` compares patched vs full network. No new off-by-default mode, no pricing path touched, real NYC save fixture.

6. goal P2 still untrue: only removes the worker rails-identity cascade on NYC end-stop drop (the shared ~80 ms `apply` gap on drops, other slower edits, loading, and other saves remain); held by T-6804, T-6805, T-6806, and T-6807 (if the shared gap keeps end drop over 20% of live).
goals: none further away

CHECK: PASS
