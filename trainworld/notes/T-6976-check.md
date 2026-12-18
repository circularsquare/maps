VERDICT: simplest
Moving `flatMask` into [demFlat.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demFlat.worker.ts) and computing the 5x5 cell window via two running-sum passes per tile avoids both a 258 GB world tile rebuild (option 1) and per-block derived flatness state with border-ring repairs on block arrival/drop. Re-exporting `ClassGrid`, `classAt`, and `mercLat` from [terrainBlocks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/terrainBlocks.ts) through [terrain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/terrain.ts) keeps existing readers untouched and adds zero new files.

2. edit time ok
`flattenDem` is only called from the `twdem://` basemap tile protocol ([basemap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/basemap.ts#L310-L318)), never on edits, trials, previews, stops, or lines, and does no whole-world scan.

3. derived state: none
The flat mask is computed on demand per tile from the immutable `ClassGrid` blocks, just as in master ([demFlat.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/demFlat.ts#L81-L127)), with nothing cached or synchronized across block arrivals/drops.

4. visible: as asked
The hillshade smoothing is pixel-for-pixel identical (verified byte-equal by the stop rule) and removes the panning/zooming stutter on new ground, matching Anita's calls in [T-6976.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6976.md#L3-L16).

4b. limits: ok
The probe stop rule compares master against the tree in the same run on the same machine and core pin ([T-6976-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6976-plan.md#L128-L132)), with no fixed speed or memory threshold and no penalty, rule, or test limit removed.

5. gaps: two minor implementation details for the builder (readers table matches `git grep` on all moved/deleted symbols; done command, `t2901-terrain-world.mjs`, and `d6976` probe fixtures are present; no new off-by-default setting and no edit pricing path touched):
- [demFlat.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/demFlat.ts#L188-L199): `flatMask` was synchronous, so `signal.aborted` was only checked before it and after the 8-neighbour fetch. After making the `mask` step `await post(...)`, add `if (signal.aborted) return own;` before fetching the 8 neighbours (and count `r.error` on `mask` as `demFlatStats.failed++` rather than `noFlat`).
- [demFlat.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demFlat.worker.ts#L111): top-level `self.onmessage = ...` will throw `ReferenceError: self is not defined` when the `vite-node` stop-rule script imports `flatMask` unless guarded (`if (typeof self !== "undefined")`) or shimmed in the scratch script. Also note `.terrain` files in `data/terrain-world-v2` are gzipped and must be gunzipped before `decodeClassGrid` (as in [t2901-terrain-world.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t2901-terrain-world.mjs#L27)).

6. T-6976 carries no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L302).
goals: none further away
No track, line, demand, or performance goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is degraded; no new refusal or regression is introduced.

CHECK: PASS WITH FIXES
