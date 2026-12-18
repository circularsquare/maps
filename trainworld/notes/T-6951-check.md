VERDICT: simplest
A single non-view stand-in flag in [zonePlace.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/zonePlace.ts#L79-L92) plus a private `landed` counter and `onBoundaries` callback for [zoneFocus.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/zoneFocus.ts#L70-L72) covers every network place by construction (including edge midpoints and 200 m bus-route segments in [regionMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/regionMoney.ts#L76) and [regionRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/regionRules.ts#L141)), without importing world state or adding spatial queries to the worker-shared `zonePlace.ts`.

2. edit time ok
Edits keep their existing `placeAt`/`stationZone` path; boundary batches over empty ground no longer trigger `zonesLoaded` / `onZonesIn` listeners (`money`, `regionMoney`, `achievements`, `listScope`, `transitModes`, `Cities`, `DiagramButton`, `diagram/view`, `demandClient`).

3. derived state: none
`landed` is a monotonic batch counter alongside `arrivals`, and the stand-in flag is cleared whenever `arrivals` bumps in `bumpLoaded`.

4. visible: as asked
No UI, string, or rule changes; view focus and nearby bubbles still update on every batch via `onBoundaries`.

4b. limits: ok
The timing stop rule compares before and after in the same run (`asianita-day633.save` `far-z9`, no `money`/`achievements`/`submitNetwork` LoAF entries and worst frame below before); no fixed speed/memory threshold is used and no rule or limit is removed.

5. gaps: `placeAt` cache-hit path on a view stand-in
- Every reader of `zonesLoaded`, `zonesIn`, `onZonesIn`, `flushZonesIn`, `placeAt`, `zoneAt`, and `zoneUnsettled` matches the plan's table (checked via `git grep`; `demandClientCores.ts:469-470` immediately calls `stationFareCity` -> `stationCity` -> `stationZone` -> `placeAt`).
- **Fix needed in `placeAt` ([zonePlace.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/zonePlace.ts#L81-L82)):** if the view calls `placeAt(lon, lat, true)` first and caches a stand-in (`hit.at === landed`, flag left `false`), and a network caller (`view = false`) hits that same `placed` entry before the next batch lands, the early cache return would skip setting the stand-in flag and `arrivals` would never bump when the boundary arrives. On a cache hit, set the stand-in flag whenever `!view && hit.at >= 0`.
- **Note for `flushZonesIn` ([zonePlace.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/zonePlace.ts#L49-L51)):** bump both `landed` and `arrivals` as planned, and do not clear the stand-in flag there (since `flushZonesIn` does not notify `onZonesIn`/`zonesLoaded`).

6. goal P1 still untrue: this removes a pan hitch from zone arrivals rather than scaling edit waits with what an edit touches; held by other `{goal:P1}` / `{L:edit-speed}` tasks (e.g. T-6949, T-6950, T-6952, T-6953).
goals: none further away

CHECK: PASS WITH FIXES
