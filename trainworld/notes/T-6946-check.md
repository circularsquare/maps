VERDICT: simplest
Setting the worker's draw anchor from `TrackApi.save_stations` in [clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L328-L341) before `openNetwork` posts the first network once at the save's busiest degree, avoiding a full-network redraw on the first deep zoom without rewriting every shader to hi/lo world coordinates.

2. edit time ok
Nothing is added to edits, trials, or previews. Only one linear pass over `save_stations` runs once per save load, right beside `stationsAhead` ([clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L328-L332)).

3. derived state: none
The anchor remains stored in one place per thread ([geo.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/geo.ts#L85-L92)), and `wantedAnchor` already exists on `ClockClient` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L396-L397)).

4. visible: as asked
No UI or rule change; only the first-zoom re-anchor stall on non-New York saves disappears.

4b. limits: ok
The timing stop rule compares master vs tree in the same `bench_hold.ps1 -Cores 4` run with no fixed ms/MB cap ([T-6946-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6946-plan.md#L99-L106)); no penalty, rule, or test limit is removed.

5. gaps: one race bug in `atAnchor`, one omitted reader, and one small deduplication
- **`atAnchor` version-tie race (fix required):** In [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L957-L967), the plan says `wantedAnchor` updates only when a state's anchor is *newer* than `wantedAnchor`. If `followView` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L402-L410)) requested version `v` at place X while `openSave` picked version `v` at place Z, the worker drops `(X, v)` (`msg.version > anchor().version` at [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1150)) and posts `(Z, v)`. `anchorOf` replaces `(X, v)` with `(Z, v)`, but `a.version > this.wantedAnchor.version` is false (`v === v`), leaving `wantedAnchor` stuck at `(X, v)` even though the network is drawn at `(Z, v)`. Update `wantedAnchor` when `a.version >= this.wantedAnchor.version` (or `a.version > this.wantedAnchor.version || (a.version === this.wantedAnchor.version && a !== this.wantedAnchor)`).
- **Omitted reader (minor, harmless):** `anchorVersion` is also read by [reversalMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/reversalMarks.ts#L102), and `onAnchor` is wired at [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L474); both handle an initial anchor move cleanly.
- **One copy of grid snapping (minor):** Extract or reuse the grid-snap + `[-180, 180]` / `[-80, 80]` clamp from `anchorWanted` ([geo.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/geo.ts#L106-L107)) so `openSave` bins stations onto the exact same grid points and guards non-finite coords.
- Done command, fixtures (real saves in `d6976/saves/`), and standing checks ([t2261-graph-anchor.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t2261-graph-anchor.mjs#L44-L48), [t4170-one-path.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4170-one-path.mjs#L248-L253)) are all compatible; no off-by-default setting or edit pricing step is added.

6. goal P1 still untrue: this removes the first-zoom whole-network re-anchor stall on non-New York saves, not edit waits or remaining panning/per-frame costs; held by T-6946 (remaining causes), T-6953, T-6959, T-6963, T-6972, T-6999 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L277-L307)).
goals: none further away

CHECK: PASS WITH FIXES
