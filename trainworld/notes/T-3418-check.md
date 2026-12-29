1. Model simplicity and rule:

VERDICT: simplest

- One pin in world coordinates, one minimum real travel time per origin station via existing `DestSearch::run_for(dst, false)` + `walk_column` + `start_walk_min` (at most 8 searches: `K=6` + `BUS_SLOTS=2`), one visible raster picture, nothing saved, no old-save fallback, no work while closed ([T-3418-plan.md], [kernel.rs], [search.rs]).
- rule: Click a spot to see how long it takes to get there from anywhere on the map using midday service and walking; exceptions: none. Without the direction in the name, a one-way line can mislead the player.

2. edit time risk: unfinished plan on visible-area work.
- Routing work per fresh answer is bounded (at most 8 destination searches, 1 free-flow graph build, 23,420 bytes for 5,855 stations on `player-big.save`, nothing while closed).
- Visible-area work (`V` visible subzones and `C` visible cells) is explicitly left uncounted for the worker to measure later ([T-3418-plan.md], [T-3418-plan.md]): *"I could not establish V or C from the packed network. Count both..."*. On `player-big.save` (103 cities, up to ~80k cells per city per [commutersProtocol.ts]), zooming out over many cities can scan millions of res-9 cells on pan/zoom. The plan neither bounds `V`/`C` on `player-big.save`, nor picks a coarsened path that cannot grow, nor makes counting `V`/`C` step 1 with a stated fallback if the count is worse.

3. derived state: the open view's cached station-time array (<= 23.4 KB on `player-big.save`) and visible raster/hover grid, refreshed on pin move or network change and released on close.
- Recomputing station times on every pan/zoom is unnecessary; caching one `f32` per station has no edit-repair logic (replaced whole on network change, dropped on close). Reuses `DestSearch::run_for`, `walk_column`, `Subzones` walk entries, `nearest_cell`, `terrainTint.ts` raster placement, and `demandHover.ts` `addFinder`.

4. visible: as asked.
- Matches Anita's 12-29 call (*"we can do to the spot, doesn't matter that much to me. just have one of them ig."*) and the approved "Travel time to here" design in [travel-time-map-design.md].

5. limits: ok.
- No fixed speed or memory stop rules ("No timing"), no removed penalties/rules/test limits, no track rules touched.

6. gaps: split-solve worker ownership, bare-city pins, edit-trigger timing, and two omitted wiring files.
- **Split-solve worker ownership breaks single-worker query**: On desktop, `this.holding = new Holding(n)` is active ([demandClient.ts]). Under a split solve ([demandQueries.ts]), each city's `DemandApi` (and its `Subzones` access data) is held only by its assigned worker (`plan.cities.find(c => c.id === city)?.by`), not by every worker in the cluster. One query to one worker ([T-3418-plan.md]) cannot read other visible cities' `Subzones` to colour a multi-city view. The plan must specify the split (e.g. pin's holder computes the station-time array; each visible loaded city's holder—including the aux worker for bare cities—projects those times onto its own cells) and what happens when the pin is clicked in a **bare city** (only in the aux worker) or dead space.
- **Edit-while-open trigger timing is ambiguous**: [T-3418-plan.md] cites [demand.ts] (`networkWorld`, `finalWorld`, `demandStep`), but does not state whether the query fires immediately when `networkWorld` advances (running on the worker during the solve, unlike normal queries in [demandQueries.ts]) or waits for `finalWorld`.
- **Omitted production files**: [T-3418-plan.md] omits [demandClient.ts] (to wire the new query method out of `demandQueries.ts`) and `trainworld/app/src/map/icons.tsx` (no clock icon exists yet).
- **Verified ok**: all cited master files/lines exist; all commands (`agent_cargo.py test|wasm`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs`, `ts-test.mjs`, `play.mjs`, `changelog.py add`) are allowed by [worker_allowlist.py]; budget matches [CLAUDE.md]; mode-on TS suite run, master baseline, 2-run stop rule, and docs heading ([ui-demand-views.md]) are present.

## Goals

- No goal tag on `T-3418` in [TASKS.md].
- goals: none further away ([GOALS.md]).

CHECK: FAIL

After the check: its gaps are settled in the plan's "Calls of 12-29".
