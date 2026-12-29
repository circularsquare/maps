VERDICT: simplest

1. Part 1 stores the naming preferences in `DisplaySettings`, passes kind and preferences into one owner ([stationNames.ts]), and checks nearby stations' positions against the nearest real station at placement with no saved link or repair step. No old system is kept beside it.
   rule: A new station takes the first available name starting from the source you picked for its kind (train/metro or tram), falling back through the remaining sources in order, and may share a real station's name with another station within 500 m that is nearest to that same real station; exceptions: ferry ports keep today's order without real stations until part 2 (keep, no bus/port row yet); bus/BRT stations keep today's order at 150 m until part 2 (keep, bus row waits for T-8250); cable cars, monorail, rubber-tyred metro and maglev follow train and metro (keep, track stations); dropping the 150 m / same-line guard from [T-8227.md] lets two stations up to 500 m apart on the same line take the same name if both are within 300 m of and nearest to one real station (drop — keep a guard or confirm with Anita).

2. edit time ok.
   Name lookup already runs asynchronously after paint (`nameLater`, [stationTool.ts]), and speculative lookup stays behind the 350 ms timer, `whenIdle`, and `areTilesLoaded()` ([stationTool.ts]). `nearby` uses a 0.01° grid ([realStations.ts], [realStations.ts]), so 300 m still touches at most 4 cells; checking existing stations within 500 m is one O(N) pass after paint, same as `takenNames()` ([stationTool.ts]).

3. derived state: none.
   Preferences are stored inputs in [ui.ts]; real-station reuse is computed at placement from positions. The existing speculative lookup cache `tk.named` already invalidates via `nameKey` ([stationTool.ts]), which step 5 extends with kind and current preferences.

4. visible: Tram stops starting on Cross street instead of Real station (changing automatic names for players who never open Settings), cable cars/monorail/rubber-tyred/maglev following Train and metro, and allowing two stations up to 500 m apart on the same line to share a real station's name were proposed rather than asked by Anita ([asks-log.jsonl]).
   What a player who never opens Settings notices in Part 1: (a) tram stops placed on/near a real station now take the cross street instead of the real station name; (b) train/metro (and other rail-family) stations take a real station's name from up to 300 m away instead of 150 m (approved in `a-2026-12-29-34`); (c) a second station within 500 m of an existing station at the same real station now reuses that real station's name instead of falling back to a street/neighborhood (approved in `a-2026-12-29-34`, though without the same-line/150 m guard this can also name two consecutive stops on one line identically).

5. limits: ok.
   No fixed speed or memory stop rule, no track rule row or refusal/penalty change, and no new setting starting off.

6. gaps: several readers and Part 1 scoping items need fixing before launch:
   - **Unlisted caller of `suggestNames` and the two duplicate checks**: [StationInspector.tsx] calls `nextSuggestion` ([stationNames.ts]), which calls `suggestNames` with `others: () => Set<string>` (names only, no positions, no kind) and `real = true`. Removing the unconditional duplicate checks in [realStations.ts] and [stationNames.ts] will either break `nextSuggestion` at typecheck or silently alter its duplicate/reach behavior unless `nextSuggestion` (and/or `StationInspector.tsx`, not in Part 1's production files) is updated or kept compatible until Landing 2.
   - **Other readers of names/settings**:
     - [SettingsSearch.tsx] aliases `settingsTab.lineShapes` to `settingsSearch.aliasShapes` ("bullets, icons, badges, symbols"); renaming `settingsTab.lineShapes` to "Defaults" makes those aliases match the whole Defaults section unless moved to `settingsTab.bulletShapes` (add `SettingsSearch.tsx` to Part 1's files).
     - `namesOut` in [stationTool.ts] stores only `{ at, ticket }`, not `(lng, lat)`, so two rapid clicks before the first lands in `clickWorld()` have no position for the 500 m same-real-station check unless `namesOut` also stores coordinates.
     - [realStations.ts] (`window.twRealStations`) uses `NAME_M` as default radius; keep `NAME_M = 150`.
     - [BusInspector.tsx] imports `endsInStation` and `placeName` from `stationNames.ts` (keep both exported until part 2); [tools.ts] imports `warmStreetNames` and `loadRealStationsAt`; [ferryDraw.ts] and [stationPort.ts] call `newStationName(..., false)`.
   - **Missing kinds & Part 1 docs**: [ui.ts] has `monorail`, `rubberTyred`, and `maglev` alongside `rail`, `tram`, `cable`, `bus`, `port`; state explicitly that they follow Train and metro (300 m) and that BRT `bus` stations stay on today's order (150 m) until part 2. Add [ui-panels.md], [track-and-service.md], and [ui-inspectors.md] / [ui-inspectors.md] to Part 1's production files so docs stay current ([CLAUDE.md]).
   - **Part 1 "Done when" still mixed with Part 2**: [T-8227-plan.md] lists Rust `loop_tests.rs`, Hong Kong bus ends/crossings, and save checks (`held-saves.mjs`, `load-invariants.mjs`), which belong to Part 2. Give Part 1 its own app-only "Done when" (typecheck, `gates.mjs`, `i18n.mjs`, 1 app-logic game run + Settings screenshot per [CLAUDE.md]). All those commands are allowed by [worker_allowlist.py], and changelog area `other` is valid ([changelog.py]).

## Goals

Neither `T-8227` nor `T-8250` carries a goal tag in [TASKS.md].
goals: none further away (Part 1 changes no track rules, line drawing, save format, demand, or load/perf path in [GOALS.md]).

CHECK: PASS WITH FIXES
