### Simplicity check
The model is the simplest that works: it reuses `FIRSTS`, `PerLine<NetPart>`, `demandFiguresOf`, `profitFigures`, `metNow`, and `shop.ts` without parallel state or old-save fallbacks, and pure [placeFeats.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/placeFeats.ts) keeps station/complex/region/attraction logic unit-testable. No redo needed; there are four concrete fixes below.

---

### (1) Earned wrongly or missed when it should be earned

- **Fix 1 — `Tourist` can be missed on a cached load when `attractions.json` finishes loading after `settledDemand`**
  - [attractions.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/attractions.ts#L100-L121), [achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L467-L487), [achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L627), [demandClient.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/workers/demandClient.ts#L300).
  - `loaded` in `attractions.ts` is a plain `let`, not a signal.
  - **Player's path:** Open a save with 100+ attractions within 500 m of served stations that hits the demand cache. `settledDemand` publishes before the 1.15 MB `attractions.json` fetch resolves, so `demandFiguresOf` reads `EMPTY_ATTRACTIONS` (`n: 0`), gets `0`, and never re-runs when the fetch finishes; `Tourist` is not earned until a later edit triggers `demandFiguresOf` again.

- **Fix 2 — `Octuple tracks` can be missed on wide-spaced bundles (`e.spacing > 4 m`) and on load before `edgePts` arrives**
  - [trackPick.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/map/trackPick.ts#L72-L73), [trackPick.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/map/trackPick.ts#L100), [ui.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/ui.ts#L722).
  - `usedAcross` caps `beside()` reach at `width * 2 * HALF_GAP_M * kAtY(y)` (`32 m` for 8 tracks), ignoring custom track spacing (`e.spacing`, up to 20 m). It also reads `live.overlay?.renderer.net?.edgePts` non-reactively.
  - **Player's paths:**
    1. Lay an 8-track snapped bundle with track spacing > 4 m (e.g. 8–20 m) and run trains on all 8 tracks: outer slots sit beyond `32 m` from `middle(p)` and are dropped by `beside()`, so `Octuple tracks` is never earned.
    2. Load a save with an 8-track used bundle from cached demand before `renderer.net.edgePts` is populated for the loaded world: `usedAcross` returns `false` (or compares against the previous game's `edgePts`) and never re-runs when `edgePts` arrives.

- **Fix 3 — `Scenic route` reads unbuilt blueprint endpoints from `l.stops[0]` and `l.stops[stops]`**
  - [achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L264-L265), [achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L272).
  - Unlike lines 251 and 327, `start` and `end` do not filter to `s.built`.
  - **Player's path:** Extend a running rail line with a planned (blueprint) station folded back near the other end (still ≥ 20 km apart). `direct` shrinks to the blueprint endpoint while `st.km` stays the running length, letting a planned extension trigger `Scenic route` (or hide a valid one if extended away).

- **Minor edge case (not blocking alone, easy to fix alongside):** [achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L266-L269) checks `(lat_a) * (lat_b) < 0` for `Equator`; if a running line has a node at exact `lat === 0` (south → `0` → north), both edges give `0` and miss `Equator`. Checking whether the line's path visits both `lat > 0` and `lat < 0` handles `lat === 0`.

- **Checked and OK:**
  - **Planned / closed lines:** `runningLines` ([achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L220-L227)) requires `st.status === "running"` and `tph > 0`; `placeFeats` checks `s.built` and `running.get(id)`. Note `Stairs world` counts built stations in a complex regardless of whether a line serves them ([placeFeats.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/placeFeats.ts#L18-L22)), matching the plan and `docs/ui-windows.md`.
  - **Sandbox / modded games:** Sandbox is blocked in [achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L683), [achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L768), and [clock.worker.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/workers/clock.worker.ts#L1049). Modded games are only excluded from leaderboards ([docs/ui-windows.md](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/docs/ui-windows.md#L395-L397)), matching all existing achievements.
  - **First unfinished results / calculating / zero trips:** `finalDay` ([achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L461)) is `null` while `demandUpdating || demandHeld || linesPending.size`, and `settledDemand` only exposes whole finals ([demandClientPublish.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/workers/demandClientPublish.ts#L99)). Zero trips cannot trigger `oneSeat` (`v.railTripsPerDay >= 10e6`), `oneLine` (`trips >= 3e6`), `town` (`cv.split.train >= 20`), or `cableCity` (`cv.tripsPerDay > 0`).
  - **Anita's numbers:** `STATIONS_WORLD = 1000` ([achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L91)) and `ONE_SEAT = 0.2` ([achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L90)) match.

---

### (2) Mode checks read stored mode, never size, speed or stop
- **Pass.** All new mode checks go through `modeOf(st)` ([vehicle.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/vehicle.ts#L23-L24), [trainTypes.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/trainTypes.ts#L11-L15)), which reads `st.bus` / `st.bus.ferry` / `st.type` only:
  - `running` map at [achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L620),
  - `boardingsByMode` at [achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L555-L557) (replaces `st.tram`),
  - `placeFeats` at [placeFeats.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/placeFeats.ts#L28-L29) (`bus | tram | ferry | cable` vs `"train"` for all other rail modes).

---

### (3) Cost on a big save (thousands of stations, ~170 lines)

- **Per demand-triggering edit (track/station/line change that sets `demandUpdating`):**
  - `netPartOf` runs via `PerLine<NetPart>` only on changed lines (`scenic` O(1), `equator` O(path edges)). `finalDay` becomes `null`, so `demandFiguresOf` does not run until the final result lands.
- **Fix 4 — Per non-demand edit (whole-network scans in `demandFiguresOf` while `finalDay` stays non-null):**
  - [achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L234-L241), [achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L467-L487), [achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L622-L628), [trackPick.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/map/trackPick.ts#L27-L37), [trackPick.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/map/trackPick.ts#L71-L105), [stops.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/stops.ts#L155-L173).
  - **Player's path:** On a big save with settled demand, place/delete a **blueprint station**, rename a station, or rename/recolour a running line. `demandUpdating` stays `false` (`finalDay` stays non-null), `w.save.stations` or `running` changes so `achWorld` changes, and the `demandFigures` effect schedules `demandFiguresOf` in `laterTask` on **every such edit**, walking the whole network:
    - `linesAtMap(w.w)`: walks all ~170 lines × all stops (new `WorldView` misses `linesAtMemo`).
    - `placeFeats(...)`: walks all thousands of built stations.
    - `attractionsNear(...)`: the 50,378-attraction spatial grid is built **once** per session (`WeakMap` `grids` at [placeFeats.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/placeFeats.ts#L55-L70)), NOT per edit; however, if the save has `< 100` attractions near stations, it still walks **all** served stations (9 grid cells each) on every such edit.
    - `usedAcross(w.w, running, OCTUPLE)`: walks **all `w.edges` twice** — once at [trackPick.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/map/trackPick.ts#L83) and again inside `bundled(w)` at [trackPick.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/map/trackPick.ts#L30) (new `WorldView` misses `members.w === w`) — and runs O(pieces²) `beside`/`nearestPoint` on every bundle with `width >= 8`. Furthermore, `widths` ([trackPick.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/map/trackPick.ts#L87-L91)) does not skip unbuilt blueprint pieces (`!e.built`), so a 4-track corridor with a 4-track blueprint snapped beside it enters the O(pieces²) loop too.
  - Note: these scans also still run on every final result and non-demand edit even in sandbox games or after those achievements are already earned.
- **Per hour of game time:**
  - `profitFigures` ([achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L681-L721)) queries `pastFares` and loops over ~170 running lines to track `worst` alongside `best`/`ferry`/`pearl`. Cheap O(lines). `demandFiguresOf` does not run per game hour.
- **Per final trip result:**
  - `demandFiguresOf` runs once in `laterTask`: `placeFeats` (1 pass over stations), `linesAtMap`, `attractionsNear` (cached grid, capped at 100), `usedAcross` (2 passes over `w.edges` + O(pieces²) on bundles with `width >= 8`), and `boardingsByMode` (1 pass over running lines' stops).

---

### (4) Did the transfers count change alter an existing achievement or figure?
- **Yes — intentionally, as flagged in the plan.** Moving `transfers += rows.changes[i]` above `if (!rows.on[i]) continue;` at [achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L584-L586) adds transfers at roadside bus stops (present in `v.stations` via `busSnapshot`, absent from `w.save.stations`) to `transfersPerTrip`.
- This affects two existing things (and nothing else in the app — `git grep` confirms `transfersPerTrip` is only read in `achievements.ts`):
  1. **`Transfers world` (`id: "change"`) achievement** ([achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L617)): becomes slightly easier to earn in bus-heavy saves because roadside bus-stop transfers now count toward `>= 1` transfer/trip.
  2. **`Transfers world`'s unearned hover figure** ([achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L180)): `Now X.XX transfers per trip` will increase for players with roadside bus-stop transfers.

---

### (5) Hovers and strings match what is checked
- All 13 names, rules, and post-earned hovers in [en.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/i18n/messages/en.json#L236-L270), [context.json](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/i18n/context.json#L260-L294), and [achievements.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/app/src/game/achievements.ts#L188-L200) match the thresholds and formatting checked in code (`$50M`, `3`, `100`, `1M`/`20%`, `0.2`/`10M`, `8`, `6%`, `5`, `3M`, `1,000`, `10`).
- Minor wording note: `ruleStationsWorld` says `"1,000 stations in one city"` (matching Anita's phrasing), while [SPEC.md](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/SPEC.md#L17) and [ui-windows.md](file:///C:/Users/anita/projects/maps/.tw-trees/t8345/trainworld/docs/ui-windows.md#L708) say `"region"`; and `ruleEquator` says `"A line"` (same convention as `border`/`continents`, which also check rail only).

VERDICT: FIX 4
