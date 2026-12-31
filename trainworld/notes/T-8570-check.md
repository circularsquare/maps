1.
VERDICT: simplest
- Storing `regions: CityId[]` in click order and deriving `partsOf(regions)` at Start (and for sheet state) avoids a second model; dropping `tai` and `kao`'s duplicate rows removes the overlapping single-city-vs-country special case.
- rule: Click regions on the map to add or remove them in order, click "All of \<country\>" to add the rest of a country, or "Select all" / "Clear", and the first picked region is your start; exceptions: none.

2. edit time ok
- No track edit, preview, or solve path is touched; only `realStarts.ts`, `NewGame.tsx`, `RealNetworks.tsx`, `realauto.json`/`realauto.py#write_app_list`, and tests/docs change.

3. derived state: none
- `partsOf(regions)`, `pickNames(regions)`, and `widerNetwork(regions)` are pure functions computed from `regions: CityId[]` on render and at Start; no caches or synced tables are added.

4. visible: as asked; controls: Select all = Clear (`RealNetworks` modal, `.real-list .btn.text` in [RealNetworks.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/RealNetworks.tsx#L61))
- Matches Anita's request for any mix and selecting all built cities; the sheet already has `realPickedMany`, `realWhole`, `realClear`, and the `RealNetworks` map modal.

5. limits: ok
- No fixed speed or memory stop rule (the timing run and "Select all" have no pass mark; the 10 s figure in item 5 only decides whether to ask for a loading-card string). No track rule or test limit is removed or loosened.

6. gaps:
- **Master drift since 12-30**: T-8405 already landed ([ARCHIVE.md](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md#L24)) and `"left"` is already gone from `tw` in [realauto.json](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realauto.json#L30) (plan line 44 still says "so take that out"); `tw.save` still awaits rebuild and `tw.regions.json` does not exist yet in `trainworld/data/packs/real/` (needed before the builder's Brussels + Taipei game run).
- **Landing 3 (`t8473c`) interface**: `NewGame.tsx` must fetch `real/${id}.regions.json` (not `regions.json`), flatten `{ [region]: [xMm, yMm][] }` ([real_regions.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8473c/trainworld/pipeline/real_regions.py#L29-L55)) into `RealPart.drop: number[]` ([saveFile.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8473c/trainworld/app/src/workers/saveFile.ts#L436)), and fail on 404 (unlike `realNames`) so a missing file never silently opens the whole country uncut.
- **`allRegions` signature**: plan line 30 writes `allRegions(first)`, but line 13 needs both current `regions` and the sheet's `start` city, and [RealNetworks.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/RealNetworks.tsx#L14-L16) does not currently receive `start`.
- **Missing files/details**: add [context.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/context.json#L2044-L2050) to Production files for the new `newGame.realAll` key (required by `checks/i18n.mjs`); specify `--area other` on the changelog item; state master's result for `t3225-real-load.mjs` if the worker runs it (note [t3225-real-load.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3225-real-load.mjs#L38-L39) already clicks `network.start` then `[data-network="${city}"]` for countries, so it already fits the new click rule).
- **Download / double-click / phone gaps**: see Question 3 below.

## Goals
- T-8473 has no `GOALS.md` head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L360-L363).
- goals: none further away (no track refusal, rollback, save-format regression, or load-path slowdown).

## Specific questions

1. **Does `partsOf` with `RealPart.drop` fit what landing 3 built?**
   - **Yes, with the flattening/404 detail above.** Landing 3's [realJoin.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8473c/trainworld/app/src/workers/realJoin.ts#L18-L39) passes `drop` straight through for a single network (`parts.length === 1`) and concatenates `parts.flatMap((p) => p.drop ?? [])` for multiple networks, feeding [clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8473c/trainworld/app/src/workers/clockSaveOpen.ts#L320-L405) (`keptStations`, skipping `sendNetKey` when `drop?.length`) -> [clockGround.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8473c/trainworld/app/src/workers/clockGround.ts#L853) (`set_load_drop`) -> [saves.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8473c/trainworld/sim/src/track/wasm/saves.rs#L42-L53) (`stations_at` + `cut_regions`). Because [real_regions.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8473c/trainworld/pipeline/real_regions.py#L29) writes nested `{ [region]: [[x, y], ...] }` while `RealPart.drop` is flat `number[]`, `NewGame.tsx` just flattens the dropped regions' pairs.

2. **What happens to a player's click today on Taipei and Kaohsiung's own rows, and is dropping them safe for games and links that name them?**
   - **Today's click**: [realStarts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/realStarts.ts#L6-L20) sorts `REAL_STARTS` by `regions.length` ascending, so `tai` and `kao` (length 1) match before `tw` (length 10). Clicking `tai` or `kao` picks only that city (replacing any prior pick) and shows "All of Taiwan"; only the other 8 Taiwan regions pick all 10 (plan line 9 is imprecise here).
   - **Safety of dropping `tai` and `kao`**: **Safe.** No URL parameter or share link selects a real network by id (checked all `URLSearchParams` callers). Existing saves begun from `tai` or `kao` are ordinary saves with `start: "tai"|"kao"` and `lineage.real: "tai"|"kao"`; [runningSide.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/runningSide.ts#L35-L39) only checks truthiness of `lineage?.real` and looks up `zoneCountry(h.start)`, and [runningSide.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/runningSide.test.ts#L24) only tests `["cai", "tw", "mad", "rom", "lis", "sto", "bue"]`. [realShare.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/realShare.ts#L11-L19) only lists the 7 hand-made cities. Keeping `tai`/`kao` files on the server for one update covers open tabs.

3. **Is anything missing for a region whose network is still downloading, a double click on Start, or a phone?**
   - **Network still downloading**: while `draft.busy.value` is `true` in [NewGame.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/NewGame.tsx#L251-L293), mode buttons, `START_CITIES`, `Current location`, `FindInput`, and `Choose on map` are **not disabled**. Clicking one mid-download changes the sheet's state without cancelling `go()`, so `onStart(spec)` still launches the old real network when `Promise.all` resolves. Also, "Select all" fires `Promise.all` across all 61 networks (~123 simultaneous `patientFetch` calls) with no concurrency cap or `SharedLine`; `patientFetch` starts its 45 s stall timer immediately ([patientFetch.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/patientFetch.ts#L9-L44)), risking timeouts or browser resource errors (compare `WATER_FETCHES = 32` in [clockGround.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8473c/trainworld/app/src/workers/clockGround.ts#L53-L55)).
   - **Double click on Start**: [NewGame.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/NewGame.tsx#L170) captures `const busy = draft.busy.value;` at render and line 226 checks `if (busy) return;` instead of `draft.busy.peek()` (unlike `ModButton` at line 149). A fast double-click before re-render starts two downloads and calls `onStart` twice (and non-real starts never set `draft.busy`). Check `draft.busy.peek()` and set `draft.busy.value = true` synchronously in `go()`.
   - **Phone**: at `@container (max-width: 680px)`, [style-main.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-main.css#L347-L351) caps `.real-list` to `max-height: 61px` (2 rows). Because [RealNetworks.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/RealNetworks.tsx#L55-L62) puts "All of ...", "Select all", and "Clear" *after* the picked chips and scrolls to `last` (the last chip), picking several regions or tapping "Select all" pushes "Clear" (and "All of ...") out of sight below the 61 px viewport. Keep the action buttons outside the scrollable chip list (or before it).

4. **Are the strings within `docs/text-style.md`?**
   - `newGame.realAll` (`"Select all"`): **yes** — plain, short button label, starts with a verb, no period or dashes; add its note to `app/src/i18n/context.json`.
   - Reused keys (`realPicked`, `realPickedMany`, `realWhole`, `realClear`, `realRemove`, `downloadFailed`, `realTip` only when `names.length === 1`): **yes**.
   - Changelog item (`"Start a sandbox from the real networks of any mix of cities and regions"`): **minor fix** — [changelog-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/changelog-style.md#L20) requires a lowercase bullet (e.g. `"start a sandbox from the real networks of any mix of cities and regions"` or `"can start a sandbox from any mix of real networks"`), plus `--area other`.

CHECK: PASS WITH FIXES
