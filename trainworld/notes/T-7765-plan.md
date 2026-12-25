# T-7765 plan: a game that stops unexpectedly opens one step lighter and says so
By reading, 2026-12-24, master at 9bcc87ff5. Nothing was run. It goes in after T-7759 and replaces that task's browser-wide flag and note.

## The rule
**Each time a game stops unexpectedly, it opens one step lighter and says so. It stays that way until you change it.**
1. A lower quality map and half the cores (never more than Auto gives), together.
2. No intercity trips either.
3. No trips.
- A step that would change nothing here is skipped. Computer: 1, 2, 3. A computer that runs 1 core: the same, step 1 being only the map. A phone with its own defaults: the lower map, then no trips.
- One failure is one step, whatever the cause: the map lost and not back after 6 s (calculating or not), the last worker out of memory in a load or in play, or a tab that vanished. Failing on step 3 gives today's screens.
- Kept with the save, in the browser, with no end: a new version, a good session and a closed tab change nothing. Only the player does, for that save alone: "Reload with my settings", "Save and reload" under the intercity box or under more cores, and "Calculate trips", which goes back one step.
- **Not a stop, so no step:** a tab closed or a map lost in the background; a map that comes back within 6 s; workers halved while the game goes on, now for that page only; the track model running out (no step makes it smaller); a duplicated tab.
- **No save, no step:** a map lost on the start menu, graphics refused before a save opens, a viewed network, a file not saved yet.
- Is it all memory? Not shown: 10 of 12 lost-map reports have 4 or 8 GB, but two had finished their trips and one had 4 lines. The rule doesn't need to know.

## Where the player sees it
**One place: the line under the top bar,** where "Trips aren't calculated for this game." is today. It shows all three steps, at every opening, with "Reload with my settings". A note at each opening isn't enough: it goes after 45 s and the game stays lighter. Steps 1 and 2 have a close button, for that opening only; step 3 has none, since its figures are empty. The bottom notes for this go.

## How it is built
1. **New `game/lighter.ts`,** about 35 lines, importing no game code: `{[slot]: {step, cores?}}` in one localStorage key, without a build check; `openAs(slot)` fixes what this page runs; `stopped()` writes that plus one step, so two failures on one page count once; `mySettings()`; `stepBack()`. Each write reads the storage again and changes one save.
2. **Readers:** `poolSize` (cores), `startMarket` (step 2), `startLoad` (step 3), `cappedPixelRatio`, `msaaHere` and the schematic (any step; read when the map is made, no longer at import). `?continue=1` gives its slot first.
3. **From the start menu** the map is already drawn, so a save on a step opens through `location.replace(pageWith({ slot }))`. Without that the lower map would have to hold for every save in the browser, as T-7759 does it, and other saves would look worse with nothing saying why.
4. **loading.ts:** `stopped()` at the 6 s timer, or when a visible page leaves with its map lost; at `demandStopped` "memory"; and at the start for a vanished tab. A load out of memory in the page's sight saves, takes its step and opens the save again by address, so the retry flag and `caught` go. `stopped()` drops the load mark, or the next page would count again.
5. **Duplicated tab:** before the vanished tab's mark is read, main.ts awaits `navigator.locks.query()`; if another tab holds this save's lock, the mark counts as `hidden`. About 8 lines. By reading: the first tab's clock worker holds that lock while the save is open.
6. **Counts:** "graphics context lost (calculating, step 1)" in place of "first" and "again". Settings hides "Running on 1 core to fit in memory" while a step caps the cores, since memory may not be why.
7. **Changelog, raw:** "when a game stops unexpectedly, it opens lighter next time and stays that way until you change it".

**Deleted:** `retryPlan` with its "detail" step, `lightEnough`, `playWithoutIntercity`, `withoutIntercityUrl`; `RetryKind`, `startRetry`, `loadRetried`, `keepLoadForRetry`, `reloadForRetry`; `rememberPoolCap`, `rememberedPoolCap`, `forgetPoolCap`, `forgetPoolCapAtLeave`; `lostCalculatingTwice`, `calculateOnceMore`, `noteLostCalculating`, `calcLosses`, `clearCalcLosses`, `calcLossNoted`, `lostCalculatingBefore`, `coresPicked`'s phone case; `ranOut`; T-7759's flag and note.
**Kept:** the tab's intercity mark, only for "Load without intercity trips", the player's own choice; her start menu warning; the kept report line, card and ratio.
**Size, estimated by reading:** about 210 lines out, 110 in, so 100 fewer (25 before). About 80 minutes, one landing, Opus.

## Texts
| Old | New |
|---|---|
| "This game ran out of memory, so it loaded again with fewer cores." | step 1: "This game stopped unexpectedly, so it now loads with fewer cores and a lower quality map." On 1 core: "This game stopped unexpectedly, so it now loads with a lower quality map." |
| "This game ran out of memory, so it loaded again without intercity trips." | step 2: "This game stopped unexpectedly, so it now loads without intercity trips and with a lower quality map." |
| "Trips aren't calculated for this game." (stays for a game opened that way on purpose) | step 3: "This game stopped unexpectedly, so its trips aren't calculated and it has a lower quality map." |
| "This game ran out of memory, so it loaded again in less detail." | deleted |
| "The map's graphics stopped working, so the map is now drawn in lower quality." (T-7759) | deleted, step 1 says it |
| "Play without intercity trips" (button after a failure, two places) | deleted: "Save and reload" takes the step |
Reused: "Reload with my settings", "Calculate trips", "Save and reload". Unchanged: "This game ran out of memory the last time it loaded." Strings: 5 out, 3 in.

## What gets worse than the last version
- **One more failed opening before no trips:** a computer with several cores 3 failures (was 2), a computer on 1 core 3 (was 2), a phone 2 (was 1; 0.5.1.1 also 2 for a lost map). Each costs a load: the phones in the reports lost the map about 2 minutes in.
- **Nothing heals by itself:** a power cut with the tab restored costs one step until the button is pressed. On a phone that is only the lower map now, where the last version took the trips. A version that fixes the cause leaves the save on its step.
- A first map loss with nothing calculating also halves the cores. A map lost on the start menu, 1 of the 12 reports, no longer lowers anything.
- A page short of memory starts with full cores again at its next opening and halves again. A file not saved yet that runs out of memory has only "Try again" and "Play without demand", or the intercity box on the start menu. A save on a step takes a moment longer from the menu (one more page load, not measured).

## Done
- `npm run test:ts --prefix trainworld/app src/game/oomRetry.test.ts`, `npm run test:ts --prefix trainworld/app src/game/crashCount.test.ts`, `npm run test:ts --prefix trainworld/app src/workers/demandKept.test.ts`, `npm run check --prefix trainworld/app`, `node trainworld/checks/i18n.mjs`, `node trainworld/checks/gates.mjs --change fix`
- **Expected results that change:** oomRetry.test 3 to 13, rewritten to the rule above (1 and 2, the hidden tab, stay); crashCount.test's words. **Cases:** each cause gives the same step; 3 cores -> 1, 2, 3; phone -> map, no trips; two failures on one page -> one step; a new version -> step kept; the button on save A leaves B's; open in another tab -> no step.
- **One game run:** copy `artifacts/trainworld/scratch/t7628/game.mjs` to the builder's own scratch folder. `deviceScaleFactor` 2, the typical save, from the menu: lose the map three times -> steps 1, 2, 3 with their lines; Calculate trips -> step 2; the button -> everything back; another save -> untouched.
- Docs: ui-panels.md "Loading" and the intercity paragraph, architecture.md's solving workers paragraph. Edit time, derived state, track rules, limits: none.

## Production files
- trainworld/app/src/game/lighter.ts (new), trainworld/app/src/game/oomRetry.ts#*, trainworld/app/src/game/oomRetry.test.ts#*, trainworld/app/src/game/loading.ts#*, trainworld/app/src/game/crashCount.ts#graphicsLine#startCrashCount, trainworld/app/src/game/crashCount.test.ts#*, trainworld/app/src/game/ui.ts#startMarket#dropMarket, trainworld/app/src/main.ts#startLoad#urlChoice, trainworld/app/src/map/graphicsInfo.ts#*, trainworld/app/src/map/overlay.ts#msaaHere, trainworld/app/src/map/mapView.ts#createMap, trainworld/app/src/map/toolMarks.ts, trainworld/app/src/diagram/view.ts, trainworld/app/src/workers/demandClientCores.ts#poolSize#coresPicked, trainworld/app/src/workers/demandClientMemory.ts#memoryShort#restartForSave, trainworld/app/src/workers/demandClient.ts, trainworld/app/src/workers/clockSaves.ts#calculateTrips, trainworld/app/src/workers/saveFile.ts#leaseSlot
- trainworld/app/src/ui/RetryNote.tsx#*, trainworld/app/src/ui/TopBar.tsx#SaveNotice, trainworld/app/src/ui/SettingsTab.tsx#CoresRow#IntercityCheck, trainworld/app/src/ui/DemandStopped.tsx, trainworld/app/src/ui/LoadingScreen.tsx, trainworld/app/src/ui/StartMenu.tsx, trainworld/app/src/ui/saveRun.tsx#runSave, trainworld/app/src/ui/ripple.ts, trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json, trainworld/docs/ui-panels.md, trainworld/docs/architecture.md

VERDICT: simplest
