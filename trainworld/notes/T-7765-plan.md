# T-7765 plan: one chain of lighter settings, whatever failed
By reading, 2026-12-24, master at d6ae54515. Nothing was run. It goes in after T-7759 (the lower quality map). It replaces "landing B" of that plan.

## 1. How the game reacts today
| What happens | What it lowers | Remembered | What the player reads |
|---|---|---|---|
| The tab dies, loading or playing | one of: half the cores, no intercity trips, less detail, no trips; a retry that dies loading: no trips | in the tab: cores for every game, intercity for the save. Less detail: ticks the player's own setting for good. No trips: that open only | "This game ran out of memory, so it loaded again with fewer cores." / "... without intercity trips." / "... in less detail." / no trips: the top bar notice |
| ... and the save is opened from the start menu | nothing | browser, until it loads with trips | "This game ran out of memory the last time it loaded." Open anyway / Cancel |
| The last worker fails in a load | the same list, after a save and reload | same | same; in no slot: "Ran out of memory. Close other tabs and try again." with "Play without intercity trips" |
| A worker fails, others left (`memoryShort`) | half the cores, at once | tab, every game | Settings: "Running on 1 core to fit in memory" |
| The last worker fails in play | nothing; a button drops intercity trips | the button: tab, that save | "Demand ran out of memory, so the game is paused. Reload the page to start it again." Save and reload / Play without intercity trips |
| A save finds no memory (`restartForSave`) | workers replaced, half the cores | tab, every game | nothing; if it still fails "The browser ran out of memory saving this game. Close other tabs, then try again." |
| The track model runs out (T-7599) | nothing, stops at once | - | "The train simulation stopped working. Reload the page to go on. Your last autosave is kept." |
| The map is lost while calculating | after T-7759 the map's quality; after two in a row on 1 core no trips; a phone's picked cores | browser, until a new version | "The map stopped drawing, so the game is paused. Reload the page to start it again.", then T-7759's note |
| The map is lost, nothing calculating | the map's quality | same | same |
| Graphics refused at the start | the map's quality | same | the full screen, "The map's graphics stopped working in this browser. ..." |
| Size warning before opening | nothing; a button drops intercity trips | the button: tab, that save | "This save needs about {need} GB of memory. ..." Load anyway / Load without intercity trips |

Seven stores: the tab's core cap, its intercity mark, the retry flag in the load mark, `coarseDemand`, `tw-died-slot`, the map's loss count, the lower map.

## 2. Is it all memory?
Not shown. **For it:** 10 of the 12 lost-map reports have 4 or 8 GB, against 12 of 40 others, and none of 13 players with 32 GB lost it. **Against:** two have 16 GB, one had 4 lines, one had no game open, and two had finished their trips. 5 of the 9 with a known moment were calculating, but so were 13 of 27 others with big saves. No report measures memory. A dead tab is only a page that never closed: memory is the likely cause, not a proven one. A worker or the track model can also hit its own 4 GB limit on a computer with plenty free. **The chain holds either way:** each step means less to draw, to hold or to calculate, and it reacts to the failure, never to a reading of memory. If the cause is something else, the cost is lighter settings, and one button undoes them.

## 3. The rule
**When a game fails, its next opening is one step lighter than the one that failed, whatever failed. The save keeps its step until the player presses "Reload with my settings", raises the setting, or a new version comes.**
1. **Lower quality map** (T-7759). Comes along with every step below when the page was lost. Kept for the whole browser: the map is made before a game is picked.
2. **Fewer cores:** half, never more than Auto gives, while it ran more than 1.
3. **No intercity trips,** on 1 core.
4. **No trips.** Failed here too: today's "Ran out of memory" screen, or the lost map's.
- A step that lowers nothing is skipped (a phone starts at 1 core without intercity trips, so 4 is its first). "Less detail" leaves the chain: it saves 0 to 3% (T-3071, T-4086) and changes the player's own setting for good.
- **Lighter settings that fail while loading go straight to 4,** as today: at most two failed loads in a row.
- **A map lost with nothing calculating takes only step 1, the first time.** One bad moment must not turn intercity trips off (Anita, 12-24). If the map was already lower, it takes the next step like the rest.
- **Halving live is step 2 taken.** The game goes on, so its map stays as it is, and there is no note: Settings says "Running on 1 core to fit in memory", as today. The next failure is counted from what the page opened with, so 3 cores cut to 1 and then a dead tab gives 1 core, as today.
- **The last worker failing in play takes its step at once,** so Save and reload opens lighter by itself and "Play without intercity trips" isn't needed.
- **Calculate trips** puts the save back to step 3, on 1 core. Failing again while loading: 4.

**What keeps its own handling, and why**
- *What the page does at the moment of failure:* halve and go on, save and reload, pause, or the full screen. A lost map can't be reloaded by the page itself: Chrome lifts its block only for a reload the player starts. Only what comes next is shared.
- *The track model:* no step. Its memory is its own, no step makes it smaller, and the one case explained was a single read growing past 3 GB (T-7599). The reload gives it all back.
- *A save that finds no memory on 1 core:* no step. Nothing was lost and a reload could lose the edits. Closing tabs is the help.
- *Refused at the start:* step 1 only. No game is open yet, and the loss before it already took that save's step.
- *The size warning:* a guess before anything failed. Its button stays the player's choice for that save in that tab, with no note.
- *A game in no slot yet:* its entry waits in the tab and moves to the save once it has a slot. A dead tab with none still gets the screen. *A tab closed or a map lost in the background:* no step.

## 4. How it is built
1. **New `game/lighter.ts`,** the only owner; it imports no game code, since cores, settings and loading all read it. One record in localStorage, `{build, plain, card, ratio, line, saves: {[slot]: {step, cores?, untried?}}}` (T-7759's, moved here from graphicsInfo.ts), and the same entry shape in sessionStorage for a game with no slot or the player's own choice (`chosen`). `openWith(slot)` fixes what this page runs; `failed({loading, idle, peak})` works out the next step from that and writes it; `cameBack()`; `coresCut(n)`; `played()` clears `untried`; `slotKnown(slot)`; `mySettings()` clears it all. Each write reads the storage again and changes only its own save (two tabs).
2. **The steps are one table,** a row a step: name, whether there is anything left to lower, what it sets. Another step is one more row.
3. **oomRetry.ts** keeps only the page's part: reopen after a dead tab, save and reload after the last worker. **loading.ts** calls `failed` for a dead tab, the last worker, `demandStopped` "memory", and a map lost on a visible page (at the loss, not 6 s later); `cameBack` when the map returns. The dead tab's page is not alive, so the next page calls it, from the load mark's slot and peak cores.
4. **Readers:** `poolSize` takes `cores`; `marketOff` takes step 3 up; `startLoad` turns step 4 into `noTrips`; `?continue=1` must give its slot first. `?demandWorkers` skips step 2. Settings: ticking intercity trips or picking more cores than the game runs calls `mySettings()` at the tick.
5. **Counts:** the graphics line also says what the page opened with: "graphics context refused (calculating, again, fewer cores)". A dead tab gets a line too, "tab died (loading, fewer cores)": today one that reopens is counted nowhere, so nobody can tell whether the steps help. No server change.
6. **Changelog,** replaces T-7759's idea for this half: "when a game crashes, it opens lighter next time: a lower quality map and fewer cores, then without intercity trips, then without trips".

## 5. Deleted, and the size
- `RetryPlan`, `lightEnough`, `playWithoutIntercity`, `withoutIntercityUrl`; `RetryKind`, `startRetry`, `loadRetried`, `nextIsRetry` and the mark's `retry`; `DIED_SLOT`, `diedSlot`, `setDiedSlot` and `died` in StartMenu, saveRun and MemoryWarn; `lostCalculatingTwice`, `calculateOnceMore`, `noteLostCalculating`, `calcLosses`, `clearCalcLosses`, `calcLossNoted`, `lostCalculatingBefore` and `coresPicked`'s phone case; `rememberPoolCap`, `rememberedPoolCap`, `forgetPoolCap`, `forgetPoolCapAtLeave`; `NoMarket`, `noMarket`, `setNoMarket`, `dropMarket`, `marketSlot`, `restoreMarket`; the "detail" step.
- **Lines, estimated from the files: about 225 out, 145 in, so 80 fewer** (tests about even). Seven stores become one record, plus its tab copy for a game with no slot. Strings: 6 out, 3 in.
- **About 100 minutes, one landing.** Splitting it would leave two chains side by side in between. A builder who meets design calls, so Opus. Old tab keys die with the tab, and old records with the version.

## 6. Texts
One set for every cause. "Crashed" is true for a dead tab as well as a lost map, where "ran out of memory" is a guess. Six notes would otherwise say the same three things.
| Old | New |
|---|---|
| "This game ran out of memory, so it loaded again with fewer cores." and her OK'd "The map's graphics stopped working in this game, so it now loads with fewer cores and a lower quality map." | "This game crashed, so it now loads with fewer cores and a lower quality map." |
| "This game ran out of memory, so it loaded again without intercity trips." and her OK'd "The map's graphics stopped working in this game, so it now loads without intercity trips and with a lower quality map." | "This game crashed, so it now loads without intercity trips and with a lower quality map." |
| T-7759's "The map's graphics stopped working, so the map is now drawn in lower quality." | "The game crashed, so the map is now drawn in lower quality." |
| "This game ran out of memory, so it loaded again in less detail." | deleted |
| "Play without intercity trips" (button, two places) | deleted: Save and reload and Try again now do it. The failed load's screen shows "Play without demand" there |
| "This game ran out of memory the last time it loaded." with Open anyway / Cancel | deleted: the save opens lighter by itself. **This undoes her call of 11-23 (T-3940), so it needs her yes.** If no, the question stays and reads `untried`, 5 lines more |
Reused: "Reload with my settings" on all three notes; "Trips aren't calculated for this game." / "Calculate trips". Notes 1 and 3 go after 45 s and come back at each opening; the intercity one stays until closed.

## 7. What a player notices, against 0.5.1.1
- **Computer:** after a lost map while calculating, the game opens lighter (0.5.1.1: the same settings every time, until twice on 1 core). A second crash opens it without trips (0.5.1.1: "Ran out of memory"). Closing the browser no longer brings the crash back. Other games opened in that tab keep their full cores.
- **Phone:** the first crash opens the game without trips and with a lower quality map (0.5.1.1: "Ran out of memory", or two lost maps). A map lost with nothing calculating only lowers the map.
- **Lighter than before, for some:** a crash because other programs were open used to be forgotten with the tab; now fewer cores or no intercity trips stay with that save until the button or a new version. So does a live halving, which only Settings mentions. A save left without trips stays so at later openings, its money standing still, until Calculate trips. One memory crash lowers the map for every game in that browser. Two map losses with nothing calculating, even days apart, take a phone's trips.

## 8. Done
- `npm run test:ts --prefix trainworld/app src/game/oomRetry.test.ts`, `npm run test:ts --prefix trainworld/app src/game/crashCount.test.ts`, `npm run test:ts --prefix trainworld/app src/workers/demandKept.test.ts`, `npm run check --prefix trainworld/app`, `node trainworld/checks/i18n.mjs`, `node trainworld/checks/gates.mjs --change fix`
- **Expected results that change** (oomRetry.test): 1 to 3 (the died slot and the tab's cap are gone), 5 to 7 (the save's entry, not the tab's mark; no detail step), 8 (the button is gone), 9 (`untried`), 10 to 12 (one loss is a step), 13 (also a lower map). crashCount.test: the new words.
- **New cases:** each cause from 3 cores gives the same entry; 3 -> 1 -> dies loading -> no trips; a step played through, then a crash -> the next step only; an idle loss -> map only, again -> next step; a map that comes back -> entry as before; live halving -> cores kept, map unchanged; two tabs, two saves; `mySettings` leaves nothing; a game with no slot carries its entry into its slot.
- **One game run** (script `artifacts/trainworld/scratch/t7628/game.mjs`, `deviceScaleFactor` 2, the typical save, a new tab each time): lose the map while calculating -> 1 core, lower map, note; put a dead tab's mark back -> no trips; Calculate trips -> final figures without intercity trips; the button -> everything back. It shows the steps are taken, not that they save a weak laptop: the counts do that.
- **Docs:** ui-panels.md "Loading" and the intercity paragraph, architecture.md's solving workers paragraph, one row in DECISIONS.md for the orchestrator (T-3072's "for the tab only" and T-3940's warning end). Edit time: none. Derived state: none. Track rules: none.
- **How sure (a judgement):** the chain does what it says, 90%. That it saves most laptops that lose the map: 50%.

## Production files
- trainworld/app/src/game/lighter.ts (new), trainworld/app/src/game/oomRetry.ts#*, trainworld/app/src/game/oomRetry.test.ts#*, trainworld/app/src/game/loading.ts#*, trainworld/app/src/game/crashCount.ts#*, trainworld/app/src/game/crashCount.test.ts#*, trainworld/app/src/game/ui.ts#startMarket#marketOff#dropMarket#restoreMarket
- trainworld/app/src/map/graphicsInfo.ts#*, trainworld/app/src/map/overlay.ts#msaaHere, trainworld/app/src/map/mapView.ts#createMap, trainworld/app/src/main.ts#startLoad#urlChoice, trainworld/app/src/workers/demandClientCores.ts#poolSize#coresPicked#rememberPoolCap#forgetPoolCap, trainworld/app/src/workers/demandClientMemory.ts#memoryShort#restartForSave
- trainworld/app/src/workers/demandClient.ts, trainworld/app/src/workers/clockSaves.ts#calculateTrips, trainworld/app/src/workers/clockClient.ts, trainworld/app/src/ui/RetryNote.tsx#*, trainworld/app/src/ui/SettingsTab.tsx#CoresRow#IntercityCheck, trainworld/app/src/ui/saveRun.tsx#runSave
- trainworld/app/src/ui/StartMenu.tsx, trainworld/app/src/ui/MemoryWarn.tsx, trainworld/app/src/ui/DemandStopped.tsx, trainworld/app/src/ui/LoadingScreen.tsx, trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json, trainworld/docs/ui-panels.md, trainworld/docs/architecture.md

VERDICT: simplest
