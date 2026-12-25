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
**When a game fails, its next opening is one step lighter, whatever failed.** The steps: a lower quality map; half the cores (never more than Auto gives); no intercity trips, on 1 core; no trips. A step that lowers nothing is skipped (a phone starts at 1 core without intercity trips). A lighter opening that fails while loading goes straight to no trips.

| Failure | Next opening | Kept |
|---|---|---|
| **Seen by the game:** the map lost while calculating, or a worker's memory running out in a load or in play with none left to halve | the next step and the lower map | with the save (the lower map: in the browser, since the map is made before a game is picked) |
| **Guessed:** the tab vanished | the next step, map unchanged | in this tab, as today. With the save when that save's last session also ended badly |
| **The map lost with nothing calculating** | the lower map only. The next step too when that save's last session also ended badly | with the save |
| Graphics refused at the start | the lower map only | in the browser |

- **"Ended badly" is one mark on the save** (`once`), set by a vanished tab or a map lost with nothing calculating. A session that played with its trips and closed with its map drawing removes it. So a power cut, or one bad moment, is forgotten, and another save's loss never counts (Anita, 12-24: one bad moment never takes trips).
- **A duplicated tab is no crash.** The save's lease works at that point, by reading: the clock worker of the first tab holds a browser lock named after the save, and `navigator.locks.query()` can be asked from the page before anything opens. If another tab holds it, the save opens as after a tab closed in the background: nothing lowered, nothing marked, no warning. It is asked only when a vanished tab's mark is found, and not when the page reloaded itself (`caught`). A browser without locks behaves as today. A tab that really crashed has let go of its lock (saveFile.ts says so of the browser; not run).
- **Going back:** "Reload with my settings" clears this save's step and mark, the lower map, and this tab's cap and intercity mark; never another save's. Raising the cores or reloading under the intercity box clears this save's step too. A new version clears all.
- **Calculate trips** puts a kept "no trips" back to the step before it. Failing while loading: no trips again.
- **Unchanged:** halving the workers live (the tab only, no note), a save that finds no memory, the track model running out (no step makes it smaller), the size warning and its button, "Play without intercity trips", a game in no slot, and the start menu's warning (her 11-23 call; it costs no lines, since its code stays).
- **"Less detail" leaves the chain:** it saves 0 to 3% (T-3071, T-4086) and ticks the player's own setting for good.

## 4. How it is built
1. **map/graphicsInfo.ts:** T-7759's record gains `saves: {[slot]: {step?, cores?, once?}}` in place of `slot` and `calc`. Each write reads the storage again and changes one save (two tabs).
2. **oomRetry.ts,** the only owner of the chain. The steps are one ordered table. `retryPlan` only works out the next step from what the page ran; it no longer sets the cap. `failed(slot, "seen" | "guessed" | "idle")` marks or keeps it. `openLighter(choice)` replaces `lightEnough` and most of `retryDiedLoad`: it applies the step through what exists already (`rememberPoolCap`, `dropMarket`, `noTrips`) and calls `startRetry`, so the note shows at each opening.
3. **loading.ts:** calls `failed` when a visible page loses its map (at the loss, not 6 s later; "calculating" is the first figures not in, or `solving()`) and at `demandStopped` "memory". A map that comes back puts the save's entry and the lower map back. `pagehide` removes `once`. `lastLoadDied` takes "open in another tab" and treats it as `hidden`.
4. **main.ts:** `await` the lock question before `lastLoadDied()`; the module already waits like this further down. `?continue=1` must give its slot to `openLighter`.
5. **TopBar.tsx:** a game without trips because of the chain says so, with both buttons, for as long as it lasts. **RetryNote.tsx:** one note at a time, as now: the step's, then the lower map's when the map is lowered.
6. **crashCount.ts:** the graphics line also says what the page opened with, "graphics context refused (calculating, again, fewer cores)", so the counts tell whether each step helps.
7. **Changelog, raw:** "when a game stops working, it opens lighter next time: fewer cores, then without intercity trips, then without trips".
- **The check's missed readers:** `marketChanged` and `marketRun` keep working, since the intercity mark stays where it is. FeedbackPanel's `keepLossLine` and `lossLine` stay in graphicsInfo.ts.

## 5. Size
- **Out, about 120 lines:** `lostCalculatingTwice`, `calculateOnceMore`, `noteLostCalculating`, `calcLosses`, `clearCalcLosses`, `calcLossNoted`, `lostCalculatingBefore`, `coresPicked`'s phone case, `lightEnough`, the "detail" step with its note and report words, `retryDiedLoad`'s branches. **In, about 95.** So about 25 fewer, an estimate by reading. If the builder ends above today's count, item 6 goes first.
- **About 75 minutes, one landing** (was 100). Opus.
- **Cut from the last version:** the new file `lighter.ts` and moving every store into it; removing the "Play without intercity trips" buttons; a count of vanished tabs. The tab's cap, intercity mark, retry flag and died slot stay as they are today.

## 6. Texts
One set, true in every case: "stopped unexpectedly" fits a lost map, a full memory, a vanished tab and a power cut, and names no cause. The lower map is said only where the map is lowered.
| Old | New |
|---|---|
| "This game ran out of memory, so it loaded again with fewer cores." | "This game stopped unexpectedly, so it now loads with fewer cores." |
| "This game ran out of memory, so it loaded again without intercity trips." | "This game stopped unexpectedly, so it now loads without intercity trips." |
| "The map's graphics stopped working, so the map is now drawn in lower quality." (T-7759) | "The game stopped unexpectedly, so the map is now drawn in lower quality." (a full memory lowers it too) |
| "Trips aren't calculated for this game." (after a failure; kept for a game opened so on purpose) | "This game stopped unexpectedly, so its trips aren't calculated." with "Calculate trips" and "Reload with my settings" |
| "This game ran out of memory, so it loaded again in less detail." | deleted |
Not needed: her two OK'd texts, "The map's graphics stopped working in this game, so it now loads with fewer cores and a lower quality map." and "... without intercity trips and with a lower quality map." Reused: "Reload with my settings", on every note and in the top bar. Unchanged: "This game ran out of memory the last time it loaded.", "Play without intercity trips", "Load without intercity trips". Strings: 4 out, 4 in.

## 7. What a player notices, against 0.5.1.1
- **Computer:** after the map is lost while calculating, the save opens lighter, in any tab, until they go back. A crash while loading the lighter game opens it without trips (0.5.1.1: "Ran out of memory"). A lone vanished tab acts as today, apart from the texts.
- **Phone:** the first vanished tab opens the game without trips, in that tab (0.5.1.1: "Ran out of memory"). One map lost while calculating is enough for no trips, with a lower quality map (0.5.1.1: two).
- **Lighter than before:** a lost map or a full memory now stays with the save; two bad endings in a row do too. One of the seen failures lowers the map for every game in that browser.

**Known edges, left alone** (rare, or only a slightly lighter opening with the button beside it)
- A power cut or restart with the tab restored: one lighter opening in that tab, on a phone without trips, as on master. Two in a row for the same save are kept.
- Other games opened in the same tab after a lighter one also get fewer cores until the tab closes, as today. A save at fewer cores that fails while loading weeks later goes straight to no trips.
- On a phone with its own defaults, "Calculate trips" and "Reload with my settings" do nearly the same. A save open in another tab shows "Autosave off" in place of the no trips line.

## 8. Done
- `npm run test:ts --prefix trainworld/app src/game/oomRetry.test.ts`, `npm run test:ts --prefix trainworld/app src/game/crashCount.test.ts`, `npm run test:ts --prefix trainworld/app src/workers/demandKept.test.ts`, `npm run check --prefix trainworld/app`, `node trainworld/checks/i18n.mjs`, `node trainworld/checks/gates.mjs --change fix`
- **Expected results that change** (oomRetry.test): 6 (no detail step: straight to no trips), 10 (no phone case; a phone's 4 picked cores go to 1 through the chain), 11 and 12 (one loss while calculating is a step; figures no longer clear it). crashCount.test: the new words.
- **New cases:** seen from 3 cores -> kept, 1 core; that load fails -> no trips; vanished once -> this tab only, a new tab opens whole; vanished twice -> kept; vanished, a good session, vanished -> this tab only; open in another tab -> nothing lowered, no warning; idle loss on save A, then on B -> no step for either; idle twice in a row on A -> a step; a map that comes back -> entry as before; the button on A leaves B's step.
- **One game run:** copy `artifacts/trainworld/scratch/t7628/game.mjs` into the builder's own scratch folder (the allowlist runs nothing else). `deviceScaleFactor` 2, the typical save, a new tab each time: lose the map while calculating -> 1 core, lower map, the two notes; lose it again while loading -> no trips, the top bar line; Calculate trips -> final figures; the button -> everything back; then a second page on the same save with the first page's session storage copied in -> opens whole.
- Docs: ui-panels.md "Loading" and architecture.md's solving workers paragraph. Edit time: none. Derived state: none. Track rules: none. Limits: none. **How sure (a judgement):** the chain does what it says, 90%. That it saves most laptops that lose the map: 50%.

## Production files
- trainworld/app/src/game/oomRetry.ts#*, trainworld/app/src/game/oomRetry.test.ts#*, trainworld/app/src/game/loading.ts#*, trainworld/app/src/game/crashCount.ts#graphicsLine#startCrashCount, trainworld/app/src/game/crashCount.test.ts#*
- trainworld/app/src/map/graphicsInfo.ts#*, trainworld/app/src/main.ts#urlChoice#showStartMenu, trainworld/app/src/workers/demandClientCores.ts#coresPicked, trainworld/app/src/workers/clockSaves.ts#calculateTrips, trainworld/app/src/workers/saveFile.ts#leaseSlot
- trainworld/app/src/ui/RetryNote.tsx#*, trainworld/app/src/ui/TopBar.tsx#SaveNotice, trainworld/app/src/ui/SettingsTab.tsx#CoresRow#IntercityCheck
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json, trainworld/docs/ui-panels.md, trainworld/docs/architecture.md

VERDICT: simplest
