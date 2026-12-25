# T-7759 plan: a computer that loses the map's graphics opens lighter next time
By reading, 2026-12-24, master at 377f41e0e. Nothing was run.
## Differs from the brief
- **"Less detail" goes from the steps, for memory too.** It saves almost nothing (New York 2,142 -> 2,138 MB, T-3071; Tokyo 44 MB, 3%, T-4086), costs a player one more loss, and ticks
  their own setting for good (`setDisplay`). The setting itself stays. Phones have it on already, so nothing changes for them.
- **Master already counts "calculating" apart.** Only 0.5.1.1 filed it under "game" (its crashCount.ts). Section 4 adds what is still missing.

## The rule
**A game in a slot whose map is lost opens next time one step lower, on every device, and stays there until the player goes back or a new version comes.**
One stored fact per slot: the step its next open takes. `retryPlan` picks it, for lost graphics and memory alike. A step can't live in the tab's storage alone, as memory's does: the lost-map screen
tells players to close the browser, which empties it, and they would start from the top each time.

## 1. The steps
| Step | Off the graphics card | Other memory |
|---|---|---|
| With any step: plain drawing (no antialiasing, no menu logo; exists) | about 70 MB (T-3497, emulated phone); 0 at pixel ratio 3 | - |
| Fewer cores: half, never more than Auto gives here | nothing directly | about 0.2 GB a worker (T-7628) |
| No intercity trips, on 1 core | the long-trip drawings, not measured | about 0.4 GB (New York, T-3071) |
| No trips | bubbles too, not measured | about 0.6-0.7 GB (Tokyo, T-4086) |

- **Why this order:** what the player misses least goes first. It is not ordered by what frees the card most: only plain drawing is measured there.
- **Guesses:** that calculating is what kills the map. Two ways it could: built-in graphics share the computer's memory, and busy cores may starve the browser's graphics process.
- As for memory (T-7717), a lighter load that is lost **while loading** goes straight to no trips: at most two losses in a row. Phones have the first two steps done, so one loss is enough (today two).
- "Never more than Auto" replaces `coresPicked`'s phone case: a phone with 4 picked goes to 1.
- **If drawing the network is the cause,** no step helps, and a game lost without trips opens without trips again. Not built here: none of T-7628's seven reports shows it. Section 4 will: any count ending
  "no trips". The follow-up is then to draw that slot at pixel ratio 1 (`cappedPixelRatio`), which cuts every canvas.

## 2. Going back
- Only three things clear the steps: the new button, the player changing Cores or ticking intercity trips, a new version. No timer: a weak laptop would lose its map again each time it ran out.
- **Every open on a step says so** (`RetryNote`): cores for 45 s, intercity until closed and again at the next open, no trips in the top bar for as long as it lasts.
- **The button** is on the cores and intercity notes, for memory too, once the game is ready: it saves, clears the steps and reloads with the player's settings.
- **Calculate trips** opens with trips at the step above (1 core, no intercity trips), with that note. Lost again: no trips again.

| Key | Where | Text | |
|---|---|---|---|
| `retryNote.graphicsCores` | note, bottom of the map | The map's graphics stopped working in this game, so it now loads with fewer cores. | new, her OK |
| `retryNote.graphicsIntercity` | same | The map's graphics stopped working in this game, so it now loads without intercity trips. | new, her OK |
| `retryNote.useSettings` | button on the cores and intercity notes | Use my settings again | new, her OK |
| `topBar.noTrips`, `topBar.calculateTrips` | under the top bar | Trips aren't calculated for this game. / Calculate trips | reused |
| `retryNote.detail` | note | This game ran out of memory, so it loaded again in less detail. | deleted |

## 3. Lost while opening, or in play
- **The same step for both**, as for a tab that dies. The screens and their texts stay: refused, the full screen (game saved, reload from the browser's menu); lost only, the paused notice with Save and reload.
- The step is stored **when a visible page loses its map**, not 6 s later, so a player who reloads at once gets it too. If the map comes back, the record returns to what it was when the page opened.
- **On the start menu, or in a game in no slot:** no step. A refusal still gives plain drawing.
- Cost: a chance loss in play drops a 1-core computer's intercity trips (4 GB or less, or under 6 threads) until the button. The gentler version, stepping down in play only if `solving()`, is one condition more.

## 4. The counts
`graphics context refused (recalculating, again, no intercity)`. New are "recalculating" (`solving()` in game/demand.ts, trips calculated again after an edit; "calculating" stays the first time, "game" becomes
idle) and what the page had opened with: whole, fewer cores, no intercity, no trips. Still one line a page, no server change; the privacy page's "one line about the error" covers it. It tells whether losses
come while calculating and whether each step helps. The kept report line says the next step in place of "loss N here".

## Steps for the builder
1. **graphicsInfo.ts:** the record becomes `{build, refused, steps: {[slot]: {step, workers}}, line}`, with read, write, put back and `forgetSteps()` (all slots and `refused`). `refused` is also set by a map lost for 6 s.
2. **oomRetry.ts:** `retryPlan` takes what the page ran with and loses `detail`; one `applyStep(slot, step)` serves both causes: the pool cap; intercity off through the tab mark, only if the setting is on; `noTrips`.
   It hooks loading.ts's loss and return, as `handleLoadFail` does. `lightEnough` applies the stored step; `useMySettings()` is the button.
3. **loading.ts:** the hook fires in `armGraphicsTimer` and on the last canvas back; it needs the mark while playing too (`loadInHand` is null then). `startRetry` takes the cause.
4. **main.ts:** `lightEnough` for a game from the address or the menu, never on top of a memory retry's step. A tab closed in the background still gets its stored step.
5. **Settings:** the Cores pick and the intercity row's reload also call `forgetSteps()`, at the pick and not at leave, or a loss after the pick would be wiped.
6. Strings, counts, docs, tests. One changelog item: "when the map's graphics stop working on a computer, the game opens with fewer cores next time, then without intercity trips, then without trips".

**Traps:** `?continue=1` names no slot and `startMarket(undefined)` drops the mark, so `lightEnough` must return the choice with its slot. `dropMarket(true)` would say "ran out of memory": pass false, the
cause comes with `startRetry`. `?demandWorkers` fixes the cores: go on to the next step for graphics. Steps are kept per slot, or two big saves would wipe each other's.

## Readers and owners
- `lostCalculatingTwice`, `calculateOnceMore`, `noteLostCalculating`, `calcLosses`, `clearCalcLosses`: loading.ts:255,277,293,329; oomRetry.ts:82; clockSaves.ts:207 -> the record, owner graphicsInfo.ts
- `lostCalculatingBefore`: demandClientCores.ts:135. `lightEnough`: main.ts:208,1003. `retryPlan`: oomRetry.ts:56,113 -> owner oomRetry.ts
- `loadRetried`, `startRetry`, `RetryKind`: loading.ts:368-383,489-493; oomRetry.ts:73; RetryNote.tsx:15,38 -> owner loading.ts
- `graphicsRefusedBefore`: crashCount.ts:60; overlay.ts:32; StartMenu.tsx:93 (unchanged). `watchGraphics` and `graphicsLossPlace` are also in demandKept.test.ts:158-160
- **Deletes:** the five functions in the first line and `lostCalculatingBefore`; `coresPicked`'s phone case; `calcLossNoted`; the `detail` step and its note (`node trainworld/checks/l10n.mjs drop retryNote.detail`). A record in the old shape is dropped with its version.

## Done
- `npm run test:ts --prefix trainworld/app src/game/oomRetry.test.ts`, `npm run test:ts --prefix trainworld/app src/game/crashCount.test.ts`,
  `npm run test:ts --prefix trainworld/app src/workers/demandKept.test.ts`, `npm run check --prefix trainworld/app`, `node trainworld/checks/i18n.mjs`, `node trainworld/checks/gates.mjs --change fix`
- **Expected results that change.** oomRetry.test: case 6 (no detail step), 10 (`coresPicked` on a phone), 11 and 12 (one loss is a step; figures no longer clear it). crashCount.test: the line's new words; a map lost for 6 s
  is remembered as refused. **New cases:** 3 workers -> 1 -> lost loading -> no trips; lost in play -> no intercity; the map back -> record as before; Calculate trips -> 1 core without intercity; another slot untouched.
- **One game run, no weak laptop needed:** a throwaway script from `artifacts/trainworld/scratch/t7628/game.mjs`, which calls `WEBGL_lose_context.loseContext()` on every canvas in the page (such a loss never comes
  back by itself; `restoreContext()` brings it back) and makes `getContext` refuse. Desktop user agent, `navigator.deviceMemory` 4, the typical save in a slot, a **new tab each time** (as after closing the browser):
  1. lose and refuse while first calculating -> next open: 1 worker, no intercity, the note and button; 2. again while calculating -> opened from the menu: no trips, notice, an edit saves;
  3. Calculate trips -> final figures without intercity; 4. lose in play without refusing -> notice, Save and reload -> no trips; 5. lose, then restore -> plays on, record unchanged; 6. the button -> whole again.
- It proves the steps are taken, not that they save a real laptop. Only the next release's counts can; T-7628 keeps the goal of 4 per 1,000 plays.

## Size, risks
- **One landing, 60 to 75 minutes** (launch to landing: T-7717 30, T-7628's last 40, T-7630 55). Any builder; not track work.
- **How sure (a judgement):** a laptop killed by calculating opens after at most two losses: 85%. That calculating is the killer: 60%.
- Fewer cores also holds for other games opened in that tab, as after a memory failure today. A phone goes without trips after one loss; one tap brings them back.
- Edit time: none. Derived state: none. Track rules: 0 added, 0 removed. Goals: none less true (Performance 2 is about a game on the player's own settings).

## Production files
- trainworld/app/src/game/oomRetry.ts#*, trainworld/app/src/game/oomRetry.test.ts#*
- trainworld/app/src/game/loading.ts#watchGraphics#armGraphicsTimer#noteLoss#finalFiguresIn#startRetry#loadInHand#onGraphicsLoss#GraphicsPlace#RetryKind#lastLoadDied
- trainworld/app/src/map/graphicsInfo.ts#GraphicsRecord#lostCalculatingTwice#calculateOnceMore#noteLostCalculating#calcLosses#clearCalcLosses#forgetSteps (new)
- trainworld/app/src/game/crashCount.ts#graphicsLine#startCrashCount, trainworld/app/src/game/crashCount.test.ts#*
- trainworld/app/src/workers/demandClientCores.ts#coresPicked, trainworld/app/src/workers/clockSaves.ts#calculateTrips
- trainworld/app/src/main.ts#urlChoice#onGraphicsLoss#showStartMenu
- trainworld/app/src/ui/RetryNote.tsx#*, trainworld/app/src/ui/SettingsTab.tsx#CoresRow#IntercityCheck
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json
- trainworld/docs/ui-panels.md

VERDICT: simplest

## Orchestrator's call (2026-12-24)

- In play, a lost map steps down only when it was lost while trips were calculating. Any other loss in play opens with the same settings the first time and steps down on the second loss in a row: one bad moment must not turn intercity trips off (Anita: "i wanna make sure people arent unintentionally running with intercity trips disabled").
