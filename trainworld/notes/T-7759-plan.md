# T-7759 plan: a game that lost the map's graphics draws a lower quality map next time
**Only landing A is here.** The lighter settings (fewer cores, no intercity trips, no trips), once landing B, are T-7765: notes/T-7765-plan.md.
By reading, 2026-12-24, master at 377f41e0e. Nothing was run.
## Differs from the brief
- **Master already counts "calculating" apart.** Only 0.5.1.1 filed it under "game" (its crashCount.ts). Section 4 adds "recalculating".

## The rule
**After any lost map the next opening draws plainly**, whatever the game was doing, since it costs no trips: pixel ratio 1, no antialiasing, no menu logo. It stays so in that browser until the player presses the button; nothing else undoes it, a new version neither (Anita, 12-24).
It can't live in the tab's storage alone: the lost-map screen tells players to close the browser, which empties it.

## 1. What it lowers
| What | Off the graphics card |
|---|---|
| Any loss: plain drawing. Antialiasing and logo off (exists), pixel ratio 1 (new) | antialiasing about 70 MB (T-3497, emulated phone; 0 at ratio 3); every map canvas to 1/4 of its pixels on a ratio 2 screen, 64% at 1.25, all at 1 |

- **Drawing alone can be the cause.** Two of the 9 reports with a known moment (1797872062, 1798119411; 345 and 260 lines) lost the map after their trips had finished. Fewer cores and no trips may not help those, so
  plain drawing comes with the first loss. On a ratio 1 screen it only takes off antialiasing.
- **On a sharp screen** the map, its names, track, trains and the schematic look softer and lines have jagged edges, as on an ordinary monitor. Panels, buttons and their text stay sharp. The notes say "lower quality", true on a ratio 1 screen too (jagged lines only).

## 2. Going back
- Only the new button clears it. No timer: a weak laptop would lose its map each time.
- **Every open says so** (`RetryNote`), for 45 s; in a game without trips too, beside the top bar's notice.
- **The button** is on this note and on memory's, once the game is ready: it saves, clears the plain drawing, the tab's core cap and its intercity mark, and reloads.

| Key | Where | Text | |
|---|---|---|---|
| `retryNote.graphicsPlain` | note, bottom of the map, in any game | The map's graphics stopped working, so the map is now drawn in lower quality. | new, her OK |
| `retryNote.useSettings` | button on the notes | Reload with my settings | new, her OK |

## 3. Lost while opening, or in play
- **The same either way.** The screens and their texts stay: refused, the full screen (game saved, reload from the browser's menu); lost only, the paused notice with Save and reload.
- It is stored **when a visible page loses its map**, not 6 s later, so a player who reloads at once gets it too. A map that comes back takes back only what this page's loss stored. A map lost behind a hidden tab counts once it is still gone 6 s after the player is back.

## 4. The counts
`graphics context refused (recalculating, again)`. New is "recalculating" (`solving()` in game/demand.ts, trips calculated again after an edit; "calculating" stays the first time, "game" means
idle). Still one line a page, no server change; the privacy page's "one line about the error" covers it. It tells whether losses come while calculating.
- **The kept line also names the card and the pixel ratio.** Both are read at each start that gets graphics (`noteRenderer`) and kept in the record, so a page refused at the start can say them ("no context, before: ...").
  It is the ratio the map is drawn at, which the privacy page's text already allows; before a loss that is the screen's own, at most 2 on a small device.

## Does everything follow ratio 1? (by reading)
- **Follow already:** the map (`pixelRatio`), the track, train, demand and face canvases (`sizeCanvasLike`, `fitSparse`), the stored track picture, the station picture (`drawSnapshot`), ripples. Phones run so today, 3 drawn at 2. **Clicks** are worked out in CSS px (`clientX` minus the box), never from the canvas's pixels, so nothing changes.
- **Don't follow:** the schematic (diagram/view.ts `paintNow`) and the line tool's band (toolMarks.ts) read `devicePixelRatio`. Both get the plain ratio, only after a loss, so a phone's schematic stays as sharp as now. **Stay sharp on purpose:** the schematic saved as a picture (its own size), bullets, charts and thumbnails (small).

## Steps for the builder
1. **graphicsInfo.ts:** the record becomes `{build, plain, card, ratio, line}` beside master's `slot` and `calc`, which stay until T-7765. `plain` replaces `refused`: set at any
   loss and at a refused start, put back when the map comes back. `cappedPixelRatio` moves here from deviceMemory.ts (which the workers load): 1 after a loss, `min` with the screen's own, else as now.
2. **loading.ts:** set in `noteLoss`, put back on the last canvas back; "recalculating" from `solving()`. **oomRetry.ts:** `useMySettings()` is the button (`plain`, `forgetPoolCap`, `restoreMarket`).
3. **RetryNote.tsx:** the note and its button, due only when no other retry note is. The schematic and the line tool's band take the plain ratio.
4. Strings, counts, docs, tests. One changelog item: "after the map's graphics stop working, the map is drawn in lower quality".

## Readers and owners
- `graphicsRefusedBefore` (now plain drawing): crashCount.ts:60; overlay.ts:32; StartMenu.tsx:93. `cappedPixelRatio`: mapView.ts:45; ripple.ts:140 -> owner graphicsInfo.ts. `watchGraphics` and `graphicsLossPlace` are also in demandKept.test.ts:158-160
- **Deletes:** `refused` and `noteGraphicsRefused` (now `plain`); `cappedPixelRatio` in deviceMemory.ts.

## Done
- `npm run test:ts --prefix trainworld/app src/game/oomRetry.test.ts`, `npm run test:ts --prefix trainworld/app src/game/crashCount.test.ts`,
  `npm run test:ts --prefix trainworld/app src/workers/demandKept.test.ts`, `npm run check --prefix trainworld/app`, `node trainworld/checks/i18n.mjs`, `node trainworld/checks/gates.mjs --change fix`
- **Expected results that change.** crashCount.test: "recalculating"; any loss is kept as plain, with card and ratio.
- **New cases:** after a first loss `cappedPixelRatio` is 1 on a ratio 2 screen and 0.8 on a 0.8 one, null again after the button; a map that comes back leaves the record as it was; a refused start reports the last card and ratio.
- **One game run, no weak laptop needed:** a throwaway script from `artifacts/trainworld/scratch/t7628/game.mjs`, which calls `WEBGL_lose_context.loseContext()` on every canvas in the page (such a loss never comes
  back by itself; `restoreContext()` brings it back) and makes `getContext` refuse. Desktop user agent, `navigator.deviceMemory` 4, `deviceScaleFactor` 2, the typical save in a slot, a **new tab each time** (as after closing the browser):
  lose in play without refusing -> notice, Save and reload -> same settings at ratio 1, the note, a click on a station and on the schematic still selects it; lose, then restore -> plays on, record unchanged; the button -> whole again.
- It proves the map is drawn plainly, not that it saves a real laptop. Only the next release's counts can; T-7628 keeps the goal of 4 per 1,000 plays.

## Size, risks
- **40 minutes, one landing.** Any builder; not track work. A phone keeps today's two-loss rule until T-7765.
- Edit time: none. Derived state: none. Track rules: 0 added, 0 removed. Goals: none less true (Performance 2 is about a game on the player's own settings).

## Production files
- trainworld/app/src/map/graphicsInfo.ts#GraphicsRecord#noteGraphicsRefused#noteRenderer#rendererText, trainworld/app/src/map/webgl2.ts#webgl2State, trainworld/app/src/workers/deviceMemory.ts#cappedPixelRatio
- trainworld/app/src/map/mapView.ts#createMap, trainworld/app/src/map/overlay.ts#msaaHere, trainworld/app/src/map/toolMarks.ts, trainworld/app/src/diagram/view.ts, trainworld/app/src/ui/ripple.ts, trainworld/app/src/ui/StartMenu.tsx#LOGO
- trainworld/app/src/game/loading.ts#watchGraphics#armGraphicsTimer#noteLoss#onGraphicsLoss#GraphicsPlace, trainworld/app/src/game/oomRetry.ts, trainworld/app/src/main.ts#onGraphicsLoss, trainworld/app/src/ui/RetryNote.tsx#*
- trainworld/app/src/game/crashCount.ts#graphicsLine#startCrashCount, trainworld/app/src/game/crashCount.test.ts#*, trainworld/app/src/game/oomRetry.test.ts#*
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json, trainworld/docs/ui-panels.md

VERDICT: simplest
