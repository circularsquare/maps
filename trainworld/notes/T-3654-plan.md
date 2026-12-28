# T-3654 Draw on the map

**Call made mid-build, 12-28 08:23 (orchestrator, answering t3654's question 1):** Add sim/save-levels/T-3654.level now: the level is a count, so there is no number to take and nothing to wait for. Go on to the finished code with all your checks, then report 'Code written'. The rebase over maglev comes after the review; maglev brings its own level file, and yours simply counts on top. Question: "Save level is BASE plus a count of sim/save-levels/*.level here, no number to allocate. I am leaving that file out pending your announced rebase per brief. Will you trigger it in this run or should I deliver code written with the level and final checks deferred until review? I would add T-3654.level at rebase then run full landing checks."

**Call made mid-build, 12-28 08:39 (orchestrator, to t3654):** Review by Neon: model simple and clean, three findings, all to be fixed after checking them against the code (artifacts/trainworld/review/t3654-T-3654-code-written-neon.md). (1) A drawing is an edit like any other for saving: markEdited(), and the empty-new-game guard in autosave also counts drawings; the rule to hold is that whatever the player made is saved, in the slot and the cloud. (2) Drawings read from a file are cleaned on open: a line that isn't well formed is dropped, and the cap holds. (3) The notice becomes 'No room for more drawings.' Also the two minor notes. A test for (1) and (2) where the existing ones are, no new file if one fits. Then the rest of your list: held saves, one game run through the player's path (draw, erase, clear, undo, redo, Esc in a stroke, hide in Settings, save and open again, a new game with only a drawing survives a reload; fare zones drawn as before with mouse and touch), and the pictures into artifacts/trainworld/scratch/t3654/: in use light, in use dark, the picker open, hidden, a phone. Start your own page server on a free port (pickFreePort). Leave the full Rust suite: it runs on GitHub after the rebase over maglev, which I do. Every string old -> new again in the report. Fate: done.

**Anita, 12-27: "yes this seems fine, though there should be a color picker not just 4 colors."** Lines only, the pencil there from the start, drawings left out of Community. T-3654-check.md's findings are in.

## For Anita: what it would be

**A pencil for the map.** You draw freehand lines on the ground to sketch where things could go, before building anything. Drawings cost nothing, trains ignore them, and they stay at their place on the map
when you zoom and pan. They lie under your tracks, a bit see-through, so they don't look like track.

**What you can draw:** freehand lines in any color, all one thickness. You choose the color with the same picker the lines have, with your own palette in it.

**Left out to start with:** text, straight lines, arrows, filled areas, pictures, thickness, and drawings on the schematic map (its shape changes as you build, so a drawing would no longer fit).
A blueprint already does the exact version: real track at real prices. The pencil is for the rough idea before that.

**Where the button is:** a small pencil beside the search button at the map's upper left. Clicking it opens a small bar at the place the other tools' bars open: the color, eraser, undo,
clear. It starts on red, and after that on the color you used last. Esc or the pencil again puts it away, and the drawings stay.

**Hiding it:** Settings, under Show, gets a "Drawings" checkbox. Unticked, the drawings and the pencil are both gone. Nothing is deleted.

**Erasing:** drag the eraser across a line and the whole line goes. Clear removes all of them. Undo (Ctrl+Z while the pencil is out) brings back whatever you did last, a Clear too. With the pencil away, Ctrl+Z
undoes track as always.

**Saving:** drawings are saved with the game, so they are there on your other computer, and in a save file you send to a friend. They add little: about 14 KB for 100 lines (my estimate from made-up
lines), next to about 110 KB for a typical player's save. There is a limit of roughly 1,000 long lines.

**Community:** when you share a network there, your drawings stay behind. With a pencil, people will also draw things nobody wants to see, and Community has only the report button, which works after others have already seen it.

## What the game has that is close

- **Blueprints:** real track with its rules and prices. Drawings must not touch that model.
- **Fare zones tool** (`map/fareZoneTool.ts`): the same hand movement, a freehand loop on the map with one finger or the left button. Its pointer code is what this tool needs.
- **Search** only moves the camera: I found no pin that stays. **The schematic** places its labels itself; I found no way for a player to move them.

## Rule

A drawing is a list of lines on the ground that belongs to the game. Only the pencil changes it, and nothing that calculates reads it.

## Change

1. **`game/drawings.ts` (new):** the signal `drawings` (list of lines, each `[color, lng, lat, dlng, dlat, ...]`: the color as one whole number, 0xRRGGBB, by `palette.ts#hexInt`, the rest in whole 1/100,000 degrees, about 1 m), `erasing`, and
   `addLine`, `eraseAt`, `clearAll`, `undoDrawing`, `redoDrawing`. The past is a list of earlier lists, the last 50, for this session only and emptied when a game opens. The first point is stored
   in full and the rest as steps. Over 50,000 points in all, a new line isn't kept and the player is told.
2. **`map/dragDraw.ts` (new), taken out of `fareZoneTool.ts`:** the left button or one finger draws, the right or middle button and two fingers move the map, a second finger ends the drawing.
   Today it is `holdTouchPan`, `fingers`, `pan` and the start of `onDown`/`onMove`/`onUp`. The fare tool uses it too, so there is one copy.
3. **`map/drawTool.ts` (new):** with the tool on, a finished line is thinned to points that matter by 1 px at the zoom it was drawn at. The eraser takes the lines within 8 px. Drawing itself is
   MapLibre's: one GeoJSON source and line layer under the network, as `realNetwork.ts#showReach` has, plus a second small source for the line in hand, so the long list isn't sent again while drawing. The color is each line's own property. Width 3 px, opacity 0.7. It is put back on `style.load`. `cancel()` drops the line in hand.
4. **`game/ui.ts`:** `Tool` gets `"draw"`, `display` gets `drawings: true` and `drawColour: LINE_PALETTE[0]` (#d7263d, red). `display` is kept in the browser, so the last color is remembered there, for every game; it isn't part of the save. Unticking "Drawings" with the pencil out puts the pencil away.
   **`palette.ts`:** `CLICK_MODE_COLOURS` needs a `draw` entry. **`mapView.ts`:** `"draw"` joins the tools that turn off right-drag rotation. **`main.ts`:** Esc drops a line in hand first, then leaves the tool; the two places that leave clicks to a tool's own handler (`"blueprint"`, `"fares"`) take `"draw"` too, and Ctrl+Z / Ctrl+Y go to the drawing while it is the tool.
5. **`ui/DemandSelector.tsx`:** the pencil in `.map-find`, not while viewing someone else's network. **`ui/ToolBar.tsx`:** `DrawBar`: a button showing the color, which opens the game's own `ColourPicker` (`ui/ColourPicker.tsx`, the one for lines and groups, unchanged) under the bar, then eraser, undo, clear. Choosing a color ends erasing. **`ui/SettingsTab.tsx`:** the checkbox.
6. **Saving:** header field `drawings?: number[][]`, listed in `HEADER_FIELDS` and left out when there are none. A new game and a fresh real network start with none. The page posts the list after each change (`kind: "drawings"`), the clock worker keeps it as it keeps `guide` and marks the save dirty. The worker sends
   it to the page **once, when a game opens** (`clockMain.ts`, beside `diagramCities`), in a message of its own and never in the money message, which goes out all the time.
7. **`sharedSave.ts`:** `FIELDS` gets its shape. `forShare` and `copyFromShare` both drop it, so a file made by hand can't bring drawings in either.
8. **Docs:** a short section in `docs/ui-map.md`, the header field in `docs/architecture.md`, the new files in `docs/code-map.md`.

An older build refuses a save that has drawings as one from a newer version (`headerUnread`), so it can't lose them. Saves without drawings open there as before.

**Edit time:** none, no track edit reads or writes it. **Derived state:** the map's source, made from `drawings` whole. **Deletes:** the pointer code in `fareZoneTool.ts` that moves to `dragDraw.ts`.

## Player text (all new, except where marked)

| Where | Text |
|---|---|
| pencil button, hover | Draw on the map |
| bar: color button | Color |
| bar | Eraser |
| bar | Undo, with hover "Undo (Ctrl+Z)" (reused) |
| bar | Clear (reused) |
| Settings, Show | Drawings |
| notice at the limit | No room for more drawings. Erase some first. |

Changelog, one item, area schematic (the map): "you can draw on the map".

## Checks (budget row: app logic, with the save checks near it)

`npm run check --prefix trainworld/app` and `node trainworld/checks/gates.mjs`. One new small test, `game/sharedSave.test.ts` (there is none today): a save with drawings goes up and comes down without them, since a slip there would publish them unseen. One game run: draw three lines in two colors, erase one, undo, clear, undo, reload, and the three are
there; then one loop with the fare zones tool, since its pointer code moved. One screenshot, over dense track.

## Stop if

- The fare tool can't share the pointer code without a switch for each tool inside it: leave it as it is and report.

**Model:** Opus (the bar's look and the shared pointer code are open calls). **Order:** t5900 has committed changes in `sharedSave.ts` and `SettingsTab.tsx`, t7883 in `saveFile.ts`; after both.

## Production files

- `trainworld/app/src/game/drawings.ts` (new)
- `trainworld/app/src/map/dragDraw.ts` (new)
- `trainworld/app/src/map/drawTool.ts` (new)
- `trainworld/app/src/map/fareZoneTool.ts#FareZoneTool`
- `trainworld/app/src/game/ui.ts#Tool`
- `trainworld/app/src/game/palette.ts#CLICK_MODE_COLOURS`
- `trainworld/app/src/map/mapView.ts`
- `trainworld/app/src/game/sharedSave.test.ts` (new)
- `trainworld/app/src/game/sharedSave.ts#FIELDS#forShare#copyFromShare`
- `trainworld/app/src/main.ts`
- `trainworld/app/src/ui/DemandSelector.tsx#MapTopLeft`
- `trainworld/app/src/ui/ToolBar.tsx#MapToolBar`
- `trainworld/app/src/ui/SettingsTab.tsx`
- `trainworld/app/src/ui/style-main.css`
- `trainworld/app/src/workers/saveFile.ts#SaveHeader`
- `trainworld/app/src/workers/protocolEdits.ts`
- `trainworld/app/src/workers/protocolState.ts`
- `trainworld/app/src/workers/clockClient.ts`
- `trainworld/app/src/workers/clock.worker.ts`
- `trainworld/app/src/workers/clockState.ts`
- `trainworld/app/src/workers/clockMain.ts`
- `trainworld/app/src/workers/clockSaveOpen.ts`
- `trainworld/app/src/workers/clockFollowUpOrder.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-map.md`
- `trainworld/docs/architecture.md`
- `trainworld/docs/code-map.md`
