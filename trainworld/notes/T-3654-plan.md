# T-3654 Draw on the map

## For Anita: what it would be

**A pencil for the map.** You draw freehand lines on the ground to sketch where things could go, before building anything. Drawings cost nothing, trains ignore them, and they stay at their place on the map
when you zoom and pan. They lie under your tracks, a bit see-through, so they don't look like track.

**What you can draw:** freehand lines in four colors (red, orange, green, blue), all one thickness.

**Left out to start with:** text, straight lines, arrows, filled areas, pictures, thickness, and drawings on the schematic map (its shape changes as you build, so a drawing would no longer fit).
A blueprint already does the exact version: real track at real prices. The pencil is for the rough idea before that.

**Where the button is:** a small pencil beside the search button at the map's upper left. Clicking it opens a small bar at the place the other tools' bars open: four colors, eraser, undo,
clear. Esc or the pencil again puts it away, and the drawings stay.

**Hiding it:** Settings, under Show, gets a "Drawings" checkbox. Unticked, the drawings and the pencil are both gone. Nothing is deleted.

**Erasing:** drag the eraser across a line and the whole line goes. Clear removes all of them. Undo (Ctrl+Z while the pencil is out) brings back whatever you did last, a Clear too. With the pencil away, Ctrl+Z
undoes track as always.

**Saving:** drawings are saved with the game, so they are there on your other computer, and in a save file you send to a friend. They add little: about 14 KB for 100 lines (my estimate from made-up
lines), next to about 110 KB for a typical player's save. There is a limit of roughly 1,000 long lines.

**Community:** when you share a network there, your drawings stay behind. With a pencil, people will also draw things nobody wants to see, and Community has only the report button, which works after others have already seen it.

**Questions**
1. Lines only at first, or short text labels too? I'd do lines only: text needs its own typing, moving and sizing, and it is the part most likely to be misused if drawings are ever shared.
2. Leave drawings out of Community? I'd leave them out. They can be let in later; taking them out again is harder.
3. Is the pencil there from the start, or only after ticking "Drawings" in Settings? I'd have it there from the start, since few people would find a checkbox. It is one small button.

## What the game has that is close

- **Blueprints:** real track with its rules and prices. Drawings must not touch that model.
- **Fare zones tool** (`map/fareZoneTool.ts`): the same hand movement, a freehand loop on the map with one finger or the left button. Its pointer code is what this tool needs.
- **Search** only moves the camera: I found no pin that stays. **The schematic** places its labels itself; I found no way for a player to move them.

## Rule

A drawing is a list of lines on the ground that belongs to the game. Only the pencil changes it, and nothing that calculates reads it.

## Change

1. **`game/drawings.ts` (new):** the signal `drawings` (list of lines, each `[color, lng, lat, dlng, dlat, ...]` in whole 1/100,000 degrees, about 1 m), `drawingMode` (a color or the eraser), and
   `addLine`, `eraseAt`, `clearAll`, `undoDrawing`, `redoDrawing`. The past is a list of earlier lists, the last 50, for this session only and emptied when a game opens. The first point is stored
   in full and the rest as steps. Over 50,000 points in all, a new line isn't kept and the player is told.
2. **`map/dragDraw.ts` (new), taken out of `fareZoneTool.ts`:** the left button or one finger draws, the right or middle button and two fingers move the map, a second finger ends the drawing.
   Today it is `holdTouchPan`, `fingers`, `pan` and the start of `onDown`/`onMove`/`onUp`. The fare tool uses it too, so there is one copy.
3. **`map/drawTool.ts` (new):** with the tool on, a finished line is thinned to points that matter by 1 px at the zoom it was drawn at. The eraser takes the lines within 8 px. Drawing itself is
   MapLibre's: one GeoJSON source and line layer under the network, as `realNetwork.ts#showReach` has, plus a second small source for the line in hand, so the long list isn't sent again while drawing. Width 3 px, opacity 0.7. It is put back on `style.load`.
4. **`game/ui.ts`:** `Tool` gets `"draw"`, `display` gets `drawings: true`. **`main.ts`:** the two places that leave clicks to a tool's own handler (`"blueprint"`, `"fares"`) take `"draw"` too, and Ctrl+Z / Ctrl+Y go to the drawing while it is the tool.
5. **`ui/DemandSelector.tsx`:** the pencil in `.map-find`, not while viewing someone else's network. **`ui/ToolBar.tsx`:** `DrawBar`. **`ui/SettingsTab.tsx`:** the checkbox.
6. **Saving:** header field `drawings?: number[][]`. The page posts the list after each change (`kind: "drawings"`), the clock worker keeps it as it keeps `guide` and marks the save dirty. The worker sends
   it to the page **once, when a game opens**, in a message of its own and never in the money message, which goes out all the time.
7. **`sharedSave.ts`:** `FIELDS` gets its shape. `forShare` and `copyFromShare` both drop it, so a file made by hand can't bring drawings in either.
8. **Docs:** a short section in `docs/ui-map.md`, the header field in `docs/architecture.md`, the new files in `docs/code-map.md`.

An older build that opens such a save drops the drawings when it next saves. No save level is added for that.

**Edit time:** none, no track edit reads or writes it. **Derived state:** the map's source, made from `drawings` whole. **Deletes:** the pointer code in `fareZoneTool.ts` that moves to `dragDraw.ts`.

## Player text (all new, except where marked)

| Where | Text |
|---|---|
| pencil button, hover | Draw on the map |
| bar: color buttons (screen readers) | Red, Orange, Green, Blue |
| bar | Eraser |
| bar | Undo, with hover "Undo (Ctrl+Z)" (reused) |
| bar | Clear (reused) |
| Settings, Show | Drawings |
| notice at the limit | No room for more drawings. Erase some first. |

Changelog, one item: "you can draw on the map".

## Checks (budget row: app logic, with the save checks near it)

`npm run check --prefix trainworld/app` and `node trainworld/checks/gates.mjs`. The existing test of `sharedSave.ts` gets one case: a save with drawings goes up and comes down without them. One game run: draw three lines, erase one, undo, clear, undo, reload, and the three are
there; then one loop with the fare zones tool, since its pointer code moved. One screenshot, over dense track.

## Stop if

- Anita answers a question differently: 1 changes the size of the task, 2 needs a moderation plan first.
- The fare tool can't share the pointer code without a switch for each tool inside it: leave it as it is and report.

**Model:** Opus (the bar's look and the shared pointer code are open calls). **Order:** t5900 has committed changes in `sharedSave.ts` and `SettingsTab.tsx`, t7883 in `saveFile.ts`; after both.

## Production files

- `trainworld/app/src/game/drawings.ts` (new)
- `trainworld/app/src/map/dragDraw.ts` (new)
- `trainworld/app/src/map/drawTool.ts` (new)
- `trainworld/app/src/map/fareZoneTool.ts#FareZoneTool`
- `trainworld/app/src/game/ui.ts#Tool`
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
- `trainworld/app/src/workers/clockSaveOpen.ts`
- `trainworld/app/src/workers/clockFollowUpOrder.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-map.md`
- `trainworld/docs/architecture.md`
- `trainworld/docs/code-map.md`
