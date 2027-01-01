# T-8737 plan: players adjust their schematic map by hand

Written 2027-01-01. Paths are under `trainworld/`. No code was changed. Nothing here differs from what Anita asked for,
except that nudging water comes after the first version (Questions). Picture: `../artifacts/trainworld/review/schematic-edit.png`.

## What players do and ask for

Counted in the feedback inbox, the board's grouped asks and the Discord messages held on disk (back to about 16 Nov).

| Adjustment | People who ask | Today |
|---|---|---|
| Move station names | 1 | no |
| Move stations and lines | 1 (the same person) | no |
| Key (legend), mostly for the saved picture | 1 (the same person), and 1 who drew one by hand | no |
| Font; station symbols such as ticks; icons for airports and landmarks; lines marked closed or planned (one each) | 1 (the same person) | no |
| Save as SVG | 2 | T-8627 |
| Hide lines | 3 | built |
| Line symbols at line ends | 2 | T-5139 |
| Lines of one group or branch drawn as one | 2 | no |
| A line's color on the schematic only | 1 | no |
| Hide the transfer labels; names inside a complex; a denser map | 1 each | no |
| Faults a hand tool would mend: lines far from their real place, stations too close, a split that rejoins wrongly, a wrong loop at a terminal | 4 or 5 | no |

Nine or ten people post saved schematics. One of them is clearly edited in an image app: a Boston map posted before and after the player
added line symbols at the ends of lines and a key (each line's symbol, name, ends, hours and how often it runs)
(`../artifacts/trainworld/feedback/discord/general/1584583663536967883-1-Boston_diagram_with_key.png`). The symbols are in the game
since T-5139, the key isn't. The other posted maps look unedited at thumbnail size. What people who draw transit maps change by hand (from general knowledge): where
lines bend, even station spacing, a name's side and line breaks, the order of lines side by side, color and width,
what is left out, simpler water, a title and a key.

## How the layout is made today

- **Takes in**: stations (one point per station complex), which lines run between them, colors, hidden modes, chosen
  cities, and names with their widths. The clock worker makes it only while the schematic is open (`clockPost.ts#postDiagram`).
- **Solved** in its own worker (`workers/diagram.worker.ts`), once per region: the country is stretched so busy areas get
  room (`sheet.ts#rubberSheet`); each stretch between junctions becomes one straight run or one bend at 0, 45 or 90
  degrees (`layout.ts#layoutDiagram`); coast and borders are carried with the stations (`sheetLines.ts#sheetMap`);
  then the drawing (`draw.ts#drawing`) and the names (`names.ts#placeNames`).
- **Kept between rebuilds**: nothing but whole regions whose stations, lines and names are all unchanged (`regions.ts#regionSig`).
  One new station lays its whole region out again from scratch, and other stations may move.
- **Time**: New York with 855 complexes 5.3 s and all Japan 38 s before the last round of speedups (notes/T-2589.md, one core).
  Measured 2027-01-01 on the typical save, one core: its Japan region (542 stations) about 3.1 s to lay out, and only 0.11 s for the
  drawing and 0.09 s for the names. So a nudge that skips the layout is answered in about 0.2 s. Not measured on the big save.
- **Saved picture**: PNG or SVG of the whole map in the current theme, from the same painters as the screen. SVG has one
  group per kind (water, borders, cities, lines, stations, names, symbols). Anything kept in the layout or the
  names is in both files and in Community pictures with no extra work.

## What an adjustment is

| | (a) hints the solver respects | (b) a frozen copy | (c) offsets on the finished layout |
|---|---|---|---|
| Player adds a station | whole region solved again, pinned places hold, the rest shifts | missing until the player starts over | whole region solved again, offsets land on a different base |
| Moves track | as above | copy is out of date | as above |
| Deletes a line | as above | the line stays drawn | as above |
| Our program changes in an update | the map changes around the pins | unchanged | adjusted places go wrong |
| Tidy angles | fails when pins disagree, so some nudges are refused | the player's job | break at once |
| Wait after a nudge | seconds | none | none |
| Undo | slow, same solve | easy | easy |
| Save size | small | whole drawing, hundreds of KB | small |

**Pick: keep the places, keep the network live.** From the first move of a station, that map keeps the place of every
station on it. The network still decides which stations and lines exist. This takes (b)'s steadiness without its staleness.

**Invariant: on an adjusted map a station stays where it was last drawn until the player moves or resets it, and everything
else (lines, bends, water, names) is worked out from those places.**

Nothing simpler works: storing only moved stations is (c), since the others are solved afresh on each network change.

- **Tidy angles hold by construction.** A stretch of line is never stored. Two stations in line at 0, 45 or 90 degrees get a
  straight line, any other two get one bend (which of the two bends is kept if the player flips it). No nudge is refused.
- **New station**: on a line between two kept stations, it goes on the drawn path between them, at its share of the way.
  Anywhere else, it takes the automatic place, shifted as its nearest kept neighbors are shifted. Then it is kept too.
- **Moved track**: nothing moves. **Deleted line**: it goes, the rest stays. **Deleted station**: its place goes unused and is
  dropped at the next adjustment. Undoing the deletion brings the place back.
- **Update with a new layout program**: an adjusted map doesn't move. Others get the new layout.
- **Regions that join**: the one with more kept stations stays, the other shifts as a block. Regions that split keep their places.
- **Older saves**: no field, automatic map. A save opened in an older build loses the adjustments and nothing else.
- **Never the network**: places are only read by the diagram worker, after the clock worker has finished the edit.

**Matching stations**: a record is keyed by the station's place on the ground, never its id. Saves renumber node ids
(`sim/src/track/save.rs`), and a new station takes the lowest free id, so an id could hand a deleted station's place to another.
A record belongs to the nearest station without a nearer record, within 500 m (a proposed figure: a platform added to a
complex moves its middle by tens of metres). Name records and place records use this one function.

## Landings

| | What the player gets | Minutes |
|---|---|---|
| L1 | Adjust mode; drag a name to any of 8 sides; undo, redo, reset; in the save and the pictures | 60 |
| Key | A key on the saved picture: each line's symbol, name and ends | 75 |
| L2 | Kept places in the worker and the save, rule for new stations (no control yet) | 75 |
| L3 | Drag a station with guide lines; reset one or all | 75 |
| L4 | Drag a stretch of line; flip a bend; move several at once; arrow keys; phone | 80 |

All five are the first version, about 6 hours of builder time. The key needs its own short design and picture first. Similar tasks: T-3654 (drawing on the map, 515 lines) and
T-8627 (SVG, 344 lines, 40 minutes of agent time before landing). L2 is the risky one: its plan needs a second check.

Later, each on its own: nudging water (a kept ground point given to `sheetMap` beside the stations, 60); a title on
the picture (30); order of lines side by side (30); rewording or hiding a name on the map only; a line's color or
width on the schematic only; free angles; ticks for stations.

### How the tools work (L1 to L4)

- **Mode**: a pencil button in the schematic's top row. While on, the bar used for drawing on the map shows Undo, Redo and Reset.
  Esc cancels a drag, then clears the selection, then leaves the mode, then closes the schematic.
- **Station**: drag. It snaps to lines at 0, 45 and 90 degrees through its neighbors (drawn as thin guides) and to half steps
  of the spacing between lines. Lines to its neighbors redraw as it moves. On drop the region is drawn again with its names.
- **Stretch of line**: drag it sideways. Every station on that straight run moves together, and the runs at each end get longer or shorter.
  A click on a bend flips it to the other side.
- **Several**: Shift+click adds or removes, Shift+drag draws a box. Dragging one moves all. Arrow keys move half a step.
- **Phone**: tap picks a station and adds it to the pick, dragging a picked one moves all, dragging empty map pans, two fingers zoom.
- **Reset** acts on what is picked, or the whole map when nothing is. A reset station goes where the rule for new stations puts it.
- **When an adjustment can't be kept**: only when its station is gone. No notice is shown.
- **Water** follows the stations as now. It is redrawn in the background when the player leaves the mode (the carry takes seconds).

## Landing 1: move names

One record per moved name: ground place and one of `names.ts`'s 8 directions. It is shared by every choice of cities, since a side is
relative to the station. (Places in L2 are per choice: each choice has its own layout.)

- `app/src/game/undoStack.ts` (new) `#undoStack`: past and future of a value, 50 steps, as `drawings.ts` has now.
  `drawings.ts` moves onto it, so there is one copy.
- `app/src/game/schematicNames.ts` (new) `#schematicNames #takeSchematicNames #moveName #resetNames #undoNames #redoNames #adjusting`:
  the records as a flat number list (lng and lat in 1e-5 degrees, direction), the mode signal, the stack. A load empties the stack.
- `app/src/diagram/keptPlaces.ts` (new) `#matchGround`: records to graph nodes by the rule above, from the graph's `x`, `y`, `mid`,
  `origin` and `k`. Nearest pairs first, so the answer doesn't depend on order.
- `names.ts#placeNames` takes an optional kept direction per node. Such a node has only that direction's candidates. At
  levels above `faint` it is placed before all others and is always drawn, at the lowest lift clear of lines, else unlifted. At
  faint levels it takes its usual turn. Without kept directions the result is what it is now.
- `diagram.worker.ts`: the graph message carries the directions; a new `names` message places names again from `shown`, with no layout.
- `view.ts#startDiagramView`: in the mode, a press on a name (`nameAt`) starts a drag. The view draws that name at the nearest of
  the 8 places around the pill as the pointer moves, and on drop sends `names` for that region. A press elsewhere pans as now.
  `canvasGesture.ts#canvasGesture` gets an optional end-of-drag handler.
- `DiagramButton.tsx#DiagramTopLeft`: the toggle. `ToolBar.tsx#DrawBar`'s row is the pattern for the bar.
- `main.ts`: Ctrl+Z, Ctrl+Y and Esc go to the mode while it is on, beside the pencil's branch.
- Save: header field `schematicNames`, message `schematicNames` both ways, class "flush" and "change" as `drawings` has.
  Unlike drawings it goes with a shared copy.

**Stop rule**: stop and report if with no records any name of the typical save's schematic is placed differently from master,
or if a name can't be placed again without running the layout.

### Readers and owners

| Thing | Read or written at | Owner |
|---|---|---|
| `placeNames` | `diagram.worker.ts:178` (share), `:202` (screen) | `names.ts` |
| `nameAt` | `view.ts:1314` | `names.ts` |
| `canvasGesture` | `view.ts:1385`, `map/regionMap.ts:266` (passes no new handler) | `canvasGesture.ts` |
| Undo of drawings | `main.ts:1112`, `ui/ToolBar.tsx:35`, `:453`, `clockClient.ts:1219` | `undoStack.ts` (new) |
| Header field, pattern `schematic` and `drawings` | `saveFile.ts:182`, `:411` (key table), `clockSaveOpen.ts:54` (write), `:424` (read), `clockState.ts:351`, `sharedSave.ts:58`, `:72` (key table) | `clockState.ts` |
| Message to the page | `protocolState.ts:1019`, `clockMain.ts:957`, `clockClient.ts:1218` | `clockMain.ts` |
| Message to the worker | `protocolEdits.ts:458`, `clock.worker.ts:1050`, `clockFollowUpOrder.ts:86`, `:122` | `clock.worker.ts` |

`saveFile.ts#currentZones` needs nothing: the records are places, not zone ids.

## Deletes

- `app/src/game/drawings.ts`: its own `past` and `future` and the bodies of `undoDrawing` and `redoDrawing`, replaced by `undoStack`.

## What the player will see

A pencil button joins the schematic's top row. With it on, names can be dragged to any side of their station, and other
names make room. Ctrl+Z takes back the last move and Reset puts every name back. The names stay put after
saving, after building more, and in saved pictures and Community.

Strings, all new unless marked: "Adjust map" (button hover), "Undo" and "Redo" (reused), "Reset". Changelog: area `schematic`,
"Move station names on the schematic."

## Edit time

No work is added to an edit. The clock worker holds the list and writes it with the save: no scan, no cache skipped. Matching is
one pass over a region's stations, only while the schematic is open. In L2 a region whose stations are all kept skips the layout solve.

## Derived state

L1: none stored. Which station a record belongs to is worked out at each graph. L2: none beyond the places, since bends and water
are worked out again.

Size: about 20 characters a record. All 690 stations of the typical save would be about 14 KB before packing.

## Track rules and goals

No rule row in docs/track-rules.md is added or removed. Stops and waypoints are not touched. Goals: none further away.

## The picture

A real player's New York from the typical save. The moved lines, pills and names were drawn by the game's own `drawing` and `placeNames`
from places moved by the rule in this plan. The guides, pointer, name boxes, pencil button and bar are mock-up.

## Questions

- Keep the whole map still from the first station moved, or only the stations moved? (whole map)
- Names first, then stations and lines? (yes: about an hour, and useful alone)
- Separate adjustments for each choice of cities? (yes for stations and lines, since each choice has its own layout; names are shared)
- Nudging water: first version or later? (later: it already follows the stations)
- A key on the saved picture: first version too? (yes, right after names)

## Not asked for

- Redo and Reset buttons: should they be there beside Undo? (yes: the drawing tool has Undo and Clear)
- Should Community pictures use the adjusted map? (yes, it is the map the player made)

## Production files

- `trainworld/app/src/game/undoStack.ts#undoStack` (new)
- `trainworld/app/src/game/schematicNames.ts#schematicNames#takeSchematicNames#moveName#resetNames#undoNames#redoNames#adjusting` (new)
- `trainworld/app/src/diagram/keptPlaces.ts#matchGround` (new)
- `trainworld/app/src/game/drawings.ts#takeDrawings#change#undoDrawing#redoDrawing#canUndoDrawing`
- `trainworld/app/src/diagram/names.ts#placeNames`
- `trainworld/app/src/diagram/view.ts#startDiagramView`
- `trainworld/app/src/map/canvasGesture.ts#canvasGesture`
- `trainworld/app/src/workers/diagram.worker.ts#onSheet#liteLayout`
- `trainworld/app/src/workers/clock.worker.ts#schematicNames` (new handler in the message table)
- `trainworld/app/src/workers/clockMain.ts#*` (one message sent beside `drawings`; top-level code)
- `trainworld/app/src/workers/clockClient.ts#saveSchematicNames` (new, and one case beside `drawings`)
- `trainworld/app/src/workers/clockState.ts#cs`
- `trainworld/app/src/workers/clockSaveOpen.ts#header#loadGame`
- `trainworld/app/src/workers/clockFollowUpOrder.ts#CLOCK_MSG_CLASS#MAP_CHANGE`
- `trainworld/app/src/workers/protocolEdits.ts#ToClock`
- `trainworld/app/src/workers/protocolState.ts#FromClock`
- `trainworld/app/src/workers/saveFile.ts#SaveHeader#cleanSchematicNames` (the second is new)
- `trainworld/app/src/game/sharedSave.ts#FIELDS`
- `trainworld/app/src/ui/DiagramButton.tsx#DiagramTopLeft#AdjustBar` (the second is new)
- `trainworld/app/src/main.ts#*` (key handler; top-level code)
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/app/src/diagram/names.test.ts` (new)
- `trainworld/app/src/game/sharedSave.test.ts`
- `trainworld/docs/ui-diagram.md`
- `trainworld/changelog/next.json`

## Done

- `npm run check --prefix trainworld/app`
- `node trainworld/checks/ts-test.mjs trainworld/app/src/diagram/names.test.ts` (new; its comment cites ui-diagram.md "Names"). It must
  show: a kept direction is used at every level above `faint` even where it overlaps; no records gives the same plan as before; a
  record follows its station when the ids change and is not given to a different station built elsewhere. Small graph as in `graph.test.ts`.
- `node trainworld/checks/ts-test.mjs trainworld/app/src/game/sharedSave.test.ts`: names go with a shared copy, drawings still don't.
- One `play.mjs` run on the typical save (`checks/player-saves.json`): open the schematic, drag one name to the other side,
  Ctrl+Z, Ctrl+Y, reload, one screenshot with the name where it was dropped. No benchmark (budget row: App logic).

Estimate 60 minutes. Builder: Claude Opus or Codex Astra for L1, L3 and L4 (app work), Opus for L2. Gemini Neon isn't needed: no track work.

VERDICT: simplest

## The orchestrator's calls (01-01)
Each set of cities has its own station and line adjustments, moved names are shared; Community pictures show the adjusted map; the key gets its own short design. With Anita: whether the whole map holds still, and water after the first version.
