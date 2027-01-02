# T-8737 plan: players adjust their schematic map by hand

**Call made mid-build, 01-02 05:49 (orchestrator, answering schemnames's question 1):** Right: leave the translations alone, noRail is red on master and T-8789 translates all new texts at once. Count it as master's and finish as you planned. Question: "T-8737: extra text-style check node trainworld/checks/i18n.mjs fails on tripInspector.noRail missing noWayBack in all 15 translations. Master has identical English for this key and identical translations, unrelated to my four new diagramButton keys. Should I leave these to localization and report Fate left per the failed test instruction, or count as a master issue and report done if landing checks pass? I recommend leaving translations alone and counting as master issue."

Written 2027-01-01, revised the same day after the check (notes/T-8737-check.md) and after Anita's answers (see "Anita's answers"). Paths are under `trainworld/`. No code was changed. Nothing here differs from what Anita asked for,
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

**Pick: keep the places, keep the network live, and give the player a "Tidy up the rest" button.** From the first move of a station, its
region keeps the place of every station in it. The network still decides which stations and lines exist. Nothing else moves by itself.
When building has made the map crowded, the player presses the button and everything they haven't moved is laid out again.

**Invariant: in an adjusted region a station stays where it was last drawn until the player moves, resets or tidies it, and everything
else (lines, bends, water, names) is worked out from those places.**

Nothing simpler works: storing only moved stations is (c), since the others are solved afresh on each network change.

- **Tidy angles hold by construction.** A stretch of line (between junctions, line ends and moved stations) is never stored. Its two ends get a
  straight line at 0, 45 or 90 degrees, else one bend (which one is kept if the player flips it). No nudge is refused.
- **Per region.** Only the region with the moved station is held. Other regions stay automatic.
- **New station, rule 1**: on a line between two held stations, it goes on the drawn stretch between them, at its share of the way. No layout.
- **New stations, rule 2**: any others. Each group of new stations joined by lines takes its places from the automatic layout as one block, moved
  so that the held stations it joins on to match (the mean, when it joins at several). The group keeps the spacing and angles the layout gave it.
- New places are stored once drawn, so the next change doesn't move them. This is not an undo step.
- **Moved track**: nothing moves. **Deleted line or station**: it goes, the rest stays. Its record is left unused, so undoing the deletion
  brings the place back.
- **Update with a new layout program**: an adjusted region doesn't move until it is tidied. Others get the new layout.
- **Older saves**: no field, automatic map. A save opened in an older build loses the adjustments and nothing else.
- **Never the network**: places are only read by the diagram worker, after the clock worker has finished the edit.

**Matching stations**: a record is keyed by the station's place on the ground, never its id. Saves renumber node ids
(`sim/src/track/save.rs`), and a new station takes the lowest free id, so an id could hand a deleted station's place to another.
A record belongs to the nearest station without a nearer record, within 150 m (proposed; was 500 m). Name records and place records
use this one function.

### The check's questions on the pick (landings 2 to 4)

**1. A new line across a held city whose stations can't move apart.** True, and the real weakness of holding still. The line is drawn, nothing is
refused, and lines that share a stretch go side by side (`draw.ts#besideShifts`). But the new line can pass close to stations it doesn't serve,
and wide bundles can touch their neighbors. Only the layout makes room (`layout.ts#separate`), so the player needs a way to run it: the
button. Without it, one early nudge would switch off automatic layout in that region for the rest of the game.

**2. A region that doubles in size.** Rule 2 places the new half as blocks, so it is tidy inside and joins on at the right places. Both halves are
in pitches (the spacing between lines), so their scales agree. A block that wraps round the old part, such as an orbital line, can overlap it:
the button again. Rule 2 does run the layout, so that wait is the same as today's, never longer. Rule 1, deletions and nudges don't run it.

**3. Two regions that merge.** A record carries the number of the drawing it belongs to, so two held regions aren't read as one frame. The one
with more held stations stays. The other moves as one block, shape kept, by rule 2's shift at the lines that join them. If only one was held, the other is
simply new stations. Different densities stay different, and the blocks can overlap: the button. At the next adjustment both get one number.
A region that splits keeps its places on both sides.

**4. A new station taking a deleted one's record.** 500 m was too wide: stations in dense cities are 200 to 450 m apart. At 150 m, a platform added to
a complex (tens of metres) still matches, and a station built at the next corner doesn't. A new station within 150 m of a deleted one does
take its record. That is wanted: it is nearly always a replacement, and its drawn place is the gap the old one left. A station moved
farther than 150 m counts as new, and rule 1 puts it between its neighbors, close to where it was. Records are no longer dropped at the
next adjustment, so undoing a deletion always finds its place. Only Reset and the cap (oldest first) drop them.

**5. Adding a city to the chosen ones.** A choice without adjustments starts from the moved stations of the choice the player came from, as if tidied
around them. After that it has its own. So adding Philadelphia to New York keeps New York's adjustments.

### The middle way compared

**What would be held**: each station the player has moved, and the station at the other end of each stretch of line leaving it (the next
junction, line end or moved station). Stations in between follow from those. Held stations joined by such stretches form a group.

**Tidy up the rest**: run the automatic layout; put each group, shape unchanged, where the layout has it (its middle on the mean of its stations'
automatic places); shift the other junctions and line ends with the nearest groups, weighted by nearness; place the
stations between them by rule 1. The solver itself isn't changed. Places next to a group can stay crowded. Reset those stations to free them.

| | Hold everything, no button | Lay the rest out again at each change | Hold everything, with the button (pick) |
|---|---|---|---|
| While building | nothing moves | unmoved stations move at every change | nothing moves |
| After a lot of building | crowded for good | tidy | tidy when the player asks |
| Wait after a nudge | redraw only | full layout | redraw only |
| New code | rules 1 and 2 | groups, and the shift | both |

**The middle way doesn't replace the pick, it completes it.** Until the button is pressed the rest must stand still anyway, so the places have to be
kept in both. A record gets one more mark: moved by the player, or only kept. The button forgets the second kind and reuses rules 1 and 2.
Laying the rest out at every change is rejected: a map the player has worked on would shift each time they build.

**For Anita**: the answer stays yes, the other stations hold still while you build. New: a "Tidy up the rest" button lays out everything you haven't moved.

## Landings

| | What the player gets | Minutes |
|---|---|---|
| L1 | Adjust mode; drag a name to any of 8 sides; hide a name and bring it back; undo, redo, reset; in the save and the pictures | 100 |
| Key | A key on the saved picture: each line's symbol, name and ends | 75 |
| L2 | Kept places in the worker and the save, rules 1 and 2, merged regions (no control yet) | 90 |
| L3 | Drag a station with guide lines; reset one or all | 75 |
| L3b | "Tidy up the rest"; a new choice of cities starts from the last one's moved stations | 50 |
| L4 | Drag a stretch of line; flip a bend; move several at once; arrow keys; phone | 80 |

All six are the first version, about 8 hours of builder time. L3 and L3b go out in the same update. The key needs its own short design and picture first.
Similar tasks: T-3654 (drawing on the map, 515 lines) and T-8627 (SVG, 344 lines, 40 minutes of agent time before landing).

**Before L2 is planned in detail, measure two numbers on the big save** (`checks/player-saves.json`), one core, its largest region:
1. **Time from drop to redrawn**: `drawing` plus `placeNames`, without a layout. It decides whether a whole region can be redrawn after each
   drop or only the stretches touched. The typical save's 542 stations take 0.2 s.
2. **What a fully held map adds to a save**: packed bytes, and the time added to writing it, since `header()` runs at every autosave. 4,000 made-up
   stations came to 122 KB, 53 KB packed (random places, so near the worst case).

Later, each on its own: nudging water (a kept ground point given to `sheetMap` beside the stations, 60); a title on
the picture (30); order of lines side by side (30); rewording a name on the map only; a line's color or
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
- **Reset** acts on what is picked, or the whole map when nothing is. A reset station goes where the rules for new stations put it.
- **When an adjustment can't be kept**: only when its station is gone. No notice is shown.
- **Water** follows the stations as now. It is redrawn in the background when the player leaves the mode (the carry takes seconds).

## Landing 1: move and hide names

Build it in two steps: moving, then hiding. Moving is complete by itself, so if the run gets long, stop after it and report.

One record per moved or hidden name: ground place and one number for its side and whether it is hidden. It is shared by every choice of cities, since a side is
relative to the station. (Places in L2 are per choice: each choice has its own layout.)

**Undo and mode** (page)
- `app/src/game/undoStack.ts` (new) `#undoStack`: past and future of one value, 50 steps, as `drawings.ts` has now: change, undo, redo, clear,
  and signals for whether undo and redo are possible. `drawings.ts` moves onto it, so there is one copy.
- `app/src/game/schematicNames.ts` (new) `#schematicNames #takeSchematicNames #moveName #resetNames #undoNames #redoNames #adjusting #pickedName #hideName`: the records
  as one flat list of threes: lng and lat in 1e-5 degrees, then the **side code**: 0 to 7 the direction, 8 the automatic side, plus 16 when hidden.
  Also the mode signal and the stack. `moveName` replaces the record matched to that station,
  else adds one at the end. The stack keeps its steps when the mode is left and empties on a load.
- **`adjusting` turns off** in `takeSchematicNames` (every load, and a refusal) and whenever `diagramShown` turns off.
- **Keys** (`main.ts`): only while `diagramShown.peek() && adjusting.peek()`. Ctrl+Z, Ctrl+Y and Ctrl+Shift+Z first call `view.ts#cancelNameDrag`, then
  undo or redo names. They never reach the network's undo, even with nothing left to undo. Esc cancels a drag if there is one, else drops the
  picked name, else leaves the mode. The next Esc does what it does today. The branch goes before the chain of Esc handlers.

**Matching** (page)
- `app/src/diagram/keptPlaces.ts` (new) `#matchGround`: records and one region's graph in, the record of each graph node out (-1 for none). Ground places
  come from `regions.ts#nodeLngLat`. It reads the region's own `graph` as the page holds it, never the worker's stretched one.
- **Grid**: records go in square cells 150 m wide (longitude scaled by the cosine of the latitude, wrapped at 180), and each station looks in its cell and the 8 around
  it. The pairs found are sorted by distance, then record, then node, and taken in that order while both are free. Work grows with stations plus
  records, never their product.
- The worker gets one side code per node, 8 where there is no record, and never sees records. "Directions" below means these codes.

**Placing** (`names.ts`)
- `#nameAnchor` (new, taken out of `placeNames`' candidate loop): the anchor on a pill for a direction. `placeNames` and the drag both use it.
- `#placeNames` takes an optional side code per node. With a side of 0 to 7, a node's candidates are only those of that direction, on its first pill; with 8 they are what they are now. At the levels above `faint`
  these nodes are placed before all others, each at its cheapest candidate that passes the tests, else its cheapest one regardless, so a
  moved name is always drawn there. At faint levels it takes its usual turn. With no directions the result is what it is now.

**Hiding** (the second step)
- **Where it is clicked**: in the mode, a click on a name picks it (`pickedName`, the station's graph key), and an outline is drawn round it. The bar then has a fourth button,
  "Hide name", or "Show name" when the picked name is hidden. Dragging a name picks it too. A click anywhere else drops the pick and does what it does today. The pick also
  goes when the mode ends, on a load, and when its station is no longer drawn.
- `#hideName` turns the hidden mark of the picked station's record on or off, adding a record with side 8 if it has none. A record left at a plain 8 says nothing and is removed.
  A hidden name keeps its side, so showing it puts it back where it was. Each click is one undo step. Undo, redo and Reset need nothing more, since it is the same list.
- **Placing**: `placeNames` leaves hidden names out of each level's names, so their room goes to the others. After all others are placed, at levels above `faint`, each
  hidden name gets a place by the same rules into a second list for the level (`NamePlan#off`, new and optional: a shared drawing read back by `decodeShared` has none), at its cheapest candidate if none is free. At faint levels it gets none.
- **Everything else follows because it reads only the first list**: the saved PNG and SVG, Community pictures (`shared.ts#encodeShared`), city names, line symbols at the ends, and hovers.
  Thin bus and ferry lines are fitted after the names and don't depend on them. None of these needs a change.
- **Only while adjusting**, `view.ts` paints the second list faint (`FAINT_ALPHA`), and `nameAt` looks in it after the first. `paintNames` and `nameAt` take the list to use, so there is one copy
  of each. `regions.ts#mergeParts` carries the second list like the first.
- The station itself, its panel and its hover on the map still have the name.

**Keeping drawn regions current** (`view.ts`, `diagram.worker.ts`)
- One rule, copied from `askThin`: **every laid-out region remembers the directions its names were placed with, and is asked again when they differ.**
  This covers regions kept while cities are chosen (`keepSigs`), the switch for redrawing with buses, and undo, redo and reset alike.
- `LaidOut` gets the directions used and the number of the last ask. `#askNames` (new) works out each region's directions and posts `names` where they
  differ. It is called at the end of `compose`, like `askThin`, and when `schematicNames` changes.
- The `graph` message carries the directions too, so a first layout needs no second pass.
- New message `names` to the worker: `seq`, the region's `DiagramNames` (the page has them in its `NamePlan`), directions, ask. The worker calls `placeNames` with
  the `graph`, `layout` and `d` of its `Shown`. `Shown` needs no new field. It answers `names` with `seq`, the plan and the ask. The page ignores an
  old ask, keeps the plan's city names, puts the plan in the region and composes.
- A region laid out for a share only (`lite`) isn't in the worker's `shown`. If its directions differ, the page drops it from `parts` and it is laid out again.
- **Shares and pictures wait**: `shareReady` and `sharer`'s quick answer also need every region they use to have no names outstanding. The `names` answer calls
  `shareReady`. `saver` uses what is on screen, as now.

**Dragging** (`view.ts#startDiagramView`, `canvasGesture.ts#canvasGesture`)
- In the mode, `nameAt` is asked before stations and lines (`hitAt` asks it last). A press on a name starts a drag once the pointer has moved `CLICK_PX`. The name is drawn at whichever of the 8 places has its
  middle nearest the pointer. The node's region is `partOf` and its index in it is counted from `base`.
- `canvasGesture` gets two optional handlers: `end` (the last pointer lifted after a move) and `cancel` (pointer lost, or a second finger down). `regionMap.ts` passes neither.
- On drop, `moveName`. Dropped where it started: no record, no undo step. A press elsewhere pans. Clicks on lines and stations do what they do today. A faint hidden name can be dragged too and stays hidden.

**Controls**: `DiagramButton.tsx#DiagramTopLeft` gets the toggle before the save button, in the style of `diagram-water`. `ToolBar.tsx#MapToolBar` returns `AdjustBar` while
`adjusting`, built like `DrawBar`: Undo, Redo, Reset. Each is greyed when it has nothing to do. Reset is one undo step.

**Save and shared maps**
- Header field `schematicNames`, message `schematicNames` both ways, class "flush" and "change" as `drawings` has. Unlike drawings it goes with a shared copy.
- `saveFile.ts#cleanSchematicNames` (new), used on load: not a list, none. It reads threes and skips any that isn't three whole numbers with lng within
  180 degrees, lat within 90 and a side code of 0 to 7 or 16 to 24. Over `MAX_MOVED_NAMES`, 20,000 (a guard against a broken or made-up file), it drops the oldest. `moveName` keeps the same cap.
- **Someone else's turn**: `clock.worker.ts#refuse` sends `cs.schematicNames` back, as it does for `drawings`, so the page returns to what is saved.
  `editGate.test.ts` gets the message in `others` and a line that the names come back.

**Stop rule**: stop and report if with no records any name of the typical save's schematic is placed differently from master,
or if a name can't be placed again without running the layout.

### Readers and owners

| Thing | Read or written at | Owner |
|---|---|---|
| `placeNames` | `diagram.worker.ts:178` (screen, `onSheet`), `:202` (share, `liteLayout`) | `names.ts` |
| `nameAt` | `view.ts:1314` | `names.ts` |
| Placed names of a level (`NamePlan.at`) | `names.ts` (`placedBox`, `paintNames`, `nameAt`), `cityNames.ts:203`, `terminalBullets.ts:383`, `shared.ts:82`, `view.ts:1478`, `regions.ts` (`mergeParts`): hidden names are never in it | `names.ts` |
| `NamePlan` of a region | `view.ts` `parts` (kept by `regionSig`, `keepSigs`), `compose`, `shareReady`, `sharer`, `saver` | `view.ts` (`askNames`) |
| Ground place of a node | `regions.ts#nodeLngLat` | `regions.ts` |
| `canvasGesture` | `view.ts:1385`, `map/regionMap.ts:266` (passes no new handler) | `canvasGesture.ts` |
| Undo of drawings | `main.ts:1112`, `ui/ToolBar.tsx:35`, `:453`, `clockClient.ts:1219` | `undoStack.ts` (new) |
| Header field, pattern `schematic` and `drawings` | `saveFile.ts:182`, `:411` (key table), `clockSaveOpen.ts:54` (write), `:424` (read), `clockState.ts:351`, `sharedSave.ts:58`, `:72` (key table) | `clockState.ts` |
| Message to the page | `protocolState.ts:1019`, `clockMain.ts:957`, `clockClient.ts:1218` | `clockMain.ts` |
| Message to the worker | `protocolEdits.ts:458`, `clock.worker.ts:1050`, `clockFollowUpOrder.ts:86`, `:122`, `clock.worker.ts:515` (`refuse`), `editGate.test.ts` `others` | `clock.worker.ts` |

`saveFile.ts#currentZones` needs nothing: the records are places, not zone ids.

## Deletes

- `app/src/game/drawings.ts`: its own `past` and `future` and the bodies of `undoDrawing` and `redoDrawing`, replaced by `undoStack`.

## What the player will see

A pencil button joins the schematic's top row. With it on, names can be dragged to any side of their station, and other
names make room. Click a name and press Hide name to hide it. While adjusting, hidden names stay as faint text, so they can be picked
and shown again. Ctrl+Z takes back the last move and Reset puts every name back. Names stay where they were put, or hidden, after
saving, after building more, and in saved pictures and Community.

Strings, all new unless marked: "Adjust map" (button hover), "Undo" and "Redo" (reused), "Reset", "Hide name", "Show name". Changelog: area `schematic`,
"Move or hide station names on the schematic."

## Edit time

No work is added to an edit. The clock worker holds the list and writes it with the save: no scan, no cache skipped. Matching uses
a grid over one region's stations and runs only while the schematic is open. In L2 a region with no rule 2 stations skips the layout solve, a small part of the wait
(0.4 of 3.1 s on the typical save): the sheet and the water still run.

## Derived state

L1: each laid-out region on the page keeps the names placed for it. `askNames` compares the directions they were placed with and asks again when they differ.
Nothing derived is saved. L2: places of new stations are stored once drawn. Bends and water are worked out again.

Size: about 20 characters a record. All 690 stations of the typical save would be about 14 KB before packing.

## Track rules and goals

No rule row in docs/track-rules.md is added or removed. Stops and waypoints are not touched. Goals: none further away.

## The picture

A real player's New York from the typical save. The moved lines, pills and names were drawn by the game's own `drawing` and `placeNames`
from places moved by the rule in this plan. The guides, pointer, name boxes, pencil button and bar are mock-up.

## Anita's answers (2027-01-01, on the board)

- The whole map holds still once something is moved: "yeah hold still. also maybe be able to hide/show individual name labels". Hiding is in L1.
- Names first, then stations and lines, water later: "ok".
- Each choice of cities has its own station and line adjustments, moved names are shared: "yea". Hidden names are shared the same way.
- Community pictures show the adjusted map: "yeah sure".
- "Tidy up the rest" (L3b) was described to her in chat and she had nothing against it. It is planned. Its wording goes in L3b's string list.

## Not asked for

Nothing in L1. The key on the saved picture gets its own design first.

## Production files

- `trainworld/app/src/game/undoStack.ts#undoStack` (new)
- `trainworld/app/src/game/schematicNames.ts#schematicNames#takeSchematicNames#moveName#resetNames#undoNames#redoNames#adjusting#pickedName#hideName` (new)
- `trainworld/app/src/diagram/keptPlaces.ts#matchGround` (new)
- `trainworld/app/src/game/drawings.ts#takeDrawings#change#undoDrawing#redoDrawing#canUndoDrawing`
- `trainworld/app/src/diagram/names.ts#placeNames#paintNames#nameAt#placedBox#NamePlan#nameAnchor` (the last is new)
- `trainworld/app/src/diagram/regions.ts#mergeParts`
- `trainworld/app/src/diagram/view.ts#startDiagramView#askNames#cancelNameDrag` (the last two are new)
- `trainworld/app/src/map/canvasGesture.ts#canvasGesture`
- `trainworld/app/src/workers/diagram.worker.ts#onSheet#liteLayout#ToDiagram#FromDiagram` (and the message handler, top-level code)
- `trainworld/app/src/workers/clock.worker.ts#refuse#schematicNames` (the second is a new handler in the message table)
- `trainworld/app/src/workers/clockMain.ts#*` (one message sent beside `drawings`; top-level code)
- `trainworld/app/src/workers/clockClient.ts#saveSchematicNames` (new, and one case beside `drawings`)
- `trainworld/app/src/workers/clockState.ts#cs`
- `trainworld/app/src/workers/clockSaveOpen.ts#header#loadGame`
- `trainworld/app/src/workers/clockFollowUpOrder.ts#CLOCK_MSG_CLASS#MAP_CHANGE`
- `trainworld/app/src/workers/protocolEdits.ts#ToClock`
- `trainworld/app/src/workers/protocolState.ts#FromClock`
- `trainworld/app/src/workers/saveFile.ts#SaveHeader#cleanSchematicNames` (the second is new)
- `trainworld/app/src/game/sharedSave.ts#FIELDS`
- `trainworld/app/src/ui/DiagramButton.tsx#DiagramTopLeft`
- `trainworld/app/src/ui/ToolBar.tsx#DrawBar#MapToolBar#AdjustBar` (the last is new)
- `trainworld/app/src/main.ts#*` (key handler; top-level code)
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/app/src/diagram/names.test.ts` (new)
- `trainworld/app/src/game/sharedSave.test.ts`
- `trainworld/app/src/workers/editGate.test.ts`
- `trainworld/docs/ui-diagram.md`
- `trainworld/changelog/next.json`

## Done

- `npm run check --prefix trainworld/app`
- `node trainworld/checks/ts-test.mjs trainworld/app/src/diagram/names.test.ts` (new; its comment cites ui-diagram.md "Names"). It must
  show: a kept direction is used at every level above `faint` even where it overlaps; no records gives the same plan as before; a
  record follows its station when the ids change and is not given to a station more than 150 m away; of two
  stations in reach the nearer one gets it; a hidden name is in no level's names, is in `off` above `faint`, and a name that had no room beside it now gets a place. Small graph as in `graph.test.ts`.
- `node trainworld/checks/ts-test.mjs trainworld/app/src/game/sharedSave.test.ts`: names go with a shared copy, drawings still don't.
- `node trainworld/checks/ts-test.mjs trainworld/app/src/workers/editGate.test.ts`: a refused move sends the saved names back.
- One `play.mjs` run on the typical save (`checks/player-saves.json`): open the schematic, drag one name to the other side,
  Ctrl+Z, Ctrl+Y, choose one city and go back to all (the name is still moved). `play.mjs`
  test pages don't autosave, so for the save: catch the page's download from "Download as a file" (`clockSaves.ts#exportGame`) with `page.waitForEvent`, save it in
  the scratch folder and open it with `play.mjs reload <file.save>`. Then hide another name and check
  that it is faint while adjusting and gone outside the mode. One screenshot, in the mode, with the moved name and the faint one. No benchmark (budget row: App logic).

Estimate 100 minutes (moving 80, hiding 20). That is over the usual 90 for one run, hence the two steps. Builder: Sonnet, Opus or Codex Astra for L1; Opus for L2 and L3b; any of them for L3 and L4. Gemini Neon isn't needed: no track work.

VERDICT: simplest

## The orchestrator's calls (01-01)
Each set of cities has its own station and line adjustments, moved names are shared; Community pictures show the adjusted map; the key gets its own short design. Anita has since answered the rest (above).

A new choice of cities starts from the last one's moved stations: confirmed (orchestrator, 01-01). The "Tidy up the rest" button was described to Anita in chat (01-01).
