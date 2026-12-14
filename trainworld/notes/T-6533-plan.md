# T-6533 plan: add a point where the player clicks

**Build it with the fixes in item 5 of notes/T-6533-check.md (Neon, PASS WITH FIXES, 12-14); where they differ from this plan, the check wins.** **Anita's answers, 12-14:** P is fine as the key. No Shift for several points ("no shift"). No special case for several selected pieces ("we should show whatever is selected as selected. i dont see why this case requires special thought"): the selection stays shown as it is, and the button shows whenever track is selected, one piece or several. A click on a crossover is refused ("yeah lets refuse crossover thats potentially ocnfusing"): reuse an existing refusal text if one fits, else "A crossover can't have a point added to it", listed in the report as a new string.

Written 12-14 against master 65d17dc9c from reading the code. Nothing was run.

## What the code does today
- Add point works on **built track as well as blueprint**. `PickOnePiece` (Blueprint.tsx) shows the button for any pick of one piece,
  and `TrackApi.add_point_middle` has three cases:
  - Blueprint piece: `Op::Split`, a plain node halfway.
  - Built piece with no move waiting: the same `Op::Split`, free. Lines keep running and it can be undone (T-4864,
    `t4864_add_point_on_built_track_unmoved_and_planned`).
  - Piece with a move waiting for Construct: a corner goes into the planned shape; the laid track is not cut.
- docs/track-and-service.md ("refused on constructed track") and docs/ui-building.md ("one blueprint piece") are out of date.
- The old double click (T-2951, removed by T-5541 in 0c0d83cd0) sent x, y to `add_point`. On built track that was refused
  until T-4864 (12-01) and split it from then until 12-06. It did nothing on a node or station. T-5541 removed it because the
  same double click also picks track.
- **S is taken**: it starts and ends Edit stops (`ACTION_KEYS.s`, Anita's pick, docs/ui-panels.md "Keys and focus").
  Used letters: A B C D E F G L M N O R S T U Y. **P** (point) is free: no `keydown` handler, key table or MapLibre default uses
  it, and the platform picture has no keys.

## Every place the edit is reached
| Place | Blueprint | Built | After |
|---|---|---|---|
| Selection bar, plain selecting (`BlueprintBar` > `PickOnePiece`) | yes | yes | the button starts the tool |
| Selection bar, Select tool (same component) | yes | yes | the same button |
| One track of a wider piece picked (still one piece in the pick) | yes | yes | same; the whole piece is split, as now |
| Track inspector panel | no button (information only since T-3746) | none | no change |
| Key | none | none | P, on any track |
| Fuzzer (`edit_fuzz.rs`) | yes | yes | sends x, y |

## Simplest model and invariant
**Add point is a map tool (`Tool` "point"), and the place is always the player's: `addPoint` carries x, y, and the sim has one
`add_point(edge, x, y)`.** The button and P only pick the tool. A click sends the spot where the mark is drawn.

- A tool already gives what the mode needs: one signal, Esc and the cross leave it, another tool replaces it, clicks wait for
  earlier edits (`waitClick`), taps arrive through `Tools.tap`, and the mouse's double click zoom is off.
- Rejected: a separate "adding a point" signal on top of plain selecting, as passages do (`linking`). Every reader of
  `tool === "select"` (node drag, hovers, bubbles, capacity tags, realm marks, the Select tool's box) would need a second test.
- Sim rule kept: a split changes no shape and moves no rail (track-rules R7, I3; a platform runs across the new joint, R41).

## The interaction
1. Press Add point in the selection bar, or P. P needs no pick. The bar goes away while the tool is on, as with other tools. The
   bottom left line reads "Click a track to add a point" with its usual cross.
2. With a mouse, the white square that marks a point follows the pointer along the track. Off track there is no square.
3. Click: the point goes at the square and the game returns to plain selecting with that piece selected, so the new point has
   its square and can be dragged at once. This is also where it returns from the Select tool.
4. On a phone, one tap on the track places it. No second tap to confirm: the split changes no shape, and undo takes it back.
5. A click off track does nothing and the tool stays on. A refused click gives the sim's reason and the tool stays on.
6. It ends after one point, or with Esc, the cross, or another tool. Esc brings back the piece that was selected. P again does
   nothing, like the other tool keys.

Which piece: the selected piece where it is under the pointer (so a piece under another can still be split), else what
`trackAt` picks, as a click on track does now: planned moves, then blueprint, then built, hidden track passed over.

## Near things (all existing sim rules, no new check in the app)
- Within 5 m of a piece's end (an existing point, a junction, a station at the end of a piece), or on a ramp: refused with the
  existing `issues.splitPoint` text.
- On a platform: accepted (R41). At a station's middle inside a piece: the sim's answer, as halfway gets now.
- On a curve: the split keeps the curve. It moves up to 2 m onto a curve's start or end, or to the arc's end where the
  remainder is too short (`split_plan`).
- On a crossover: `add_point` accepts it today and still will. `trackAt` picks the wide track unless the crossover is drawn
  nearest (T-5460).

## Changes
**Sim**
- `wasm/edits.rs` `add_point`: absorbs `add_point_at`. `wasm/move_plan.rs` `add_point_move_plan`: takes the spot, no `Option`.
- `bin/edit_fuzz.rs` `gen`, `apply`: both `addPoint` rolls send a spot from `on_edge`, as `stationEdge` does. T-6512 is editing
  this file's op list: rebase on it.
- Tests: move `mid_of` from `runrows_tests.rs` to `wasm/tests/util.rs`; tests that wanted halfway call `add_point` there.

**App**
- `workers/protocolEdits.ts` `EditOp` (x, y on `addPoint`, comment), `workers/clockEdits.ts` `applyInner`. A crash copy from an
  older build holds `addPoint` with no x, y: the split is refused as a bad spot, and the rest replays.
- `game/ui.ts` `Tool`: add "point". Not in `isBuildTool`, so the selected piece stays selected and Esc restores the pick through
  the existing effect in blueprintPick.ts.
- New `map/toolPoint.ts`, beside toolDelete.ts: `pointHover` (piece, and the spot on its drawn middle) and `pointClick`
  (work out the spot from the click itself, since a tap has no hover; send the edit; on success, if the tool is still on,
  select the piece and `exitNow`).
  - The drawn middle is halfway between the nearest points on the first and last `slotLines`, as `nodeHandleLocal` does at a node.
    For a piece with a move waiting it is the planned line (`movePlan.edges`), since the sim projects onto that.
- `map/pick.ts`: a small exported test for one given piece under the pointer (`topSeg` with its accept filter, on the same
  sources as `tracksNear`).
- `map/tools.ts` `move`, `clickNow` (through `carrying`), `tapNow` (straight to `clickNow`, as the line tool).
- `map/toolMarks.ts` `placeMarks`: at "point", one `pi-mark` at the hover, ring and tag hidden, return.
- `map/trackDraw.ts` `cameraMoved`: includes "point", so zooming under a still pointer moves the mark.
- `ui/Blueprint.tsx` `PickOnePiece`: the button calls `pickTool("point")`; the hover names the key.
- `ui/toolKeys.ts`: `POINT_KEY`, and one table of the keys that pick a map tool and leave the tab alone (T trip, P point).
  `main.ts`'s T block becomes one block reading it; `diagram/view.ts` `BUILD_KEYS` reads it, so P leaves the schematic as T does.
- `ui/ToolNotes.tsx` `Notice`: the descriptor. Its own message, not a new choice in `toolNotes.simple`, whose older translations
  would fall through to "Exploring a trip".
- `game/palette.ts` `CLICK_MODE_COLOURS`: `point`, the Select tool's colour.
- `ui/HelpPanel.tsx` `sections`: the row for P, after T.

**Docs**: ui-building.md "Adding a point" and the selection bar's Add point (any one piece, built or blueprint);
track-and-service.md "Adding a point" (where clicked; blueprint, built, move waiting; drop "refused on constructed track" and the
platform refusal); ui-panels.md key table and controls list; code-map.md (toolPoint.ts).

**Checks**: `checks/t2951-add-point.mjs` part 3 presses the button, then clicks a third of the way along; `checks/lib/actions.mjs`
`splitTrack` does the same at `p` (its double click path has been dead since T-5541).

## Readers
| Thing | Readers | Owner |
|---|---|---|
| `add_point_middle` | edits.rs:461; edit_fuzz.rs:429; save/tests.rs:2120, 2670 (comment 2647); addtrack_tests.rs:823; move_plan_tests.rs:162; drag_tests.rs:245; reach_tests.rs:547, 668, 670, 671; clockEdits.ts:210 | goes; `TrackApi::add_point` |
| `add_point_at` | edits.rs:457, 468, 471 | goes into `add_point` |
| `add_point_move_plan` | edits.rs:454, 466; move_plan.rs:274 | move_plan.rs |
| `addPoint` op | Blueprint.tsx:228; clockEdits.ts:209; protocolEdits.ts:103; editTraits.ts:57 (`replayable`, kept); buildSound.ts:35 (kept) | protocolEdits.ts |
| `trackInspector.addPointTip` | Blueprint.tsx:228; en.json:2820; context.json:2793 | en.json |
| `TRIP_KEY` | main.ts:31, 847; diagram/view.ts:62, 132; HelpPanel.tsx:14, 143; toolKeys.ts:35 | toolKeys.ts |
| `splitTrack` | checks/lib/actions.mjs:436; checks/play.mjs:31 | actions.mjs |

## Deletes
- `TrackApi::add_point_middle`, `add_point_at`, the `Option` in `add_point_move_plan`.
- The halfway button action and its hover text.
- `splitTrack`'s double click path and `viaButton`.
- The separate T key block in main.ts.

## What the player will see
Add point in the selection bar, or P, asks for a click on the track. A white square shows where the point will go. The click
puts it there, on blueprint and built track alike, and the point can be dragged straight away. Adding a point to built track is
still free and lines keep running. One undo takes it away.

## Strings (Anita reviews)
- Button's hover: "Add a point halfway along" -> "Add a point ({key})", shown as "Add a point (P)"
- Bottom left line while the tool is on (new): "Click a track to add a point"; on touch "Tap a track to add a point"
- Help, Keys (new row): "P", "Add a point to track" (the same words as the Help row T-5541 removed)
- Unchanged, reused: screen reader name "Add point"; refusal "Too close to the end of a piece of track, or on a ramp. Stations,
  junctions and branches need 5 m of track on each side."
- New keys `toolNotes.addPoint` and `help.addPoint` get notes in context.json, and `trackInspector.addPointTip`'s note changes.
  Other languages show the English until their next batch.

Changelog item (area track): "Add point now puts the point where you click on the track, on blueprint or built track. Its key is P."

## Not asked for
None of these is in the build.
- Should the tool stay on for several points while Shift is held?
- Should the button also show when several pieces are selected? P already works there.
- Should a click on a crossover be refused? Cutting one in two leaves two pieces the game no longer treats as a crossover. The
  track tool already refuses to branch off one.

## Edit time and derived state
- Edit: the same split as now. No whole-world scan, no skipped cache, no added save work.
- Pointer move: at most two `topSeg` calls (grid indexed) and one pass over the hit piece's points. No worker query.
- Derived state: none. The hover is worked out again on each move and cleared as the other tools' is.

## Files
- `trainworld/sim/src/track/wasm/edits.rs#add_point#add_point_middle#add_point_at`
- `trainworld/sim/src/track/wasm/move_plan.rs#add_point_move_plan`
- `trainworld/sim/src/bin/edit_fuzz.rs#gen#apply`
- `trainworld/sim/src/track/wasm/tests/util.rs#mid_of`, `trainworld/sim/src/track/wasm/runrows_tests.rs#mid_of`
- tests: `save/tests.rs`, `wasm/addtrack_tests.rs`, `wasm/move_plan_tests.rs`, `wasm/tests/drag_tests.rs`, `wasm/tests/reach_tests.rs`
- `trainworld/app/src/map/toolPoint.ts#*` (new), `trainworld/app/src/map/pick.ts#tracksNear`
- `trainworld/app/src/map/tools.ts#move#clickNow#tapNow`, `trainworld/app/src/map/toolMarks.ts#placeMarks`, `trainworld/app/src/map/trackDraw.ts#cameraMoved`
- `trainworld/app/src/workers/protocolEdits.ts#EditOp`, `trainworld/app/src/workers/clockEdits.ts#applyInner`
- `trainworld/app/src/game/ui.ts#Tool`, `trainworld/app/src/game/palette.ts#CLICK_MODE_COLOURS`, `trainworld/app/src/main.ts#keydown`
- `trainworld/app/src/ui/toolKeys.ts#TRIP_KEY`, `trainworld/app/src/diagram/view.ts#BUILD_KEYS`
- `trainworld/app/src/ui/Blueprint.tsx#PickOnePiece`, `trainworld/app/src/ui/ToolNotes.tsx#Notice`, `trainworld/app/src/ui/HelpPanel.tsx#sections`
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`, the four docs, the two checks

## Done and tests
- Rust (`agent_cargo.py test`), extending the existing tests and their fixtures:
  - `add_point_to_blueprint` (drag_tests.rs): off-centre points land where asked, and one undo removes each.
  - `t4864_add_point_on_built_track_unmoved_and_planned` (`built_straight_line`): an off-centre point on built track is free and
    keeps the line running; with a move waiting, the corner goes where asked on the planned line, and the laid piece is not cut.
  - Every test moved off halfway keeps its expected results. If one changes, stop and report.
- `agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`.
- One game run, the two-segment fixture in `checks/t2951-add-point.mjs`: the button and then P; blueprint, then the same track
  constructed; a click a third of the way along lands under the mark and the new point drags; a click near an end gives the
  refusal and keeps the tool on; Esc leaves with the piece still selected; one tap in touch mode places a point. One screenshot
  with the mark showing.
- `node trainworld/checks/gates.mjs --change feature`.

## Estimate and builder
About 45 minutes, one landing. Recent Astra runs: T-6489 13 min, T-6500 15, T-6201 28; this one adds the WASM build, moved tests and
a longer game run. **Builder: Astra for all of it.** The sim part is small: it deletes one entry point and moves tests to the one that
stays, with no new track geometry, so it doesn't need Neon.

VERDICT: simplest
