# T-4486 plan: monorail in the track and station tools (stage M4 of T-4335)

Written 12-21 against master 85af5ee8a, by reading; nothing was run. Paths are under `trainworld/app/src/` unless they start with `sim/`, `docs/` or `checks/`. "The switch" is defined under "Hidden until the chain ends".

**The id:** T-4486 is taken by nothing else. It is in ARCHIVE.md as "closed without code: folded into T-4335 as stage M4", as are T-4487 to T-4490. Reopen it, or land it under T-4335.

**Differs from the task text, plainly:**
- **Split in two landings.** The app decides what a track is in about 40 places, mostly as "any kind number means tram". Teaching each about a sixth kind is the patching the brief warns against. Landing A gives the app one table, read from the simulation, and changes those places once. Landing B (T-4486 proper) is then mostly rows and texts. Landing A needs an id from the orchestrator.
- **Levels below ground are left out, not greyed.** The design greyed them with a hover; her 12-20 answer is "should not be offered in the UI".
- **No text for monorail below ground.** No tool can ask for it once the levels are not offered (T-4335's plan listed one).
- **The rule is R109, not R108** (R108 became the curve rule).
- **The mode gear is hidden from everyone today** (`SHOW_MODES_GEAR` false since 12-02; T-6597 brings it back), and while it is hidden `modeShown` answers yes for every mode. A monorail row "unticked at first" would therefore show to all players. The switch below is what hides it, never the gear's default.

## Goals and track rules
- Track 4 (what may refuse a drawn track) gets truer: today train track drawn onto a busway snaps to it and is refused, a reason not in the list. After A it passes across. Track 5 ("starts and ends on the track you actually clicked") holds for every kind that can join; a click on track of a kind that can't join is a point on open ground there.
- Track rules: adds 0, removes 0. R109 (joins) and R10 (flat crossings) already say it.

## Simplest model and invariant
- **Invariant: the app asks one table what a track is.** `TRACK_SPECS`, written from the simulation's, says what differs between kinds; `TRACK_TYPES` says what the track bar offers for each type; no other file tests a kind number except to ask "is this a busway" where a busway is truly drawn or picked as a road.
- **Why nothing simpler works:** adding a sixth entry to each list leaves "kind means tram" as the default in every place missed, so monorail is quietly priced, drawn and hidden as a tram. Asking the simulation at run time doesn't work: the page needs the table before any WASM loads (the bar's first draw, saved settings). A file written by a Rust test is what `game/purposeTable.ts` already does (sim/src/demand/purpose.rs), and its test fails when the file is stale.

## Landing A: "The app reads track kinds from the simulation" (first; new id)
- **sim/src/track/params.rs tests:** `write_track_specs` (ignored; writes `game/trackSpecs.ts`) and `track_specs_file_is_current`, copies of purpose.rs's pair. Per kind: number, name, family, join group, lowest level, top speed, smallest curve, price by level, terrain, water, upkeep, platform range, quote rows. Also the base price, single-track share and station price constants that `ui/trackPrice.ts` and `trackKinds.ts` keep by hand; trackPrice.ts says cargo tests check them, and no such test exists.
- **game/trackKinds.ts:** keeps the level maths; its hand table goes. Adds `kindOf(edge or node)` (high speed is kept apart from the number), `specOf`, `joins(a, b)` by join group, and `TRACK_TYPES`: per track type its kind, look (rail, high speed, tram), which snaps it offers (rail, tram, none), which real network it follows, and "plain" for busway (always double, no ramp switch, no target speed).
- **game/ui.ts:** `trackType` becomes the one stored signal. `highSpeed`, `tramTrack` and `buswayTrack` become read-only answers from it, or go where a caller really asks for a `TRACK_TYPES` field. `setTrackType` restores the level, speed, snaps and count by the row, not by pairs of types. Saved as `build.type`; the old `hsr`/`tram`/`busway` fields are read once and not written.
- **Edits to the worker:** `RouteAsk` and a free `StationAt` carry `kind` (0 to 5) in place of `hsr`, `tram`, `busway` and `street`. `routeArgs`, `addStation`, the station preview and `routeKey` read it. (`routeKey` leaves busway out today, so a busway and a tram route with the same points share a key; this fixes it.) `edgePis` and node drags keep `hsr`.
- **map/trackSnap.ts `snap`, `danglingEndSnap`:** the track tool passes over nodes and pieces whose join group differs from the type picked; the station tool takes pieces by the station kind's family. `tramEdgeSet` and `buswayEdgeSet` become one set by family. Snap beside keeps offering any track: it places track alongside and joins nothing.
- **Every "kind means tram" reader** (table below) asks `specOf`.
- **ui/Blueprint.tsx:** price rows find their kind by the table's quote rows; the row numbers and the "6 or more is single" test go.

## Landing B, T-4486: "Monorail in the track and station tools" (after A)
- **Track bar:** a `monorail` row in `TRACK_TYPES` (kind 5, train look, rail snaps, target speed 80, no real network until M6) and in `trackTypeIcons`. It offers single, double and More, the ramp switch, Advanced, Snap to roads and Snap beside; Snap to real world network is not shown for it yet.
- **Levels:** `offeredLevel` also keeps to the picked type's lowest level, and the effect that calls it follows the type, so -2 becomes ground when Monorail is picked and comes back with another type (as leaving Tram does). `LevelButtons` and its Any level stepper take a lowest level and leave out what is under it. main.ts's level keys do nothing for a level not offered.
- **Select bar:** `pickedState` gains the highest `lowest level` among the picked pieces, given to the bar's level buttons and the level keys. Monorail counts as neither rail nor tram there, so the type row doesn't show for a pick of monorail alone; in a mixed pick the simulation leaves monorail as it is and the notice says why.
- **Station bar:** `StationKind` gains `monorail`, with its own remembered length (40 to 120 m, starts at 80). `platFor`, the bar's stepper, the station panel's length stepper and the line panel's cars stepper all take their range from the station's track kind; `TRAM_PLATFORM`'s range goes. On open ground it lays monorail track at the drawing level, or ground if that is lower.
- **Auto:** the station kind comes from the family of the track under the pointer; train still wins where train and other track overlap.
- **Line panel:** the Normal / High speed choice is hidden for a line stopping on monorail. Otherwise a click is refused with "Trains per hour cannot be negative."
- **Track panel and hovers:** monorail's name and "monorail track"; the track count icon takes its colour.
- **Icon and colour:** both bars need them to be usable, so B adds a first icon and one `MODE_ICON_COLOURS` entry. The final pair is M5's, shown to her there.

## Hidden until the chain ends: one switch
- `MONORAIL_ON` in `game/modes.ts`: true only when `localExtras()` is (a dev server, or port 8800 without `?published=1`) and the address has `monorail=1`. `trackTypeShown` and `stationKindShown` ask it, and Auto goes through `stationKindShown`. Nothing else asks it.
- **Anita:** http://localhost:8800/trainworld/?monorail=1. **An agent:** the same parameter on its own Vite. `checks/lib/actions.mjs` `TRACK_TYPES` and `STATION_KINDS` gain Monorail, so `act.tool` can pick it.
- A browser that had Monorail picked falls back to Regular and Train station without the switch (the effect in modes.ts already does this).
- A save with monorail opens anywhere the build knows kind 5, and its panels name it whatever the switch says.
- The turn-on landing deletes the switch.

## This landing and M5
- **B:** the type and station kind, levels, lengths, snapping, refusals, price rows, panel names, a first icon and colour.
- **M5:** monorail as a mode: its `MODES` row and map-filter bit, Lines tab type, diagram button, mode bars, Money tab fleet rows, default headways, the gear box, final icon and colour.
- **Until M5** a monorail line reads as a train line in every list, and the Money tab and the line's "cars bought" hover use train cars' price (US$2.5M, not 3M). What is charged is right. **Until M6** its track is drawn as train track.

## What the player will see
**A:** drawing train or tram track over a busway, or a busway over them, no longer snaps and gets refused: the new track passes across. Everything else looks and costs the same. **B:** nothing, in any published game. With the switch: a Monorail type in the track bar and a Monorail station kind in the station bar, levels from ground up, prices from US$45M a km at ground, curves to 30 m. Monorail joins only monorail and crosses other track flat, or ramps over it with the ramp switch on.

## Not asked for
- Nothing visible is added beyond the design. Idea for M6: monorail could start with Snap to roads on, since real ones mostly run above avenues. Off, as for train track, unless she likes it.

## Texts (B; old -> new; all shown only with the switch)
| Key | Where | Old -> new |
|---|---|---|
| `toolBar.monorail` | track type button | new -> "Monorail" |
| `toolBar.kindMonorail` | station kind button | new -> "Monorail station" |
| `toolBar.priceTipMonorail` | hover on the price | new -> "{level}, monorail track" |
| `blueprint.lengthLevelMonorail` | price row | new -> "{distance} monorail track, {level}" |
| `trackInspector.nameMonorail` | track panel's title | new -> "Monorail track" |
| `trackInspector.kindMonorail` | under the title | new -> "monorail track" |
| `issues.monorailJoin` (`JoinsOwnOnly:Monorail`) | refusal | new -> "Monorail track can only join other monorail track." |
| `issues.monorailTrack` (`KeepsKind:Monorail`) | why a picked piece stayed | new -> "Monorail track can't become another type." |

Reused: "Platforms are {min} to {max} long." with 40 and 120 m. Each new key gets its context.json note; translations wait for the text pass. A has no new text and one changelog item (area build, `--fix`): "drawing track over a busway no longer tries to join it". B has no changelog item: players can't see it.

## Readers, from a search on 12-21
**Owner `game/trackKinds.ts` (A), places that treat any kind number as tram:** game/pieceAhead.ts:29, :34, :111; game/regionRules.ts:170; game/blueprintPick.ts:462, :546; map/networkEdges.ts:596, :652; map/trackStrokes.ts:392; map/lineAhead.ts:150; map/visibility.ts:86; map/trackHover.ts:260, :277; ui/inspector/PieceLimit.tsx:18; ui/inspector/TrackInspector.tsx:45, :51, :54.
**`TRACK_SPECS`:** game/issues.ts:22; pieceAhead.ts:34; regionRules.ts:170; ui.ts:580-581, :711-724; map/toolMarks.ts:357; ui/Blueprint.tsx:92, :102; ui/inspector/LineInspector.tsx:532; PieceLimit.tsx:18; ui/trackPrice.ts:26, :41.
**Owner `ui.ts trackType` (A), readers of the three flags:** game/buildMode.ts:12; issues.ts:15-17; main.ts:648-649; map/blueprintBox.ts:502; map/edgeEdit.ts:176; map/nodeDrag.ts:205; map/toolMarks.ts:357; map/tools.ts:270, :301-302, :410, :418; map/trackDraw.ts:281, :312-313, :323, :373-374, :435, :526, :665; map/trackTagRows.ts:308; workers/clockClient.ts:1568-1577; ui.ts:632, :731-733; checks t3137:79, t3162:44, t3153:115, t3166:125-127.
**`RouteAsk` and `StationAt` (A):** workers/clock.worker.ts:495, :864, :1126; clockEdits.ts:202, :257, :806-822; map/stationFree.ts:108; map/ghostLocal.ts:96, :134, :178; checks t1898:197-202, t3078:40-42, t3153:46, t3166:98, :190 (t2232, t2233 and t3007 also send routes; look for the old fields).
**Snapping (A):** map/trackSnap.ts:31-60, :112, :129-131, :225-241, :485-500; map/tools.ts:445-447.
**Station kinds (B):** game/modes.ts:132, :146; ui.ts:504-507, :532; ui/ToolBar.tsx:266-275, :295; map/stationAuto.ts:30-34; map/stationFree.ts:79-80, :97; map/toolMarks.ts:253, :381-382; map/tools.ts:231, :449, :581, :641; game/stationLayout.ts:15-17; issues.ts:42; ui/inspector/StationInspector.tsx:491; LineInspector.tsx:409, :508; checks/lib/actions.mjs:35, :39.
**Levels (B):** ui.ts:536-546; ui/widgets.tsx:304-378; ToolBar.tsx:192, :248; Blueprint.tsx:302, :333; main.ts:830-834, :881-882.
**Right as they are (they mean "a busway is a road"):** lineActions.ts:122; stretchMoney.ts:228; buswayLines.ts:19; directionClicks.ts:21; lineTool.ts:133; networkEdges.ts:187, :587-610; networkMarks.ts:166, :369; pick.ts:604; clockPatch.ts:88; PlatformPicture.tsx:281; TrackPicture.tsx:77.

## Deletes
- A: trackKinds.ts's hand table; three stored track flags in ui.ts and their saved fields; `RouteAsk.hsr/tram/busway/street`, `StationAt.hsr/tram`; `tramEdgeSet`, `buswayEdgeSet`; `edgeFamily` in trackHover.ts; Blueprint.tsx's row numbers; the hand constants in trackPrice.ts.
- B: `TRAM_PLATFORM`'s range (its starting length stays); `stationOnTram` where a platform range or family is what is asked.
- Later: `MONORAIL_ON`, by the turn-on landing.

## Edit time and derived state
Edit time ok: the snap filter reads one field per nearby piece, as today's tram set does; no new pass over the world. Derived state: none. `trackSpecs.ts` is a written copy that its test keeps in step.

## Production files
**A**
- trainworld/sim/src/track/params.rs#kind_tests
- trainworld/app/src/game/trackSpecs.ts (new, written by the test), trainworld/app/src/game/trackKinds.ts#*
- trainworld/app/src/game/ui.ts#trackType#setTrackType#highSpeed#tramTrack#buswayTrack#snapMode#besideOn#load
- trainworld/app/src/game/buildMode.ts#buildMode, game/issues.ts#TEXT, game/pieceAhead.ts#kindOf#keptLimit#pieceGuess, game/regionRules.ts#edgeUpkeepAt, game/blueprintPick.ts#pickedState#kindPicked
- trainworld/app/src/map/trackSnap.ts#snap#danglingEndSnap#tramSpot, map/tools.ts#freeClick#streetSwitch, map/trackDraw.ts#routeReq#streetReq#realReq#tangentSpec, map/ghostLocal.ts#TangentSpec, map/stationFree.ts#piece
- one lookup each: map/toolMarks.ts, networkEdges.ts, trackStrokes.ts, lineAhead.ts, visibility.ts#edgeMode, trackHover.ts#countIcon, trackTagRows.ts
- trainworld/app/src/workers/protocolEdits.ts#RouteAsk#StationAt, clockEdits.ts#routeArgs#apply, clock.worker.ts#routeKey
- trainworld/app/src/ui/trackPrice.ts, ui/Blueprint.tsx#rowName#rowTip, ui/ToolBar.tsx#TrackBar, ui/inspector/PieceLimit.tsx#kindTop, ui/inspector/TrackInspector.tsx#TrackInspector
- the checks named above; docs/ui-building.md (track bar)

**B**
- trainworld/app/src/game/modes.ts#MONORAIL_ON#trackTypeShown#stationKindShown#STATION_KIND_MODE, game/trackKinds.ts#TRACK_TYPES, game/palette.ts, game/ui.ts#StationKind#offeredLevel#setTrackType, game/blueprintPick.ts#pickedState, game/stationLayout.ts, game/issues.ts#TEXT
- trainworld/app/src/map/stationAuto.ts#kindAt, map/stationFree.ts, map/toolMarks.ts, map/tools.ts#platFor, map/icons.tsx, main.ts (level keys)
- trainworld/app/src/ui/widgets.tsx#LevelButtons#LevelStepper#trackTypeIcons, ui/ToolBar.tsx#StationBar, ui/Blueprint.tsx, ui/inspector/TrackInspector.tsx, StationInspector.tsx, LineInspector.tsx
- trainworld/app/src/i18n/messages/en.json, i18n/context.json; checks/lib/actions.mjs; docs/ui-building.md (track bar, station kinds)

## Done command and tests
- Both: `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change refactor` (A) or `feature` (B). A also `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`. Budget row "App logic": one game run each.
- **A:** `track_specs_file_is_current` passes, and the old hand table's figures equal the written ones (compare once in the scratchpad). Checks t3153, t3166, t1898, t3078, t3137 and t3162 give master's result in the same run. The game run draws one piece of each type by the bar; price, kind and speed match master's; then train track across a busway makes a crossing.
- **B:** the game run on a new NYC game with the switch: monorail at +1 and at ground, a branch joined to it, a flat crossing with train track, one ramped over, a station placed on it, by Auto and on open ground, and a line between two; no level under ground in the bar, by the keys or for a pick; then the same page without the switch shows neither button. One screenshot of both bars. In a cargo test (copy `t4484_monorail_ramps_over_rail_and_never_under`): monorail whose free end lies on train track is laid.
- **Stop rule:** if that free end is refused, stop and report: it would be a refusal Track 4 doesn't list. If any other test's expected result would change, stop and ask.

## What must land first
- **T-7299 before B** (saves and crash recovery keep owned monorail trains). It edits clockEdits.ts and clock.worker.ts in other functions than A, so A and T-7299 can go in either order; the second rebases. T-7299 itself waits on T-7329.
- **T-7335 and T-7329:** no overlap (links.ts, buildings.ts and sim files; A's only sim edit is a test in params.rs). Tree t6366 has unlanded edits in ui.ts and en.json: rebase only.

## The rest of the chain
- **M5 (T-4487) stays**, about 75-90 min. It also sends each line's car kind in place of the tram flag, so fleet prices need no test per mode.
- **M6 (T-4488) stays**, about 75-90 min: the beam, the real monorail snap, train track no longer following real monorails.
- **M7 (T-4489) shrinks to "Turn monorail on"**, about 45 min: delete the switch, one full game run, wiki page, changelog. The docs go with each landing. It needs T-6597 (the Choose modes gear) landed first, or monorail has no box to be unticked in.
- **M8 (T-4490) stays last and holds nothing up**, 60-120 min: monorail can be released before the real-network starts are rebuilt.
- Order: A, B, M5, M6, turn on, M8. About 8 h.

## Estimate
- A: about 330 changed lines, half of them deletes, **80-90 min**. B: about 230 lines, **75-90 min**. Similar landings: T-7202 (+264/-288), T-7310 (81 min of worker time). Gemini Neon for both; A's done test is "same as master", which is easy to check.

VERDICT: simplest
edit time ok
derived state: none
visible: A, track passes across busways where it was refused; B, nothing without the switch
