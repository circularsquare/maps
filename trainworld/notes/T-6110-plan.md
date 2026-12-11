# T-6110 plan: delete the app's part-built line fields

This is Landing 2 of notes/T-6107-plan.md, which was planned and checked whole (its VERDICT and check cover both
landings). Landing 1 landed as T-6107 (6dd4e9468). Read that plan's Landing 2 lines: the first bullet under its
simplest model ("Line panels and stop tools read one stop list"), its Tests bullet, Production files "Landing 2",
"Landing 2 done", and the estimate (about 50 minutes, LineInspector's and GroupInspector's index mapping are the
careful part).

Invariant: no app code reads a part of a line's stops or path; a line's panel and the stop tools read its one stop list.

## What the player will see
Nothing. Every deleted branch is unreachable since T-5687 and T-6107.

## Deletes
symbols: planStops, stopStart, planStopsOf, planLoops, servedStopCount, planM, atPlan
net lines: <= -40

## Production files
- app/src/game/types.ts#LineInput#planStopsOf; app/src/game/bridge.ts#BridgeLine#listStations#listLines; app/src/game/exactRows.ts#planLoops#displayedStopCount
- app/src/game/lineActions.ts#toggleEditStops#addAllPassedSelected; app/src/game/pieceAhead.ts#*; app/src/game/quotes.ts#LineQuote#lineQuote; app/src/main.ts#*
- app/src/map/lineTool.ts#queueStop#stopEdited#toggle; app/src/map/lineToolAhead.ts#stopPath#cutBack; app/src/map/stationAhead.ts#stationGoneShow
- app/src/map/stopMarkers.ts#StopMarkers; app/src/map/tools.ts#*; app/src/map/trackHover.ts#lineTip
- app/src/ui/inspector/LineInspector.tsx#RailLineInspector; app/src/ui/inspector/GroupInspector.tsx#GroupInspector; app/src/ui/inspector/ttRows.ts#groupTable; app/src/ui/inspector/stopEdits.ts#*
- checks/lib/reads.mjs; checks/t3166-quad.mjs; checks/t3734-stops-out.mjs; checks/t5419-tallinn-invariants.mjs; app/src/ui/inspector/stopEdits.test.ts

## Done
Typecheck; `npm run test:ts --prefix trainworld/app -- src/ui/inspector/stopEdits.test.ts`; one screenshot of a
Planned line's panel on its Vite (stop list, distance, Construct button as before); `node trainworld/checks/gates.mjs
--change delete`. Budget "App logic". Gemini Neon.

VERDICT: simplest (the T-6107 plan's, checked)
