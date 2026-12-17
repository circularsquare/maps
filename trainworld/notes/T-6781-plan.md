# T-6781 plan: landing 2 of the T-6766 page redo

The plan is `notes/T-6766-plan.md`, section "L2: the stand-in is the edit's own patch, and the tools' points are the
table". Read that section whole, and the plan's top ("Simplest model and invariant") and "Not asked for". It was
checked with the rest of the four-landing redo in `notes/T-6766-check.md` (VERDICT: simplest). L1 landed as T-6766 on
12-16; build on master as it is now, and where the plan's file:line readers have moved, follow the code.

## Production files
- trainworld/app/src/game/pending.ts#Show#Composed#compose#pendingWord#ahead#pendingPatches
- trainworld/app/src/map/clickMap.ts#*
- trainworld/app/src/map/aheadShow.ts#draw#aheadNow#aheadMapMoved
- trainworld/app/src/map/trackDraw.ts#segmentClick
- trainworld/app/src/map/stationTool.ts#stationClick
- trainworld/app/src/main.ts#onPatch#onState
- trainworld/app/src/workers/clockClient.ts#onPatch#takePatch#receiveMessage
- trainworld/docs/architecture.md

VERDICT: simplest (from notes/T-6766-check.md)
