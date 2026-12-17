# T-6781 plan: landing 2 of the T-6766 page redo

**Call made mid-build, 12-17 02:11 (orchestrator, answering t6781's question 1):** Use NYC (the held-state three-segment probe, before and after) for the one game run, as L1 did; don't spend runs on day 792. Say in the report that her NA save wasn't used and why. Question: "L2 asks for step 0 on day 792 plus a station screenshot beside master. L1 notes report repeated save pack timeouts on this host and approval to use NYC. Use the NYC held-state three-segment probe before and after for the one game run, or try day 792 twice? I prefer NYC to capture the station while track is ahead reliably."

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
