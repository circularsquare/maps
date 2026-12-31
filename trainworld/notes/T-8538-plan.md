# T-8538 plan: the number of tracks to draw is stored once

Trivial (15 minutes, Sonnet, logic). From notes/code-health-2026-12-31-app.md, finding 4; check it against the code first.

**Model:** in `game/ui.ts` the picked count (`countPicked`: 1, 2 or 4) with `moreTracks` is the only stored state. `singleTrack` and `quadTrack` become
computed from it and from `trackSettings.plain`. The setters write the count only; one that then does nothing more goes.
**What a player sees:** no change. If a sequence of clicks gives another count than today, stop and report it with the clicks.
**Check:** typecheck, `pointerWork.test.ts` (it writes `singleTrack.value` itself: use the setter; no expected result changes), gates. One game look: single,
double, four tracks, then a kind of track that has no single, and back.

## Production files
- `trainworld/app/src/game/ui.ts#quadTrack#singleTrack#countPicked#setQuadTrack#setSingleTrack#setDoubleTrack#setTrackType#setTrackCount`
- `trainworld/app/src/map/pointerWork.test.ts`

VERDICT: simplest

## After the review (the orchestrator, 12-31)
Neon's one finding (a second click on Double track now clears the directions picked for each track) is refuted: on master `setDoubleTrack` calls `resetBuildWays()`
itself after the two setters, and More does the same, so only Single keeps them there. The tree behaves the same. No change made.
