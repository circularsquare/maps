# T-6770 plan: side platforms facing another track are drawn full width

**Call made mid-build, 12-16 23:26 (orchestrator, answering t6770's question 1):** Yes to all three. Those expectations pin the old rule (a face toward another track is closed); her words replace it: 'platform is allowed to overlap platform', and her yes that one-platform stations facing another track widen the same way. So remove ONE_FACE_RIM_M, correct both ui-map.md paragraphs, and change the stationWidth.test.ts expectations to check full drawn reach and equal sides for faced sides; keep a check that a bare side still stops at half the gap. List each changed expectation old -> new in your report, and add ONE_FACE_RIM_M to the Deletes line of your report. Question: "T-6770: oneBox already passes sides. Opening that face means its ground rim becomes the usual 4 m, screen reach full. This obsoletes exported ONE_FACE_RIM_M and contradicts existing stationWidth.test.ts expectations for closed inward faces and ground rims meeting on [6,-6]. Plan Deletes says none. May I remove this unused constant, correct both affected ui-map paragraphs and update these expectations to check full drawn reach/equality instead? I recommend yes to keep the approved invariant without a dead rule."

**Call made mid-build, 12-16 23:32 (orchestrator, answering t6770's question 2):** Yes: replace the stale screenshot. Your Vite on 5770 is yours to restart (CLAUDE.md: your own Vite, restarted after app edits); restart it, confirm the page's stationGeometry.ts has the new spanForRun, then take the one screenshot. If a restart is refused, say which command and I'll sort it. Question: "The hosted game screenshot showed the old behavior and importing stationGeometry.ts in the page confirms it still has ONE_FACE_RIM_M and the old spanForRun. May I reload with play.mjs and replace the stale screenshot with the same single check once I verify it serves updated code? I recommend yes since the first capture is of the old build. If Vite still serves the old code after reload can you restart it?"

**Call made mid-build, 12-16 23:39 (orchestrator, to t6770):** Visual review findings: artifacts/trainworld/claude-reviews/t6770-visual.md. Please (1) retake the screenshot with no hover, selection or blue highlight, so the two platforms facing each other are both visible beside the outer strips; (2) add a second shot (or a second station in the same shot) of a one-platform station facing another track, its own box, zoom 17; (3) check the small notch in the right-hand box's bottom edge (about x 1010-1230 in width.png): fix it if this change caused it, compare with master's drawing if unsure, otherwise note it as older. Same Fate line at the end.

The platform-width part of notes/T-6769-plan.md (its "Part 2" and change 5), split off as its own landing. Written
against master b68a94fb6; the check is notes/T-6769-check.md (VERDICT: simplest; its findings were all on the sim part,
which stays in T-6769). Paths under `trainworld/app/src/` unless they start with `trainworld/`.

## Simplest model and invariant
**Invariant: a station box's side is open when the edge track on that side has a platform facing that way, whatever
lies beyond it.** Bare sides keep T-5191's clamp (half the gap), which keeps a bare middle track out of a split box.

Today `map/stationGeometry.ts` `spanForRun` calls a side with another track of the piece beyond it "closed": rim 4 m
(`SPAN_RIM_M`), cut to half the gap, and the shader (`boxSidePx`, `BOX_HW_GLSL`) gives only open sides the full reach.
A side platform facing another track counts as closed, so it draws about 4 m against about 6 m outside (her 12-16
~22:20: "platform is allowed to overlap platform"). Nothing is stored: the side's openness is read from the faces the
node already has, so nothing new needs keeping in sync.

**Rows: 0 added, 0 removed, 0 reworded** in docs/track-rules.md (drawing only). `docs/ui-map.md`'s box paragraph: "A
platform side with no track of the piece beyond it" adds "or whose platform faces that way".

## Changes
1. `map/stationGeometry.ts` `spanForRun`: a new `faced` mask (1: slot a's platform faces the low-slot side, 2: slot b's
   faces the high side) opens that side. `platformSpans` works each run's mask out of the node's face pairs (bits as
   `buildStations`' `emitRun` reads them); `anchorSpans`, `stationSpans` pass them through; callers pass the node's
   `faces` (`buildStations` twice, `buildMovePlanDraw`, `drawnBox`, `placedBox`), and `pickSpans` its per-slot faces.
2. **One-platform stations too** (her yes, 12-16, to T-6769-plan's "Not asked for"): `oneBox` (map/trackStrokes.ts) passes its face the same
   way instead of 0, so a one-platform station facing another track draws full width (today 5 m of a 10 m gap).
3. `trainworld/docs/ui-map.md`: the sentence above.

## Readers, from a search (one owner each; T-6769-plan.md)
- `spanForRun`: stationGeometry.ts:365, :370; stationTool.ts:515, :520, :528; trackStrokes.ts:707.
- `platformSpans` / `anchorSpans` / `stationSpans`: trackStrokes.ts:530, :543; networkStations.ts:458, :727;
  movePlan.ts:314; stationAhead.ts:65; stationTool.ts:730; stationFree.ts:116 (a new station, no faces: unchanged).
- `PlatformSpan.open`: stationGeometry.ts:321 `mirrorSpan`, :711 `spanFlags` (read by `boxSidePx` :520-528 and
  `BOX_HW_GLSL` :718-727), networkStations.ts:462 `sameSpans`.
Line numbers are from b68a94fb6; re-grep before editing.

## Deletes
None.

## What the player will see
Side platforms facing another track are drawn full width, the same as the outer ones, at every station, the ghost
included; a one-platform station facing another track too. Changelog (track, fix): "side platforms facing another
track are no longer drawn narrower". No new in-game text.

## Not asked for
None.

## Edit time and derived state
- Edit time ok: drawing only, per run, from faces already on the node; no scan added.
- Derived state: none.

## Tests
- app/map/stationWidth.test.ts: offsets [4, 0, -4], slots [0, 1], slot 1 facing slot 2: the span is open on that side
  and both `boxSidePx` sides are equal; a bare side still stops at half the gap; a one-platform station facing another
  track is open on that side.

## Done command
`npm run test:ts --prefix trainworld/app -- src/map/stationWidth.test.ts`; `npm run check --prefix trainworld/app`; one
game run and one screenshot (a double side station with platforms facing each other, zoom 17: both platform strips the
same width; and a one-platform station facing another track); `node trainworld/checks/gates.mjs --change fix`.
Budget: "UI, text, CSS".

## Production files
```
trainworld/app/src/map/stationGeometry.ts#spanForRun#platformSpans
trainworld/app/src/map/trackStrokes.ts#anchorSpans#stationSpans#oneBox
trainworld/app/src/map/networkStations.ts#buildStations
trainworld/app/src/map/movePlan.ts#buildMovePlanDraw
trainworld/app/src/map/stationAhead.ts#drawnBox
trainworld/app/src/map/stationTool.ts#pickSpans#placedBox
trainworld/docs/ui-map.md
```

## Estimate and builder
Astra. About 25 min (T-6769-plan.md's split).

VERDICT: simplest
