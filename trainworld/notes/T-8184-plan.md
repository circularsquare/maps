# T-8184 plan: planned crossovers show over the line when zoomed out

Track lead, 12-28. [R] = read on master, [I] = inferred. Nothing run. Checked 12-28: pass with fixes, worked in (`T-8184-check.md`; its implementation notes under Fix 2 count as part of this plan).

**Hers, 12-28** (picture: Hong Kong, a planned Line 1 from Lai King to Chai Wan, about 40 m to a pixel). "when zoomed out and planning a new line that requires some new crossovers to be built, like, the crossovers dont really show up unless you zoom in cuz theyre drawn over by the line. it would
be useful to be able to see at a glance where crossovers rae being built, so like draw the blueprints over the line in this case." Then: "oh maybe they are shown but as a lighter version of the line. i'd rather have them show up as blueprint color. very different (unless the line is light blue in which case oh well.)"

## Cause
- [R] She is right: a line over track that isn't built is drawn in its own colour mixed 45% with white (`rendererShaders.ts` `bpFadeRgb`; `networkLines.ts` `strokeFlags` gives it `F_BLUEPRINT`), over the blueprint track (`rendererDraw.ts` `trackStrokes`). Until the tracks are drawn apart the line covers the crossover whole.
- [I] A crossover is some 60 to 150 m long, so 2 to 4 px at her zoom. In another colour it would still be a speck there, so it also needs a smallest size.

- [R] The crossover's own stroke can't simply be recolored: on double track it is folded into the pair's stroke and not drawn until the tracks part (`F_PAIR_XO`), and no flag bit is free (`T-8184-check1.md`, FAIL on the first version, which did that; this version is its simpler one).

## Rule
**Until the tracks are drawn apart, a crossover waiting for Construct has a short blueprint bar over the line, 12 px long.** Close in, everything is as today.

## Change
One new mark, `M_XO`, in the pass that already draws over track and lines, a selected line included (`map/gradeMarks.ts`, data in `map/markData.ts`).
- `buildMarks` in `map/networkMarks.ts` pushes one for each piece with `crossover` that isn't built, as it does the towers: at the piece's middle, along its heading, tier 1 (blueprint; 3 when switched off), its real level in the last column, so hidden levels and hidden blueprints hide it.
- Look: a bar with round ends, 12 px long and as wide as the line's stroke, at least 4 px: light blue middle (`BP_MID_RGB`) in a dark blue outline (`u_bp`, bound already), as blueprint track is. Switched off: the pale colors such track has (`shades.offMid`, outline `shades.offRail`).
- It fades out exactly as the pair's own crossover fades in: 1 minus the `pairXo` smoothstep in `rendererShaders.ts` (0.06 to 0.36 of the line's width), worked out from the same inputs. `lanes.t` won't do: it ends sooner, and in the Traffic view, on high speed track and at large line sizes no crossover would show in between. One shared function or GLSL piece holds the two numbers, not a copy.
- `rendererDraw.ts` hands `GradeMarks.draw` the line width and what the fade needs; `draw` has the colors already.
- Several at one place lie over each other and read as one. A planned crossover no line runs on has one too: one rule.
- Lowest zoom: 9, where the other blueprint marks stop too. The early return in `draw` stays as it is.
- Nothing points at it, as at towers and ramp ends: hover and click stay with the crossover and the line (`xoDrop.ts`). The three readers that name `M_TOWER` as an exception (`clearFlat` in networkMarks.ts, `setPreview` and `markRadius` in gradeMarks.ts) must except this too: one shared list in markData.ts of marks that nothing points at or compares with, in place of a second name in each.
- Not for the hover's preview, flyovers, or other blueprint track.
- `docs/ui-map.md`, "Marks on the track": one sentence. No player text.

**Stop and report** if, between her zoom and the zoom where the tracks part, the bar looks like something other than the crossover it lies on. (On a light blue line it can't be told apart. Hers: "oh well".)

## Check
- `gradeMarks.test.ts` tests what is visible and what the pointer finds, so its list of shapes gets `M_XO`. No new test of `buildMarks`; the game run covers it.
- One game run on the typical save: a planned line that needs two or more new crossovers. Screenshots at her zoom (about 11.8), at about 13.5, just before the tracks part, while the bar fades, and close in; the fading one in the Traffic view too; one in dark mode; one after Construct, with no bar left. Undo after that brings the bars back.
- Changelog, area `track`: "planned crossovers now show in blueprint blue over the line".

Size: about 45 min, Gemini Neon.

## Production files
trainworld/app/src/map/markData.ts#*, trainworld/app/src/map/networkMarks.ts#buildMarks#clearFlat, trainworld/app/src/map/gradeMarks.ts#*, trainworld/app/src/map/rendererDraw.ts#strokesPass, trainworld/app/src/map/gradeMarks.test.ts#*, trainworld/app/src/map/rendererShaders.ts#*, trainworld/docs/ui-map.md

## Verdict
VERDICT: simplest
derived state: none (one more kind of mark in the list that is kept already)
visible: as asked, plus the smallest size, without which it would be a speck
goals: none further away
