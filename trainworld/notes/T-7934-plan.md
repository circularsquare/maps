# T-7934: Built busways have darker round patches where pieces meet

Written 2026-12-27 by a planning agent, from the code; nothing was run. One landing, Sonnet, about 40 min. P3.

## What happens

From about zoom 16 a built busway is a see-through grey road, with a darker round patch at each joint between its straight bits. Seen in `artifacts/trainworld/scratch/t7924/cmp/tree_built_16.5.png`.

## Cause, read in code

- `rendererShaders.ts` `STROKE_FS` (the `if (strokeFlag(ROAD))` block near the end) gives the road's body an alpha of 0.3, so a bus line drawn under it shows. Its kerbs and dashes are solid.
- `STROKE_VS` draws every bit of a stroke as a quad with round ends, so each bit covers the end of its neighbour. Blending (`rendererDraw.ts` `beginFrame`: ONE, ONE_MINUS_SRC_ALPHA) adds the two: 0.3 over 0.3 is 0.51.
- Solid strokes overlap the same way without showing it. Junctions and two busways crossing darken for the same reason.

## The rule

**A pixel takes a built busway's road once, at the strongest of the bits that cover it.** That one rule covers joints, bends, junctions and crossings. Blueprint and placement strokes are already solid and stay as they are.

## The change

1. `rendererShaders.ts` `STROKE_VS`: a new `uniform int u_roads` (0 every stroke, 1 only built busway roads, 2 all but those), an early-out beside the `u_bp_part` one, using the `road` bool already there.
2. `STROKE_FS`: where `u_roads == 1`, write `gl_FragDepth = 1.0 - a` with `a` rounded to steps of 1/64, and never quite 1.0 for a pixel that draws. Otherwise the depth stays 0.0 as now. The rounding stops interpolation noise from letting a second equal bit through.
3. `rendererDraw.ts` `stroke()`: in the colour passes of the track strokes, when the network has a built busway, first draw with `u_roads = 1`, DEPTH_TEST on and the depth buffer cleared (depthFunc stays LESS), then turn the test off and draw with `u_roads = 2`. The selected pass does the same with its own clear. The Reach view (`u_paint == 5`) already turns the test on for itself: its own setting goes back on for the second draw. The stroke cache's layer and the canvas both have a depth buffer already.
4. `networkEdges.ts` `drawOrder`: built busways first, then other built track, then blueprints. `renderer.ts` then reads `hasRoads` from the first track segment's flags, beside `hasBlueprint` (which reads the last), so nothing is scanned. Add `u_roads` to the stroke uniform list.
5. `docs/ui-map.md`, the line on a busway's centre dashes: add that its road is one even shade where bits overlap.

Over water, parks and streets the road stays the 30% see-through grey it is between patches today. Where a busway crosses other track, the other track is drawn on top; today it depends on which was listed first (question for Anita in the report).

Cost: one more instanced draw per colour pass, only on redraws, only in a game with a built busway. Other games draw exactly as now.

Not chosen: a solid mixed colour (hides water, parks and the bus line under it); no round ends (gaps on bends, and junctions stay dark); MAX blending (hides the bus line's tint).

## Production files

- trainworld/app/src/map/rendererShaders.ts#STROKE_VS
- trainworld/app/src/map/rendererShaders.ts#STROKE_FS
- trainworld/app/src/map/rendererDraw.ts#stroke
- trainworld/app/src/map/renderer.ts#hasRoads
- trainworld/app/src/map/networkEdges.ts#drawOrder

## Checks

- Typecheck. `strokeWidth.test.ts` runs the shader bodies with a list of uniforms (`env({...})`): add `u_roads: 0` there if it needs it. No expected result changes.
- One screenshot at zoom 16.5 on the t7924 scene (`artifacts/trainworld/scratch/t7924/cmp/edits.json`, its track 4 is the busway), with a second busway added across it. Look for one shade at bends and the crossing, solid kerbs, and a bus line still showing through.
- Strings: none. Changelog: `changelog.py add "built busways no longer have darker patches where pieces meet" --area track --fix --task T-7934`.

## Stop

**Stop and report if** thin lines show at the round ends at 16.5 (the rounding is too coarse or too fine: try 1/32 once, no further), or if the depth clear breaks the Reach view. Leftovers to accept: up to a pixel slightly darker at a round end's smoothed edge, and a piece just constructed may overlap until the network answers. Lines that don't run (alpha 0.55, `FADED_ALPHA`) probably overlap the same way: not in this task.

## Fixes from the check (T-7934-check.md, 12-27; they win over the text above)

1. Reach view (`u_paint == 5`): clear the depth buffer again before the second pass, and write the busway's depth after the final `a`; else other track is cut off under a busway it crosses. One picture of that view with such a crossing.
2. Discard pixels with `a <= 0.0` in the busway pass, so unseen corners write no depth.
3. `hasRoads` tests the whole look, `(flags & (F_LOOK | F_BLUEPRINT)) === BUSWAY_LOOK`: monorail shares the busway bit.
4. `u_roads` starts at 0, is set back to 0 at the end of `stroke()`, and the split happens only for `kind === 0 && cas === 0 && hasRoads && phase !== "under"`, not on blueprint-only passes.
5. The scene needs a bus line on the busway, to see that it still shows through. `changelog.py add ... --area track --fix --task T-7934 --by <tree>`.
Settled: other track is always drawn over a busway it crosses.
