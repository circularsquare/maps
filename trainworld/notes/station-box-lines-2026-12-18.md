# Lines inside station boxes jump sideways (her 12-18, Throstle Terrace, Leeds)

Read only, nothing run. Master 51751e0f1, tdraw's tree read for overlap. Spacings measured from her four pictures
(zoomed out 1 to zoomed in 4) with a pixel script.

## True geometry (the sim)
Around the island the tracks are pushed apart beside the platform and past its ends; spacing changes only between a
platform's end and the next platform (track-rules R16, R89; sim net/spread.rs). Fixed in metres, never moves with zoom.
Inside and outside the box the true spacing is the same: picture 4, 75 px apart both sides (about 4.7 x 4 m, estimated).

## Drawn only
A built line on a double is one stroke; its two edges are the "stripes". Its width is line width W plus a spread.
1. **Zoom pull, everywhere.** Spread = `max(true gap x growth, true gap - W)` (strokeWidth.ts `lineSpreadPx`,
   `lineGrowth`; rendererShaders.ts `loneSpread`, `pairW`). Growth is under 1 until zoomed in, so the stripes sit closer
   than the tracks. Outside the box: picture 1 one solid 9 px band, 2 one 12 px band, 3 stripes 16 apart (tracks about
   26), 4 at the true 75.
2. **Box cap, used twice.** In a box the line is drawn again (rendererDraw.ts `trackStrokes(trackCap)`, TRACK_IN_BOX 0.3
   of the box's white). Thinning each stripe to the cap is intended; but the thinned width also goes into `loneW`
   (rendererShaders.ts:416), so into growth and the `gap - W` floor. Thinner W, bigger spread: the stripes jump out.
   Picture 1: 3 px stripes about 6 apart, so the solid band opens into two stripes. Picture 2: 12.7 apart, the true
   spacing, against the rim (outside: 12 px solid). Picture 3: 21 apart inside, 16 outside. Picture 4: growth 1 both
   sides, no jump. All measured. Along the line at one zoom: middle, out to the box sides at its end, back past the
   other end, which is her "middle, sides, back toward the middle". Worst at mid zoom (pictures 2-3).
3. **Cousins, from code, not in her pictures.** Lines sharing a track squeeze to the middle in a box (`bandCap`,
   rendererShaders.ts:519). Bare double drawn as one stroke (zoomed out, before its tracks part) is capped after the
   spacing is added (:474), so an island's grey squeezes in; docs/ui-map.md "Inside the white" says before.
- "Three stripes" (picture 1): measured two blue ones (3 px, 1-2 px white between), a grey true-track pixel outside each;
  guess those read as a third. Check: guesses of 4 m on screen = 2, 2.6, 5.5, 16 px and a 4.7 x 4 m true gap reproduce
  every spacing above within a pixel. Zooms guessed about 15.5, 16, 17, 18.5 at pixel ratio 1.

## Simplest model
**Each stripe of a line is centred on its own true track at every zoom, inside a box and out; a box only thins
strokes, never moves them.** Spread = true gap (times the ribbon fade it already has).
- Player sees: picture 1, outside a solid band about 15 px (9 today), inside two thin stripes on the same centres over
  the grey tracks; 2, two 7 px stripes 13 apart (one 20 px band) outside, thin ones on the same centres inside; 3, 26
  apart both sides (16 and 21 today); 4 unchanged. No sideways step at a box end at any zoom, only thickness changes.
- Deletes: `lineGrowth` (TS and GLSL twin), the growth and floor in `lineSpreadPx`, the `u_cap` passed to `loneW`, the
  growth asserts in strokeWidth.test.ts (T-6592 L2 / T-6998 L1 block). `laneState.grow` stays (blueprint). With the
  cousins: `bandCap`, and bare track capped per track before the spacing, as the doc says.
- Cost: every double's line is wider at mid zoom, by 4 m on screen on plain double (a few px near z15-16) and by the
  push at islands. Goal 1 of lines (width only from lines beside it) holds per stripe, but far out a double's outline is
  no longer one line wide. Her call.
- Box-only version: pass the uncapped width to `loneW` (one argument). Stops the jump, keeps the pull, and at mid zoom
  the blue sits nearer the box middle than the grey tracks it runs on. I would not pick it.

## Overlap
- **T-7025 does not cover this.** Its re-plan changes no drawing and asks her to accept splits and station approaches
  poking out of a double by up to 3 px at z15.5-16.5. Same root: the pair drawn narrower than its rails. The full rule
  closes those too (pair on the true rails, where one-track strokes already are). Put both to her together.
- **T-7027/T-7028 (tdraw)** move these STROKE_VS lines into a shared function, behaviour kept (`loneW` still capped).
  No conflict; start after tdraw lands.

## Suggested task
- Line map-look. "Lines sit on their own tracks at every zoom, inside station boxes too". After T-7027, T-7028; serves
  lines goal 3; big-design ack (changes every double's look).
- Context: Her 12-18 Throstle Terrace pictures: in a box a double's line jumps to the box sides and back, because the
  box's thinner stroke also widens the spread; outside, lines are pulled toward the middle until zoomed in.
- Goal: Each stripe of a line on a double is centred on its true track at every zoom; a station box only thins strokes.
- Files: app/src/map/rendererShaders.ts, strokeWidth.ts, strokeWidth.test.ts; docs/ui-map.md (lines on a built
  double, Inside the white), docs/track-rules.md (E19, R38), DECISIONS.md.
