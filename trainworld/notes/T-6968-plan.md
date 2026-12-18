# T-6968 plan: bare track looks the same in Line and Traffic view (the grey middle at half width in both)

Written 12-18 against master dd8390892. Read only; nothing run. Folded into T-6967's landing (same function, same
test file): notes/T-6967-plan.md. Paths under `trainworld/app/src/map/`.

Her words. 12-17 (T-6900): "lets not have the grey stripe come off. rather lets make it half width." 12-18: "i asked
for the middle line of high speed track to be drawn half as thick. it still looks the same thickness as the outer
track"; then "it seems like the grey center line is half width in line view but not traffic view for some reason. i
just want it to be half width in traffic view as well. bare track should always look the exact same in line view and
traffic view.... that is how default bare track should look."

## Where it is drawn
Built high speed track with its tracks drawn apart is three passes (`laneModes(bareApart, "rails")` = 2, 3, 1): each
rail, then the grey middle (lane mode 1, `STRIPE_ONLY`). The middle's half width is `max(0.3, 0.08 * G)` in
`STROKE_VS`, then T-6900's halving: `if (lm == 1 && u_kind == 0 && !bpShape && u_paint == 0 && u_band_traffic == 0)
hs *= 0.5;`. The `u_band_traffic == 0` clause keeps Traffic view at full width: at Leeds close in (4 m = 11 px) the
Traffic middle is 1.8 px against 2.3 px rails, so it reads as a third rail; Line view's is 0.9 px.

That clause is the only place bare track reads the view: everything else in `STROKE_VS` that tests
`u_band_traffic` (`trafficLine`, `tBand`) is a line's, and rendererDraw.ts `stroke` gives kind 0 the "rails" look in
both views. So deleting it makes bare track one look in both views.

## Simplest model and invariant
- **Invariant:** bare track (built, any kind) draws the same pixels in Line view and Traffic view at every zoom and lane
  mode; built high speed track's grey middle is half its old width in both.
- **The change:** drop `u_band_traffic == 0` from that line. One owner of the bare-track look stays `STROKE_VS` with
  no view key; no second copy.
- **Why not "half of the rail's width":** her 12-18 follow-up says Line view's middle is right; making it half the
  rail would widen it there (0.9 to about 1.1 px at Leeds), which she didn't ask for.
- **Track rules:** 0 added, 0 removed.

## Readers, from a search (owner in brackets)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| middle half width `hs` (lm 1) | rendererShaders.ts:590-599; strokeWidth.test.ts:190-193, :209-217 | rendererShaders.ts `STROKE_VS` |
| `u_band_traffic` | rendererShaders.ts:232, :366, :383, :594; rendererDraw.ts:186 | rendererDraw.ts `strokeUniforms` |
| bare track's look per view | rendererDraw.ts:269-271 (`look` "rails" for kind 0 in both views) | rendererDraw.ts `stroke` |

## Deletes
- The `u_band_traffic == 0` clause.

## What the player will see
In Traffic view, high speed track's grey middle line, where its two tracks are drawn apart, is half as wide as before,
as in Line view, so it no longer looks like a third track. Bare track is the same in both views.

## Not asked for (one question each)
- Level, Speed and Profit views still draw that middle at full width (the clause's `u_paint == 0`). Half width there too?

## Edit time and derived state
None: one shader condition. Derived state: none.

## Goals
None made less true.

## Production files
- trainworld/app/src/map/rendererShaders.ts#STROKE_VS
- trainworld/app/src/map/strokeWidth.test.ts#*
- trainworld/docs/ui-map.md ("High-speed track": the half width holds in Line and Traffic view)

## Tests and done
- **strokeWidth.test.ts, new loop:** bare track of each kind (rail, tram, high speed; built) x lane modes the renderer
  draws (`laneModes` touching and apart) x zooms 9-20 every 0.5: the shader slice gives the same width, offset, stripe
  and wire with `u_band_traffic` 0 and 1.
- **Changed expectation (her 12-18 words authorise it):** `partedStripe({ traffic: 1 })` goes from 0.8 to 0.4, as
  Line view's; the Traffic line, overlay, blueprint and ghost cases stay 0.8.
- Typecheck, the test run and gates as in T-6967. **Screenshot:** her Leeds save east of Regent St at zoom 17.5,
  Line and Traffic view side by side, master vs after: the middle line the same width in both.

## Estimate
About 10 min inside T-6967's landing (alone: about 20 min, one Astra run). Builder Astra.

VERDICT: simplest
