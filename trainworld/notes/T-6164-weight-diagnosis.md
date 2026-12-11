# T-6164 follow-up: why a high-speed pair still reads thinner than one lone line

Read only, against master with T-6164 landed (cd8acc999). Numbers are CSS px at dpr 1, Line view, NYC latitude, her
day-506 save, two high-speed lines on double track Fanwood to Plainfield. Code: strokeWidth.ts (`LINE_PX`, `LINE_K`),
rendererParts.ts (`HSR_WIDTH`, `HSR_STRIPE_PX`), bandConstants.ts (`BAND_SHARE`, `bandGapPx`), rendererShaders.ts
STROKE_VS :299-353 (widths), :386-397 (min clamp, `v_aa`), :507 (stripe), STROKE_FS :577-586.
Measured from `artifacts/trainworld/scratch/t6164/shot-{A,C}-fw-z*.png` with a perpendicular-profile script
(scratchpad, not kept): averaged across 60 cuts per stretch, "extent" is where the line is over half dark.

## The widths, from the code

- Lone line, colour: `LINE_K` 1.24 x `HSR_WIDTH` h x W + G (the double's 4 m, `pairW`). Centre stripe 2 x 0.18 x width
  once the width passes 3-5 px (`HSR_STRIPE_PX`).
- Band, colour: slot `BAND_SHARE` 0.8 x W, whatever the kind (`bandWidth` drops h by design, T-5398), no G
  (`pairW` x (1 - bandOn)), minus the gap (15% of the slot, at most 1 px). Its own stripe, sized the same way from its
  colour. Its smoothed sides (`v_aa`, FS :580, ramp `1.6d - 0.5`) put the half-dark edge 0.125 px inside the colour:
  0.25 px per band.
- The gap is cut from both sides of every band, so the ribbon's outer edge also loses half a gap each side: a pair's
  outer edge is 2 x slot - gap - 0.25, not 2 x slot.

| zoom | W | h | lone colour (G) | lone stripe | lone dark sides | slot | gap | band colour | band stripe | band dark sides | pair outer / lone |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10.5 | 3.09 | 1.29 | 5.03 (0.10) | 1.8 | 2 x 1.6 | 2.47 | 0.37 | 2.10 | none | 1 x 1.85 each | 4.32 / 5.03 = 0.86 |
| 11 | 3.75 | 1.25 | 5.95 (0.14) | 2.1 | 2 x 1.9 | 3.00 | 0.45 | 2.55 | none | 1 x 2.3 each | 5.30 / 5.95 = 0.89 |
| 13 | 6.24 | 1 | 8.29 (0.55) | 3.0 | 2 x 2.65 | 4.99 | 0.75 | 4.24 | 1.0 | 2 x 1.5 each | 8.98 / 8.29 = 1.08 |
| 15 | 8.58 | 1 | 12.84 (2.2) | 4.6 | 2 x 4.1 | 6.86 | 1.00 | 5.86 | 2.1 | 2 x 1.75 each | 12.48 / 12.84 = 0.97 |

Plain (not high-speed) pairs: outer 1.10x a lone line at z10.5, 1.08x at z13, 0.97x at z15, solid bands (Times Sq).

## Measured (C = 0.15, the landed one)

| zoom | pair extent | lone extent | pair darkest L | lone darkest L | look |
|---|---|---|---|---|---|
| 10.5 | 4.25 | 5.0-5.25 | 124 | 134-144 | pair one solid stroke, lone two dark rails round a light core |
| 11 | 5.25 | 5.75 | 122 | 127-129 | same |
| 13 | 9.25 | 8.25 | 147 | 122-123 | pair four ~1.5 px strokes that never reach the line's colour; lone two 2.6 px |

(z15 shots have no line in frame: the camera at z15 missed the track, so the sheet's z15 row checks nothing.)

## Causes, by size

1. **z12.3 in: each band has its own high-speed stripe.** Two bands make four thin dark strokes (1.5 px at z13,
   1.75 at z15) where a lone line has two heavy ones (2.65, 4.1). Thin strokes read light and their pixels never reach
   the full colour (L 147 against 122). The pair carries as much or more ink in total (measured 764-769 against
   557-696 L x px at z13), so an ink count (T-6164's plan) calls it fine; what reads is stroke weight. This is the
   dominant cause where the stretch is drawn with stripes.
2. **z10-12: the pair's outer edge is 0.6-0.7 px narrower than a lone line** (0.86-0.89x): half a gap lost on each
   outer side (0.37-0.45 px together), the band's sharp side ramp (0.25), the lone line's G (0.10-0.14). h is no loss
   here: 2 x 0.8 = 1.6 W just matches 1.24 x 1.29 W. Below z10.5 h climbs to 1.4 and the shortfall grows a little.
3. Not causes: the 1 px minimum (only below about z9.7, where bands fold anyway), opacity (1 for running lines),
   casing (drawn once round the whole ribbon, same rim as a lone line), muting (only with a line picked).

## Simplest rule

**A band is its line drawn narrower, the same kind and look: no centre stripe of its own (the casing gap between bands
stands in for it), and on high-speed track its slot takes high speed's width too.**

- Stripe: one condition in STROKE_VS :509, no stripe on a band's colour pass (`v_aa > 0`). A high-speed pair then
  reads dark, light gap, dark, like a lone high-speed line: dark sides 4.0 px at z13 (lone 2.65), 5.6 at z15 (lone
  4.1). Touches nothing else (pitch, trains, picking).
- Slot: pitch `BAND_SHARE` x h x W on high-speed pieces. Pair outer 1.12x at z10.5 and z11; nothing changes
  from z13 in (h = 1).

## Costs and risks

- No stripe on bands: a bundled high-speed stretch loses its own high-speed mark; a ribbon mixing a high-speed track
  with a conventional one (a corridor of parallel tracks) no longer shows which band is which. N >= 3 high-speed
  ribbons become solid bands, like subway ribbons now.
- h in the pitch: every CPU reader of the pitch must take the same h (`bandShiftAt` for trains, shown from z10;
  picking; one-way chevrons; `FIT_UNITS` is at z15, unaffected), and a mixed ribbon needs one h for all its lines
  (its widest), or bands overlap. More lines to touch than the stripe change; worth it only if she still sees z10-11
  pairs as thin after the stripe change.
- N: bands do not scale per N beyond the fixed pitch; a ribbon of N is N x 0.8 W (2.4-4.8 W for 3-6 lines), already
  far over a lone line (1.24-1.6 W). Times Sq (subway, h = 1, at z15.5) is unchanged by either rule. Raising
  `BAND_SHARE` itself instead would widen every Manhattan ribbon and change where `fitGroups` holds ribbons.

## Old numbers

- `BAND_SHARE` 0.8 (Anita 10-29, "a band's width as a share of a line's") was set when a lone line was 1.0 of the
  ramp; since T-5733 (12-07) a lone line is 1.24, and high speed 1.25-1.4 more far out, so a band is 65% of a plain lone
  line and 46-52% of a far-out high-speed one. Plain pairs still come out wider, so it does no harm there, but the
  comment no longer says what the number is.
- `HSR_STRIPE_PX` [3, 5] and the stripe's 0.18 share were sized on lone lines; on a 4-6 px band they leave 1.5-1.75 px
  of colour each side.
