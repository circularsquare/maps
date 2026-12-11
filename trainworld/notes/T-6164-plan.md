# T-6164 plan: two bundled lines weigh as much as one lone line

Written against master 03b52f26a (T-6147 landed). Read only; nothing here was run in the game. Numbers: CSS px at dpr 1,
Line view, NYC latitude, from `artifacts/trainworld/scratch/plan6164/weights.py` and `versions.py` (outputs beside them).

## Why the bundle is lighter
A lone line on double track is `LINE_K` (1.24) x the line ramp `wLine` (x `HSR_WIDTH` 1.25-1.4 far out for high speed),
plus 4 m on screen (`pairW`). Two bands sit at a fixed pitch of `BAND_SHARE` (0.8) x `wLine` each, so the pitch alone
gives 1.6 x `wLine`: enough ink. What takes it away, worst far out:
1. **The 1 px gap is fixed** (`BAND_GAP_PX`, rendererShaders.ts:352 takes it off every band's colour). At z10.5 a slot is
   2.5 px and loses 1 px (40%); at z15 a slot is 6.9 px and loses 15%. At z10 the 1 px floor (`max(1.0, ...)`) leaves
   two 1 px bands with a 0.9 px gap beside a 4.1 px lone line.
2. **A high-speed band's centre line is sized from its smoothed quad** (`hs` at :505 reads `w` after :395 adds 1 px for
   the edge ramp), so from z12 each band carries a light stripe 0.36 px wider than its colour warrants. Two stripes plus
   the gap make three light lines where a lone line has one.

Dark ink of two bands over one lone line (high speed counts its light centre line as not ink):

| zoom | 10 | 10.5 | 11 | 12 | 13 | 14 | 15 | 15.5 |
|---|---|---|---|---|---|---|---|---|
| wLine px | 2.43 | 3.09 | 3.75 | 5.07 | 6.24 | 7.41 | 8.58 | 8.58 |
| plain, now | 0.49 | 0.62 | 0.73 | 0.86 | 0.90 | 0.91 | 0.87 | 0.82 |
| high speed, now | 0.46 | 0.76 | 0.92 | 0.86 | 0.73 | 0.77 | 0.76 | 0.71 |
| plain, gap share 0.15 | 0.91 | 0.94 | 0.96 | 0.97 | 0.96 | 0.93 | 0.87 | 0.82 |
| high speed, 0.15 + stripe fix | 0.86 | 1.15 | 1.21 | 1.29 | 1.11 | 0.90 | 0.85 | 0.80 |

Her screenshot (two dark strokes, one light gap, no stripes) is about z10-11, the worst plain/high-speed band.
(High speed over 1.0 at z11-12 is the lone line's stripe already on while a 2.7 px band has none: a lone striped line
still reads as one heavy line, so this measure overstates the lone line's lightness there.)

## Invariant
**Two bands carry one lone line's ink at every zoom: the casing gap between bands is a fixed share of a slot,
`BAND_GAP_SHARE` x `BAND_SHARE` x `wLine`, at most `BAND_GAP_PX`, and nothing else in a band is sized from that gap's
pixels.** For plain lines, 2 x (slot minus gap) / (`LINE_K` x `wLine`) = 2 x 0.8 x 0.85 / 1.24 = 1.10 at every zoom.
Pitch, `BAND_SHARE`, slots, trains, chevrons, picking and lineBands.ts `FIT_UNITS` (:31) don't move: only colour
width changes. With 0.15 the cap holds from z14.8 in, so z15 and Times Sq at 15.5 are pixel-identical.

## Changes, one landing (UI row: typecheck + one screenshot sheet)
- `app/src/map/bandConstants.ts#BAND_GAP_PX`: stays as the cap; add `BAND_GAP_SHARE = 0.15` and
  `bandGapPx(slotPx) = min(BAND_GAP_PX, BAND_GAP_SHARE * slotPx)` beside it (comment: Anita T-6164).
- `app/src/map/rendererDraw.ts#strokeUniforms` :168: `u_band_gap` = `bandGapPx(BAND_SHARE * wLine / dpr) * dpr` (0 with
  `?perfOff=bandGap`, as now). One uniform, so the Traffic view takes the same gap at the same zoom.
- `app/src/map/rendererShaders.ts#STROKE_VS` :505: the stripe's width from the band's colour, `v_aa > 0 ? 2 * v_aa : w`
  (v_aa is set only on a band's colour pass in lane mode 0, the one pass that stripes a band; track has v_aa 0).
- `app/src/map/bandConstants.test.ts` :82, :107, :113: the Traffic check's gap becomes `bandGapPx(BAND_SHARE * W)`; one
  new assert: for z 9.5-16 in 0.5 steps, 2 x max(1, slot - gap) is 0.9-1.15 of `LINE_K` x `wLine` (LINE_PX x 1).
- `docs/ui-map.md` :256: "colour less 1 px" becomes "less 15% of its slot, at most 1 px".

## Every reader of what changes (grep, master)
- `BAND_GAP_PX`: bandConstants.ts:25; rendererDraw.ts:15, :168; bandConstants.test.ts:2, :82, :107, :113; docs/ui-map.md:256.
- `u_band_gap`: rendererShaders.ts:156 (decl), :352 (only use); renderer.ts:427 (uniform list); rendererDraw.ts:168;
  strokeWidth.test.ts:49 (stub 0, unaffected).
- `hs` / `v_stripe`: rendererShaders.ts:505-509 (set), :581-585 (fragment). Lone strokes and track keep `w`.
- Not touched: `BAND_SHARE` (slotShift, bandWidth, BAND_WIDTH_GLSL, :352's ease, :421, lineBands.ts:31), `BAND_FOLD_PX`.

## What the player will see
Line view, two or more lines side by side, zoomed out past about z14.8: each band's colour wider, the white line between
them thinner (0.3 px at z10, 0.6 at z12, 0.75 at z13), so a pair reads about as heavy as one line. Ribbons of 4+ are
heavier far out the same way (n lines about n/2 lone lines). High-speed bands at z12-14 get a narrower centre line.
Traffic view bands gain the same fraction of a pixel. From z14.8 in, nothing changes. No new text. One changelog
item (map area): "Lines drawn side by side look as heavy as a single line when zoomed out".

## Check (her save, one sheet)
Copy `artifacts/trainworld/scratch/t6147/shots.mjs` and `sheet.mjs` into the builder's scratch. Save
`artifacts/trainworld/scratch/t6147/fetched/trainsworld-new-york-boblovespi-day-506.save`, Line view, lines side by side.
Rows: Fanwood to Plainfield (the shared stretch with a lone leg in frame) at z10.5, 11, 13, 15, and Times Sq at 15.5.
z10.5 is added to her three: the table's worst plain/high-speed point. Columns: master, then `BAND_GAP_SHARE`
0.10, 0.15, 0.25 (0.10 also thins Times Sq's gap to 0.7 px at 15.5; 0.15 and 0.25 leave it 1 px). Versions by a
temporary `?gapShare=` read in `bandGapPx`, deleted before the report (gates.mjs lists it otherwise). Recommend 0.15
on the sheet; she picks. `npx vite-node src/map/bandConstants.test.ts`, `npm run check --prefix trainworld/app`,
`node trainworld/checks/gates.mjs --change fix`.

## Overlap and estimate
t6165 changes rendererDraw.ts (stationsPass only, :462-945) and t6148 docs/ui-map.md (:304): no shared hunks.
Similar: T-5464's build 6.7 min (Sonnet), T-6112's 31.7 min (Opus). About 15 lines; the sheet (5 loads of her save,
4 versions) is most of it: **about 25-35 min, Sonnet** (the brief settles every call; the number is hers).

VERDICT: simplest (one constant's rule and one shader line; pitch and layout untouched; the only simpler, a smaller
fixed gap such as 0.5 px, also changes Times Sq at 15.5 and still eats 20% of a z10.5 slot)
