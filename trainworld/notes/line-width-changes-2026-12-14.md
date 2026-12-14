# Why a line's width and stripe change along its way (Berlin, 2026-12-14)

Read only: code on master (efadc6b04), T-6176's uncommitted diff, T-6201's tree, and pixel widths cut from her three
pictures (`artifacts/trainworld/scratch/linewidth/measure.py`, `sep.py`). No browser probe: the code's formulas give the
measured widths. The pictures' scale, 1.25 device px to a CSS px, is inferred from that fit, not read from anywhere.

## What decides width and stripe now

`STROKE_VS` (rendererShaders.ts) per stroke segment, Line view, zoomed out until a double's tracks part:
`width = W x kind x (1 - loss) + lane x G x (1 - paired)`

- `W` the zoom's line width (strokeWidth.ts), `kind` 1.24, x 0.75 for tram, x high speed's 1 to 1.4.
- `G` 4 m on screen; `lane` is 1 on a stroke drawn for both tracks of a double, 0 on a stroke drawn for one track.
- `loss`: how far it is narrowed as one of several lines side by side (ribbonSlots.ts `placeAt` -> `widthRamp`).
- Stripe: 18% of the width each side of the middle, and none where `v_aa > 0`, which is set on any segment with `loss` above 0.

## 1. The high-speed line loses its stripe beside the tram

- Lines are put in one ribbon by nearness: tracks within 20 m, about the same direction, for 200 m or more (corridors.ts
  `CORRIDOR_M`, `steadyBeside`). Being on the same piece or track bundle is not asked. In her picture the two lines'
  middles are 13-16 px apart over the solid stretch, about 10-13 m, so 6-9 m between the nearest rails.
- Any narrowing at all, even 1%, removes the whole stripe (`v_aa <= 0.0`). The rule was meant for two high-speed lines in
  one bundle, where the gap between them stands in for the stripe. Beside a tram there is no such gap, so it fills solid.
- Measured: 18-19 px with the stripe, 14-20 px solid. It reads as wider mostly because it is filled.
- From: T-6176's first landing, 291d15041 (12-11). T-6163 (6d61bddc4) and T-6238 (f315026cd) made the narrowing start and
  stop by zoom on 8800, so it comes and goes along the line. The stripe rule is in 0.5.0.2 (live) too; there the
  ribbon is fixed for all zooms, since `PACK_LINES` is on only in dev and on 8800.

## 2. The tram line's width steps near island platforms

A line using both tracks of a double is sent in one of two forms (sim polylines.rs `stroke_groups`):

- **one stroke for both tracks**, on the middle, `lane` 1; or
- **one stroke per track**, `lane` 0, wherever a station pushes the piece's tracks apart (compile.rs `shares_line_stroke`
  refuses the whole piece), and on quads, crossovers and planned track.

The two forms are drawn by different rules:

| | both tracks in one stroke | one stroke per track | measured (her pictures) |
|---|---|---|---|
| zoomed out (tram-width-b, about zoom 15) | 0.93 W + G = 10.7 CSS px | both strokes pulled to the middle (`linePoints`): 0.93 W = 8.0 | 13.2-14.0 and 8.8-10.8 px; formula x 1.25 = 13.4 and 10.0 |
| zoomed in (tram-width-a, about zoom 17.5) | a pale band fills between the tracks (lane mode 1) | no fill; a pale fringe round each track | outer width the same, 27-28 px |

So the step is at the end of the piece next to the platform, where the form changes, not where the tracks part.

- From: T-6143, f1e0d6b2f (12-11), which added `G` to the one-stroke form only. T-5265 (c11453822, 12-03) had made both
  forms one width by pulling per-track strokes to the middle, and she said it looked good on 12-08. In 0.5.0.2, not in 0.4.7.4.
- The pale fill dates from 10-19 (d931dcf02). It ends at platforms because those pieces are sent per track (T-6004, 12-10).
- `strokeWidth.test.ts` checks each form alone (per-track strokes fold; the one stroke covers both rails), never that
  the two come out the same width.

## What T-6176's diff does to each

| | effect |
|---|---|
| stripe beside another line | fixed: the `v_aa` test is gone, each line sizes its stripe from its own width. Two high-speed lines in a bundle each get a stripe again, undoing her 12-11 look |
| narrowing beside a line on other tracks | not fixed: the nearness test is unchanged, so a lone high-speed line near a tram goes 100% -> 55% (about 51% today at full overlap) and starts a little sooner |
| width step at platforms | left as it is: `pairW = lfm * G * (1 - bandOut)` keeps `G` on one form only. The diff also stores the lane on every segment (`writeKinds`, `lineKind`'s `gap`) to carry that difference |
| pale fill | left as it is |

T-6201 changes none of the rules above. Its tree edits the same files (bandConstants, networkEval, networkLines, pick,
renderer*, rendererShaders) for trains; it does not touch ribbonSlots.ts, lineBands.ts or strokeWidth.ts.

## The rule

**A line's width is its kind's width at this zoom, times its share of its track bundle. Nothing else changes it: not how
its strokes are sent, and not a line on other tracks.** The share is 100 / 55 / 43% for 1 / 2 / 3 or more lines, eased
where a line joins or leaves. Owner: bandConstants.ts (`bandLoss`, `bandWidth`). The stripe is a share of that width.

### A. Into T-6176 before it lands (45-60 min)

1. One width for both forms, Line view (25-30 min): the tracks' spacing shows only as the bands let go close in,
   `pairW = lfm * G * (1 - bandOn)`, the amount per-track strokes have already moved apart. Change: STROKE_VS `pairW`;
   `bandStyle.gap` in rendererDraw.ts `strokeUniforms` and drawnJoins.ts `bandViews` take the same factor. While lines
   are fully side by side the gap is then 0, so see whether `lineKind` can drop its lane part. Traffic view stays as is: its
   thinnest lines need `G` to cover both rails (T-5878's check).
   - Seen: lone lines on double track get thinner around zoom 14-16, about 20-25% at zoom 15 (tram 10.7 -> 8.0, high speed
     13.4 -> 10.6 CSS px), back to the width she approved on 12-08. The 55% and 43% are shares of this width.
   - Test: in strokeWidth.test.ts, both forms give the same outer width at every zoom from 10 until the tracks part.
2. Zoomed in, no pale fill in the Line view (20-30 min, needs her word): lines take the branch rails already use (`bareOpen`:
   each track its own stroke and casing). The third branch stays for the Traffic view, where the band shows riders.
   - Left over: zoomed in, a high-speed line's thin centre line between its tracks is drawn only on the one-stroke form,
     so it stops beside an island platform. Small; look at it after step 1.
3. Stripe: already in the diff. Add one case: a high-speed line beside one other line has a stripe.

### B. Its own task, after T-6176 and T-6201 (120-150 min, an estimate; Opus or Astra)

Only lines in the same track bundle narrow each other. Same bundle: on the same piece, or nearest rails one track
spacing apart (middles at most 2 m x the two pieces' track counts, plus a little). Her Berlin pair is 10-13 m against a
limit of 8 m, by the picture's scale; check it on a save that has the lines.

- ribbonSlots.ts `placeAt`: `q`, `contacts` and T-6176's `thirds` count bundle mates only; `RibbonPlace` needs each piece's track count.
- Lines from different bundles that would overlap still move apart, at full width, so spacing is half of each line's own
  width, not one shared slot. That replaces T-6176's `slotScale`, and every reader of a slot follows (strokes, trains,
  picking, chevrons, join check). This is the part with a real design call, and why it doesn't belong in T-6176.
- Far out, two such lines side by side are then 200% wide where T-6176 draws 110%.
