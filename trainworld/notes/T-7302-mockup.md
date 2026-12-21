# T-7302 mock-up of the line drawing rule on her Warsaw day-382 save (12-20)

No game code changed. Scripts, data and full numbers: `artifacts/trainworld/scratch/line-mockup/`. Sheets for her:
`artifacts/trainworld/review/line-mockup-{reduta,prymasa,east,swaps}.png`. "Now" is a real 8800 screenshot; the variants are
drawn over the same view with lines hidden. Stations and trains are off in both, so box narrowing is not judged here.

## What happens today
- **Shift** = slot part (place in the bundle, px) + pull part (metres from own track to the bundle's middle, times zoom),
  added in `lineShiftPx` (bandConstants.ts). The two cancel where a line joins only at the zoom and widths they were fitted for.
- **Line view** refits by zoom: `viewStrokeSetup` passes the zoom's pitch and `bandAt`/`bandEnd` turn bends on or off.
- **Traffic view** passes `FIXED_PITCH`, so bundles are the ones that touch at zoom 15 in Line view, at every zoom, with slots from
  riders' widths (`trafficBands`, `placesOf`/`knotValue`). Above 15 the pull grows with zoom and the slot doesn't.
- **Width**: Line view thins purple 10.6 -> 5.9 px while alone (`runWidths` stamps the walk's tightest place). Traffic only
  loses the 1 px gap.

Numbers per spot: `render/part1.txt`. Worst: purple at Prymasa, Traffic 15.5, 10.5 px off its track with nothing touching.
At Reduta 15.5: slot -8.0 px, pull +13.0 px, so +5 px within about 35 m of track. Her picture fits zoom about 15.5
(purple to yellow 27 px).

## The rule (rule.mjs)
1. Across each place take every line within 90 px running alongside (fading out between about 35 and 60 degrees).
2. B, C: thin each line only as far as its own overlap needs, to today's bundled width; at most 5 px of change per 100 px of line.
3. Move lines the least total squared distance that leaves them side by side. No overlap, no move. Bundles centre themselves.
4. Turn from the track at most 8.5 degrees; round corners over 9 px.
5. Order: the tracks' order on the ground. On a shared track, the side the other line comes from or leaves to; if the two
   ends disagree, one swap halfway between.
- A: full width, shift only. B: thin first. C: B, and a line whose own two tracks are nearer than one thin band all along a
  stretch is drawn once there. In Traffic B = A, since width there means riders.

## Whole save (about 320 km of line)
off = km over 1 px off its track where full-width lines don't overlap. thin = km under 90% width with no overlap there.
turn = largest angle from the track. jump = largest width change in 20 px. hidden = km where two lines cover each other by over 1 px.

Now, C and D: round 2's table. A and B: `render/measures.txt`.
Per 100 px, width change is the same now and in C, so only the 20 px version works as a test.

## Do the measures catch her pictures (now -> C, `render/spots.txt`)
- (These too leave out the game's pull.) Purple, Reduta, Traffic 15.5: off 0.11 km -> 0, turn 15.6 -> 3.7 degrees. Line 15.5: caught only by thin (0.25 km -> 0).
- Prymasa 15: turn 13.3 -> 6.5 (Line), 30.9 -> 6.8 (Traffic); swaps 6 -> 0 (Line). "Off" misses the Line kink: lines there do touch.
- Lone green, Line 15: thin 0.18 -> 0.01 km. Warsaw East, Line 15: swaps 6 -> 0.
- Swaps over the whole save can't have a target of 0: tracks that really cross count too. Test swaps on shared track instead.

## Left open after C
- Line 13 has more thin-alone line than now (3.6 against 1.8 km), the price of widening gradually.
- Not checked: trams, planned track, station boxes, edit time. The rule reads both directions along a line (limits, order), so an
  edit can change drawing beyond the edited piece.

# Round 2: D (12-20, after "excelleent. i like it" on C)

Sheets: `review/line-mockup-c-vs-d.png`, `-c-vs-d-close.png` (each fixed place), `-nyc-now-vs-d.png`. `build(view, zoom, { D: true })` in rule.mjs.
- **Little angles at Warsaw East.** Cause: `railOff`, the game's pull of a single track's line towards its double's middle
  (T-7025). It runs at 5.3 px (zoom 16) along the piece and falls to 0 over the last few px at the piece's end. C took it over as the line's own place, so
  no limit applied; today's game has the same step. The track itself is smooth. D uses the real track; a single only meets the end of a
  double it joins, and eases off from there.
- **Drawn once.** A line is drawn once, beside the others, where its two tracks go round the outside of other lines. Prymasa is not
  that: red and yellow each have a track inside and outside the other's, two pairs side by side, so both are drawn. Limits: the two
  tracks are within 40 m and come back together (green west of Warsaw East goes off on two routes, so it keeps both; without this it
  crossed red and yellow). Decided for the whole stretch: once while thin lines don't fit on their own tracks over half of it.
  At Warsaw East that is once at 14 and 15, both sides at 16. The zoom step between is not drawn or eased.
- **Hidden red** went with the above: yellow no longer crosses red.
- **Swaps.** One side per stretch between places where either line splits or parts, so a swap can only fall there. Reduta: now at the
  junction west of the middle, with a short red-green overlap at zoom 14. Prymasa: the fork is as in C, but yellow's crossing of
  green east of it (C has it too, just past the frame) moves west into the zoom 14 picture, where yellow's two tracks join.

Warsaw, whole save, now / C / D, columns as defined under "Whole save". **Correction:** round 1's off and turn left out the game's pull
(`railOff`, up to half a line's width). Counted from the real track, C is off for 21 to 109 km, not the 0.1 to 0.9 reported then; D for
0.3 to 1.6, mostly lines drawn once. D still turns past 8.5 degrees in places (17 at zoom 16), since the easing at a joint adds to the
bundle's own turn: one limit on the sum would fix it. At Warsaw East's angles, Line 16: 20 degrees in C, gone in D.

| View, zoom | off km | thin km | turn | jump | swaps | hidden km |
|---|---|---|---|---|---|---|
| line 13 | 23.12 / 21.35 / 0.77 | 1.81 / 3.63 / 3.56 | 32.3 / 11.5 / 8.5 | 3.5 / 1.1 / 1.1 | 10 / 7 / 7 | 8 / 4.88 / 4.95 |
| line 13.5 | 83.75 / 73.52 / 0.73 | 3.36 / 3.3 / 3.19 | 35.4 / 12.7 / 8.5 | 3.8 / 1 / 1 | 13 / 9 / 7 | 7.84 / 4.3 / 3.48 |
| line 14 | 131.13 / 103.85 / 0.81 | 4.71 / 2.82 / 2.59 | 33.9 / 12.8 / 9.6 | 4.1 / 1 / 1 | 22 / 10 / 9 | 6.52 / 3.29 / 2.48 |
| line 14.5 | 123.92 / 103.65 / 0.69 | 6.92 / 2.32 / 1.95 | 30 / 15.2 / 12.1 | 4.5 / 1 / 1 | 33 / 13 / 7 | 9.09 / 2.46 / 1.68 |
| line 15 | 107.44 / 106.37 / 0.9 | 9.2 / 1.48 / 1.15 | 36.3 / 15.5 / 10.4 | 4.8 / 1.1 / 1.1 | 44 / 12 / 8 | 10.34 / 1.85 / 1.23 |
| line 16 | 110.26 / 109.29 / 0.28 | 18.13 / 1.11 / 0.97 | 16.9 / 20.4 / 16.9 | 3.1 / 1 / 1 | 18 / 16 / 12 | 38.81 / 1.01 / 0.86 |
| traffic 13 | 20.89 / 21.48 / 1.07 | 7.24 / 0 / 0 | 31.9 / 10.3 / 8.4 | 0.7 / 0 / 0 | 20 / 8 / 7 | 7.73 / 3.6 / 3.82 |
| traffic 13.5 | 82.08 / 73.76 / 0.87 | 8.86 / 0 / 0 | 39.9 / 13.9 / 8.5 | 0.8 / 0 / 0 | 22 / 9 / 7 | 5.25 / 3.61 / 2.9 |
| traffic 14 | 131.2 / 103.92 / 1.6 | 13.02 / 0 / 0 | 41.4 / 13.9 / 8.5 | 0.9 / 0 / 0 | 24 / 9 / 9 | 3.63 / 2.91 / 2 |
| traffic 14.5 | 132.59 / 103.84 / 0.34 | 16.88 / 0 / 0 | 49 / 9.4 / 9.8 | 1.3 / 0 / 0 | 24 / 10 / 9 | 2.49 / 2.23 / 1.63 |
| traffic 15 | 138.91 / 83.24 / 0.69 | 22.22 / 0 / 0 | 48.2 / 10.5 / 11.1 | 2.8 / 0 / 0 | 26 / 11 / 8 | 2.37 / 1.7 / 1.24 |
| traffic 16 | 146.77 / 81 / 0.56 | 33.25 / 0 / 0 | 31.6 / 19.6 / 17.2 | 5.2 / 0 / 0 | 29 / 16 / 11 | 30.91 / 1.04 / 0.84 |

## New York (T-007-real-nyc.save, only strokes within 2.2 km of Times Square and Woodside)
**Times Square: better.** Traffic's spikes and jagged edges are gone. Still wrong: crossings on Sixth Avenue (Line 14, 15), and in
Traffic wide lines cover narrower ones.
**Woodside: not good enough.** D removes today's spikes at the station, but south-east of it today draws neat parallel lines and D
draws them crossing and covering each other. About 17 lines on a few tracks (28 m) need up to 74 px of shift; at 8.5 degrees they got
about 30 there. Allowing 22 or 45 degrees separates them but they weave, because sides are chosen pair by pair, which gives a big bundle
no steady order. Today's order on shared tracks (`ORDER=game`, slots at zoom 13) didn't fix it.
Next to try: one order for all lines of a bundle at once (`networkOrder` in lineBands.ts is a start), and a turn limit that grows
with the shift needed.

Now -> D, swaps: Line 14 690 -> 290, Line 15 816 -> 369, Traffic 14 738 -> 273, Traffic 15 841 -> 361. Hidden km: 101 -> 62, 98 -> 45,
123 -> 98, 108 -> 66. The numbers improve even where Woodside looks worse, so a build can't be judged on them alone: look at Woodside too.
Rerun: `SAVE_DIR=nyc CLIP="lng,lat,km;..."` before cells.mjs and measure.mjs; `nyc.mjs` loads the save, `nyc_shots.mjs` takes the pictures.

# Round F: one centre line per bundle (12-21)
**It fixes Woodside.** Sheets: `artifacts/trainworld/review/line-mockup-nyc-f.png` (now, D, F) and `line-mockup-warsaw-f.png` (D, F). Scripts:
`artifacts/trainworld/scratch/line-mockup-f/` (`f.mjs` is the rule; `all.sh`, `merge.py`, `sheets.py`, `meas.sh` remake everything). New cells and
measures only near the places on the sheets, not whole saves.

## The rule
1. At a zoom, tracks running within about 32 degrees of each other whose lines, thinned and side by side, would overlap become one bundle, over and
   over until nothing overlaps (LOOM, the usual method for transit maps, uses the same distance test). Everything else stays on its own track, as in D.
2. The bundle's centre is its steadiest long track, smoothed over 45 m or 45 px, moved to the middle of its lines' tracks. Hooks, gaps and ladder
   tracks inside the bundle's width don't show.
3. Every line is the centre plus its place in one order. A line with two tracks in the bundle shows once.
4. The order: wherever a track leaves, joins or splits off, that is a vote for the side its line should lie on. Each pair gets the sides with the
   fewest crossings over all the bundles the two share (a smallest cut); one sort per bundle puts the pairs together. Pairs only change sides at such
   a place, or where their tracks really cross. No sorting by small offsets, so E's flipping on rounding is gone.
5. The order is worked out over a ladder of zooms, out to in and back, so it stays the same between zooms unless a crossing is saved.
6. Easing: every line's path is averaged over the same window at the same place, wide enough for the biggest shift there (1 in 5 for small
   shifts, up to 1 in 2.5 for large). Lines that stay together shift by the same amount, so they stay parallel while they ease. That is also why it avoids T-1848's
   sideways step: a change of centre or place is never drawn at one point.

## Numbers (within 1 km of each place; now / D / F)
gap = most the gap between two neighbours changes, 75 px or more from where the set of tracks changes. crossings = pairs changing sides there.
hidden = km where a line covers another. off = furthest from its own track.

| Place, view, zoom | gap px | crossings | hidden km | off, F |
|---|---|---|---|---|
| Woodside line 13 | 18.2 / 12.9 / 0.1 | 10 / 0 / 0 | 12.86 / 20.54 / 0.84 | 46 px, 333 m |
| Woodside line 14 | 49.3 / 27.9 / 0.1 | 99 / 39 / 0 | 13.31 / 18.11 / 0.45 | 58 px, 210 m |
| Woodside line 15 | 75.5 / 53.2 / 0.2 | 149 / 54 / 0 | 13.53 / 14.41 / 0.5 | 74 px, 133 m |
| Woodside traffic 14 | 46.4 / 28.3 / 0.2 | 97 / 33 / 0 | 12.21 / 18.85 / 0.64 | 59 px, 214 m |
| Woodside traffic 15 | 71.2 / 54.4 / 0.2 | 146 / 57 / 0 | 12.68 / 15.12 / 0.67 | 74 px, 134 m |
| Times Square line 14 | 19.9 / 19.8 / 0.1 | 28 / 9 / 0 | 7.7 / 7.2 / 5.58 | 28 px, 103 m |
| Times Square line 15 | 14.2 / 18.7 / 0.1 | 34 / 8 / 0 | 7.03 / 4.05 / 2.15 | 28 px, 50 m |
| Times Square traffic 14 | 49.2 / 14.1 / 15.2 | 28 / 1 / 0 | 13.53 / 17.13 / 9.27 | 55 px, 199 m |
| Times Square traffic 15 | 98.3 / 73.2 / 53.1 | 70 / 23 / 5 | 11.37 / 10.79 / 4.04 | 60 px, 108 m |
| Warsaw, all three, 14 to 16 | up to 20.4 / 12.7 / 0.1 | up to 8 / 2 / 0 | up to 5.23 / 0.94 / 0.85 | up to 21 px, 32 m |

The outermost line at Woodside is far off mostly because 17 lines at 6.9 px need 117 px, over tracks 28 to 60 m wide. D is 28 to 53 px off there and still covers lines.
Traffic at Times Square: not looked into; probably the easing at Herald Square, where Sixth Avenue and Broadway cross.

## Between zooms (Woodside, Line, half-zoom steps)
- 13 to 15.5: nothing jumps over 11 px. 15.5 to 16: up to 16 px on 3 of 31 km.
- **16 to 16.5 is the one real jump**: the big bundle comes apart into groups, up to 83 px on 15 of 31 km, half of it lines changing order. It needs an
  animated change, or a zoom range where the two pictures blend. No other place or view was swept.
- **Zoom 17 is not fully apart at Woodside.** Within 500 m, bundles of different tracks still cover 1,740 m at 17, 850 at 18, 120 at 19, 6 at 19.5 and none at 20.
  Four or five lines share one track there and the next track is 2 to 9 m away, so at 5.9 px each they can't fit sooner. Meeting Anita's "everything on
  the actual track" by 17 there needs thinner lines close in (about 2 px each at 17), or the overlap. Warsaw East: 66 m left at 17 within 400 m, about none (1 m) at 18; its picture at 17 is right.

## Still wrong
- Prymasa 14 and 15: yellow crosses red and green at the fork. D shows red and yellow twice there, with no crossing, and looks better.
- Warsaw East 14: green and yellow cross where green's north track joins. East's order differs from D's and changes between 14, 15 and 16.
- Traffic at Times Square 14: three avenues become one band, up to 199 m off (D 164 m).
- Woodside's order is a free choice where lines share all their track, so two lines of one colour can lie side by side.
- Crossing lines (the 7 at Woodside) show through the gaps: the mock-up draws all outlines first.
- The new zoom 13 and 17 backgrounds were taken before the map had finished loading, so they are greyer. Stations, trams and planned track not checked.
- Results depend on where the clip cuts lines (E's note holds).

## If built
- **Replaces:** the slot and pull parts of a line's shift and what computes them: `lineBands.ts` (1,239 lines), `trafficBands.ts` (245), `ribbonSlots.ts`, `bandRuns.ts`,
  probably `corridors.ts` (1,154), and the bends and shift half of `bandConstants.ts` and `rendererShaders.ts`. From a grep, not a read: `corridor` may have other users. New: about 260 dense lines here,
  perhaps 700 written properly.
- **Stored:** per zoom step (half zooms, 13 to about 19) and view, a sideways offset and width per point of line. Traffic needs its own, redone when riders' figures change.
- **After an edit:** the bundles the edited track is in or comes within a bundle's width of, and for the order every bundle those line pairs share. That second part can
  reach across the city: hold the order fixed outside the edited bundles and accept a crossing at the edge until the next full pass.
- **Time, plain JavaScript, one thread, busy machine:** Woodside with 3.5 km around it, per zoom and pass: 1.5 s at 13, 2.4 at 14, 4.7 at 15, 11.7 at 16, 31 at 17. The ladder is two
  passes. Too slow for an edit as it is: it needs a few bundles at the zoom on screen first, the rest in a worker, and most likely Rust. Not tried.
- **Hover and picking** can use the same places: each point has one drawn position and width. `pick.ts`, `drawnJoins.ts`, `oneWayMarks.ts` and the trains (`networkEval.ts`) each add up today's
  shift themselves and would read the stored offset. Where a line shows once for two tracks, a click has to choose a track.

Found on the way: `trainworld/checks/lib.mjs` calls `readdir` without importing it, so any check on a machine that finds Playwright in the npx cache fails; `PLAYWRIGHT_MODULE` gets around it.

# Round G: two looks and one short swap (12-21)
Sheets: `artifacts/trainworld/review/line-mockup-nyc-g.png` (now, F, G), `line-mockup-warsaw-g.png` (D, F, G), `line-mockup-g-zoom.png` (Woodside from 15.4 to 18, and the
swap over 0.2, 0.4 and 0.7 zoom). Scripts: `artifacts/trainworld/scratch/line-mockup-g/` (`g.mjs` is the rule, on a changed copy of F's `f.mjs`; `g_all.sh`, `f_cells.sh`,
`fa.sh`, then `sheets_g.py` remake everything). Anita, 12-21 about 00:12: "woodside looks great! / im wondering if the "coming aprt at middle zooms" is even avoidable.
perhaps we should just shorten the interval over which we swap between the "zoomed in" and the "zoomed out" look?" So the brief's gradual opening became two looks.

## The rule
1. **Zoomed out:** F's bundle, laid out once at zoom 15 and only scaled from there.
2. **Zoomed in:** every line on its own track, in the order the tracks lie on the ground. Where strokes would overlap they are pushed just far enough to lie side by side,
   with the least total movement. Lines sharing one track lie side by side round it. Where tracks really cross, the lines cross there.
3. **The swap:** a bundle goes from one to the other over 0.2 zoom. It is centred where a fifth of its neighbouring tracks have room for their lines at bundled width, and never
   before 15.5 or after 17. Woodside's 17 lines: 16.2 to 16.4. Most others: about 15.5 to 15.9. Traffic at Times Square, with wide strokes: mostly 16.1 to 16.7.
   A fifth is not "mostly": half would be 17.7 at Woodside, by which time the bundle holds lines 100 px off. By 16.5 it already holds 0.8 km of line off free track (0.1 km at 16).
4. **A bundle swaps as one piece,** cut only where the two looks agree. Swapping place by place was tried: lines cross over between a swapped part and one that has not.
5. **A line shows twice in a bundle** when its two tracks belong to two groups of lines (Prymasa), or go round others and then part for good (Warsaw East's green).
6. **The order** is F's, but ground order over a long stretch (about 1.5 km at zoom 15 against one crossing) now outweighs a crossing. Woodside still has none, and pairs lying on the
   wrong side of each other for their tracks fall from 48 to 26 in 100, so fewer lines change places in the swap.
7. Lines in a bundle keep the normal bundled width, as one solid stroke. F's thin lines at 17 and 18 were partly a mistake in the mock-up, which drew each as two rails.

## The jump
0.1 zoom steps from 15 to 20, within 1 km. Swap: most a line moves against its own track in a step. Outside: movement that steady scaling of a fixed layout doesn't explain.

| Place | Line: swap, outside | Traffic: swap, outside |
|---|---|---|
| Woodside | 45 px, 3.7 px | 47 px, 4.6 px |
| Times Square | 18 px, 3.6 px | 56 px, 11.5 px |
| Warsaw East | 6 px, 0.7 px | 7 px, 1.1 px |

- So the movement is not gone: it is gathered into 0.2 zoom, about 90 px in all for the furthest line at Woodside. A fixed layout also scales against its track, up to 4 px a step in Line and
  17 px in Traffic just before a swap. The 11.5 px is beside a swapping piece.
- **0.2 is the recommendation.** Halfway through, lines slide over each other and some are covered. At 0.4 and 0.7 that lasts two and three times as long, with more chance of stopping in it.
  The player sees a tidy ribbon, then a quick shuffle, then lines on their tracks. An animation by time once a zoom is passed would never stop halfway; not tried.
- **Neighbours swapping at different zooms look fine** when they are separate streets (Woodside's subway at about 15.7, the railway at 16.3).

## Numbers (within 1 km; F / G where both were measured the same way)
gap, crossings, hidden and off as in F. free = km drawn over 2 px off its track though its place there is free, and the furthest. It should be about 0.

| Place, view, zoom | gap px | crossings | hidden km | off px | free |
|---|---|---|---|---|---|
| Woodside line 14 | 0.2 / 0.1 | 0 / 0 | 0.53 / 0.46 | 58 / 52 | 0.10 / 0.07 km |
| Woodside line 16 | 0.2 / 9.3 | 0 / 0 | 0.46 / 0.61 | 92 / 85 | 0.09 / 0.09 km |
| Woodside line 16.5 | 6.6 / 5.9 | 1 / 0 | 1.31 / 2.53 | 54 / 53 | 0.41 / 0.33 km, 27 px |
| Woodside line 17 | 6.5 / 0 | 1 / 0 | 0.94 / 1.84 | 62 / 52 | 0.18 / 0.16 km, 25 px |
| Woodside line 18 | 6.8 / 0 | 1 / 0 | 0.45 / 1.00 | 53 / 49 | 0.12 / 0.11 km, 22 px |
| Times Square line 14 | 0.1 / 0.1 | 0 / 0 | 5.85 / 5.17 | 28 / 31 | 0.60 / 0.33 km |
| Times Square traffic 14 | 13.1 / 9.3 | 0 / 0 | 9.76 / 7.33 | 56 / 67 | 1.89 / 1.17 km, 67 px |
| Times Square traffic 15 | 15 / 17.2 | 3 / 3 | 4.24 / 3.33 | 54 / 55 | 0.55 / 0.56 km |
| Times Square traffic 16 | 12.1 / 19.6 | 0 / 8 | 2.61 / 2.18 | 78 / 81 | 0.70 / 2.15 km, 66 px |
| Warsaw East line 15 | 0.1 / 0 | 0 / 0 | 0.15 / 0 | 21 / 13 | 2.46 / 2.28 km, 21 / 4 px |
| Warsaw, all three, line 16 and 17 | 6.4 / 0 | 1 / 0 | 0.15 / 0.26 | 13 / 11 | 0.26 / 0.12 km |

- Woodside's 9.3 px at 16 is the subway beside it, next to a piece that has swapped. More is hidden at 16.5 and in because lines now cross where tracks cross.
- What is left of "free" at Woodside 17 and 18 was looked at in Line 17: all in the station's crossovers, where a line eases round hooks in its track.

## The brief's other items
- **Avenues, Traffic 14: still one band, because the strokes do overlap.** Near Times Square 16 lines need 256 px; the middles of 7th Avenue, Broadway and 6th are 27 and 46 px apart
  and need 66 and 64. The furthest line is 67 px (242 m) off, worse than F's 56 (201 m). Only narrower Traffic strokes would separate them there.
- **Herald Square:** Broadway crosses 6th in one place. In Line 14 and 15 the crossing is woven, line by line, as in F.
- **Prymasa 14 and 15: fixed.** Red and yellow show twice, no crossing.
- **Warsaw East: fixed.** Yellow, red, green at 14 and 15; at 16 yellow's second track joins it: yellow, red, yellow, green.
- **An edit:** one line taken out at Woodside (155 km of line in the clip), redoing only the bundles it was in, against a whole pass. Line 61: 2.0 s against 12.9 s, pictures within 2 px of
  each other. Line 47 (3 of 10 bundles): 2.2 s against 15.6 s, the same picture. The other lines close the gap, up to 9 px. Adding a line was not tried.
- **Trams, planned track, station boxes:** not done; left for the next round.

## Still wrong
- Traffic at Times Square: 8 crossings at 16, and lines held up to 66 px off free track until the swap there.
- Below 15, wide bundles meet their neighbours, so 14 and 13 need a layout of their own. How 15 passes into 14 was not swept.
- Backgrounds between whole zooms are the one below, enlarged. "Now" at 16.5, and Traffic now at 17 and 18, is worked out, not a screenshot.
- Results still depend on where the clip cuts lines.

## If built (what G changes)
- **Layouts:** yes, about two per bundle from zoom 15 in, plus one each for 14 and 13 where bundles meet, instead of 13 half zooms. The zoomed-out one is exact as slot (px) plus metres to the
  centre line, the two numbers a stroke already carries. The zoomed-in one is that only while a line stays pushed or stays free: store it at about three zooms (16, 17, 18.5) and
  go straight between, or push in the worker. Not tried. Each piece also needs its swap zoom. By count that is about 6 stored places per point against 13, per view.
- **Time, plain JavaScript, one thread, busy machine, Woodside with 3.5 km round it:** 18.6 s for zoom 15 (both looks), 9 s for 14, 5.6 s for 13: about 33 s. F's ladder took 51 s for one pass of the
  five whole zooms 13 to 17, and needs two passes, half zooms and 18 and 19 too. Drawing a zoom from the layout takes 0.2 to 0.6 s. An edit is about 2 s here, so it still wants Rust or a worker.
- **After an edit:** redo the bundles the line was in, with every other bundle's order fixed. The second part of F's note (orders reaching across the city) is not needed.
- **"Lines side by side" off** (from reading the code, not run): it saves almost none of the work today. The setting reaches only `renderer.lineBands` (`main.ts`), which `viewStrokeSetup`
  (`rendererParts.ts`) turns into `bandOn` 0, so strokes are drawn unshifted. Nothing passes it to the worker or the layers. Still worked out with it off: `lineBands` with its corridors
  (`networkLines.ts` calls it on every network build that redoes lines), then `ribbonSlots`, and in the Traffic view `trafficBands` (`demandLayers.ts`, main thread). A build must send
  the setting to the worker and skip bundles, orders and both looks there, skip the Traffic layout, and work them out when it is switched on. In `networkLines.ts` only
  `ribbonSlots` reads the result of `lineBands`; what reads the slots after that (picking, trains, arrows) was not checked with them absent.
