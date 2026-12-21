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
