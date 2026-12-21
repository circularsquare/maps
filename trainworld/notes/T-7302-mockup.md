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

Purple, px off its own track (+ up), drawn/alone width, gap to the next edge, what the least-move rule asks for:

| Place | View, zoom | off | width | gap | needed |
|---|---|---|---|---|---|
| Reduta 20.9493 | Line 15.5 | 0.0 | 5.9/10.6 | 14.8 | 0 |
| Reduta 20.9505 | Line 15.5 | 0.0 | 5.9/10.6 | 5.7 | -3.0 at full width, 0 thinned |
| Reduta 20.9499 | Traffic 15.5 | 0.0 | 8.3/9.3 | 12.1 | 0 |
| Reduta 20.9505 | Traffic 15.5 | **+4.9** | 8.3/9.3 | 2.3 | 0 |
| Prymasa 20.9604 | Line 15 | -4.5 | 5.9/10.6 | 5.0 | -18.9 at full width, -6.9 thinned |
| Prymasa 20.9604 | Traffic 15 | **+2.7** | 8.3/9.3 | 0.1 | -7.0 (the other way) |
| Prymasa 20.9636 | Traffic 15.5 | **+10.5** | 8.3/9.3 | 1.9 | 0 |

At Reduta 15.5: slot -8.0 px, pull +13.0 px, so +5 px within about 35 m of track. Her picture fits zoom about 15.5
(purple to yellow 27 px). All rows: `render/part1.txt`.

## The rule (rule.mjs)
1. Across each place take every line within 90 px running alongside (fading out between about 35 and 60 degrees).
2. B, C: thin each line only as far as its own overlap needs, to today's bundled width; at most 5 px of change per 100 px of line.
3. Move lines the least total squared distance that leaves them side by side. No overlap, no move. Bundles centre themselves.
4. Turn from the track at most 8.5 degrees; round corners over 9 px.
5. Order: the tracks' order on the ground. On a shared track, the side the other line comes from or leaves to; if the two
   ends disagree, one swap halfway between.
- A: full width, shift only. B: thin first. C: B, and a line whose own two tracks are nearer than one thin band all along a
  stretch is drawn once there. In Traffic B = A, since width there means riders.

Tried and dropped: today's slot order (brings its swaps); C deciding place by place (opened and closed at zoom 14 by Warsaw
East); one side per whole shared stretch (cleaner at Reduta, but yellow and light blue lay on each other for 4 km south-west).

## Whole save (about 320 km of line)
off = km over 1 px off its track where full-width lines don't overlap. thin = km under 90% width with no overlap there.
turn = largest angle from the track. jump = largest width change in 20 px. hidden = km where two lines cover each other by over 1 px.

| View, zoom | off now / A / B / C | thin now / B / C | turn now / C | jump now / C | swaps now / A / B / C | hidden now / A / B / C |
|---|---|---|---|---|---|---|
| line 13 | 2.9 / 1 / 0.21 / 0.8 | 1.81 / 3.65 / 3.63 | 32.3 / 8.5 | 3.5 / 1.1 | 10 / 11 / 8 / 7 | 8 / 15.88 / 5.76 / 4.88 |
| line 14 | 26.89 / 0.51 / 0.14 / 0.09 | 4.71 / 2.82 / 2.82 | 33.9 / 8.5 | 4.1 / 1 | 22 / 10 / 10 / 10 | 6.52 / 7.8 / 3.42 / 3.28 |
| line 15 | 21.68 / 0.55 / 0.1 / 0.18 | 9.2 / 1.48 / 1.48 | 36.3 / 8.3 | 4.8 / 1.1 | 44 / 11 / 13 / 12 | 10.34 / 4.29 / 2.21 / 1.85 |
| line 16 | 21.76 / 0.4 / 0.14 / 0.14 | 18.13 / 1.11 / 1.11 | 15.7 / 6.9 | 3.1 / 1 | 18 / 15 / 16 / 16 | 38.81 / 2.1 / 1 / 1 |
| traffic 13 | 0.62 / 0.28 / 0.28 / 0.9 | 7.24 / 0 / 0 | 31.9 / 8.5 | 0.7 / 0 | 20 / 9 / 9 / 8 | 7.73 / 4.96 / 4.96 / 3.6 |
| traffic 14 | 47.34 / 0.2 / 0.2 / 0.16 | 13.02 / 0 / 0 | 41.4 / 8.5 | 0.9 / 0 | 24 / 10 / 10 / 9 | 3.63 / 3.04 / 3.04 / 2.91 |
| traffic 15 | 56.72 / 0.12 / 0.12 / 0.23 | 22.22 / 0 / 0 | 48.2 / 8.3 | 2.8 / 0 | 26 / 12 / 12 / 11 | 2.37 / 1.82 / 1.82 / 1.7 |
| traffic 16 | 73.77 / 0.1 / 0.1 / 0.09 | 33.25 / 0 / 0 | 31.6 / 6.8 | 5.2 / 0 | 29 / 16 / 16 / 16 | 30.91 / 1.04 / 1.04 / 1.04 |

Traffic's "thin now" is mostly the 1 px gap taken from narrow lines. Per 100 px, width change is the same now and in B and C
(4.8 px at zoom 15), so only the 20 px version works as a test.

## Do the measures catch her pictures (now -> C, `render/spots.txt`)
- Purple, Reduta, Traffic 15.5: off 0.11 km -> 0, turn 15.6 -> 3.7 degrees. Line 15.5: caught only by thin (0.25 km -> 0).
- Prymasa 15: turn 13.3 -> 6.5 (Line), 30.9 -> 6.8 (Traffic); swaps 6 -> 0 (Line). "Off" misses the Line kink: lines there do touch.
- Lone green, Line 15: thin 0.18 -> 0.01 km. Warsaw East, Line 15: swaps 6 -> 0.
- Swaps over the whole save can't have a target of 0: tracks that really cross count too. Test swaps on shared track instead.

## Still wrong in C
- Red is under yellow for a stretch by Warsaw East at 14 and 15, where yellow goes from one side of red to both sides.
  A smaller turn limit makes it longer: 5.7 degrees looked clearly worse, 11.3 better.
- Green crosses red on shared track at Reduta, zoom 14 to 15.5. Today it doesn't inside that frame. Better where they part.
- Line 13: more thin-alone line than now (3.6 against 1.8 km), the price of widening gradually.
- B and C differ clearly only at zoom 13. C changes yellow-red-yellow into red-yellow between 13 and 14; not looked at between.
- Not checked: zooms 13.5 and 14.5, other saves, trams, planned track, station boxes, edit time. The rule reads both directions
  along a line (limits, order), so an edit can change drawing beyond the edited piece.
