# T-7817: frame rate with cities inactive, measured 2026-12-25

Setup: headless Chrome on the real GPU (ANGLE, AMD RX 6600, D3D11), 1400x900, pixel ratio 1, 60 Hz, dev Vite
(not the production build), globe, clock running at the slowest step, Homes bubbles on. Other agents held all
14 cores, so single readings move by a few ms. Scripts, profiles, screenshot: `artifacts/trainworld/scratch/t7817/`.

Saves (copies with `inactive` written into the header, `mk.mjs`):
- Asia: `trainsworld-asianita-day-633.save` (280 lines, 3,207 stations); B = all but Singapore, Johor Bahru, Batam.
- Big: `player-big.save` (336 lines); B = all but Tel Aviv, Jerusalem, Amman.

Main-thread ms per frame (frame median / worst tenth in ms where not 16.7):

| view | Asia A | Asia B | big A | big B |
|---|---|---|---|---|
| globe z2.7 still | 4.5 | 0.6 | 3.9 | 4.0 |
| globe turning | 11-13 | 11-12 | 13 | 10 |
| z5 pan | 24 (17/33) | 20 (17/33) | 13 | 10 |
| z7.5 pan | 17 | 14 | 13 | 12 |
| z11 still | 3.4 | 2.8 | 1.9 | 2.7 |
| z11 pan | 29 (33/33) | 20 (17/33) | 29 (33/33) | 24 (17/33) |
| z11 pan, overlay draw ms | 18 | 11 | 16 | 13 |
| z11 stroke instances / stations / trains | 268k / 6,414 / 7,803 | 185k / 6,414 / 4 | 154k / 4,600 / 118 | 94k / 4,600 / 5 |

At globe zoom: 111k (Asia B), 211k (Asia A) stroke instances, 0 stations and trains drawn.
Panels at z11 pan (Cities, Lines, none): Asia B 23.5 / 21 / 25, Asia A 30 / 31 / 28. No difference.

## What costs

1. **z11 (globe) pan: `TrainIndex.updateCamera` (map/trainCull.ts).** About half of the CPU profile of Asia B
   (2.25 of 4.5 s), nearly all `boxVisible` -> `mercToCss` (globe trigonometry per box corner). It tests every
   line's blocks, trains or not, on every camera move. Stubbed: overlay draw 11.9 -> 1.0 ms (Asia B),
   20 -> 7.7 (Asia A), 15 -> 1.7 (big B), 14 -> 3.1 (big A); 30 fps -> 60 in most. Flat projection: 1.5-2.5 ms
   (but flat also draws less). T-7817.md item 7 ranked this low: wrong. From z12 the map is flat, so no cost.
2. **z5 pan: the far-out city bubbles' labels (map/intercityView.ts).** `render` is about 1.0 of 4.4 busy s,
   `measureText` another 0.5 s, on every move. Bubbles off: busy 20-24 -> 7.6 ms. MapLibre is the other third.
3. Track and lines at globe zoom cost under 1 ms (cached). Station and city name elements, shading, panels: no
   measurable change.

## Globe turning, Asia B (baseline 11.3-12 ms busy, 60 fps throughout)

network off 11.5; bubbles off 11.0; names off 12.7; shading off 11.8; panels off 11.6; hills off 8.0; whole
background map off 6.8; network + bubbles + names off 9.8; all of those plus background, shading, panels off 3.1.

## The red circles

They are the far-out trip bubbles (`canvas.overlay.demand`, `intercityView.renderCities`), one per city zone,
not station circles (those need z9+). An inactive city has no calculated trips, so its bubble falls back to
the pack's `localTrips` with no rail, which colours it all car (red). The white ones are zones not opened.

## Not measured

Her screen, refresh rate and GPU load; the production build; the save she plays now (if newer than day 633);
the Cities tab's hourly redraw; a three-city-only game (skipped).
