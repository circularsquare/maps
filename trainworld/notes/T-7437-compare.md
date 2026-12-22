# T-7437: the new line drawing beside today's

**The new drawing is better, and by a lot where many lines run together.** Zoomed out to street level (13.4 to 15), New York goes from
about 1,400 short crosses to 11 to 16. Close up (16.5) it goes from 380 to 194, so that is where the work is left. In three spots it is worse than today.

Pictures, today left and new right: `artifacts/trainworld/review/t7437-compare-all.png`, and `t7437-compare-<place>.png` beside it.
The new drawing is `?places=1` on master of 2026-12-22. New York is the converted real network, Warsaw is Anita's save of day 382.

| Place | 13.4 to 15 | 16.5 |
|---|---|---|
| Woodside | far better: a tangle is now 17 parallel lines | better: hidden lines show, still busy where the tracks weave |
| Jamaica | far better: a tangle is now one smooth bundle | about the same: more lines show, so it is busier |
| Midtown | better: Park Avenue and 59 St untangled | better: Lexington's lines are all visible |
| Times Square | better: fewer swaps, no wobble on the 7 | a little better |
| Hoboken | better, but lines 31 and 33 lie under the bundle at the terminal (T-7451) | about the same |
| Warsaw 5 and 6 | better at 13.4 and 14.4, **worse at 15**: line 6 is hidden under 5 for 300 m | the same |
| Warszawa Zachodnia | better: no swaps or pinches | better: a hidden green line shows |

## The count
"Short cross": two lines cross and cross back within 300 m, and their tracks go over each other by at most two line widths (73, 43, 31 and 11 m
in New York at the four zooms). "Hidden": the line's middle is under another line for over 60 m, lengths added up per line.

| Zoom | 13.4 | 14.4 | 15 | 16.5 |
|---|---:|---:|---:|---:|
| New York short crosses, today / new | 1532 / 16 | 1390 / 11 | 1349 / 11 | 380 / 194 |
| New York km hidden, today / new | 476 / 58 | 452 / 25 | 415 / 10 | 1049 / 3 |
| Warsaw short crosses, today / new | 3 / 0 | 5 / 1 | 4 / 1 | 0 / 1 |
| Warsaw km hidden, today / new | 3.8 / 2.6 | 4.4 / 0.8 | 4.3 / 0.7 | 27.4 / 0 |

- Fair: both drawings hold the same strokes and only move them differently. Each was read from the running game and moved by the game's own code.
- Today's strokes drawn back from those numbers look like the game's picture at Woodside and Jamaica. By eye, not pixel by pixel.
- Left out: the narrowing inside station boxes, the simpler shapes when zoomed far out, and bus lines. The top line is taken from buffer order.
- Today stacks lines that share a track at 16.5 on purpose. That is most of its 1,049 km, and stacked lines can't cross, so its 380 is flattered.

## Short crosses left at 13.4 to 15: 38 in New York, 2 in Warsaw
Every one, with lines, length and tracks, is in `scratch/t7437b/short-crosses-new.txt`; close-ups in `spots1.png` and `spots2.png` there.
- **Joins or leaves a bundle over its outer line, then goes back: 15, not real** (the tracks never cross). 74 St (43, 47 and 61 with 62), Mott Haven
  (6 and 7 with 67), Court Sq (8, 61), Journal Square (89, 108), Queens Plaza (24, 63), Jamaica (15-47, 56-60, 58-60), Nevins St (2, 27), Coney Island
  (18, 26). 9 to 243 m. Warsaw's two are lines 5 and 6 near Reduta Ordona, 180 and 240 m, tracks 6 m apart at the nearest.
- **One shared track, order swaps for nothing: 3, not real.** York St (12, 14; two zooms, 144 and 180 m), Mott Haven (6, 7; 300 m).
- **The tracks do cross, but by little: 11, real but small.** Orange (107, 108), DeKalb Av (25, 27), 9th Street (10, 14), Lexington Av/59 St (4, 5), Campbell Hall
  (103, 104), MSU (93, 95), Cortlandt St (25, 27), Jamaica Center (58, 59). Tracks cross by 8 to 59 m, for 75 to 294 m.
- **Loops at a terminal: 9, real.** Canal St (7, 25, 26, 29), Hoboken (31, 33, 89).

## Short crosses left at 16.5: 194 in New York, 1 in Warsaw
- **The tracks do cross, by 0.5 to 11 m: 182.** 113 of them by less than one line width (5.4 m). Most at Woodside (20), Northern Blvd (15), Mott Haven (10),
  Jamaica (9), Vernon Blvd (8), DeKalb Av (7), Forest Hills (7). Lines on one track are fanned out, so a small move of one track takes its line across all of them.
- **The drawing's own: 12**, on tracks that touch or never cross. Mott Haven (5-7, 67-73, 68-75), 33 St-Rawson St (36, 42, 56, 57), Woodside (36-59, 56-57), Jamaica (55-56).
  Warsaw's one is lines 4 and 5 near Rembertow, 30 m.

## Worst things left
1. **Vernon Blvd at 16.5 (-73.9565, 40.7413):** line 61 swings across eight lines and back, for a track that moves 2.9 m. Exactly what Anita described, and today's
   drawing doesn't do it. Forest Hills is the same with line 36 and seven others. Picture: `scratch/t7437b/shots/vernon-16.5-new.png`.
2. **Warsaw 5 and 6 at 15:** line 6 disappears for 300 m at Marynarska, where today it splits round line 5 (T-7375).
3. **Two lines stacked at 16.5 though their tracks are side by side:** Douglaston (62 under 63, 780 m), Radburn (101 under 102, 576 m). No task has this.
