# T-6976 / T-6999 / T-6946 bench: before and after (2026-12-18)

Builds: before-speed3 (31cfc4d7b, none of the three fixes), after-speed3 (93e4fe36a, all three). Production builds, headless
Chrome 1400x900, 4 cores claimed as bspeed3, 3 demand workers (Cores on Auto), hillshade on, clock running except far-z9.
Order per save: before-1, after-1, before-2, after-2 (a fresh browser profile each). Long frame = gap between animation frames over 50 ms.
Scripts, runs and logs: `artifacts/trainworld/scratch/bspeed3/` (probe.mjs, run.mjs, sum.mjs, cats.mjs, owners.mjs; `runs/*.json`).
No CPU trace; CPU profile (CDP Profiler, 0.5 ms) plus long-animation-frame script entries.

Scenarios: first-zoom = first zoom 8 to 15 straight after load (no zoom out); zoom-in-out = 8 to 15 and back at the network;
pan-z10 = 8 strokes at z10 near the network (172 / 145 / 241 km on Leeds / St Petersburg / Asia); far-z9 = 10 strokes at z9 over
~690 km of new US ground, clock stopped; lines-tab = Lines tab open, clock at 4x, two game hours (about 30 s).

## Long frames, count / worst ms (run 1, run 2)

| Save | Scenario | Before | After |
|---|---|---|---|
| Leeds | first-zoom | 7/134, 8/150 | 2/67, 1/51 |
| Leeds | zoom-in-out | 34/167, 38/200 | 0/50, 0/34 |
| Leeds | pan-z10 | 1/83, 2/67 | 3/67, 2/84 |
| Leeds | far-z9 | 51/467, 50/333 | 0/17, 0/33 |
| Leeds | lines-tab | 0/17, 0/19 | 0/17, 0/25 |
| St Petersburg | first-zoom | 9/211, 9/166 | 1/65, 0/33 |
| St Petersburg | zoom-in-out | 20/217, 22/177 | 1/84, 1/50 |
| St Petersburg | pan-z10 | 0/50, 2/83 | 1/50, 3/100 |
| St Petersburg | far-z9 | 59/217, 61/267 | 0/34, 0/22 |
| St Petersburg | lines-tab | 0/20, 0/19 | 0/18, 0/20 |
| Asia | first-zoom | 31/648, 19/652 | 6/83, 6/183 |
| Asia | zoom-in-out | 51/633, 34/233 | 10/200, 6/132 |
| Asia | pan-z10 | 21/284, 14/3267 (audio start, 3.3 s) | 6/267, 16/200 |
| Asia | far-z9 | 67/232, 54/250 | 0/33, 2/200 |
| Asia | lines-tab | 1/117, 4/150 | 0/21, 0/22 |

Sum of long-frame time, Asia: first-zoom 3.2 and 2.5 s to 0.4 and 0.5 s; zoom-in-out 6.1 and 3.7 s to 1.0 and 0.5 s; far-z9
8.2 and 6.0 s to 0 and 0.3 s; pan-z10 2.0 s (4.6 s with the audio outlier) to 0.7 and 1.7 s.

## Gone

- The hillshade flat mask (before: `l`/`NNe` in index-Cixbo6OY.js:815:183931, the 25-cell lookup, and its timer/worker-message release),
  in every zoom and every fresh-ground pan on all three saves. Far-z9 goes from 50-67 long frames to 0-2 on every save, including Leeds
  (12 stations), so that fix is the stutter on new ground and does not depend on save size, as the diagnosis found.
- Lines tab with the clock running on Asia: 117-150 ms frames (1 and 4 of them in 30 s) down to none. On Leeds and St Petersburg it was
  never over 50 ms.
- Deep zoom after load (T-6946): first-zoom on Asia loses the 650-686 ms clock-worker message frame (the re-anchor) in both runs
  (worst 83 and 183 ms after). The 183 ms one is renderer frames (rAF) and a map worker result, not the anchor.

## Remaining (after build), Asia mostly; named by the script that owns the frame

- Demand publish apply (`MessagePort.onmessage`, the yield in the demand client): 102-190 ms, about once per zoom or pan that opens zones.
- Demand sums worker result (`demandSums` worker `onmessage`): 55-129 ms.
- Demand `zoneProgress` timer (setTimeout in the demand client): 51-218 ms (Asia pan-z10, run 2).
- Renderer frame callbacks (rAF, MapLibre draw/render of the drawn network at zoom 9 to 12): 78-286 ms on Asia, 56-98 ms on St Petersburg and Leeds.
- Hover pick on the first mouse move after a zoom band change (`onmousemove`): 77-165 ms, Asia only.
- Audio start (idle callback in StartLogo chunk, `new AudioContext`): 69-142 ms once a session (the 3.3 s outlier is the same call in one before run).
- Clock worker messages (`arrive`): 58-69 ms.
- Frames over 50 ms with no script of 5 ms or more: 9 of the 16 in Asia after-2 pan-z10 (up to 195 ms), 2 in after-2 far-z9 (219 ms), 4 in zoom-in-out.
  Not attributed (render, GC or GPU wait); GC shows 13-23 ms in the profile windows.

## Does save size still drive them?

Yes, for what is left. Leeds after has 0-3 long frames per scenario (worst 97 ms), St Petersburg 0-3 (worst 100), Asia 0-16 (worst 286):
the remaining ones are demand publish, sums, zoneProgress and drawing the network, all of which grow with lines and track. The terrain stutter does not.

## Caveats

- Run-to-run spread on Asia is large (after pan-z10: 6 and 16 frames); two runs each only show the order of size.
- Before and after were not on the same tiles of the network at the same time (separate sessions, internet tiles).
- Asia first-zoom after-run figures include the first-session audio and hover-pick frames.
- The first-zoom scenario precedes zoom-in-out in the same session, so zoom-in-out revisits cached tiles.
