# T-6786 memory check and T-6269 gate: bench results (2026-12-17, b6786, 4 held cores)

Printed figures are medians of 2 runs; "run 2" figures come from perfbench/runs/*-2.json (marks.drawn = first map, marks.playable = trips calculated).

## 1. compare nyc, base m-pre6786 vs head m-99d3fd92b (2 runs, interleaved)
| | base | head |
|---|---|---|
| download | 53.1 MB | 53.1 MB |
| track / map | 12 s / 16.2 s | 11.5 s / 15.7 s |
| trips calculated | 81.8 s | 93.1 s |
| edit | 1 | 1.1 |
| cpu | 191.6+10.8 s | 191.3+11.7 s |
| tab memory | 2286.5 MB | 2244.5 MB |
| settled | 2258 MB (gpu 472.5, native 692) | 2260.5 MB (gpu 475.5, native 691.5) |
| per thread | page 57, clock 65, demand 804 | page 56.5, clock 65, demand 804 |
| rail trips/day | 11857281 | 11857281 |
solver 131.3 -> 155.7 s (+19%), setup 5.3 -> 7.1 s (+33%). Same wasm hashes both sides. Output file stated the run was not judged noisy.

## 2. run m-99d3fd92b on resaved-nyc.save (2 runs)
Printed: track 9.4 s, map 13.6 s, trips 124 s, edit 1.3, cpu 256.9+9.1 s, tab 2193.5 MB, settled 2182.5 MB (gpu 474, native 742), page 57 clock 65 demand 676, 73.7 MB down, solver 106.6 s, 11857281 rail/day.
Run 1: track 8.7, map 12.8, trips 129.0 s. Run 2: track 10.0, map 14.4, trips 118.9 s.

## 3. run v0.4.7.2 on nyc (2 runs)
Printed: track 9 s, map 9 s, trips 75.3 s, edit 0.4, cpu 182.9+9.6 s, tab 2136.5 MB, settled 2041.5 MB (gpu 256.5, native 567.5), page 49 clock 65 demand 932, 52.1 MB down, solver 151.8 s, 12672641 rail/day.
Run 1: track 8.0, map 8.0, trips 75.2 s. Run 2: track 10.0, map 10.0, trips 75.3 s.

## Deciding figure
Run 2 map on resaved NYC: 14.4 s, against 9.2 s asked for (v0.4.7.2 run 2 map: 10.0 s).
Conversion: the run records (log entries, marks) hold no save-level or conversion line in either resaved run; the bench prints none either. Not directly observable from these outputs.
