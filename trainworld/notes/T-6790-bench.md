# T-6790 / T-6784 bench results (b6790, 2026-12-17)

## 1. T-6784 memory: perf_bench compare, nyc, 2 runs, 4 held cores
base m-f29eb14eb, head m-33cf90e80. Both have track WASM 49edd45f10283a83; sim source differs (tool warns it may measure one build twice).

| | base | head |
|---|---|---|
| track | 10.8 s | 8.6 s |
| map | 15.1 s | 12.6 s |
| trips | 80.8 s | 72.4 s |
| cpu | 193.4+12.2 s | 193.6+11.9 s |
| tab | 2273.5 MB | 2357 MB |
| page / clock / demand | 57 / 65 / 804 | 57.5 / 65 / 804 |
| download | 53 MB | 53.1 MB |
| settled | 2275.5 MB (gpu 480.5, native 698) | 2264.5 MB (gpu 472, native 697) |
| solver | 130.2 s, 2 solves | 118.4 s, 2 solves |
| rail trips/day | 11864562 | 11857279 |

The tool printed no separate "memory per worker" line; page/clock/demand are the per-thread figures above. Hold busy 70% mean.
Results: C:\Users\anita\projects\maps\artifacts\trainworld\perfbench\compare-2026-12-170954.json

## 2. T-6790 edit_bench --only stop --runs 3 --steps, nyc, tree build 38f6e088 (Vite dev, WASM built in this run)
Cores 46% busy before, 58% over the game.

| ms | remove | add |
|---|---|---|
| line path samples | 517, 321, 628 | 718, 546, 494 |
| panel rows | 217, 118, 89 | 220, 128, 96 |
| shows | 21, 14, 11 | 13, 12, 20 |

Summary vs 12-06 baseline: added line path 387 -> 546 median (+41%, samples 381-431 baseline; ours 494-718); removed 431 -> 517 (+20%).
Shows and panel rows are faster than baseline (-42 to -58%).

Steps (ms), each click:
- remove 1: apply 89, network wait 173, rows taken+drawn 74, drawn 104, queue 4
- add 1 (slowest, 718): apply 146, network wait 414, rows out 20, rows taken+drawn 48, drawn 70, queue 0
- remove 2: apply 27, network wait 136
- add 2: apply 27, network wait 309
- remove 3: apply 27, network wait 481
- add 3: apply 25, network wait 333
Median over all: apply 27 (10.6%), network wait 321 (57.3%), drawn 56.5. Queue 0 with nothing behind (invariants sweep never appears in `behind`).
Slowest sample's worker split: sLineRails 15.5, n.lines.slots 139, n.rest.facilities 73, n.rest.links 20 (state build 23 + buffers 257).

## 3. Production build (--dist m-33cf90e80), nyc, 3 runs, cores 3% busy before, 59% during
- line path ms: added 338, 381, 446 (median 381, baseline 387); removed 470, 395, 503 (median 470, baseline 431). Dev: added 718/546/494, removed 517/321/628.
- shows: added 14/10/12, removed 19/20/11. panel rows: added 147/121/97, removed 221/86/119.
- Slowest add (add 3, 446): apply 25, network wait 298, rows out 28, rows taken+drawn 38, drawn 42, queue 0. Medians over all clicks: apply 26, network wait 199.5 (51.8%), drawn 48.5, queue 0.
- n.lines.slots and the other worker pieces are not printed in the production build (no stateTiming); only stateMs [state, buffers]: add 1 = 17.1 + 116.7 ms, add 2 = 32.8 + 150.7, add 3 = 17.7 + 77.7. Dev buffers for adds: 257, 216, 130 ms (n.lines.slots 82-139).
- Production add median 381 ms is inside the 12-06 range; dev is 546. Network wait is still the largest step but 321 -> 199.5 ms median.

## Reading (dev run)
Only the first press of each op has high apply (89, 146 = warm-up); later applies are 25-27, so suspect 1 (sim far-end) is not the steady cost.
Queue is ~0, so suspect 3 (sweep) is not it. The large and varying part is network wait (136-481), the worker-side line build and the hand-over; n.lines.slots (ribbonSlots, 82-152 ms) is the biggest worker piece: suspect 2.
Not all three added samples in 250-450 (546, 494 median-ish, 718), so not plain noise, but spread is wide (321-718) on a 58% busy machine.
