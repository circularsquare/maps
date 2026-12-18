# Pan timings, 2026-12-18 (T-6948, T-6949, T-6951, T-6952, T-6953)

Her Asia save asianita-day633.save, one run each, before (260bb432c^ = b5b50f655, Vite 6261) then after (master 5ae054cea, Vite 6262) in one
bench_hold (4 cores), clock paused unless noted, basemap tiles aborted, real mouse drags (60 steps a stroke), headless Chrome 1400x900.
Probe: artifacts/trainworld/scratch/pan-after/probe.mjs (d6946 probe2 with TW_URL, first-move and guardMs added), run.mjs; logs and runs/*.json beside them.
Single runs: noise between runs is not measured. The before tree already holds 4e50cb05b (T-6953's first part, the guard reuse).

| Scenario | worst frame ms | frames over 50 ms | figure |
|---|---|---|---|
| far-z10 pan, 360 km (T-6948, T-6952) before | 618 | 13 | 4 anchor moves; long frames 15, 3123 ms in all |
| far-z10 after | 52 | 1 | 0 anchor moves; 1 long frame, 76 ms (coarse outlines) |
| warm, 2 strokes, before / after | 164 / 53 | 3 / 1 | outlines long frame 170 / 67 ms |
| far-z9 pan, 770 km (T-6951) before | 195 | 2 | long frames 2, 297 ms, one in zonePlace |
| far-z9 after | 177 | 1 | 1 long frame, 199 ms, in demandQueries; none in zone code |
| dense z11 paused (T-6953) before / after | 106 / 36 | 1 / 0 | guard 1.608 / 1.594 ms on frames that ran it (0.647 / 0.572 mean of all frames) |
| dense z11 clock running before / after | 90 / 53 | 2 / 2 | guard 1.605 / 1.570 ms every frame |

First mouse move (no button) after the pan / after a jump from z9 to z13, move call ms, worst frame gap ms:
- after the z10 pan: before 98 ms, gap 71; after 27 ms, gap 32.
- after the z9 to z13 jump: before 113 ms, gap 90; after 37 ms, gap 20.

## Per task
- T-6948: anchor moves 4 to 0 per 360 km (1.1 per 100 km to none); worst frame 618 to 52 ms, 92% off, 566 ms. Goal met.
- T-6952: outlines long frame on a new realm 172 to 76 ms (56% off, 96 ms; warm 170 to 67, 60%). Under a fifth of a second. Goal met.
- T-6951: the long frame in zone code (zonePlace) is gone; far-z9 worst 195 to 177 ms (9% off, 18 ms), frames over 50 ms 2 to 1. The one left is 177 ms in demandQueries, not zone arrivals. Goal met for zone boundaries; that other stall remains.
- T-6949: first move after a pan 98 to 27 ms (72% off, 71 ms); after a zoom jump 113 to 37 ms (67% off, 76 ms). Goal met.
- T-6953 (left part): guard per frame 1.608 to 1.594 ms paused, 1.605 to 1.570 ms running (1% and 2%, 0.01 and 0.03 ms): no change. Goal (about 1 ms less per frame) not met. The guard still takes about 1.6 ms on every frame that runs it; the paused-frame mean fell only because fewer frames ran it.
