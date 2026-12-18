# T-7012 bench (bench1, 2026-12-18)

One bench_hold (-Cores 4), bspeed3 probe, 20:44-21:57 UTC: master (b-master-e27bec4) beside b-t6946, b-t7009, b-t7012; her Asia save (perfbench/saves/asianita-day568.save) and Leeds (d6976 trainsworld-leeds-day-2.save); scenarios first-zoom, zoom-in-out, pan-z10-clock; two runs each. Scripts and runs: artifacts/trainworld/scratch/bmaster/.

Owner "first-move hover pick" (mousemove), Asia, frames over 50 ms:
- first-zoom: master 84 ms and 77 ms (one each run); t7012 none in either run. On t6946 and t7009 (no T-7012 change) still 67-84 ms.
- zoom-in-out and pan-z10-clock: no hover frame on any build.

Stop rule (notes/T-6946-plan2.md) for this owner: met on Asia (master shows it, tree has none in either run). The worker's dev-build probe at z6 (66.6 ms) was a single mousemove over dense Tokyo on a Vite dev build; the production bench shows none.

Other owners: drawing frames (MapLibre rAF) still over 50 ms on every build, master included (T-6946's owner, not this task's). Asia pan run 2 on t7012 summed 466 ms vs master 233 ms from a 214 ms city-boundary timer (also on master, T-7011's owner) and a 135 ms frame with no script; run 1 was 2/150/200, so spread, not a regression.

Memory: all 8 pick grids 20.1 MB on Asia vs master's 2 grids 22.4 MB (worker's probe).
