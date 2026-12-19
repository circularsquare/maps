# T-7136 perf_bench (bench1, 2026-12-19, nyc, 1 run, core hold 4)

Command: perf_bench.mjs compare m-t7136base t7136 --saves nyc --runs 1 (318 s). Wasm hashes identical on both dists.
Full results: artifacts/trainworld/perfbench/compare-2026-12-192111.json

```
base nyc        track 9.2s  map 14.6s  trips 111.2s  edit 1.2/nulls  cpu 272.8+10.6s  tab 2477MB  page 58  clock 129  demand 772  71.1MB down  settled 2349MB (gpu 471, native 749)  4 zones  9 markets  solver 194s  2 solves  11866856 rail/day
head nyc        track 11.5s  map 16.5s  trips 100s  edit 1.2/nulls  cpu 279+12.1s  tab 2392MB  page 58  clock 97  demand 772  64.1MB down  settled 2355MB (gpu 481, native 778)  4 zones  9 markets  solver 164.7s  3 solves  11866856 rail/day
    work.setupMs 4695 -> 7491 (+60%)
    changed work.solves 2 -> 3
```
