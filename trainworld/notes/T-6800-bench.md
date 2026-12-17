# T-6800 bench: base m-a81b4d295 vs head t6800 (compare, 2 runs, hold 4 cores, 2026-12-17)

Full record: artifacts/trainworld/perfbench/compare-2026-12-171221.json. Hold summary: artifacts/trainworld/benchhold/20261217-072104.json.

| save | | download | tab MB | settled MB (gpu, native) | track s | map s | trips s | edit s | cpu load+edit s | rail/day |
|---|---|---|---|---|---|---|---|---|---|---|
| nyc | base | 53.1 MB | 2320.5 | 2264 (472, 696.5) | 10.2 (10.3, 10.0) | 14 (14.0, 13.9) | 77.6 (72.8, 82.4) | 1.1 | 182+10.8 | 11857273 |
| nyc | head | 53.1 MB | 2314.5 | 2272.5 (476, 701) | 9.5 (9.3, 9.6) | 14.3 (14.1, 14.4) | 77 (73.0, 81.0) | 1.1 | 183.1+10.6 | 11857279 |
| nyc-resaved | base | 73.7 MB | 2283 | 2167 (469, 731.5) | 7.4 (7.3, 7.5) | 11.3 (11.1, 11.4) | 102.1 (93.7, 110.5) | 1.1 | 204.5+8.7 | 11857273 |
| nyc-resaved | head | 73.7 MB | 2171 | 2168 (469, 733) | 5.5 (5.9, 5.1) | 10.9 (11.3, 10.5) | 107.4 (108.0, 106.7) | 1.0 | 229.6+8.9 | 11857279 |

Flags from the tool: nyc-resaved cpu.load +12%; rail trips/day 11857273 -> 11857279 on both saves.
Hold: mean busy 55.4%, no NOISY stamp.
