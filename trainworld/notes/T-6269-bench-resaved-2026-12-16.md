# b6269r: NYC first map on a re-saved save (T-6269, 12-16)

Three perf_bench runs, --runs 2 each, --no-ledger, 4 cores under bench_hold, one after the other. None flagged NOISY. Numbers are the printed summary line of each run (seconds, MB).

| run | map | trips | edit | cpu load+edit | tab peak | settled | demand WASM | MB down | solver s | rail/day |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 t6738, re-saved save | 11.7 | 122.6 | 1.2 | 253.9+11.6 | 2235 | 2157 | 676 | 72.7 | 106.5 | 11,864,574 |
| 2 t6738, original 0.4 save | 14.9 | 79.2 | 1.0 | 195.8+12.5 | 2274 | 2253 | 804 | 52.0 | 127.6 | 11,864,574 |
| 3 v0.4.7.2, original 0.4 save | 7.7 | 72.6 | 0.4 | 188.0+11.9 | 2158 | 2040 | 932 | 52.1 | 148.0 | 12,672,641 |

Per-run wall times: run 1 163 s and 162 s; run 2 118 s and 113 s; run 3 106 s and 106 s. Bench times 325, 232, 213 s.

- First map: master gap to v0.4.7.2 is 14.9 - 7.7 = 7.2 s. The re-saved save takes it to 11.7, removing 3.2 s, 44% of the gap. Master on the re-saved save is 52% slower than v0.4.7.2 (11.7 vs 7.7), not within 20%.
- Trips calculated: the re-saved save is slower here (122.6 s vs 79.2 s), more CPU (253.9 vs 195.8 s) and more MB down (72.7 vs 52.0, probably the 0.5 pack set the re-saved save asks for). Cause not looked into. v0.4.7.2 is 72.6 s.
- Rail trips/day: both master runs 11,864,574; v0.4.7.2 12,672,641 (different demand rules, not comparable work).
- Single pair of runs per build; wall-clock moves up to 20% between runs of one build (T-4025).
