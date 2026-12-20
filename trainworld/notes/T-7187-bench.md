# T-7187 bench: NYC, base (m-t7187base) vs head (t7187-bench)

Command: bench_hold.ps1 -Cores 4 -Run "perf_bench.mjs compare ... --saves nyc", 2 runs per build, exit 0, 521 s.
Same wasm track/demand/sim hashes for both builds. Raw runs: artifacts/trainworld/perfbench/compare-2026-12-200036.json

| metric | base | head | change |
|---|---|---|---|
| bytes downloaded | 71.1 MB | 63.9 MB | -10.1% |
| peak memory (tab) | 2547 MB | 2484.5 MB | -2.5% |
| settled memory | 2401.5 MB | 2355.5 MB | -1.9% |
| settled gpu | 482.5 MB | 481.5 MB | -0.2% |
| settled native | 788 MB | 744 MB | -5.6% |
| track | 9 s | 8.6 s | -4.4% |
| map | 13.3 s | 13 s | -2.3% |
| trips calculated | 81 s | 79.4 s | -2.0% |
| edit | 0.9/nulls | 0.9/nulls | 0 |
| cpu | 261.3+12.4 s | 257.1+12.5 s | -1.6% / +0.8% |
| page | 58 | 58 | 0 |
| clock | 129 | 129 | 0 |
| demand | 772 | 772 | 0 |
| zones / markets | 4 / 9 | 4 / 9 | 0 |
| solver | 134.5 s | 131.8 s | -2.0% |
| solves | 2.5 | 2 | -20% (perf_bench: "changed work.solves 2.5 -> 2") |
| rail/day | 11866857 | 11866857 | 0 |

Nothing at least 2x worse. Memory did not rise around the load.
