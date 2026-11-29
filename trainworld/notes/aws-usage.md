# AWS usage record

Every machine launched in Anita's own account (anita-own, 537239093801) by tools/aws/bench.py, one line each. bench.py adds
the line itself when it ends a run (minutes and cost from the instance's own times).
The account needs a usage history before AWS will raise the vCPU quota (her 11-27, 11-28).

| date | purpose | instance type | vCPU | minutes | rough cost |
|---|---|---|---|---|---|
| 2026-11-28 | perf_bench nyc + edit_bench nyc at 17de3100ed (run b20261128-132917): no machine started | m8a.xlarge (wanted) | 4 | 0 | $0 |
| 2026-11-28 | usage history: perf_bench nyc ran, edit_bench nyc failed (quiet check saw 0 cores) at fa8ee87ce3 (run b20261128-162036); two earlier tries (b20261128-161529, -161814, 1.5 min each, about $0.002) failed on the machine setup, fixed in bench.sh | r7a.medium (spot, $0.017/h) | 1 | 30 | $0.013 |
| 2026-11-29 | edit_fuzz nyc at e0de4813bf (run b20261129-020809, machine said: 141) | r7a.medium (on-demand, $0.0761/h) | 1 | 52 | $0.073 |
| 2026-11-29 | edit_fuzz nyc at e0de4813bf (run b20261129-030104, machine said: 0) | r7a.medium (on-demand, $0.0761/h) | 1 | 22 | $0.032 |
