# T-7883 (cable cars, stage 1): full Rust tests, run in the cloud (2026-12-28)

Commit tested: 9b44432f2206a71569262b7a43788498946eeaf2 (`tw/t7883`), unchanged, in a clone of its own. rustc 1.99.0, Linux, 4 threads:
`cargo test --profile agent --lib`, and the same with `--features demand`.

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| Plain | 1435 | 0 | 42 |
| With demand | 1770 | 0 | 59 |

No failures. Two more tests than on 3948510fc in each run. The ignored tests are the same as in `T-8017-cloud-tests.md` on
`origin/claude/busy-meitner-43a701`.

The branch forks from master at b43d20bd, so this isn't a run of it merged with today's master.
