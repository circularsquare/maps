# T-8017 (waypoints in the lines' own lists): full Rust tests, run in the cloud (2026-12-28)

Commit tested: ce944ad847dfaef6318584fca3e26c0eceef4b5b (`tw/t8017b`, on master b5d70bc7 with cable cars), unchanged, in a clone of its
own. rustc 1.99.0, Linux, 4 threads: `cargo test --profile agent --lib`, and the same with `--features demand`.

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| Plain | 1436 | 0 | 42 |
| With demand | 1771 | 0 | 59 |

No failures. One more test than on `tw/t7883` (9b44432f) in each run.
