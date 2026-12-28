# T-7795: full Rust tests, run in the cloud (2026-12-28)

Commit tested: b01bb2b9cd4e0d464eb86be8d137dbdc0fab4377 (`tw/t7795`, on master 883d231de), unchanged, in a clone of its own. rustc 1.99.0, Linux,
4 threads: `cargo test --profile agent --lib`, and the same with `--features demand`. One run per suite.

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| Plain | 1437 | 0 | 41 |
| With demand | 1773 | 0 | 50 |

No failures, so master was not run beside it. The tests that skip are the same 22 as before, no new names.
