# T-7751: full Rust tests, run in the cloud (2026-12-28)

Commit tested: 3607d51713ecda5ed938f6206a0711d96c3bf35a (tip of `tw/t7751`, on master 3b5d8b7d), unchanged, in a clone of its own.
rustc 1.99.0, Linux, 4 threads: `cargo test --profile agent --lib`, and the same with `--features demand`.

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| Plain | 1436 | 0 | 41 |
| With demand | 1771 | 0 | 50 |

No failures.
