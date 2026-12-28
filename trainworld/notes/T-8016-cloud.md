# T-8016: full Rust tests, run in the cloud (2026-12-28)

Commit tested: 2e70ae210e42e92fc6685cc4b3f05c4679ef82ee (`tw/t8016`), unchanged, in a clone of its own. rustc 1.99.0, Linux, 4 threads:
`cargo test --profile agent --lib`, and the same with `--features demand`.

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| Plain | 1436 | 0 | 41 |
| With demand | 1771 | 0 | 50 |

No failures. The run on `tw/stack6` was dropped as asked, before it gave a result.
