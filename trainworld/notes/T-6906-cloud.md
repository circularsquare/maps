# T-6906: the full Rust tests of `tw/t6906`, run in the cloud (2026-12-28)

Commit tested: 916bc44731112c9bef932800a796a275781d9293 (master 811beea20 plus T-6906), in a clone of its own, nothing changed in it.
rustc 1.99.0, Linux, 4 threads. `cargo test --profile agent --lib`, then with `--features demand`.

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| Plain | 1437 | 0 | 41 |
| With demand | 1773 | 0 | 50 |

No failures, so nothing was run at 811beea20.

**Skipped:** the same 22 as in `T-8089-cloud.md`, by name from each test's output (11 of them in the plain run). The commit changes
`sim/src/track` and nothing under `sim/src/demand`, so of the two commands in `T-8064.md` only the saves one is needed for T-6906. One of the skipped, `t7617_her_helsinki_strokes`,
is in `stroke_direct_tests.rs`, a file this commit changes.
