# The full Rust tests of `tw/stack16`, run in the cloud (2026-12-28)

Commit tested: 7a4c61945ac479e6a6a3b39a91562a5efcb32057 (master a9364c9d2 plus T-7973 and T-8100), in a clone of its own, nothing changed
in it. rustc 1.99.0, Linux, 4 threads. `cargo test --profile agent --lib`, then with `--features demand`.

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| Plain | 1437 | 0 | 41 |
| With demand | 1773 | 0 | 50 |

No failures, so nothing was run at a9364c9d2.

**Skipped:** no new names. The same 22 as in `T-8089-cloud.md`, 11 of them in the plain run.

**Still to run on the computer with the files:** the saves command in `T-8064.md`, since `sim/src/track` changes. Nothing under
`sim/src/demand` changes, so the packs one isn't needed. The app's side of T-8100 (the junction card, its texts) isn't covered by these runs.
