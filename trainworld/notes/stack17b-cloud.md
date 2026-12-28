# The full Rust tests of `tw/stack17b`, run in the cloud (2026-12-28)

Commit tested: db02094c1393e5a8011ec6e500cca10b09fc036f (on master 10a8dacc), in a clone of its own, nothing changed in it.
rustc 1.99.0, Linux, 4 threads. `cargo test --profile agent --lib`, then with `--features demand`.

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| Plain | 1437 | 0 | 41 |
| With demand | 1773 | 0 | 50 |

No failures, so nothing was run on master's side. The counts equal `stack17-cloud.md`'s: no test function is added or gone, only the cases inside
`changed_tests.rs` and `crossover_tests.rs` that went with the change taken out.

**Skipped:** no new names. The same 22 as in `T-8089-cloud.md`, 11 of them in the plain run.

**Still to run on the computer with the files:** the saves command in `T-8064.md`, on this commit, since `net/paths.rs` differs from stack17's too.
Nothing under `sim/src/demand` changes, so the packs one isn't needed. These suites say nothing about speed on a big save.
