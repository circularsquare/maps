# The full Rust tests of `tw/stack17`, run in the cloud (2026-12-28)

Commit tested: 467bde14fc28a3192ff161a03580f9454d08a17b (on master ff4a591a1), in a clone of its own, nothing changed in it.
rustc 1.99.0, Linux, 4 threads. `cargo test --profile agent --lib`, then with `--features demand`.

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| Plain | 1437 | 0 | 41 |
| With demand | 1773 | 0 | 50 |

No failures, so nothing was run on master's side.

**The counts are the old ones, not a few more:** the stack adds cases to tests that were there and no new test function. Both trees have 1,823
`#[test]` under `sim/src`, which is what ran or was ignored with demand.

**Skipped:** no new names. The same 22 as in `T-8089-cloud.md`, 11 of them in the plain run.

**Still to run on the computer with the files:** the saves command in `T-8064.md`, since the stack changes how track is cut (`net/paths.rs`).
Nothing under `sim/src/demand` changes, so the packs one isn't needed.
