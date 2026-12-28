# The full Rust tests of `tw/stack18`, run in the cloud (2026-12-28)

Commit tested: 2bcea13baf37b59f9caabed289236bb5b7dd6cd8 (master eff8404a0 plus T-8072, T-7966, T-8061 and T-8116), in a clone of its own,
nothing changed in it. rustc 1.99.0, Linux, 4 threads. `cargo test --profile agent --lib`, then with `--features demand`.

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| Plain | 1437 | 0 | 41 |
| With demand | 1773 | 0 | 50 |

No failures, so nothing was run at eff8404a0. The stack adds cases to tests that were there and no new test function (1,823 on both sides).

**Skipped:** no new names. The same 22 as in `T-8089-cloud.md`, 11 of them in the plain run.

**Still to run on the computer with the files:** both commands in `T-8064.md`. The saves one because `sim/src/track` changes (undo and put-back too),
and the packs one because this stack, unlike the last ones, changes `sim/src/demand`: how many cars a tram counts for, and what counts as a bus line.
