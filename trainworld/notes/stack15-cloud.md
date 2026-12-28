# The full Rust tests of `tw/stack15`, run in the cloud (2026-12-28)

Commit tested: 216f90a6c12f2cc01fff552f1caf1c6931f42271 (master d3ce255ee plus T-7678, T-7883 and T-7795), in a clone of its own, nothing changed
in it. rustc 1.99.0, Linux, 4 threads. `cargo test --profile agent --lib`, then with `--features demand`.

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| Plain | 1437 | 0 | 41 |
| With demand | 1773 | 0 | 50 |

No failures, so nothing was run at d3ce255ee.

**Skipped:** no new names. The same 22 as in `T-8089-cloud.md`, 11 of them in the plain run.

**Still to run on the computer with the files:** both commands in `T-8064.md`. The saves one matters more than usual: T-7795 makes the new
rules the only ones (tram curves to 15 m, shorter ramps, other upkeep), and none of the tests on kept saves ran here. Under `sim/src/demand` only a comment
changes, but the packs tests read the track's figures too, and I haven't checked whether any of those they use changed.
