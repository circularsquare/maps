# The full Rust tests of `tw/stack19`, run in the cloud (2026-12-28)

Commit tested: dddd4c78da22162c878c6300993da8460e47b83e (master 359cabcb8 plus stack18 and T-8050), in a clone of its own,
nothing changed in it. rustc 1.99.0, Linux, 4 threads. `cargo test --profile agent --lib`, then with `--features demand`.

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| Plain | 1437 | 0 | 41 |
| With demand | 1773 | 0 | 50 |

No failures, so nothing was run at 359cabcb8. As many test functions as in stack18 (1,823).

**Skipped:** no new names. The same 22 as in `T-8089-cloud.md`, 11 of them in the plain run.

**Still to run on the computer with the files:** both commands in `T-8064.md`. The saves one because `sim/src/track` changes, `save/blocks/late.rs`
and `world/load.rs` with it; the packs one because stack18's changes to `sim/src/demand` are in this stack too.
