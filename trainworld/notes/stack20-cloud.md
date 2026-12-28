# The full Rust tests of `tw/stack20`, run in the cloud (2026-12-28)

Commit tested: c5053064255cf1da1a6520f56a22f63a26745a88 (T-7999 maglev, T-8054 landing 1 and T-7256 on master bc9f5b2e), in a clone
of its own, nothing changed in it. rustc 1.99.0, Linux, 4 threads. `cargo test --profile agent --lib`, then with `--features demand`.

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| Plain | 1435 | 2 | 41 |
| With demand | 1771 | 2 | 50 |

The same two fail in both runs. Both come from maglev (T-7999), and both look like expected values it didn't update:

1. `track::wasm::tests::fleet_tests::t7299_owned_fleets_replace_all_counts` (fleet_tests.rs:7). Expected
   `[1, 2, …, 11]`, got `[1, 2, …, 11, 0]`. Maglev is the 12th fleet, and the test still lists 11 (lines 6 to 11). Line 9 needs one
   more zero, and line 11's list now keeps its 12th count; the test stops at line 7, so those two are read, not run.
2. `track::wasm::tests::tram_tests::a_tram_line_runs_onto_rail_track_and_a_train_line_keeps_off_tram_track` (tram_tests.rs:139).
   The hash of a save's bytes: expected 17197394539786562401, got 7971073445500794896. The cause is save body level 18 to 19: in a scratch
   copy with only `BODY_LEVEL` put back to 18 the test passes, so nothing else in the three trees moves this save.

**Skipped:** no new names. The same 22 as in `T-8089-cloud.md`, 11 of them in the plain run.

**Still to run on the computer with the files:** the saves command in `T-8064.md`, because the save format and `sim/src/track` change.

## Second run: with the two tests brought up to date

Commit tested: 534c20018e676d07ea7c8249b5a18522da466f56, one commit on c5053064, only the two test files. The same clone and commands.

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| Plain | 1437 | 0 | 41 |
| With demand | 1773 | 0 | 50 |

- `fleet_tests.rs`, what `fleets()` gives, old to new. All three came out as reasoned:
  - Line 7, as many counts as fleets: `1..11` to `1..12`. The list set on line 6 gets its 12th count.
  - Line 9, too few counts: `[12, 11]` and nine zeros to ten zeros.
  - Line 11, one count too many: `[9, …, 1, 10, 11]` to `[9, …, 1, 10, 11, 12]`. Line 10 now sets 13 counts, so there is still one too many to drop.
- `tram_tests.rs`: the hash 17197394539786562401 to 15548223924599586689. It now leaves out byte 20 of the save, the body level, so a new level
  alone no longer changes it: the same value comes out with `BODY_LEVEL` at 18 and at 19. A new field in a save still changes it, as it should.

**Skipped:** no new names.
