# tw/stack3: full Rust tests, run in the cloud (2026-12-28)

Commit tested: 3d78de1755491bcd8872c0438b4521e5a6a77aef (`tw/stack3`, three small tasks on T-8017), unchanged, in a clone of its own.
rustc 1.99.0, Linux, 4 threads: `cargo test --profile agent --lib`, and the same with `--features demand`.

| Run | Passed | Failed | Ignored |
|---|---|---|---|
| Plain | 1436 | 0 | 41 |
| With demand | 1771 | 0 | 50 |

No failures, and as many passed as on `tw/t8017b`. Fewer are ignored because the stack deletes 9 tests that were only run by hand:
`places_nyc_woodside_is_one_bundle_until_it_opens` (counts in both runs), and in demand `nyc_day`, `transfers_real_network`,
`complexes_real_network`, `left_behind_real_network`, `everyday_real_network`, `ferry_fans_real_cost`, `intercity_real_network_outputs`
and `trip_real_network`. Two more are renamed (`places_nyc_...` to `places_real_save_...`).

The branch this note is on also holds T-8078 parts 1, 3 and 4 and a merge of `tw/t8017b`. T-8078 isn't finished: don't take it yet.
