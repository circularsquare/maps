VERDICT: simplest
`Loads::msa_lines` (3 route-node vectors) and `Loads::msa` (`msa_lines` + the other 6 `Vec<f32>` fields) on `impl Loads` in [assign.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/assign.rs#L33-L42) replaces all four full copies ([solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/solve.rs#L158-L166), [everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L2341-L2347), [exports.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/exports.rs#L464-L472), [bench.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/bench.rs#L168-L170)) and the three `Loads` 3-field copies in [exports.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/exports.rs#L436-L457). Using `msa_lines` for `c_avg`/`r_avg`/`e_avg` keeps `c_avg`'s unused vectors bit-identical for [t2216.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/t2216.rs#L74-L81), and keeping `Part`'s 3 lines in [everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L463-L467) avoids allocating 6 extra vectors per purpose.

edit time ok
`solve.rs` and `exports.rs` do the exact same work; [everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L2341-L2347) adds two station-length `f32` loops (`board`, `alight`) per crowding round, negligible beside a demand pass, and [bench.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/bench.rs#L168-L170) is an offline benchmark helper. No scans or whole-save work added.

derived state: none
No new fields, caches, or synced state; only two methods on `Loads`.

visible: as asked
Every read field receives the same bit-for-bit `f32` arithmetic (`1.0 / ((round as f64 + 1.0) as f32)` equals `1.0 / (round as f32 + 1.0)` for all rounds `< 2^24`); `everyday.rs`'s `board`/`alight` are only mutated in place by [stalls.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/stalls.rs#L320-L330) and never read for any output, and `bench.rs`'s `Outcome.loads` has no reader (`crowd_factors` in [assign.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/assign.rs#L540-L572) reads `loads.seg` only).

limits: ok
No fixed speed/memory numbers and no penalties, rules, or test limits removed.

gaps: none
All `Loads` averaging sites and readers match the code (`msa` is also called by `SubOut::msa` in [api.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api.rs#L150-L158) and [half.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/half.rs#L197), unaffected because free `msa` stays; `t2216.rs:81` reads `load_bits(&s.c_avg)`, preserved by `msa_lines`). Minor prose nits in the plan only: `exports.rs` uses `st.round` (not `r`), and `Loads` has 6 more `Vec` fields than `Part` (not 4). Done command (`agent_cargo.py test --demand`, `gates.mjs --change refactor`, NYC figure diff at landing) matches `trainworld/CLAUDE.md`.

CHECK: PASS
