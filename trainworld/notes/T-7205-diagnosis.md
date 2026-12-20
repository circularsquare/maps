# T-7205 diagnosis: `reach_double_line` failure

**Premise the failed test assumed:** `reach_double_line` assumed that on `double_line()` a train starting eastbound at x=1000 can reverse at East (and again at West) using only `moves_from` and `turns_from` (without stub turns) to reach the westbound track at > 3,400 m and loop back onto the eastbound track west of 1000 m.

**Observation:** Running `track::wasm::reach_tests::reach_double_line` with temporary prints on `double_line()`'s edges, `line_path`, and `track_reach` rows gave:
```
main=5 x=423.18 len=2153.6400000000003 ways=[2, 1] slot=1 hdr=[0, 1076.82] off=499.99994628906256
edge 0: (0.0,0.0)->(365.1,0.0) len=365.1 ways=[2, 1]   edge 2: (2635.0,0.0)->(3000.0,0.0) len=365.0 ways=[2, 1]
line[0]: e=0 dir=0 w=Some((300.0, 365.05)) turn_pt=false -> next(mv=false tn=false stub=true)
row e=1 slot=1 w=[0.0,58.1] ab_B=1076.8 ba_B=NaN ab_A=NaN ba_A=NaN
row e=2 slot=1 w=[0.0,65.1] ab_B=1134.9 ba_B=NaN ab_A=NaN ba_A=NaN
row e=5 slot=1 w=[0.0,1076.8] ab_B=NaN ba_B=NaN ab_A=NaN ba_A=NaN
row e=7 slot=0 w=[0.0,58.1] ab_B=1076.8 ba_B=NaN ab_A=NaN ba_A=NaN
row e=2 slot=1 w=[65.1,365.0] ab_B=1200.0 ba_B=NaN ab_A=NaN ba_A=NaN
row e=5 slot=1 w=[1076.8,2153.6] ab_B=0.0 ba_B=NaN ab_A=NaN ba_A=NaN
```
Every double-track piece (`edges 0, 1, 2, 4, 5`), including through East and West, is one-way (`ways=[2, 1]`); only the scissors diagonals (`edges 3, 6, 7, 8`) are two-way (`ways=[3]`). Both `cut_from` (at interior station East, x=2700) and `nt.turns` (at `east_end`, x=3000, `compile.rs:747-749`) allow same-track (`way == 3`) reversal only. Line L turns at West and East only via a stub turn (`stub=true`, wrong-way between the scissors and platform), which `reach_from` intentionally excludes per the plan. Consequently zero westbound (`slot=0`) rows are reached and `e=5 slot=1 [0, 1076.8]` stays `NaN` (line 17 would also fail).

**Verdict & fix for the next run:** The search (`reach_from`) is right; the test's 3,400 m westbound/loop-back premise on `double_line()` is wrong given same-track-only reversal and no stub turns. Fix `reach_double_line` in `trainworld/sim/src/track/wasm/reach_tests.rs` to:
1. On `double_line()`, assert only what `moves_from`/`turns_from` allow: seed A empty, eastbound east of 1000 m and the outgoing scissors diagonal (`e=7`) reached at expected distances, and westbound / eastbound west of 1000 m unreached (`NaN`).
2. Add a separate turnaround/loop-back distance assertion on a layout where reversal is permitted by `turns_from` (e.g. a two-way terminal stub or crossover onto two-way track where `way == 3` at the reversal point, or a closed loop).
