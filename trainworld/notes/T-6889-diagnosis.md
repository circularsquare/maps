# T-6889 diagnosis (d6889, 12-17)

Premise of the failed run: once `lay_turn` falls back at W, `spot_past_split` finds a spot across the two singles and `lay_plan` accepts `plan_crossover_across`'s S.

Run 3 (`track::wasm::crossovers::turns::turns_tests::t6889_*`; runs 1-2 matched no test, since `turns_tests` sits under `crossovers::turns`), with prints:
- W's arrival start `(edge 0, s 140, fwd)`: "no spot on double; fallback=true"; the walk keeps edge 0, walked 20 m, remain 430 m.
- **Fault 1, `split_pair` returns None.** Print: `slot 0 -> (3,0,0) tracks=1 way=2 join=Link step_clear=false`, `slot 1 -> (2,0,0) tracks=1 way=1 join=Link step_clear=false`, `split_pair=None`.
  `split_pair` reuses `connected_targets`, which filters by `turn_step_clear`. That check refuses a step when any 1-track piece at the node links into our track end. The target single is itself such a piece, since its Link join pairs it with our track. So `split_pair` can never succeed when the legs are joined to the double's tracks. `scenes::one_way_legs` joins them that way (`pick_leg`, `set_route_join`), and so does a player drawing from a double end.
- With a temporary bypass (raw `tracks_into`, one target each) the rest ran. Chains: A = e3, B = e2, 1000 m each, with nothing busy except 0-20 m at the split. Spot: `anchor 30.1 at (230.0,-0.3) B=(2,30.0) gap=0.52 least=15.3 want=21.0` -> `SplitSpot { a: (3, 51.07), b: (2, 30.04) }`. `plan_crossover_across` returned Ok, and `lay_plan=true`.
  After that, `toggle_stop(E)` failed with `LinePath { line: 0 }`, and accepting the offer failed with `NodeHeading { node: 9, edge: 2 | 8 | 9 }` (node 9 is the new split node on B).
- **Fault 2, the gap is measured between piece centrelines.** Both legs' pieces start at the double's centre node (200, 0). Their centrelines are 0.1-0.5 m apart for the first 30 m, but their tracks leave the double a track pitch apart. `spot_past_split` and `plan_crossover_across` ignore each single's track offset (`track_off_at`). The result was a 21 m S for a 0.52 m offset, with zero end offsets, meeting B off its track and heading. This part is inferred: I did not print `track_off_at`. The plan's line "offset 0 ... stored with zero offsets, ends.rs eases its ends onto the rails" assumes a single's track lies on its centreline, which is false next to a split.

Verdict: the fault is in the new code, in two places. The test scene gives room: 430 m of plain single with no joint or ramp, busy only 20 m at the split. Her Berlin legs also leave one node at the double's end, joined to its tracks, so both faults would hit her save too. The plan's model holds. Only its "zero offsets" detail is wrong, and the fix stays in code.

Fix:
1. `split_pair` should check the raw `tracks_into` targets without `turn_step_clear`: exactly one each, on two different 1-track pieces. The one-target rule already rules out a branch off either track.
2. Measure A and B at their tracks (centreline plus `track_off_at`, scaled by `k_at`), both for the gap and S sizing in `spot_past_split` and for the S in `plan_crossover_across`. Give the crossover's end offsets from `track_off_at` at each split point, as `plan_crossover_ex` does with `off_a` and `off_b`.
Not shown: whether fix 2 alone clears the LinePath and NodeHeading failures.

Next: apply both fixes in `pair_walk.rs#split_pair` and `crossovers.rs#spot_past_split#plan_crossover_across`, then rerun the two tests under `track::wasm::crossovers::turns::turns_tests::`.
