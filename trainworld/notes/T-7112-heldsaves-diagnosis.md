# T-7112 held-saves refusal: diagnosis (12-19, read-only)

Landing refused on two of the eight landing saves (verdict `11dd5ac...-landing.json`). Method: each save loaded in Node
with master's WASM (main tree `app/src/wasm/track`, 11:22) and the tree's (rebuilt at landing), edges, ways, line paths
and track use diffed; then one edge deleted after load to see who uses it. Probes (scratch, may be cleared):
`C:\Users\anita\AppData\Local\Temp\claude\s\203597691402\scratchpad\hs7112\probe.mjs`, `probe2.mjs`.
Master matches the reference on both (day-99 rail 429 564.7 m equal; day-77 Line 25 path equal to the pinned route), so
both differences are T-7112's. No held-saves rerun was needed.

## 1. trainsworld-helsinki-day-77.save, L30 "Line 25": old run 1 442 m off
- Shape: Line 25 ends at station 680 (2759411, 8263968), on double 582 (690-673). West of 673 the line splits into two
  automatic one-way singles: eastbound 580/571 (676-684-673, way 2) and westbound 579 (673-683, way 1). East of 680:
  581, crossover 583 (690-689, two-way), double 570 to a bare end at 674 (2760062).
- Master: the train runs past its last stop, crosses 583 and runs about 204 m wrong-way on 570's westbound track to the
  end at 674, reverses, comes back (path `... 580- 571- 582-`, back `582- 583+ 570- 570+ 581+ 582+ 579+ ...`).
  This is a far-end turn, which the load replaces with a turnback (`far_end_lines` -> `relay_load_lines` -> `mend_one`).
- Tree: the relay lays crossover 617 (718-719, 48.9 m) between the two singles 76 m west of 673, splitting 580
  (into 580/615) and 579 (into 579/616). The train comes in over 617, runs wrong-way on 579 (76 m) and 582's westbound
  track to 680 (about 120 m in all), turns at the platform and leaves the right way. Ways of 579/580/571 stay as they were.
  Deleting 617 after the tree's load puts the old route back exactly, so the old route is still valid in the tree.
- Cause in the diff: `ways.rs` `crossover_across` / `run_through` / `past_crossover` (a crossover no longer ends a
  single's run or votes "both ways"). On master, laying 617 re-derives 579/580 two-way, the stub turn over 579 is gone
  and the relay's check fails, so the far-end turn stays (inferred from the same pinned/automatic A-B as
  T-7112-diagnosis.md round 2, Q2; not instrumented). The stub-turn seed change plays no part: no two-way single here.
- Verdict: **intended: pin with --pin, why:** the load's relay is meant to replace this far-end turn, and it now can,
  because laying the crossover no longer flips the two automatic singles two-way (R12). 4 stops before and after; the
  line turns at its last stop instead of running about 440 m past it. Rail goes up 48.9 m (not flagged).

## 2. trainsworld-helsinki-day-99.save: lost 58.1 m of rail
- Shape: Line 27 (L32) starts at station 698 (2752884, 8262869) on 4-track 616 (722-721; three one-way tracks and a
  two-way one). East of 721 is two-way double 615/833/834 with crossovers 835/836. West of 722 is 3-track 594.
- The 58.1 m is crossover 839 (953-952) on 594, which master's load lays (its mend of Line 27, `load_changes` kind 4
  line 32), splitting 594 into 594/837/838. The save itself has 594 whole (master's highest edge id 839, tree's 836).
  The tree lays none of 837-839. No line runs over 839 on master: deleting it after master's load changes no path,
  and Lines 26 and 27 still run.
- Line 27's turn at 698, both builds a stub turn on existing track with no crossover west of 698. Master: arrives
  right-way on 616's westbound track, leaves wrong-way on it to 721 (88 m), then two-way 615. Tree: the mirror,
  arriving wrong-way on 616's eastbound track from 615 (88 m), leaving right-way; its return run changes track at
  crossover 602 (708-709) in place of 836. Under 100 m off, stops unchanged: not flagged. Line 26 only loses the
  split pieces from its path.
- Cause in the diff: `stubturn.rs` `stub_for_walk`'s trim of leading two-way pieces, with `stubs_use_single` now
  reading `stub_w` at any move. Walks from 835/836 led by two-way 833/615 are keyed at the 615->616 move, so the
  turn at 698 is on the table when the mend plans, and it lays nothing more. Ways around 698 are the same in both
  builds, so `ways.rs` is not it. Why master's mend wanted 839 and then didn't use it is not pinned without an
  instrumented build (the planner laying a crossover the line doesn't run over, noted in T-7112-plan.md "Not asked for").
- Verdict: **intended: pin with --rail-loss, why:** the lost rail is a crossover that only master's load adds, that no
  line uses, and that was never in her save. Line 27 turns at 698 on her own track either way.

## Side note (not a failure)
Both saves: singles 314/316 (nodes 431-434-432, well away from both findings) go from two-way to one-way way 2
on load in the tree. This is the plan's "an old save where a crossover had flipped automatic singles two-way gets
them one-way again on load". No held line runs there.
