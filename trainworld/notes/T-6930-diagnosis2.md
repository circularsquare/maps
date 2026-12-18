# T-6930: why the Neon run spun (diagnosis 2, 12-17)

Two runs of `track::wasm::crossovers::turns::turns_tests::t6930_wide_split_singles_get_no_crossover_offer` with
temporary prints in `spot_past_split` (at its hit), `lay_past_split` and a test trying several fixtures (all removed).

**Premise of the failed runs:** a split whose two singles end up far apart has a stretch past the split where they
are more than `TRACK_PITCH_MAX_M` (20 m) apart, so the new two-end distance check in `spot_past_split` refuses it,
and the test just needs a fixture that diverges fast enough. Runs 2 and 3 never reached the assert: the 90-degree
corners at PIs 32 m from the split, R = 28, failed `RadiusTooSmall` (two 28 m tangents do not fit in 32 m; auto
radius, R = 0, with PIs at (215, +-120) builds fine).

**What the prints show:**
1. The expectation `crossover_offer_info().is_empty()` cannot hold in this scene. Every fixture's offer has 2
   crossovers, one always at the east end on the long double: `offer xo (2535.0,-2.0) -> (2476.8,2.0)`. Run 1's
   `[0.0, 2.0, 1.948]` is that one plus a west one.
2. The fixture is not the problem in the way the worker thought: no split fixture is wide where the crossover sits.
   The singles leave the split node one pitch apart, and the offer sits in the first 25-75 m. Fixture by fixture
   (gap at the crossover's near and far ends):
   - T-6889's own scene, 12 m legs: `gap_near=3.8 gap_far=1.6`, `xo (276.5,0.8) -> (220.1,-1.9)`
   - run 1's fixture, PIs (260, +-120) R 50: `gap_near=3.7 gap_far=13.3`, `xo (232.3,-7.7) -> (205.4,-1.9)`
   - sharp, PIs (215, +-120) auto radius: `gap_near=3.8 gap_far=16.3`, `xo (231.4,-10.2) -> (205.3,-1.9)`,
     though the arms are 48 m apart 50 m past the split (`s50:(240.4,23.7)` / `(240.4,-23.7)`).
   All are under 20 m, so the check never refuses.
3. Fixture oddity (also in T-6889's scene): the `way 1` leg (+y) leaves on the south track (`s5:(205.1,-1.9)`) and
   the two legs cross each other with no node (T-6889's at about x = 320, run 1's at about x = 215). Flipping
   `pick_leg`'s side changed nothing; the way decides the track. So T-6889's "12 m apart" legs are under 4 m apart
   for their first 120 m.

**Verdict:** the expectation is half right: no west crossover, but the east one is real. The fixture is not wide at
the crossover, and no split fixture can be. The `spot_past_split` change is in the right function but the rule is
wrong: separation at the two crossover ends is always small at a split. Plan's Fix 1 as written cannot refuse
Helsinki's arms either, unless they diverge faster than the sharp fixture (not checked on the save).

**Next run should change:**
- Orchestrator call first (a different rule than the plan's): in `crossovers.rs` `spot_past_split`, judge whether
  the singles run side by side: for example require the B single within `TRACK_PITCH_MAX_M` of A not only at the
  crossover's two ends but on to the far end plus the crossover's own length (`want`), or require gap_far close to
  gap_near (parallel, which `geom::s_len(best.2, ..)` already assumes). Either refuses the sharp fixture
  (48 m apart at s 50) and keeps T-6889's scene (under 4 m to s 120).
- Test (`turns_tests.rs` `t6930_wide_split_singles_get_no_crossover_offer`): keep `assert_ne!(toggle_stop)`; replace
  `is_empty()` with "the offer has 1 crossover and none of `crossover_offer_verts()` lies west of x = 1200". That
  changes an expected result, so the worker asks first. Fixture: the auto-radius one, PIs `[215, y, 0, 0, 1185, y,
  0, 0]`; it builds. Swapping the ways so the legs do not cross is likely cleaner, but I did not try it.
- Then the held-saves run the brief asks for (Helsinki day-75/77 L30 back to 588.9 m) settles whether the rule
  covers the real case.
