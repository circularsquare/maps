VERDICT: simplest
- Widening `floor`'s existing per-train check ([timing.rs:581-609](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L581-L609)) into `late_trains` for all `!own_end_slot` departures and calling it in `floor` and after `tail_follow` ([timing.rs:341-347](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L341-L347)) reuses the exact mechanism already used for moved trains, with no new state or repair loop.

edit time ok
- Runs only inside `retime` for `redo[l]` lines (clusters whose key moved), scanning `Built::days` (cached at [timing.rs:88-91](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L88-L91)) twice per `retime`; for lines without moves, `train_lost` ([timing.rs:664](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L664)) and `moved_places` ([timing.rs:646](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L646)) return empty immediately.

derived state: none
- No new fields or caches; `Run::pattern`, `Run::vars`, and `LineSvc::timed` are already derived on every `retime` and never saved.

visible: as asked
- Late timed trains on count and exact daily lines run the slot's timetable instead of dropping their next departure or starting an unbought train; no new UI, text, or rule change.

limits: ok
- No fixed speed or memory numbers; stop rule 3 compares NYC figures with master in the same run, and no penalty or test limit is removed.

gaps: four fixes needed before build
- **Missed caller of `check_drawn_fleet`:** [tests.rs:1312](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tests.rs#L1312) (`one_train_stays_one_across_stretch_changes`) also calls `check_drawn_fleet` and must be updated if its return value changes from asserting to returning a drop count (plan Readers lists only `mend_tests.rs:1398, :1404, :1407`).
- **Paced count line mismatch (`spare`) between `late_trains` and Step 1/3's late-trip check:** `late_trains` checks `at_end - excess - lost < need` where `at_end = slot_stand + end_wait` ([timing.rs:588](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L588)) includes `split * svc.spare` ([timing.rs:389-392](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L389-L392)), and `svc.spare` is non-zero for paced count lines (`line_pace > 0`, [lattice.rs:489](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L489)) even though `!own_end_slot` ([timing.rs:383](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L383)). `trip_len_var` ([service.rs:396-411](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L396-L411)) omits `split * spare`, so a paced count line's train that legitimately fits its `slot_stand` will be kept by `late_trains` yet still fail Step 1/3's `trip_len_var(var) <= trip_len_var(0) + HANDOVER_TOL_S` check. Compare against `run.prof[lev].duration + slot_stand + HANDOVER_TOL_S` (or `trip_len_var(0) + split * spare + HANDOVER_TOL_S`) in Step 1/3.
- **Bounds check when removing the `built.moves` gate:** [timing.rs:584](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L584) indexes `&built.moves[l]`, which was previously guarded by `built.moves.get(l)` at [:581](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L581); change `:584` to `built.moves.get(l).map_or(&[][..], |m| m.as_slice())` so lines with `l >= built.moves.len()` cannot panic.
- **Minor:** Step 1 filters by `auto_of` None, omitting headway loops and one-way headway lines (`!own_end_slot` with `auto_of` Some) that the invariant includes; and the Readers table omits some unaffected internal readers of `var_at`/`.timed` ([service.rs:758, :784, :818, :822](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L758-L822), [boarding.rs:820](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L820), [tripkey.rs:79](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/tripkey.rs#L79), [timing.rs:898, :1183, :1216, :1371, :1386, :1402](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L1183-L1216), [timing/check.rs:69](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing/check.rs#L69)).

CHECK: PASS WITH FIXES
