Read only, nothing run. Two faults, plus one gap in the evidence.

**1. An ordinary crossing can pull lines off their even turns on shared track.** `spacing.rs:373` gives a crossing weight 1, the same as shared track, and `:381` skips it only for the same pair of directions.
- Two lines sharing track both ways still get a crossing meeting for "A out, B back", for example at a Terminal's scissors. A third line that only crosses one of them adds more.
- Worked by hand: two lines at 6/h run 300 s apart. One colliding crossing (120 s) costs 1 at that phase and about 0.24 at 90 s off it, so `KEEP` lets the line move.
- At a merge (weight 25), one 25 s step costs about 0.81 against 1, so it moves there too.
- The player sees trains on shared track go from 5/5 min to about 3.5/6.5, and waits there change. The plan says shared lines keep their even turns at merges, and the wiki says "half a gap apart".
- The new merge test (`:233-235`) covers one 3/h layout and only checks run 0 departures, so it can miss this.
- Fix: give `ResKind::Crossing` a small weight, such as `1.0 / MERGE_FIRST`. Lines that only cross are placed as now, since only relative cost matters. In the 6/h example the 25 s step then fails `KEEP`. Add that case to the test.

**2. Which meeting is kept can depend on resource order.** `spacing.rs:387` keeps the first one seen when `tu` ties, and `swap_remove` (`capacity.rs:1636`) reorders resources after edits. Two cases tie:
- The other line passes the crossing twice in one run (turns back partway, or a loop): same key and `tu`, different `b`. Its two directions are separate owner resources, so either can come first.
- Two crossings within half a train plus the margin of the first stop: `at.max(0.0)` (`:329`) makes both `tu` equal.
- The player sees the same edit give different departures before and after reopening the save. Saved times themselves load unchanged.
- Fix: break ties on `u.at` (unclamped), then `v.at`, then `b`. The second pass of a line that turns back still isn't spaced; say so in the doc or keep both passes.

**Evidence gap, for the landing.** The "crossing alone 0 -> 0" count proves nothing: `tm.lines_redone` (`timing.rs:478-488`) covers only lines in following or passing groups, plus lines that just left one, and that layout has none. In a dense network, neighbours with spare time that only cross can now move their split (`spacing.rs:178`), which triggers another pass and retimes their group. `edit-work.mjs --saves big` has to decide this.

**Checked and fine**
- Clock and point: PASS. Both sides use `seg_off + along - hold_back`, the same level profile and the same hold treatment, in both directions, on loops and at any train length.
- Other readers of `User::at`: PASS. Holds and the service panels filter to owners, `gap_pass` reads `occ`, and crowding, `follow_targets` and `res_key` read only follow or wait resources. `canonical` sees the new number, and both sides are rebuilt when either edge is touched.
- Crossover diamonds count as crossings, on the crossed tracks only. The doc says so and it is sensible once fault 1 is fixed.
- `takes_track` replacing `running`: no change, since users are already filtered that way.
- Expected test results: none changed in the diff, only new asserts.

VERDICT: FIX 2
