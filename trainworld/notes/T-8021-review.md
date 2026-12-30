The core change is right, and every reader of shunt spans moved to it. Two pricing faults and a test gap need fixing first. I only read code: nothing was built or run, and the T-8370 branch isn't in this checkout, so I judged that task on its plan.

## Fixes

**1. The stored price still adds the wrong-way slowdown inside a shunt, and longer spans expose more of it.**
- **Where:** `stubturn.rs:610-617`, `wrong_cost`. It skips only the move into the shunt (`i + m + 1 == k`) and the move out (`i == k + m - 1`). Moves between the shunt's own pieces are still charged `slow_s`.
- **The other readers charge nothing there:** the search (`net/steps.rs:95-98`) and the timetable (`service/build.rs:183-188`).
- **Why this diff makes it worse:** with the nearest switch, the move onto the wrong-way piece was the shunt's entry, so it was skipped. When `reversal` picks an earlier switch, that move becomes interior and is charged.
- **Player's network:**
  - A two-way track has a switch, then 72 m on a crossover onto one track of a one-way double track. The next platform is 700 m along.
  - A train with E = 220 m turns just past the crossover and goes back the way it came.
  - The old stored price was about 3 s too high. The new one is about 15 s too high at 120 km/h (250 m at 40 km/h).
  - Trip times shown stay right. The stored price also ranks crossover offers and stop places, and it trips `assert_price`.
- **Fix:** use the test `for_each_past_step` already has at `net/cycle.rs:1779`, as one shared helper: `(k-m-1..k+m-1).contains(&i) || (i == k+m-1 && shunt_out_ok)`.

**This is probably the Sao Paulo fault too.**
- The shunt at k=31 has span 2 and only one possible switch, so the choice of switch can't matter. It has one interior move on the way in, which is the kind `wrong_cost` still charges.
- The excess is 1.20797 s in both removals. That equals about 27 m at 40 instead of 80 km/h, so a fixed charge on the same piece fits.
- The notes ruled this charge out on Warsaw only. The Sao Paulo probe had "no excess to probe".
- So it is another fault than the choice of switch, but it is the one in the earlier diagnosis, not an unknown one. To settle it, print `wrong_cost` at k=31 for removal 1757. If it is confirmed, the new follow-up at `TASKS.md:517` can close with this task.

**2. Drawing an unbuilt station between the two switches makes a running line's trains go further.**
- **Where:** `shunt.rs:420`, `best.is_some() && self.at_cut(p)`. The guard exists for planned lines, but `reversal` doesn't know the view, so it applies to running lines too.
- **New on this branch when the return leaves by the first switch:** master reads that return as unambiguous and measures from the first switch, which matches the search. The notes list the unbuilt-station case as left over, without saying that this half of it worked before.
- **Player's network:**
  - A line comes in on the main track, passes switch X1, then X2 180 m on, turns, and leaves by X1's branch.
  - The player draws a station between X1 and X2 and doesn't build it.
  - With E = 220 m the reversal moves from 40 m past X2 to 220 m past it, which is 360 m more per round trip. The search still says 40 m.
- **Fix:** take the guard out of `reversal`. In `for_each_past_step`, don't count the shunt as waiting when a nearer switch also fits. The exception then sits in the one place that needs it.

**3. The new test's line doesn't test the fix.**
- **Where:** `turns_tests.rs:2392-2402` in the diff, the West to branch line at the end of the new function.
- Its return leaves at the first switch, where master already gives span 2, so `assert_price` passes on master too. Only the hand-made path above it fails there.
- **Needed:**
  - a routed line that returns through both switches, with its price and `run.len` or `seg_len` checked
  - the fix 1 shape, with `slow_s` above 0
  - the fix 2 shape, before and after the station is drawn

The hand-made path is a good test of `reversal` itself (E = 220, E = 60, a stop at the second switch). The converted assertions keep their expected values, and `t7443_a_track_end_is_a_turn_of_its_own` still covers track ends.

## What I checked and found sound

| Area | Result |
|---|---|
| Readers of the span | None left on the old choice. Drawing, timetable and occupancy use `run.shunts` with the stored lengths. Price, waypoints, line length and the line check use `reversal`. |
| Reversing time, headway | No separate copy of the span. They follow the new timetable. |
| Order on a reversed piece | Correct. Legs are added nearest first and none is counted twice. |
| Both ends, one-way track | Same code for both runs. A switch reached against its track's way can't start a shunt, as in the search. |
| Stub ends, long trains | No switch fits: a track end stays its own turn, anything else is too short, as before. |
| Trams | `shunt_track` still applies at every step back. |
| 16-piece limit | Matches the search's limit. |
| Old saves | No save format change. The notes report 0 changed spans on 1,757 lines in 41 saves, so those saves show no harm but don't exercise the fix either. |

- **One stricter case:** a run's own stop between the only switch and the reversal now reads as too short (`shunt.rs:420`), where master accepted it. The search refuses that shape too, so I don't count it as a fault.
- **Simplicity:** working the switch out from the path is still the simplest model. Storing it would mean keeping it right through splits, mends and old saves.

## T-8370

**The two don't contradict each other.**
- T-8370's plan changes `stub_walk` in `stubturn.rs` and parts of `turn_end.rs`. It doesn't touch `shunt.rs`, `cycle.rs` or `build.rs`. The only shared file is `stubturn.rs`, in different functions.
- A train backing out of its own platform reverses at a stop, which `reversal` never treats as a shunt.
- Its new walks past built crossovers end at 450 m, so they add no slowdown charge.
- At a track end past several crossovers, both measure from the first switch with room.

**Land T-8021 first, with these fixes.** It is small, and T-8370's full test run moves routes, so it would otherwise hit the same `assert_price` failures. After T-8370 rebases, rerun `t7443` and `t6124`.

VERDICT: FIX 3
