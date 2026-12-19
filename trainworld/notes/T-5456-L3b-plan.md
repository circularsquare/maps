# T-5456 L3b plan: the two laps of an end loop are spaced evenly on the stem

**Call made mid-build, 12-19 03:23 (orchestrator, to t6545):** Orchestrator 0: the watch saw 3 runs of your t6545_ tests without a pass. Stop rerunning. Read the code path the failing test drives and write in notes/T-6545.md which is wrong, the test's setup, your change, or the plan's assumption (it is 5 days old), with the line that proves it. Fix that one thing and run once more. If it still fails, report Fate: left with that reasoning instead of trying again.

**Call made mid-build, 12-19 03:47 (orchestrator, to t6545):** Orchestrator 0: review PASS (artifacts/trainworld/claude-reviews/t6545-code.md). Fix the failing test's expected value to first_two(2.0, 9.0, 10.0).0 as the review says (old -> new in your report). My call on its question: keep the one even-spacing rule for every train count, 1 or 2 a day included; no special case. Then run agent_cargo.py test --full --demand and gates, add the changelog item, and report Fate: done.

**Call made mid-build, 12-19 04:07 (orchestrator, answering t6545's question 1):** Orchestrator 0: (A). The new wait is exactly what T-6545 sets out to do (evenly spaced directions, so the stem wait is half the headway plus the ride). Write the expected as that rule (2.0 ride + half of the 5.0 headway), not a bare number, keep every other assert, and list it old -> new in your report. Question: "Old test demand::kernel::tests::a_lollipop_line_changes_onto_itself_at_its_junction failed at line 1766 on T1->T0 stem wait of a 5-min-headway balloon: expected first_two(2.0, 0.0, 5.0).0 (3.6667 min, old independent-runs wait), got 3.25 min (2.0 ride + 1.25 half-headway evenly-spaced wait under T-6545). All 1123 track tests and 1405 other demand tests passed. Options: (A) update line 1766 expected value from first_two(2.0, 0.0, 5.0).0 to 1.25 + 2.0 (keep all other asserts in the test), or (B) remove line 1766 assert. I would pick (A) because the test checks balloon junction transfers and the "

**Call made mid-build, 12-19 04:14 (orchestrator, answering t6545's question 2):** Orchestrator 0: yes, same rule as line 1766: write it as 22.0 + half of the 5.0 headway's even wait, as you propose, list old -> new. Any further assert in that test that moves only by the even-spacing rule: update it the same way without asking, and list each one. Question: "Same test a_lollipop_line_changes_onto_itself_at_its_junction has a second T1->T0 stem assert at line 1800-1801 with 20 min left-behind: old let two_in = first_two(22.0, 0.0, 5.0).0 (23.6667), got 23.2867 (vs 22.0 + (5.0 / 2.0) / 2.0 = 23.25, diff 0.0367 < 0.05 tolerance). Update line 1800 from first_two(22.0, 0.0, 5.0).0 to 22.0 + (5.0 / 2.0) / 2.0?"

Read only, 2026-12-14, against master 694901340; nothing run. Sim paths are under `trainworld/sim/src/track/` unless they start with `sim/`. After notes/T-5456-L3-plan.md.

## The fault
On a loop set to both ways the two laps leave the first stop at the same moment (`service/lattice.rs` `lattice`, offset 0 for every loop). On a circle they part at once, so nobody sees it. On an end loop both go up the same stem one behind the
other, so a train every 5 minutes is really two every 10. It was so on 0.4 too. Riders' waits also treat one line's two laps as not spaced against each other.

## Simplest model and invariant
> **At the first place both laps of a loop run the same way on the same track, lap 1 comes half a headway after lap 0. With no such place, they leave together as now.**

- Worked out once, when the line's service is built, as the time from each lap's departure to that place. Kept on `LineSvc` beside the lap's running times. The offset is then (lap 0's time + half a headway - lap 1's time), within one headway.
- An end loop's place is its first stop, so lap 1 leaves half a headway later. A line with a loop at each end has it in the middle. A circle has none, so every circle keeps its departures to the bit.
- It is about track, so no test for a kind of loop is needed.

**Nothing simpler works.** Half a headway for every two-way loop would move every circle's trains for nothing, and would miss the middle of a line with a loop at each end.

**One limit:** with loops at both ends, the middle is even in one direction. It is even in both only if each loop takes the same time both ways around.

## What the player will see
On an end loop set to both ways, trains come evenly along the stem: every 5 minutes, not two together every 10. The departures board shows it, and riders there wait about half as long. Circles don't change.
No new strings. Changelog: "trains on a line with a loop at its end are spaced evenly where both directions share track".

## Changes
1. **`service/build.rs`, `service.rs` `LineSvc`**: for a loop with two live runs, the first piece of track both run the same way, and the two times to it. None otherwise.
2. **`service/lattice.rs` `lattice`**: `off_at` uses it for loops; the same for a line on an exact daily count (`daily`), whose offset is 0 now, and for weekends, which go through `off_at` already.
3. **`span/gaps.rs` `shared_hops`, `groups`**: a hop run by two laps of one line counts as shared when working out waits. `shared_hops` says which it is, another line or the line's own other lap, because `gap_pass.rs` moves whole lines apart and must
   keep seeing only different lines.
4. **`sim/src/demand/kernel/search.rs` `even_classes`**: the same rule: members that differ by line or by run. It must stay the same as `groups`, as its comment says. `build_graph` lays route nodes out by line, then way, so the way comes from the node's place; no new column is sent.

## Readers, from a search
| Reader | Effect |
|---|---|
| `Lattice::off`: boarding.rs:748, 1566; daily.rs:240; gap_pass.rs:536, 580, 681, 929; move_train.rs:100-374; span.rs:277, 298 | take the number as it is, as for an open line's return |
| `shared_hops`: gap_pass.rs:434, 587, 970, 978; gap_pass/auto.rs:375; span/gaps.rs:204 | gap_pass keeps "other line" only |
| `groups`: wasm/service.rs:70; bin/demand_mem.rs:436 | one more kind of group |
| `even_classes`: demand/kernel/search.rs:468 | edited |
| `span.rs` `line_span` (riders who won't wait long) | unchanged: it counts each lap alone, so it loses some riders on lines with long headways. The same is true of any two lines sharing track now |
| Boarding account | unchanged: a rider left behind waits for the same lap, as with two lines |

Owners: `service/lattice.rs` for the offset, `span/gaps.rs` for what is spaced.

## Deletes
The comments in `gaps.rs` and `search.rs` saying one line's two runs aren't spaced against each other. No code goes.

## Not asked for
Nothing.

## Edit time and derived state
One walk along two laps when a two-way loop line is built. `shared_hops` does the same loop. The two times are derived with the service, which is rebuilt when the route changes; nothing is stored or saved.

## Tests
1. `scenes::teardrop_tail`, both ways: at each stem stop, going out, departures of the two laps are half a headway apart at every period. The same with an exact daily count, and on weekends.
2. `double_ring`, both ways: departures identical to master.
3. `barbell`, both ways: half a headway apart at the first stop in the middle.
4. Riders' wait at a stem stop is that of one line at half the headway; at a stop on the loop it is the lap's own.
5. `gap_pass` gives the same moves as master on a network with a two-way circle.

## Done command
`python trainworld/tools/agent_cargo.py test --full --demand`, `agent_cargo.py wasm`, one look at a stem station's departures board in the game. The NYC diff should be identical (no loops there).

## Production files
```
trainworld/sim/src/track/service.rs#LineSvc,trainworld/sim/src/track/service/build.rs#build_line,trainworld/sim/src/track/service/lattice.rs#lattice,trainworld/sim/src/track/span/gaps.rs#shared_hops#groups,trainworld/sim/src/track/gap_pass.rs#*,trainworld/sim/src/track/gap_pass/auto.rs#*,trainworld/sim/src/demand/kernel/search.rs#even_classes
```
Docs: `docs/track-rules.md` (one row), `docs/track-and-service.md` on loops and on spacing, `docs/demand-kernel.md` if it names the classes, the wiki's scheduling page, `changelog/next.json` by its tool.

## In flight
After L3. T-6537 edits `service/build.rs` and `gap_pass.rs`, and lands before L3. Nothing else running touches these files (checked against the trees of T-6201, T-6462, T-6501, T-6515 and T-6533, 12-14).

## Estimate and builder
**About 70 minutes, Gemini Neon:** offset 25, waits 20, tests and docs 25.

**Least sure of:** real cities with two-way end loops (London, Fukuoka, Osaka) will gain riders on their stems from L3 and L3b together. How much is unknown, so look at one London figure diff at landing.

VERDICT: simplest
