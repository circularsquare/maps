# T-8028 plan: every train makes its next trip on its own waits

**Agreed (orchestrator, 12-27), with the check's fixes (T-8028-check.md, simplest, PASS WITH FIXES); these win over the text below.** 1. `floor` leaves a train to the end-wait search only where that search looks at it: its next departure is in the same period, on the same stretch of track and on the same local day, as `missed_gaps` has it. Every other late train goes to `floor`, on slots with a sized end wait too. A line timed again without its end wait being searched (the second `gap_and_time` in `retime_with`, or more than one hop away) counts as not looked at. 2. The work count runs on `--saves big` as well as typical, since most lines set by train count are there. 3. Only loops can lose a trip among one-way lines. 4. The new test's comment names docs/track-and-service.md, "The floor". Decided: a train that misses its next trip today may no longer be moved as far; a neighbor's line that runs one more train after a move on a headway line stays as it is. If one of the two tests under "Open calls" fails, stop and report the numbers. After T-7653, T-7266 and T-8024.


Read 12-27 on master (d5069e635) and the diffs of trees t7653 and t7266. Nothing was run. Paths without a folder are in `trainworld/sim/src/track/`.
**T-7653 and T-7266 don't fix this.** T-7653 makes it a little rarer (255 timetables per period, not 16, so fewer trains carry another
train's longer wait). It doesn't touch `floor`. T-7266 moves headway lines' spare time only.

## Rule
**A train whose own waits would make it miss its next trip runs its period's shared timetable, whoever was moved.**
Today only moved trains, and trains whose next departure is moved, get this check. The change takes that condition off.
Track rule rows: 0 added, 0 removed.

## What is true today
Waits come from `passing_waits`. Then `floor` looks for late trains, in two steps:
1. Per direction and period: if the trains on average miss, the whole direction runs the shared timetable.
2. Per train: only when the line itself has a move (`built.moves`), and only for a train that is moved or whose next departure is.

An express moved past one more local makes that local wait longer. The local is not moved, and its line may have no move at all, so step 2
skips it. What follows depends on the line:

| Slower line | After the move | Fault? |
|---|---|---|
| Set by train count, no stored end wait: shares a junction, exact daily, periods mixed in one slot, or too few trains | The late train misses its trip. `hand_over` finds the fleet full and drops the trip. | **Yes** |
| Loop or one-way line, by headway | No stored end wait, so also late. A fresh train starts, and one leaves service at the next departure. | **Yes** |
| Set by headway, out and back | A move owes the search (`nudge::lines_of`, `owe_end_k` adds every line at the same passing stations). `search_headway_end_k` counts the unmoved neighbor and stores one more gap if needed. Every train makes its trip, but the line may run one more train. | No skip |
| Set by train count with a stored end wait | The same search. The line may run slightly less often. | No skip, and no save has such a line |

So the check note (T-8024-check.md) is right about `floor` and about count lines, but not about headway lines: it leaves out the search
after `floor`. Test 2's +602 s neighbor is on a headway line that already stands a gap, so it is not an example of a skipped trip.

**How common.** Rare per move, but the lines are ordinary:
- Lines: slower lines set by train count that wait at passing stations. T-7653's note counted 150 in 8 games. All 150 share a junction, so all are in the first row.
  39 of them already run the shared timetable in at least one direction and period, and are safe there.
- Moves: moving an express, or moving a local that takes its express along, so that the express now passes another local. That local is late
  once its extra wait is over what its turn has to spare, 2 min with a 3 min turn. One more express is often more than that.
- **It also happens with no move at all.** The average can fit while single trains don't. `moved_morning_hour` says so in a comment.
- Headway lines: 1 train in 25,057 late within its period in New York, 0 of 254 in the big save (T-7653.md). Left alone.
- Not known: how many trips a day the count lines lose now, and how many saves have a moved train there. Step 1 counts the trips.

## Which answer, and why
**Chosen: the neighbor's wait gives way.** It falls back to the shared timetable, as a moved train already does. That one always makes the next
trip, since `ref_trips` pairs trains on it.
- **Not the move limit.** Whether a step makes an express meet another local is only known by timing the cluster again for each step.
  That was T-7220, dropped 12-21. It would also refuse moves that work today, and do nothing for trips lost without a move.
- **Not a shorter wait of its own.** A local that leaves before its express has passed gets in its way as much as on the shared timetable, with more code.
- **Not a stored end wait for these lines.** That changes how often they run (T-7653.md section 3), its own task.

## Change
Start after T-7653, T-7266 and T-8024 have landed.
1. **Count first**, with a temporary test on the typical and the big save (`checks/player-saves.json`): over the reference weekday, per count, loop and one-way line,
   trains on their own timetable with under `need` at the end, and departures dropped that the shared timetable would run. Keep the figures for the report. If both are 0 on both
   saves, still build it, and say so.
2. **`timing.rs` `floor`, step 2**: look at every line that has variants, not only lines with moves. Check every train with a timetable of its own.
   One exception: a train that is not moved, and whose next departure is not, is skipped in a slot with a stored or searched end wait
   (`own_end_slot`, or `end_k_of` is some). Those waits are sized on it afterwards, and dropping it first would undo that.
   - Step 1 of `floor` already works out which slots those are. Keep one test for both, not a copy.
   - Don't call `ref_trips` for a line with no moves whose variants are all in such slots.
   - The room taken by moves stays as it is: it is 0 for an unmoved train with an unmoved next departure.
3. Rewrite the doc comment on `floor`, and the sentence in track-and-service.md ("The floor") that begins "On any line, a moved train, or one
   whose next departure is moved": any train, with the exception above. In the same paragraph, "moving one never changes the line's stand, round trip or fleet" is true of the moved train's own
   waits only. Say that a neighbor's longer wait can add a gap.
4. Wiki `slower-trains.md`, "Averages in the figures": one sentence, that on other lines a train too late for its next departure runs the average waits.
5. One changelog item, area scheduling, fix. Draft: "trains that waited too long for a faster train no longer miss their next trip".

## Readers
```
timing.rs:307    fit: floor(net, svc, redo, lats, built)     the only call; owner of the rule
service.rs:1547  ref_trips                                    called by timing.rs:878 and move_train/tests.rs:616
service.rs:601   stand_left                                   read by floor, move_train.rs:139, :147 (move_range), gap_pass_tests.rs:785
timing.rs:863    own_end_slot || end_k_of is some             floor step 1; step 2 now reads it too
```
After `floor`, `following` and `tail_follow` read the locals as they then run, so expresses are timed behind the changed local. No change there.
`Service::partners` leaves out a train with no timetable of its own, so a later move of that express no longer takes this local along.

## Traps
- `floor` must stay before `following`, and `search_headway_end_k` after `tail_follow`.
- Without the exception for sized slots, T-3931 is undone: no late local would be left to size the gap on.
- Don't take out step 1 of `floor`, though step 2 now covers most of it. Anita chose to keep that fallback (DECISIONS 12-06, T-5536).
- A local on the shared timetable can leave 18 to 59 s after its express, not 60 (T-5536.md), or just ahead of one, which is then held behind it.
  **Two tests may see that**: `a_moved_morning_hour_is_timed_too` with counts (every local on its own timetable, no bad pass) and
  `counted_expresses_never_run_through_locals`. If either fails, stop and report the numbers. Don't loosen it. The way out is the narrow form: check an unmoved train only when
  `built.pairs` has it timed with a moved one. That fixes this task's case, changes nothing on a line no move touches, and leaves the trips lost without a move.

## Edit time and derived state
One `ref_trips` (a day of one line's trips) per retimed line with variants in unsized slots, as lines with a move pay now. No scan of the world, no loop over pairs.
Derived state: none new. A load works out the same timetables, since `floor` reads nothing an edit alone knows.

## What the player will see
**Before:** you move an express 1 min later. A local two stations on now waits for it, gets to its last stop too late, and its next trip is
missing from the timetable. On a loop, a train appears at the end and another disappears.
**After:** the trip runs. The local waits the line's average time at the passing stations. An express can come up behind it there and follow it for a while.
Trips that were missing without any move come back too, so some lines run a few more trips a day.
**Moves:** no step is refused that is possible now, with one exception. A train that misses its trip today counts the departure after that as its next, so its arrow
offers up to a whole gap too much. Now it ends where the train still makes its next trip, like every other train's.

## Not asked for
On a headway line, moving one train can make the neighbor's line stand one more gap and run one more train (by reading, not run). Nobody has reported it. Leave it?

## Deletes
The moved-only condition and the has-a-move gate in `floor` step 2. No old path stays.

## Proof
- New test in timing/tests.rs, on `overtake::tests::shinkansen` with passing tracks and both lines by train count, the local sharing a junction with a third line so that it stores
  no end wait (assert that). Over the 24 express phases, as the count tests do, and once more after moving an express with `move_op`: every weekday departure
  the shared timetable would run is run, and each train with its own timetable stands at least `need` at the end. Some train must have been put back on the shared timetable,
  so the test can't pass empty. It must fail with the old condition.
- The same for a two-way loop with a headway only if the fixture is at hand. Otherwise say it is read, not tested.
- `headway_pairs_wait_both_ways_at_every_phase`, `t7192_count_pairs_wait_both_ways_at_every_phase` and T-8024's test 2 pass unchanged: headway lines and sized slots don't move.
- `agent_cargo.py test --full` once: no new failures against master.
- The count of step 1 again: no late trains left on those lines, and the trips that came back.
- `agent_cargo.py wasm`, then `node trainworld/checks/edit-work.mjs <tree> --saves typical` once. The landing's figure diff shows any shift in riders.

## Production files
trainworld/sim/src/track/timing.rs#floor
trainworld/docs/track-and-service.md
trainworld/wiki/slower-trains.md
trainworld/changelog/next.json

## Test files
trainworld/sim/src/track/timing/tests.rs (one new test)

## Size
About 20 lines of code and 60 of test. 50 minutes, Sonnet: one function, and the stop rules are written down.
A separate landing from T-8024: that one changes how shares of full track are split, shares no code with this, and is Opus work. Only its docs, changelog and test file overlap.

VERDICT: simplest
