# T-8089 plan: a local keeps its next trip when an express passes close

Track lead. Rewritten 12-28 evening after step 1's count (table in `notes/T-8089.md`); the version before it put late trains on the average waits. Read in tree t8089, nothing run.
Paths without a folder are in `trainworld/sim/src/track/`.
"Late": a train whose own waits leave it short of its next departure (`floor`'s test, `LineSvc::stand_left`). It misses that trip.

## Rule
**A late train gives up the gap behind the express, never the pass: it still waits until the express has gone by, then leaves at once.** If it is late even so, it misses
the trip, as today.

- One rule for every late train, whether the average waits would have the express close behind it or running through it. No second kind to tell apart.
- An express is never drawn running through a local by this: the train's waits are still worked out against each express, only with a lead of 0.
- Only where nothing else mends it: slots with no stored end wait that no end-wait search sizes, the test `floor`'s first step skips by (`own_end_slot`, `end_k_of`): write it once.
- Track rule rows: 0 added, 0 removed. Goals: none less true.
- Her words, 12-19, on how far a local may be moved: "line frequency probably matters more".

## Why this one
Step 1 counted both on a reference weekday:

| Trips lost | Typical | Big |
|---|---|---|
| Today | 25 | 529 |
| Average waits where no express runs through | 16 | 290 |
| **Own waits with a lead of 0** | **0** | **164** |

I had turned this down for the limit on timetables per run and slot (`MAX_VARS`, 255). No run or slot on either save reached it, so the reason is gone. Past the limit `cluster` merges timetables as it does
today, and a merged train may be late again: no worse than now.

Turned down: the average waits (above: more code and half the trips), holding the express (its own waits and next trip would need checking too), and a longer stand at the end on lines sharing a merge
("this seems a bit too complicated for now", her, 12-19).

## The change
1. **In `passing_waits`**, before the timetables are put together: in a slot of the kind above, each train whose own waits would make it late has them worked out again by `overtake::train_waits`
   with every lead 0. Late: its waits add up to more than the average ones (`run.stop_holds[lev][stop] - base_holds[stop]`) by more than the stand it can lose: `slot_stand` less `floor`'s `need`, less
   `early_s` where the line has one. Nothing else tells such a train apart: it goes through the clustering with the rest.
2. `count_end_wait_k` keeps full gaps: it sizes a longer stand so that they fit. So the choice is `passing_waits`' to make, passed to `cluster_waits` or done before it.
3. `floor` doesn't change. Its first step now drops fewer slots, since the waits are shorter on average. T-8028's step stays for trains timed with a moved one that are still late.
4. `overtake.rs` goes back to master: `conflicts` needs no second way of counting.

## Traps
- **`note_waits` finds the express a train waited for by `at + lead`.** For a train with a lead of 0 it must look for `at`, or a move no longer takes that local along and T-8028 no longer sees it.
- **`conflicts` in the clustering** counts a short gap as a conflict. A train's own ones are left out (`own`), and with a lead of 0 a train has them at its passing stations. Check that they are worked out from the
  waits it really runs.
- **Two passes.** An edit that owes an end-wait search runs `fit` with nothing stored, then again with what it found. The second starts from the waits afresh, so a slot that gets its end wait there has its
  full gaps back. Check by reading.
- **A trial (`Built::trial`) runs the same rule**, so a trial and the edit after it agree.

## Tests
- **`a_moved_morning_hour_is_timed_too`, count case only: changed expectation, approved for this task.** Before: no bad pass at all. After: none that runs through a local; a local leaving a passing
  station less than the gap behind the express is allowed. The headway case stays as it is.
- **`counted_expresses_never_run_through_locals` and `t7192_count_pairs_wait_both_ways_at_every_phase`'s loop stay as they are.** If either fails, stop and report the case and its numbers.
- **New case** inside `t7192_...` (gates.mjs refuses a new track test no rule row names): `shinkansen_joined(true)`, 10/10 trains, no move, at the phase where T-8028 saw 14 trips missed. Fewer are missed, no
  express runs through a local, and no local leaves before the express it waits for. It must fail with the lead left as it is. Its comment names docs/track-and-service.md, "The floor".
- **`a_moved_express_costs_its_local_no_trip`** asserts that some unmoved local went back to the average waits because of the move (`put_back > 0`). Fewer locals are late now. Then pick phases where some still are.
  If there are none, say so in the report: T-8028's part would be unneeded on count lines, and the track lead decides. Leave it in.

## Settled after the build (track lead, 12-28 night; by reading)
A late local that leaves a station before the train ahead on its own line (big save 27 -> 78 of 6,380, typical 0) is accepted, with no guard. The map
never draws it past: `trainGuard.ts` holds a train behind the one ahead on its track, whatever the timetables say, on every line that shares track with another, and the lines this
rule touches all do. It is drawn a little late and catches up, and its trip still runs. In the timetable two trains of one line swap places. A rule against it would have to work
the trains out in order, each against the one before, for about 1 in 100.
**Count before landing:** the longest time such a train leaves ahead of the other. Both wait for the same express, so it should be about one gap, a minute or two. Over 3 minutes: send that case to the
track lead first.

## Report
- Both saves before and after: late trains, trips lost, trains per line (must not change), how many locals leave under 60 s behind an express, and the most timetables a run and slot has.
- **Stop and report** if the big save still loses over 260 trips, if any run and slot reaches 255 timetables, or if a train per line changes.
- `agent_cargo.py wasm`, then `edit-work.mjs` typical, then big. If any step grows by over 2%, stop and say which. Riders choose on the averages, so the trip figures should hardly move; the landing's figure run says.

## What the player will see
On lines set by number of trains that share a merge, far fewer trains vanish at the end of a line, and more of the promised departures run. A local that is short of time leaves right behind the express that passed it.
No in-game text. One raw changelog item (`tools/changelog.py add`, with `--area` and `--fix`): "fixed trains on some lines set by number of trains missing their next trip after waiting for a faster train".
Docs: "The floor" in `docs/track-and-service.md`, or wherever it describes the waits. Wiki: `slower-trains.md`, "Averages in the figures", one sentence beside T-8028's: "On such a line, a slow train that would be too late
for its next departure leaves right behind the fast train."

## Deletes
Step 1's count (`timing/count8089.rs`) and its changes in `overtake.rs`.

## Production files
- `trainworld/sim/src/track/timing.rs#passing_waits#cluster_waits#count_end_wait_k#note_waits#own_end_slot#floor`
- `trainworld/sim/src/track/timing/tests.rs`
- `trainworld/docs/track-and-service.md`
- `trainworld/wiki/slower-trains.md`

Tests: `agent_cargo.py test timing`, `test overtake`, then `test --full` once. About 60 minutes more. Opus: it changes what trains do, and a wrong call here is quiet.

VERDICT: simplest
