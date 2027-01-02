# T-8750 plan, with T-8671: a slow train decides on the trip it really makes

Planner: fastfirst, 2027-01-02, on master f98380961. [M] = measured, [R] = read in the code, [E] = estimate. Nothing was run for this plan.
**Waits for T-8748, and for T-8704's landings 1 and 2** (`T-8704-plan.md`). Landing 1 rewrites these functions, landing 2 takes many waits away. Names here are from before both: step 0 reads them again.

## The two faults, one cause
`overtake::train_waits` goes through a slow train's passing stations in order. At each it asks two questions, and leaves out other waits in both:
1. **T-8750: will I reach the next passing station ahead of the express?** It uses `Pass::run_s`, the running time without waits on the way. Proven [M]: in the three-speed test a local leaves B reckoning 2,268 s to F. It takes 3,012 s, as it waits 392 s at C and 352 s at E for another line, and the middle train catches it.
2. **T-8671: may I wait this long?** The limit is its own headway minus the time it needs the platform, counted from when it gets there, late or not. So it takes the next train of its line to be just as late. Cause proven in the code [R]; the case is measured in `T-8652.md`: Korea L18 waits 432, 92 and 166 s in a row, and the next train, which waited less, would come in 230 s before it leaves.

Size [M], before T-8704: later waits explain 83 of the 886 bad passes left. Korea 55 (21 of them between lines that also wait for each other), 2zx44bbq 17, 54wwcscq 7, big 4, typical 0. T-8671: 7 pairs of trains on Korea, typical 0.

## Rule
**At each passing station a slow train goes by the times it and the next train of its own line really make, their other waits included.**
- It lets an express by if, with the waits it makes on the way, the express would catch it before the next passing station.
- It leaves before the next train of its line really comes in.

Why nothing simpler works:
- **Adding the line's average later waits to `run_s`** is one line, but trains differ, and each makes its own waits.
- **Taking the waits already made off the limit** (T-8671's title) is too strict. Korea's L17 waits 1,106 s over a trip and L18 1,387 s. Mostly that is harmless, since the next train waits too. It would send those locals out in front of expresses.

## How
1. **The last departure first.** Then the next train's waits are known. The limit at a station becomes "leave by the time the next train is ready to leave there, minus the clearance", in place of headway minus clearance from this train's own time. With equal waits it is today's number. Where the list has no train within one headway (the end of a part of the day), the next one is taken to be a headway later with the same waits, as now. `Pass::most` (one express headway) stays.
2. **Waits only get added.** Work out the trip as today. Then look for the first station where an express catches the train given all its waits, within the limits. Wait for that express there, work out the stations after it again, and look again. Stop when there is none.
   - It always ends: each round adds one express to the list, and none is ever taken off.
   - The later waits are those at stations this run reaches before the next passing station; `stations` already has each one's time, so `Pass` gets no new field.
3. `conflicts` asks the same question of a merged timetable, so it counts the waits on the way too. **Put the question in one function that both call.** Today it is written twice.
4. Landing 2's test (a wait at most 5 times what it saves) holds for an added wait as for any other.

**`Plan::sweep` stays as it is.** It makes the average figures for two lines at a time. There are no waits for a third line in it, and it already holds a train behind the one ahead. So the figures keep the limit per station: that is the lie.

## Steps
0. **Count first**, on master with T-8748 and T-8704's landings 1 and 2. Copy `artifacts/trainworld/scratch/fastfirst/count.mjs` and run it on the five saves of `T-8748-plan.md`: its line "own later waits explain". Add a count of pairs of trains of one line where the second comes in before the first has left.
   - Both 0 on every save: stop, nothing to build. I'd close both tasks.
   - Only later waits left: build 2 and 3 of "How". Only meeting pairs left: build 1.
   - Both left: all of it.
1. The shared question, then part 2 of "How" with the three-speed assert. Then part 1 with its test.
2. Count again. Judge below.

## How it is judged
Against step 0's build, same saves:
- Bad passes explained by later waits fall on every save that has them. Those left are named: between lines that wait for each other, or past a limit.
- No pair of one line's trains meets.
- All bad passes together: no save has more. Leaving earlier for the next train (part 1) can put a local out in front of an express, so this is the number that shows a bad trade.
- Trips run: each save within 1% (the task's goal). A line that loses over 2% and 2 trips is named with its cause.

## Readers
- `train_waits`: `passing_waits`, `count_end_wait_k` (timing.rs). Landing 1 calls it up to 7 times a slot.
- `conflicts`: `cluster_waits`, twice.
- `Pass`: built in `stations_of` only.
- The waits themselves: `note_waits`, and the variants the map, riders, the chart and the station times read through `Trip::var`. Nothing there changes.

## Edit time
A train that no express catches on the way costs one more look, no new round [R]. One that is caught costs a round over its later stations. Count with `edit-work.mjs --saves typical`, then `big`. Over 3% more on either: stop and report.

## Derived state
None new. Waits are worked out at every load and not saved. The wait at the ends is stored and searched on edits, as now, so an old save can run with one sized for the waits of before until an edit there.

## What the player will see
Where three speeds share track, the slowest train lets the middle one by too. Two trains of one line no longer end up in the same station after long waits. Some locals take longer. No string, no setting.

## Deletes
The second copy of the question in `conflicts`. The sentence in `track-and-service.md` that a train's time to the next passing station leaves out its own later waits, which T-8665 added.

## Tests
- `every_local_waits_for_its_express` (`timing/tests.rs`), its 15 / 15 / 10 world: put back the assert in `T-8665.md`, "Start of the task on later waits". It must show no bad pass for local/middle and local/express. Before T-8704: 22 bad, 15 good for local/middle.
- On made-up times, in the test T-8699's plan extends (`a_slower_train_stays_behind_up_to_the_next_passing_station`; **not on master yet**, if the landings bring none, in `overtake/tests.rs`): two trains of one line where the first waits at three stations and the second at none. The first leaves the third before the second comes in. With equal waits both get the waits they get today.
- No other expected result should change. One that does: report it, with old and new.
- **If the three-speed case still fails after 2 tries**, stop and report the trains' times at each station, as the table in `T-8665.md` has them.
- Track rule rows: 0 added, 0 removed. Goals: none less true.

## Commands
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`; `agent_cargo.py test --full`; `node trainworld/checks/held-saves.mjs --landing`, master's result first; `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big`; `count.mjs` before and after.

## Production files
trainworld/sim/src/track/overtake.rs#train_waits#conflicts
trainworld/sim/src/track/overtake/tests.rs
trainworld/sim/src/track/timing/tests.rs
trainworld/docs/track-and-service.md
trainworld/wiki/slower-trains.md
trainworld/changelog/next.json

## Estimate
About 90 minutes [E], of which 20 for step 0. About 60 lines. Opus, as for T-8704: a wrong wait is quiet.
Both tasks are P3. If step 0 finds only a handful left, closing them is as good an answer.

VERDICT: simplest for both together. Simpler if step 0 finds only one of them left: that half alone.
