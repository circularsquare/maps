# T-8089 plan: a local keeps its next trip when an express passes close

Track lead, 12-28. Read in tree t8028 (340b31990), nothing run. Start on a master with T-8028. Paths without a folder are in `trainworld/sim/src/track/`.
"Late": a train whose own waits leave it short of its next departure (`floor`'s test, `LineSvc::stand_left`). It misses that trip.

**Where to build it:** step 1 decides whether anything is built, and it needs the big player save. That save is not in the repo, so a cloud builder can't run it.
Use a local builder, or run step 1 here and give the cloud the rest.

## Rule
**A late train that no move touches runs its period's average waits, if on those no faster train runs through it on the line. Otherwise it keeps its own waits
and misses the trip, as today.** The gap behind the express gives way, down to nothing. The express passing at the station does not.

- Only where nothing else mends it: slots with no stored end wait that no end-wait search sizes. These are lines set by train count that share a merge, are on a
  daily timetable, mix periods, or have too few trains. That is the same test `floor`'s first step skips by (`own_end_slot`, `end_k_of`): write it once.
- T-8028's part stays as it is: a train timed with a moved one goes to the average waits whatever passes it, since a move may cost no trip.
- Track rule rows: 0 added, 0 removed. Goals: none less true.
- Her words, 12-19, on how far a local may be moved: "line frequency probably matters more".

## Simplest way
`overtake::conflicts` already knows both kinds, but counts them as one. At a station, for the first faster train that leaves less than its lead before the slower one, or after it:
- **passed at the station, short gap**: it left before the slower one (`p.at <= dep`);
- **run through**: it leaves after the slower one and reaches the next passing point first (`p.at > dep && p.at + p.run_f < dep + p.run_s`).
The second is `conflicts` with lead and spacing at 0. So `conflicts` takes whether to count the gap, and no second function is written.

Turned down:
- Shortening the train's own waits by what it lacks: new timetables for single trains, against a fixed number of them a run (`MAX_VARS`). Step 1 counts what it would add.
- Holding the express: its own waits and next trip would need checking too.
- A longer stand at the end on lines sharing a merge: "this seems a bit too complicated for now" (her, 12-19).

## Step 1, before any fix: what are the late trains? (stop here and report)
A temporary count, as T-8028 made (notes/T-8028.md, "Late trains on the two player saves"), on both player saves, one reference weekday after a load. Of the late trains in the slots above, and of the trips lost:

| | Typical | Big |
|---|---|---|
| Late trains, trips lost (T-8028: 56 and 25; 1,078 and 529) | | |
| On the average waits: only short gaps | | |
| On the average waits: run through at one station or more | | |
| Of those run through: would make the trip on their own waits with every lead cut to 0 | | |

Count the last row as: seconds late <= the sum over its waited stations of the lead it kept (`p.lead` of the pass it left behind).
- **Go on** if short gaps only make up a third or more of the lost trips on the big save.
- **Stop and send the table to the track lead** if not, or if the last row is more than twice the short-gaps row.
- Trips lost and late trains differ (a missed trip can be taken by another train). If the count can't tie a lost trip to a late train, use late trains for the share and say so.

## Step 2, the rule
1. **`passing_waits`**, after `cluster_waits`: for a slot of the kind above, each train whose own waits add up to more than the average ones is tried on the average ones. Per station they are
   `run.stop_holds[lev][stop] - base_holds[stop]`, since `stations_of` took the average waits (`cap.delay`) out of `base_holds`. Where no faster train runs through it, note the train
   (`Train { line, run, lev, place }`) in a new set on `Built`. Skip `NO_PLACE`, and note nothing in a trial (`Built::trial`), for T-8028's reason: it would split a pair a move takes along.
2. **`floor`**, second step: a late unmoved train is dropped to the average waits if it is beside a moved one or in that set. The gate before it (`own_moves || beside.is_some()`) also lets in
   lines with a train in the set. The `raises` test doesn't apply to them.
3. A slot whose pair is left averaged (`stations_of` gives None) has nothing noted: nothing to do there.

`following` and `tail_follow` run after `floor` and read the trains as they then run, so an express is timed behind the changed local without more code.

## Traps
- **Two passes.** An edit that owes an end-wait search runs `fit` with nothing stored, then again with what it found. In the first pass a count slot can be dropped here and get its end wait in the
  second, which starts from the waits afresh. `search_end_k` for count slots runs before `floor` and doesn't read what it does. Check by reading that nothing dropped in the first pass is kept.
- **Don't touch slots `own_end_slot` or a stored end wait covers.** T-8028 found that dropping a train there hides it from the search.
- **`ref_trips` runs for more lines.** That is why only trains whose own waits exceed the average are noted. The work count below shows it.

## Tests
- **`a_moved_morning_hour_is_timed_too`, count case only: changed expectation, approved for this task.** Before: no bad pass at all. After: none that runs "through" a local; a local leaving
  a passing station less than 60 s behind the express is allowed. The headway case stays as it is.
- **`counted_expresses_never_run_through_locals` and `t7192_count_pairs_wait_both_ways_at_every_phase`'s loop stay as they are.** If either fails, stop and report the case and its numbers.
- **New case** inside `t7192_...` (gates.mjs refuses a new track test no rule row names): `shinkansen_joined(true)`, 10/10 trains, no move. At a phase where every late local is only passed close, no
  trip is missed (T-8028 saw 14 at one phase) and no express runs through a local. At a phase where one would be run through, it keeps its own waits. It must fail with the set left empty.
- **`a_moved_express_costs_its_local_no_trip`** asserts that some unmoved local went back to the average waits because of the move (`put_back > 0`). Those locals may now be there before the move. Then pick
  phases where they aren't. If there are none, say so: T-8028's part would be unneeded on count lines, and the track lead decides.

## Report
- Step 1's table, and both saves again after: late trains, trips lost, trains per line (must not change), and how many locals leave under 60 s behind an express.
- `edit-work.mjs` typical, then big. Riders choose on the averages, so the trip figures should hardly move; the landing's figure run says.

## What the player will see
On lines set by number of trains that share a merge, fewer trains vanish at the end of a line, and more of the promised departures run. Some locals leave right behind the express that passed them.
No in-game text. One raw changelog item: "fixed trains on some lines set by number of trains missing their next trip after waiting for a faster train".
Docs: "The floor" in `docs/track-and-service.md`. Wiki: `slower-trains.md`, "Averages in the figures", one sentence beside T-8028's: "A slow train on such a line that its own waits would make too late for its
next departure also runs the average waits, and may leave right behind the fast train, unless a fast train would then catch it on the way."

## Deletes
None. Take out step 1's count before the report.

## Production files
- `trainworld/sim/src/track/overtake.rs#conflicts`
- `trainworld/sim/src/track/timing.rs#Built#passing_waits#cluster_waits#floor#own_end_slot`
- `trainworld/sim/src/track/timing/tests.rs`
- `trainworld/docs/track-and-service.md`
- `trainworld/wiki/slower-trains.md`

Tests: `agent_cargo.py test timing`, `test overtake`, then `test --full` once. About 90 minutes, a third of it step 1. Opus: it changes what trains do, and a wrong call here is quiet.

VERDICT: simplest
