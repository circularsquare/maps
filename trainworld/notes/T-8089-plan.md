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

## Settled after the count of who leaves first (track lead, 12-28 night; by reading)
This replaces "accepted, with no guard". I expected such a train to be a minute or two ahead; it is up to 20 minutes, over 3 minutes in 60 cases on three lines of the big save. That isn't acceptable: times and
trips would say one thing and the map another.

**The rule now: where a line has a late train, every train of that direction and slot gives up the gap behind the express, never the pass.** The rest of "Rule" below holds.

Why it happened: all trains of a run and slot have the same time to spare. One that waits just under it kept the full gaps and stood 20 minutes more than the next, which waited just over it and got the short
gap. The fault is two rules inside one line. With one rule, a train that reaches a station later leaves it later (`train_waits`), as before this task: 27 cases then, 5 s at most. So the order needs no check of
its own. It also makes trips shorter for the trains that stood longest.

**The change**: in `passing_waits`, `late` becomes one yes or no for the run and slot. If yes, the waits of all its trains come from `close`, and `close` goes to `cluster_waits` and `note_waits`. These take one list
of stations again, as on master, not one for each train. The test for "late", the 1 s and the slots left out stay as built.

**Count it like the last table, both saves, rule off -> on**, with the train ahead looked for across slot edges too, and lines 89, 24 and 230 named. Go on to landing if all of these hold:
- no train leaves a station more than 60 s before the one ahead on its own line;
- lost trips at most 260 on big and 0 on typical; trains an express would run through at most 67 on big, 0 on typical;
- under 255 timetables in every run and slot, trains per line unchanged, no `edit-work.mjs` step over 2% more.
Trains leaving under 60 s behind an express will go up. That is accepted; give the figure.

If it doesn't hold:
- **Only at slot edges** (one slot has the short gap, the next the full one): decide it for the direction's whole day, over the slots the rule may touch, and count again.
- **Anything else**: the orchestrator's (a). A late train that would leave a station before the train ahead on its own line keeps its full waits, going through the trains in order, each against the waits the
  one ahead really has. Count again; it lands if the same limits hold. If not, send me both tables.

**Moves**: a train the player moves can now make the whole direction take the short gap for that slot. Accepted (Anita: "it is fine for moves to be a bit buggy and clunky"). But if a test that says an unmoved train
keeps its waits fails, stop and send me the test.
Turned down: (b), letting the train ahead have the short gap when the next would pass it, since that runs on from train to train and ends up here; and (c), accepting it.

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
