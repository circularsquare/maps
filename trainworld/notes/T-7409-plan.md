# T-7409 plan: the timetable names each train's next trip (for 0.5.1)

**After the plan check, 12-21 (notes/T-7409-check.md, pass with fixes):** the new trainFollow.test.ts needs a comment at its top pointing at docs/track-and-service.md "Trains on a running line", or the gates refuse it. The two points left out (riders drawn emptying at a loop's first station, trains matched by time alone in the sim) are T-7413 and T-7412: not in this build.

One landing, one Opus run. Paths are from `trainworld/`. No goal in GOALS.md becomes less true, and nothing differs from what was asked.

## Context

A 0.5 beta player reports that on a Yamanote loop, trains of both directions turn back at the first station. Run one way, they vanish there. The sim pairs trips correctly: a lap is followed by a lap the same way. But it sends the app only the next trip's time, so the app guesses the direction. Three of the four app readers guess "the other one" first.

## Simplest model and invariant

**Invariant: a trip's row names the trip its train runs next, and no app code works out that trip's direction.**

- `hand_over` always sets a paired trip's `end` to the next trip's departure, so the row's fourth number, that same time, repeats the third.
- The fourth number becomes **the next trip's profile** (line, direction, slot, variant), or NaN when the train leaves service. The next trip leaves at this trip's `end`. The row stays four numbers.
- Profile and departure already name every trip, so the lookup is exact. One app function, `nextTrip`, does it for the drawn hour.

Why nothing simpler works:
- A loop test in each reader keeps several copies of the rule.
- Sending only the direction leaves each reader searching by line, direction and time.
- Sending a row number fails in `assignBays`, where the next trip can be in the following hour.

Track rules: **0 rows added, 0 removed.** "Trains on a running line" in `docs/track-and-service.md` covers this.

## What the code says about the report

- **Selected or followed train:** this matches both halves of the report.
  - Two-way, the selection jumps to the opposite train leaving at the same second.
  - One-way, no opposite trip exists, so the selection and camera lose the train. The train itself runs on.
- **Unselected, two-way: yes, it can look like turning back.**
  - It needs a train still late at the end of its lap, on a line the guard holds: one that shares track, crosses another on the flat, or has single track.
  - `nextOf` gives the lateness to the opposite departure. The late train vanishes at the first station as the opposite one appears.
  - Its own next lap has already left on time, so the train is drawn twice for a few seconds.
  - A train dropped for being too late can take opposite trains away with it.
- **Unselected, one-way: no.** `nextOf` falls back to the train's own direction. Trains with no next departure do leave service there, for example when the next period runs fewer trains. That is correct.
- **Unknown:** which of these the player saw. The plan fixes both.
- **Riders, points and money are right.** They come from the sim's account, which uses `LineSvc::after`. Only the drawn filling of a standing train (`trainStands`) is wrong. Two-way it shows the opposite direction's boarding, and one-way it shows an empty train.

## Changes

- **`sim/src/track/service.rs`**
  - `Trip` gets one field beside `next`: the next trip's run, slot and variant, meaningful only when `next` is set.
  - `hand_over` is its only writer, where it sets `next`. `run_deps_with` starts it empty.
- **`sim/src/track/wasm/service.rs`**
  - `trips` and `trips_whole` share one new row function, `trip_row`.
  - `profile_index` also serves the next trip.
  - `line_trips` keeps its row, with a time in it. Its comment stops saying that number is as `trips` gives it.
- **`app/src/map/profiles.ts`**: new `nextTrip` gives the row of a trip's next trip, or -1. Its index by profile and departure is made once per trip buffer, kept the way `tripsByLine` keeps its own.
- **`app/src/map/trainFollow.ts` `followTrain`**: uses `nextTrip`. With no next trip in the buffer, the selection stays where it is, as now.
- **`app/src/map/trainGuard.ts`**: `nextOf` uses `nextTrip`. `update` takes the time from `ends`. `remap` stops filling `nextIndex`.
- **`app/src/game/boarding.ts` `trainStands`**: also takes `ends`. Direction comes from the next profile, time from `ends`, row from `nextTrip`. A next trip in a later hour must still find its platform event, as now.
- **`app/src/map/rendererTrains.ts` `sync`**: passes `ends` to `trainStands`.
- **`app/src/map/terminalBays.ts` `assignBays`**: `nextOf` reads the existing `byKey` map by next profile and `end`. Trap: `add` adds the hour's start to the fourth number, and a profile must not get that.
- **Comments on `nexts`** in `protocolState.ts`, `clockDemand.ts` and `GuardFrame`: it is now a profile, not a time.
- **`docs/track-and-service.md`**: the sentence on the fourth number.

## Readers (from a search)

Owner of the pairing: `Service::hand_over` (service.rs:1243). Owner of the app lookup: `nextTrip`.

| Reader | Today | After |
|---|---|---|
| trainFollow.ts:32 | other direction only | `nextTrip` |
| trainGuard.ts:1102 `nextOf` (called at :1002, :1116) | other direction, then own | `nextTrip` |
| trainGuard.ts:1002 | `nexts` as a time | `ends` |
| boarding.ts:312-325 | other direction only | next profile, `ends`, `nextTrip` |
| terminalBays.ts:402 (called at :414, :439) | right, through a loop flag | next profile and `end` |
| terminalBays.ts:292, :421; clockBays.ts:197 (`adjacentRun`) | asks which line end comes before a run | unchanged |
| trainGuard.ts:738, :743, :996; clockDemand.ts:260-307; clockClient.ts:393, :1322; main.ts:464-465; renderer.ts:278, :288; rendererParts.ts:21; rendererTrains.ts:335-339, :387; rendererDraw.ts:1157 | pass it on, or test that it is there | unchanged, comments aside |
| lineTrips.ts:22 (`line_trips`, a time) | nothing reads its `next` | unchanged |
| boarding.rs:1594; boarding/hour.rs:218; capacity.rs:572, :709; timing.rs:893 | `LineSvc::after`, right | unchanged |
| service.rs:573, :1336; move_train.rs:139 | need only the time | unchanged |
| timing.rs:658, :756, :992 | other direction, loops excluded | unchanged |
| **move_train.rs:146; gap_pass.rs:751-765** | match by time alone | follow-up below |

Rust tests t1071_tests.rs:45 and blueprint_tests.rs:313 read only the first three numbers. trip_memo.rs:158 and edit_fuzz.rs:515 compare whole rows, so they cover the new number.

## Deletes

- the direction guess in `followTrain`, `TrainGuard.nextOf` and `trainStands`
- `TrainGuard.nextIndex` and its filling in `remap`
- the string map `tripAt` in `trainStands`
- the map `byRun` in `assignBays`
- the next departure time as the fourth number
- the second copy of the row code in `trips_whole`

Trips are not saved, so no old save needs converting. No old path is kept.

## What the player will see

A train you select or follow on a loop goes on past the first station the same way round, lap after lap, on two-way and one-way loops. Late trains on a two-way loop no longer vanish at the first station while one going the other way appears. A train standing at a loop's first station fills with its own riders. Lines with ends run as before. Balloon loops still turn at their first stop, and a selected train there is now kept too.

There is no new text in the game. One changelog item, `--area track --fix`: "fixed trains on loop lines seeming to turn back or disappear at the first station".

## Not asked for

- Riders stay on a loop train through the first station, but the train is drawn emptying and filling again there. Should it keep them on screen? I'd make it a separate small task.

## Follow-up to file (not in this landing)

**Tell apart two trains that leave at the same second, in the sim.** Two places match a train's next trip by time alone, so they can pick the wrong train when both directions leave together:
- `move_range`, which limits how early a train can be moved
- the automatic pass that spaces trains apart

It can use the field this task adds. It is separate because it can shift automatic departures, so it needs the full suite and the New York figure comparison. I found it by reading and haven't seen it in play.

## Edit time and derived state

- **Edit time ok.** There is no whole-world scan, skipped cache or whole-save work per edit or preview. One index per trip buffer replaces two maps, and `assignBays` makes one map fewer.
- **Derived state: none to keep in sync.** The index belongs to its trip buffer and goes with it.

## Production files

- `trainworld/sim/src/track/service.rs#Trip#run_deps_with#hand_over`
- `trainworld/sim/src/track/service/handover_tests.rs#trip#t7409_each_trip_names_its_next` (second is new)
- `trainworld/sim/src/track/wasm/service.rs#trips#trips_whole#line_trips#profile_index#trip_row` (last is new)
- `trainworld/app/src/map/profiles.ts#nextTrip` (new function)
- `trainworld/app/src/map/trainFollow.ts#followTrain`
- `trainworld/app/src/map/trainFollow.test.ts#*` (new file)
- `trainworld/app/src/map/trainGuard.ts#GuardFrame#TrainGuard#remap#update#nextOf`
- `trainworld/app/src/map/terminalBays.ts#Trip#assignBays`
- `trainworld/app/src/map/rendererTrains.ts#sync`
- `trainworld/app/src/map/curvedTerminus.test.ts#*`
- `trainworld/app/src/game/boarding.ts#trainStands`
- `trainworld/app/src/workers/clockDemand.ts#TripSlice`
- `trainworld/app/src/workers/clockBays.test.ts#*`
- `trainworld/app/src/workers/protocolState.ts#FromClock`
- `trainworld/docs/track-and-service.md`

## Tests

1. **Rust, new, in `service/handover_tests.rs`.** That folder is exempt from rule keys; the comment cites "Trains on a running line". Use `ring_fixture`, `balloon_fixture` and `headway_line` from `track/tests.rs`, read through `TrackApi::of_world`. It must show:
   - on the two-way ring, both directions leave the first station at the same second (assert this first, or the test proves nothing)
   - every row with a next trip names exactly one trip, leaving at that row's `end`, in this hour or the next
   - following that name for three laps stays on the same direction, both ways, and again after `set_line_one_way`
   - a balloon's trips name their own direction, and a line with ends names the other
2. **TypeScript, new, `trainFollow.test.ts`**, with small hand-written rows in the style of `clockBays.test.ts`. It must show:
   - `followTrain` keeps its direction for three laps on a ring where both directions leave together, and on a one-way ring
   - it changes direction at each end of a line with ends, and stays put when no next trip is named
   - `trainStands` gives a standing ring train its own direction's platform event and load
3. **Changed inputs, same expected results:** `clockBays.test.ts` and `curvedTerminus.test.ts` put a time in the fourth number. It becomes a profile, or NaN for none.

On master, the ring cases in `trainFollow.test.ts` should fail and the line-with-ends cases should pass.

## Done command

The worker may run only these, from the tree root:

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/map/trainFollow.test.ts`, then the same for `src/workers/clockBays.test.ts` and `src/map/curvedTerminus.test.ts`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
- One game run with `node trainworld/checks/play.mjs` (`start nyc --port <n>`, `do --file <scratch>.js`, `stop`):
  - Build the ring with the edit steps in `checks/t2981-oneway.mjs`, without running that check.
  - Select a train and run three laps, then switch to one way and run three more. The selection must keep its direction and stay on a drawn train.
- `node trainworld/checks/gates.mjs --change fix`

Budget row: App logic, plus the Rust tests. No `--full` and no figure comparison, since no route, capacity or rider figure changes.

Stop and report if:
- a Rust figure test changes
- the ring doesn't show the fault on master's code in 2 runs (say what shape is needed)

Leave alone: on a loop whose two directions serve different stops, `trainStands` may not find the first stop and would draw the train empty there. That comes from how it finds the first stop, not from the pairing. Report it if seen.

## Estimate

**45-60 minutes**, Opus. Finished Opus "App logic" runs in `notes/agent-tokens.jsonl` mostly took 15-60 minutes, with a median of about 28. This one adds a Rust change, a WASM build and a game run. If it runs over, land the pairing fix and its tests first, and leave `trainStands`'s drawn filling for a second run. In that case `trainStands` still needs `ends` for its times.

VERDICT: simplest
