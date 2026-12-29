# T-8348 plan: kept train paths after a stop edit

Read-only dig, 12-29, master bac181a05 and later. Nothing was built or run. "Read" below means from the code; the one
run that would confirm the visible half is in "The run".

**Answer.** The message is a false alarm: the kept paths are right for the trains on screen, and the check compares them
with an empty answer from the model. The same moment has a real fault beside it: by the code, the edited line's trains
are not drawn at all from the line's new path showing until its train work is done.

This cause was already found on 12-17 for New York (notes/T-6807-diagnosis.md, point 3, first lead: "File separate
bugs"). No open task for it turned up in TASKS.md. I re-read it against today's code and it holds.

## What is kept, and who reads it

All in `app/src/workers/clockMain.ts`.

- **Run samples** (`lineMerc`; `backDrawn` for a line with its own way back): a point every 50 m along each line's run,
  with the sideways distance to its own rail. **Bends** (`lineBends`): extra points where the straight between two
  samples leaves the track by over 25 cm.
- `tablesForRuns` lays them end to end into `samples`, `sampleSide`, `sampleBend`, `bends`, `lineTable`. Readers: the
  train shader, picking and hover on trains, and the train places worked out on the page (map/networkEval.ts).
  `drawnLine` gives them to the save preview.
- If they were really stale, trains would be drawn beside the track or along a removed path, and the save preview would
  show the old line. Times would not change: those come from the profiles (`phases`, `profile_meta`).

## The rule

> Samples, bends, phases and profile table describe the services the trips on screen run. They change together, when
> the services do, and are compared with the model only when no services are owed.

"Owed": a stop click is answered from the track and the stop list, and the train work follows in pieces (T-4272, T-6460).

## Why the check fires here

1. The x sends `dropStop` (LineInspector `removeStop`) -> `take_stop` -> `run_answered` -> `commit_local`. The network
   changes; the services are left owed.
2. Ending the line one stop earlier lays an automatic turnback crossover, which splits the track there. The old service
   names track pieces that are gone (`LineSvc::stale`).
3. `handleEdit` calls `forget()`. `take_moved_lines()` is empty, since only `Service::note_moved` fills it, when the
   services are rebuilt. The kept samples stay, which is right: the trips on screen are still the old ones.
4. `followSteps` (clockFollowUp.ts) sends the line's new path first, `state(false)`, because `dropStop` has `lineStops`.
5. That state calls `checkSamples`. The line's row says ok (`lines_info` reads `svc_any`, stale or not), but `run_samples`
   reads `drawn_geom` -> `svc_geom`, which is None for a stale line while owed. It returns nothing, so 0 samples are
   compared with the kept ones: the message.
6. The settle rebuilds the line, `note_moved` names it, `settleOwed` calls `forget()`, and the last state samples it anew.

Evidence for 2 and 5: Rust test `kept_tests.rs`, about line 216, asserts that dropping an end stop leaves
`svc_geom(l0)` None while owed, and that it comes back once settled.

Any other line over the split track is stale too and can be named. I did not establish whether id 4 is Cairo Line 5
itself or a neighbour. The cause is the same.

A second false alarm by the same route: where a piece is only cut again, the old entries stay live but cover other
stretches, so the model's answer while owed is wrong rather than empty.

## What a player sees

- From the samples: nothing.
- From the same moment: `push_phases`, `stamp_phases` and `meta_rows_of` also read `svc_geom`, so a stale line has no
  phases and a profile table of zeros. The shader's `trainDist` returns false on a phase count of 0, `trainCull` and
  `pick` skip such trains. That line's trains are gone from the map until the last state. The clock being paused makes no
  difference. How long: the train work of one stop click, measured at about 2 s on boblovespi's save (T-6460), not
  measured on player-big.
- The line is drawn faded over the same time (T-6807-plan.md). That is known and not part of this task.

## Every edit against the rule

| Edit | Path sent before the train work | Kept paths after |
|---|---|---|
| Stop removed, added, ended here, loop opened or turned, platform or waypoint picked, one way | yes (`lineStops`) | right. False alarm and missing trains if the edit lays, removes or splits track under the old run (mostly an end stop's crossover); a middle stop does neither |
| Undo or redo that owes train work | yes (`stopsFirst`) | same as above |
| Station placed or moved, track moved, deleted or constructed | no: settled before the state | right: rebuilt lines by `note_moved`, lines over moved rails by its T-6480 half |
| A neighbour's track moved, or pushed aside by a spread | no | right: `Derived::rails` holds the pushed pieces |
| Timetable, train count, headway | no | right: nothing moves (`rescheduled` only) |
| Name, colour, fares | no | right |
| Trials and hovers | none | right: `trial_with` puts `moved` and `spans` back |

I checked one more suspect, the part resample (`spliceRun0`). A run's drawn end also depends on the next piece's track
(`lead_ends`), which `span_of` does not compare. It is covered: a lead is at most 40 m (`TAPER_M`) and the splice takes a
50 m sample more on each side. The gap left is the first 40 m of one run of a loop when only the other run's last track
changed at equal length. Nobody has reported it. Leave it.

## Does T-8179 (c7e4d5d49) change it

No. It does not touch `run_samples`, `svc_geom`, `note_moved`, `forget`, `checkSamples` or `followSteps`. Its
clockMain.ts change is held rails only. Rebase line numbers, nothing else.

## Other kept things on the same rule

- Phases (`stateRows.phases`) and profile table (`kept.rs` `meta_rows`): on the rule, and break it as above. Fixed here.
- `drift`, `dropped`, `droppedBack`, `runTables`, `pathsMoved`: follow the samples, nothing of their own to fix.
- `line_run_rows` (own way back, platform places at line ends): also empty for a stale line. It looks up track pieces, so
  it cannot simply read the old service. Step 3 covers the way back; the platform a train stands at may differ for the
  moment.
- `edgeMerc`, `edgeSpeedDrawn`, rails, `platformLines`: about the track, so they rightly change with the edit.
- Bus and ferry lines: dropped by `dirty_lines`, never stale.

## Steps

1. **The check waits** (`checkSamples`, clockMain.ts): return at once when `a.owes()`, with one line saying the model then
   answers for the old services over the new track. The state after the settle is always built with its network and is
   still checked, so no edit goes unchecked.
2. **The old trains keep their times** (Rust): one helper beside `svc_geom` in wasm/service.rs, `svc_trains(l)` =
   `svc_any(l)` where ok. `push_phases`, `stamp_phases` (touched.rs) and `meta_rows_of` (kept.rs) read it. All three read
   only the service and the line's rate, never a track piece, so a stale line is safe. The three must move together:
   a table that counts phases that are not there is the T-3896 error.
3. **The old trains keep their paths** (clockMain.ts): when `readRun` finds nothing for an ok line while owed,
   - `firstRun` puts back the samples and bends in `dropped`, with a drift past `DRIFT_MAX_M`, so the next `forget`
     samples the line whole and never splices onto them. Without this a second quick click can keep an empty path.
   - `tablesForRuns` takes the kept `backDrawn` for a line whose `runRows` are missing, so its trains going back stay on
     their own track.

Do step 1 alone if only the message matters: about 2 lines. Steps 2 and 3 are the visible fix. They reverse part of what
T-6460 chose (a stale line shows no phases while owed), chosen so samples and phases agree. Steps 2 and 3 keep them
agreeing.

Not chosen: holding back the path-first state, or settling before it. Both give back the wait T-6460 removed.

## Tests

- Extend the end-stop test in `kept_tests.rs`: while owed, `run_samples(l0, 0, ..)` is empty, and `line_phases(l0)` and
  l0's part of `profile_meta` equal those before the drop.
- **Expected results that change**, approve with this plan: `line_phase_stamp(l0) == empty_stamp` while owed becomes
  equal to the stamp before the drop.
- No new standing check: `?patch=check` already covers the settled state.

## The run

Not done. One game, before the fix on master for the visible half and after it in the tree:

1. `node trainworld/checks/play.mjs start <perfbench/saves/player-big.save> --port <port> --query 'patch=check' --ready 4800`
2. Open the line, `act.editStops()`. In the page, every 20 ms, record `tw.renderer.net.meta[4 * id + 1]` (how many
   profiles line `id` has; 0 means no trains drawn) and `tw.renderer.net.lineTable[4 * id + 1]` (its samples), for id 4
   and for the edited line.
3. Click the last stop's remove button, `wait.settled()`, read the record and the page errors. Then undo, and once more
   with two quick removals.

Expected before: the first number goes to 0 for a while and the T-4149 message appears. Expected after: it never reaches
0 and there is no message.

## Commands

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big` before the report
- the run above

Docs: docs/architecture.md, "A line's drawn runs are sampled again only where...": add the rule in one sentence.
Changelog: one item if the run confirms the trains vanish.

## Production files

- `trainworld/app/src/workers/clockMain.ts`
- `trainworld/sim/src/track/wasm/service.rs`
- `trainworld/sim/src/track/wasm/touched.rs`
- `trainworld/sim/src/track/wasm/kept.rs`
- `trainworld/sim/src/track/wasm/kept_tests.rs`
- `trainworld/docs/architecture.md`
