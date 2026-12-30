# T-8348 plan: kept train paths after a stop edit

Second version, 12-29, after Neon's check (notes/T-8348-check.md, PASS WITH FIXES). Read from the code on master
(c7e4d5d49 in); nothing was built or run. Both halves are to be done: the message and the missing trains. The approach
changed: one rule in the app replaces the Rust change and the guards. "Neon's points" says why.

**In short.** The message is a false alarm: the kept paths are right for the trains on screen, and the check compares them
with an empty answer. The same moment has a real fault, by the code: the edited line's trains are not drawn from the
line's new path showing until its train work is done.

The cause was already found on 12-17 for New York (notes/T-6807-diagnosis.md, point 3), and the message was seen at other
end-stop drops too (notes/play-check-2026-12-17.md).

## The rule

> The trains on screen keep the times and the path last sent with them until their new services are ready. Times and path
> always go together, and neither is read from the model while train work is owed.

"Owed": a stop click is answered from the track and the stop list, and the train work follows in pieces (T-4272, T-6460).

The train half of a state is `phases`, `meta`, `samples`, `sampleSide`, `lineTable`, `sampleBend` and `bends`.

## Cause

1. The x sends `dropStop` -> `take_stop` -> `run_answered` -> `commit_local`: the network changes, the services are owed.
2. Ending the line a stop earlier lays an automatic crossover, which splits the track there. The old service names track
   pieces that are gone (`LineSvc::stale`).
3. `forget()` finds `take_moved_lines()` empty, since only `Service::note_moved` fills it, when the services are rebuilt.
   The kept samples stay, which is right: the trips on screen are the old ones.
4. `followSteps` (clockFollowUp.ts) sends the new path first, `state(false)`, and that state reads the train half afresh.
5. For a stale line `svc_geom` is None while owed. So `run_samples` answers with nothing, which `checkSamples` reports, and
   `phases` and `profile_meta` are empty, so the shader's `trainDist`, `trainCull` and `pick` skip its trains.
6. The settle rebuilds the line, `settleOwed` calls `forget()`, and the last state is right.

Evidence for 2 and 5: Rust test `kept_tests.rs`, about lines 216-229.

How long the trains are gone: the train work of one stop click, about 2 s on boblovespi's save (T-6460), not measured on
player-big. The line itself is drawn faded over that time (T-6807-plan.md); that is known and not part of this task.

I did not establish whether id 4 is Cairo Line 5 or another line on the same track. The cause is the same.

## Which edits

| Edit | New path sent before the train work | Today |
|---|---|---|
| Stop or waypoint removed, added or picked, line ended here, loop opened or turned | yes (`lineStops`) | message and missing trains where the edit lays, removes or splits track under the old run, mostly an end stop's crossover |
| Undo or redo that owes train work | yes (`stopsFirst`) | same |
| Station placed or moved, track moved, deleted or constructed, a neighbour's track moved | no | right |
| Timetable, train count, headway, name, colour, fares | no | right |

`state(false)` is the only state with a network built while train work is owed, so it is the only place to fix.

## Neon's points, checked against the code

1. **`backDrawn` can outlive its edit: right.** `tablesForRuns` never deletes it when `runRows` is there with an empty
   `back`, and `spliceBack` can store an empty key. Harmless today, because `drawnBack` compares the key before use. It
   would have mattered only to the fallback of the first version of this plan.
2. **A second quick click loses the return path: right.** `forget()` puts it in `droppedBack`, and the first version
   restored only `dropped`.
3. **New times beside the old path: agree**, including the bound. It cannot outlive the settle: a stale line is rebuilt with
   other entries, so `note_moved` always names it.

One rule does cover it more simply. The path-first state sends the train half of `posted.net` (clockPost.ts) as it is.
That object is the last network the page was sent, with these arrays kept whole for the next compare. Then:
- 1 and 2 go away: there is no fallback to `backDrawn`, `dropped` or `droppedBack`, so neither fix is needed.
- 3 goes away: both halves come from the one object the trips on screen were sent with. It also covers a case the guards
  leave: after "settle: services" a second click today sends the new service's times under the old trips for a line that
  is not stale.
- The false alarm goes away without touching `checkSamples`: the path-first state no longer calls `tablesForRuns`.
- No Rust, no WASM change, and that state does less work.

## Steps

0. **The run on master first** (below), before any code. If the trains do not vanish, do only the message: `checkSamples`
   returns at once when `a.owes()`. Then report and stop.
1. **clockMain.ts, `buildStateSteps`.** For a build with its network (not `rowsOnly`) while `a.owes_trains()`, take the train
   half from `posted.net` in place of `profile_meta()`, `tablesForRuns` and `stateRows.phases`. Leave `render.tables` out,
   since those may be newer than the phases sent; `networkLines.ts` then compares the phases themselves. The T-1540 check
   belongs to the read and is skipped with it. Mark the state (`trainsKept`).
2. **clockPost.ts, `listsPosted`.** A `trainsKept` state posted no new train half, so it must not clear `pathsMoved`,
   `dropped`, `droppedBack` or the phase lists. **This is the step that can go wrong quietly**: a second click's `forget()`
   may already have named a line there, and once cleared the page would keep that line's old path after the settle. Remove
   the mark before posting, as `rowsRead` is, and declare it in protocolState.ts.
3. **clockMain.ts, `stateSteps`: when the kept half does not fit.** The page's last network may lack a line: one copied or
   made, then a stop click before its state went. If the running lines differ from `runningLines` (the test the service
   branch already uses), or an ok line's id is past `metaLines(posted.net.meta)`, send this state as rows (`postRows`) and
   return. The panel is as quick as now and the new path comes with the settled state.
4. **docs/architecture.md**, "A line's drawn runs are sampled again only where...": add the rule in a sentence.

About 25 lines, my estimate.

Not chosen: holding back the path-first state for every edit, which gives back the wait T-6460 removed.

## Expected results

- With this plan none changes. `kept_tests.rs` stays as it is, since Rust stays as it is.
- The approved change is needed only if the builder has to fall back to the first version (Rust readers `push_phases`,
  `stamp_phases` and `meta_rows_of` on the old service, with Neon's points 1 and 2 worked in). Then, in the end-stop test
  while train work is owed:
  - old: `line_phase_stamp(l0) == empty_stamp`
  - new: `line_phase_stamp(l0) == l0_stamp_before`
  Falling back is a stop and a report first, not the builder's own call.

## Other kept things

- `drift`, `dropped`, `droppedBack`, `runTables`, `pathsMoved`: follow the samples; step 2 keeps them until the settled state.
- `edgeMerc`, `edgeSpeedDrawn`, rails, `platformLines`: about the track, so they rightly change with the edit.
- `line_run_rows` (platform places at line ends, own way back) is still empty for a stale line. A train standing at a
  terminal may be drawn at another platform for that moment. Leave it, and say so in the report if it shows.
- T-8179 changes none of this; its clockMain.ts part is held rails.

## The run

Save: `artifacts/trainworld/perfbench/saves/player-big.save`. Before any code, on the tree as cut from master:

1. `node trainworld/checks/play.mjs start artifacts/trainworld/perfbench/saves/player-big.save --port <port> --query 'patch=check' --ready 4800`
2. `do`: open Cairo Line 5 (`act.openLine`), `act.editStops()`, clock stopped.
3. In the page, start a 20 ms timer that notes, for each line, when `tw.renderer.net.meta[4 * id + 1]` goes from above 0 to
   0 and back. That number is the profiles a line has; at 0 none of its trains are drawn.
4. Click the last stop's "Remove stop ..." button, `wait.settled()`, and read the notes and `pageErrors`.

Expected on master: one or more lines at 0 for a while, and the T-4149 message.

After the code, the same run in the tree, then an undo, then two quick removals. Expected: no line reaches 0, and no
`check:` message that master does not give. After the two removals, one screenshot of the line's trains on its track
(step 2's risk).

## Commands

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` (the tree's WASM for the game and the counts; no Rust edit)
- `npm run check --prefix trainworld/app`
- the two runs above; `node trainworld/checks/play.mjs stop` after each
- `node trainworld/checks/edit-work.mjs <tree> --saves typical`, and `--saves big` before the report

No new test or standing check: `?patch=check` compares the settled state after every edit. Changelog: one item if the run on
master shows the trains vanish.

## Calls after the check (orchestrator, 12-29; notes/T-8348-check-2.md, PASS WITH FIXES)
- Step 1 also asks that `posted.net` is there before it reads it.
- Step 2: keep `trainsKept` in a local before it is taken off the state, and pass it to `touchedOf` and `listsPosted`; otherwise the lists of moved lines are cleared all the same.
- Step 3 comes before `rowsBuilt`, and its state carries no `platforms`.
- Two runs of player-big.save are fine: the first decides whether the rest is built.

## Second step, lands apart: a line that stopped only for its own crossovers (12-29)

From the trial of the built tree on player-big (Cairo area, Line 5, id 56). Read from the code and the trial's log; nothing
was run for this. **The line's state (Planned or running) right after the removal was not read in the trial**, so run 1
below comes first.

### Cause

Not the new timetable as such. A line that keeps running through an edit keeps its trains: `note_changes` stores the old
pattern as an era and moves each running train to its place on the new path (T-206). The line here stops running:

1. Ending the line a stop earlier needs a turnback there. In Edit stops it is laid as blueprint (T-5049).
2. `line_constructed` is then false, so the line is Planned once its services are worked out: `lattice` is None and
   `note_line_era` clears its eras. It has 0 trains, with the clock running too: the trial shows none for 44 s at 60 game
   seconds a second, about 44 game minutes, where a running line sends one every 6.
3. Leaving Edit stops (Enter, Done, Escape) runs `finalize_line_crossovers`, which builds the turnback. The line runs again,
   but `note_line_era` takes it for a line that never ran: an empty era (`Lattice::NONE`) up to now. So only departures from
   now on exist, and the line fills from its ends in about 20 game minutes. Paused, it stays empty.

The trial's list of future departures and its 0 to 7 count were both read after an undo and an Enter, not after the removal.
A save opened shows its trains at once because a line without eras runs its pattern for the whole day.

On master too: T-8348 changes no Rust, and this dates from T-5049 (12-01) on top of T-206 (10-12). On master the trains go
at the click, with T-8348 when the services are done.

| Edit | Trains, by the code |
|---|---|
| Headway, train count, train length | kept (era) |
| Stop removed, added or moved, the line turns where it did or over built crossovers | kept, moved to their place on the new path |
| Stop edit that needs a new turnback or crossover (a new end, mostly) | gone until Edit stops ends, then from the ends |
| Undo back over such an edit | from the ends |

### Fix

A line that stopped running only to wait for its own crossovers comes back as if it had not stopped: no empty era, so its
timetable's trains under way at that minute are there at once, paused or not.

1. `service.rs`: `Service::waited: Vec<bool>`, beside `eras`; named in `line_state`'s list as left alone.
2. `service/eras.rs`, `note_line_era` (resize it with `eras` in `note_changes`):
   - no pattern after the edit: `waited[l] = (was_lat.is_some() || waited[l])` and, only then asked,
     `net.edit_from(l)` has `running` and a non-empty `own`. Eras and shifts are cleared as now.
   - a pattern after, none before, and `waited[l]`: clear eras and shifts, return true, push no era.
   - a pattern before and after: `waited[l] = false`, the rest as now.
   The mark stays set in the second case, so asking twice gives the same answer (the late-read check in `owed_worked` does).
3. `world/load.rs`, `reslot`: carry `waited` over the reload with `eras` and `shifts`.
4. `docs/track-and-service.md` 6.3, "Trains join and leave at the ends": one sentence for this case.

Not saved: a save finishes the crossovers first (`finalizeBeforeSave`). A line whose crossovers could not be paid and that is
reloaded fills from its ends, as today. Cost: `edit_from` for a line that has just stopped or is marked, no other line; no
more trips are sent than for any running line.

**A rule moves**: T-206 says trains join only at the ends (Anita, 10-12, about trains jumping on a running line). Here
the line is empty before, so nothing jumps, but trains do appear along the line. A new line still fills from its ends.

**What stays**: the line has no trains while Edit stops is open. Running it over unbuilt crossovers would touch "only
constructed track carries trains", and a line that can't pay would run free. T-7229's goal covers that wait.

### Run and tests

1. First, in the t8348 tree, player-big, clock stopped: Edit stops on line 56, remove its last stop, `wait.settled()`,
   and read `tw.world.value.lineStats['56'].status` and `window.__snap().pos.length` (scratch/t8348/mon.js). Press Enter,
   settle, read both again. Expected: `planned`, 0; then `running`, 0. **If it reads `running` with 0 trains before Enter, this
   cause is wrong: stop and report.**
2. In the same page, remove a middle stop of a line that keeps running and read both. Expected: `running`, and as many
   trains as before the click. This is what T-8348's changelog line rests on; no trial has shown it yet.
3. New Rust test beside `t6340_...` in `wasm/tests/reach_tests.rs`: a running line loses its end stop, 0 trips while it waits,
   and after `finalize_line_crossovers` the trips at that minute equal those of the same line with no eras. A new line
   with a turnback still has none before its first departure. No expected result changes.
4. After the fix, run 1 again: `planned`, 0; then `running`, 7.

Files of this step (not T-8348's): `trainworld/sim/src/track/service.rs`, `trainworld/sim/src/track/service/eras.rs`,
`trainworld/sim/src/track/world/load.rs`, `trainworld/sim/src/track/wasm/tests/reach_tests.rs`,
`trainworld/docs/track-and-service.md`.

## Production files

- `trainworld/app/src/workers/clockMain.ts`
- `trainworld/app/src/workers/clockPost.ts`
- `trainworld/app/src/workers/protocolState.ts`
- `trainworld/docs/architecture.md`
