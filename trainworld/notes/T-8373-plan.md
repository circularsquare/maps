# T-8373 plan: trains come back at once after a stop edit that needed a crossover

12-29, read on master 3396f63da, nothing run by me. Anita's yes: "yes trains can come back partway alon g the line" (a-2026-12-29-68). Cause: `T-8348-plan.md`, "Second step"; its run 1 confirmed it (planned with 0 trains in Edit stops, running with 0 after Enter).

## The rule
**A line that had trains and stopped running only because it waits for its own unbuilt crossovers comes back with its timetable's trains already out, partway along it too.** Every other line still fills from its ends (T-206): a new one, one with no trains, one waiting for other track, a station or a platform, one that was broken.

## Change (paths under `sim/src/track/`)
1. `service.rs`: `Service::waited: Vec<bool>` beside `eras`, and named in `line_state`'s list of what a snapshot leaves alone.
2. `service/eras.rs`: `note_changes` resizes it with `eras`. `note_line_era`, by the line's pattern before and after the edit:
   - none after: `waited` = (the pattern before had a rate above 0 on any day, or `waited` already) and `net.edit_from(l)` is `running` with a non-empty `own`. Ask `edit_from` only if the first half holds. Eras and shifts are cleared, as now.
   - none before, one after, `waited`: clear eras and shifts, add no era, return true. Leave the mark set, since the late-read check in `owed_worked` notes the same edit twice.
   - one before and after: clear the mark, the rest as now.
3. `world/load.rs` `reslot`: carry `waited` over `reload` with `eras` and `shifts`.

Without an era the line runs its pattern for the whole day, as a line in an opened save does. That is why its trains are out at once.

## Cases
- **Paused or running**: the same; the trips are read at the game's minute. While Edit stops is open the line stays empty (T-7229's goal covers that).
- **Escape** leaves Edit stops as Enter and Done do: the crossovers are built, the trains are back. A stop edit outside Edit stops builds them at once: the same.
- **Undo in Edit stops**: before the services are worked out, the click is taken back and the line never stopped. After, the undo makes it run again and the mark brings its trains back.
- **Undo after Edit stops**: nothing to undo today (the build empties the list). With T-8352 the line runs before and after the undo, so its trains carry on as in any edit.
- **Saving in between**: the mark is not saved. Leaving or hiding the page builds the crossovers first (`finalizeBeforeSave`). A timed autosave can catch the line waiting; opened from that, it is Planned until Construct, then fills from its ends, as today. Not worth a save block.
- **Too little cash**: the line stays Planned with its mark, and its trains are back when the crossovers are paid for, in the same session.
- **Several edits**: the mark stays while the line waits only for its own crossovers. An edit that makes it wait for anything else clears it for good, also if that is undone.
- **Two lines at the new end**: each has its own mark. A line that kept running keeps its trains; if both wait for one crossover, building it brings both back.
- **Train count, cars**: the count set when it comes back is what runs, never more. Counts set to 0 while it waits bring none, and trains added after that enter at the ends. Cars owned never fall and are bought as now.
- **Riders**: those aboard or waiting were gone when the line stopped, as today. Back, its trains and platforms have the usual loads for that minute, not empty ones, and "today" counts the whole day, as after opening a save. Fares per hour don't change, only when in the hour they are paid.
- **Cost on a big network**: `edit_from` for a line that just stopped or is marked. No other line, no extra trips.

## Tests (built in code, no save)
Extend `t6837_end_stop_drop_meta_matches_phases_while_owed` in `wasm/kept_tests.rs` with a helper it calls; a new `#[test]` would raise the count of track tests no rule names. Scene: `rail(&mut a, 12, 2000.0, y, true)`, `set_train_counts(l, 4, 4, 4)`, `set_now` at 11:07 on day 2, then `take_stop` of the first stop, once with `set_answer_first(true)` and `settle_owed`, once with false. Count `line_trips(l, now, now + 0.001)`:
- after the removal: not running, `edit_from(l).own` not empty, 0 trips. After `finalize_line_crossovers`: running, no eras, and the trips of the same line opened from `save()` at that minute, some of them partway along.
- undo while it waits: the trips it had before the edit. Two removals, then the build: as one.
- still from the ends (0 trips at the build): a new line needing a turnback; the line with counts 0, given trains after the build; the line made to wait for a blueprint station too, then constructed.
- a second line over the same end that kept running: its trips are where they were. Count 4 to 6 while waiting: 6 trains at most.

No expected result should change; one that does is a stop and a question. `agent_cargo.py test t6837`, then `test --full`, then `wasm` and the typecheck. The game look (run 1 of `T-8348-plan.md`: running with 7 after Enter) is the orchestrator's, on player-big.

## Docs and changelog
`docs/track-and-service.md` 6.3, "Trains join and leave at the ends": the rule above in one sentence. The boarding paragraph "A day at a time" ("When a line's trains start within that day"): such a line has no such start. No wiki page says it. Changelog, `--fix`: "fixed a line losing all its trains when you moved its last stop and it needed a new crossover".

## After the check (this wins over the steps)
From `T-8373-check.md` (pass with fixes):
- **Clear the mark** (`waited[l] = false`) also when the line goes from no pattern to one. The second look in `owed_worked` (`world/history.rs`, `#[cfg(test)]`) saves and restores `waited` beside `eras` and `shifts`, so it sees the same edit. Test: counts set to 0 while waiting, crossover built, last stop moved again, counts raised while waiting: trains enter at the ends.
- **"A rate above 0 on any day"** looks at `tph`, `rest_tph` with `rest_on`, and the line's own hours on weekdays and weekends, so a weekend-only line counts as running.
- **Test filter:** the scene is called by `kept_money_is_what_a_whole_rebuild_gives_after_each_edit`; use `agent_cargo.py test kept_tests` (`test t6837` runs nothing). The helper's comment names `docs/track-and-service.md` 6.3.
- Changelog with `--area track`.

## Production files
- `trainworld/sim/src/track/service.rs`
- `trainworld/sim/src/track/service/eras.rs`
- `trainworld/sim/src/track/world/load.rs`
- `trainworld/docs/track-and-service.md`
- `trainworld/sim/src/track/world/history.rs`
