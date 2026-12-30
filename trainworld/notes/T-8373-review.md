Read-only review from the code; I did not run the tests. There is one fix.

**1. FIX: a line whose trains have never left an end comes back full, partway along (`service/eras.rs:276`)**
- The mark is set from `was_lat.is_some_and(Lattice::has_trains)`. That asks whether the timetable has trains, not whether any have run.
- **Steps, default settings:**
  1. A new rail line starts at 0 trains (`NEW_LINE`, `app/src/game/newLine.ts`). It runs with an empty pattern.
  2. Set 4 trains. `note_line_era` adds an era with no trains up to now, so they enter from the ends.
  3. Straight away, or while paused, move the last stop so that it needs a crossover. The pattern now has a rate, so the line is marked, and `eras[l].clear()` (line 274) drops the only record that it had just opened.
  4. Enter builds the crossover. All 4 trains appear at once, some partway, though none ever ran.
- **Same fault with a default headway set for new lines:** the line has trains from its first stop. If an early stop pair already runs and a later stop needs a crossover, it comes back full. If it never ran in between, it fills from the ends. The result depends on the order of clicks.
- **Riders:** they follow the same error. With no era, the account treats it as a full day, not an opening (`RunAccount::open`).
- **Against the plan:** its rule says "Every other line still fills from its ends: a new one, one with no trains". Its step 2 (a rate above 0) is too loose for that, and the check didn't catch it.
- **Smallest fix:** before clearing the eras, keep the `until` of the last era whose pattern has no trains. When the line returns, put back one `Lattice::NONE` era with that time. A line opened 10 minutes ago then has only 10 minutes of trains out, and a long-running line has no such era and comes back full. `waited` could be an `Option<f64>` holding that time, so no second flag is needed.
- **Test to add:** 0 trains, set 4, `drop_first`, `build`, expect `out` empty. The current scenes only set trains after the build or while waiting, so they miss this.

**Areas checked**
- **Stopped by the player: PASS.** Trains set to 0 before the stop means no mark. Set to 0 while waiting, the line returns empty and the mark is used up (`std::mem::take`, line 282), so later trains enter from the ends.
- **Broken track, blueprint station or track: PASS.** `edit_from` gives `running: false` for a broken line, an empty path or anything unbuilt except its own crossovers, so the mark is cleared. A deleted line clears it too, so a reused id can't inherit it.
- **Changed route: PASS.** Old places are not reused: shifts are cleared and the trains are read from the new route's timetable.
- **Two trains on one spot, or facing on single track: PASS.** The line runs the same pattern as in an opened save, and the test compares the trips exactly. A neighbour still changing over after its own edit can overlap briefly, as after any edit today.
- **Saves: PASS.** No save field or level changes, so old saves load as before. After the return there are no eras, so a reload gives the same trips. A timed autosave taken while the line waits fills from the ends when opened, which the plan accepts.
- **Undo: PASS.** An undo while waiting brings the trains back through the mark, tested with the answer first and without. `reslot` carries the mark, and the late-read check in `history.rs` restores it.
- **Train numbers: PASS.** The count set at the return is what runs (6 at most is tested). Cars are bought as before.
- **Riders: PASS, apart from finding 1.** With no era the account is the usual full day.
- **claude/t-7911-m6: PASS, no trap in `service.rs`.** It changes `after()` (about line 707) to call `run_after`; this branch changes lines 927-998, so the edits don't overlap. I could not run a trial merge (this git lacks `merge-tree --write-tree`). m6 also reworks how ends turn, which decides whether a line waits for its own crossover. Rerun `kept_tests` after the two are joined; `drop_first` asserts that wait, so a change there fails loudly.
- **Would the tests fail on master: yes.** Master adds an era on the return, so `all_back` fails on "no era" and on the comparison with the opened save. (As written they also use only functions that master has.)
- **Test gaps, not blocking:** the weekend-only scene checks only that there is no era, not that trains are out on a weekend. Lines with their own hours are untested, as the note says.
- **Simplicity: PASS.** One unsaved mark per line is needed, because the network alone can't tell a new waiting line from one that ran. The fix keeps it at one value.

VERDICT: FIX 1
