I read the diff against the tree and ran no tests. I found no bugs in the change and nothing that has to be fixed before landing.

**Simplicity:** This is the simplest model. It is one condition in `svc_any` and one reset in `drop_stops`, with nothing derived and repaired later. PASS

**Readers of `svc_any` that now get None** (paths under `sim/src/track/`): PASS
- **No panics:** no reader unwraps it. `snapshot.rs:402-427`, `:632` and `:652`, `money.rs:96` and `saves.rs:497` all handle None. So do the `svc_geom` readers I opened: `service.rs:236` and `:807`, `kept.rs:492`, `touched.rs:141` and `:159`.
- **Same values as after the train work:** `rail_line` (`build.rs:531`) already returns a default service under two stops, and `build_ferry` (`build.rs:770`) does the same.
- **Money:** `line_run_rates` gives zeros at once. The fleet figures read `svc.lines` directly, so they still wait for the train work, as on master.
- **Trains on the map:** the phase table and its index both go through `svc_geom`. The edited line is noted (`history.rs:1867`) and its rows are redone (`kept.rs:1123`), so other lines' trains don't shift. Broken lines already work this way.
- **Page patch:** ok and running are now 0, but the stops also differ from the page's row. `movedPaths` therefore still returns a miss (`clockPatchLines.ts:77`) or `NEED_SETTLE`, and the page never gets a half-updated row.
- **Buses and ferries:** buses are exempt because their stops live in the plan. Ferries keep their ports in `line_stops`, so the check is right for them.

**Who else reaches `drop_stops`:** PASS
- **Deleted station or track** (`links.rs:1500`): the reset is right, since the waypoints have no stops left to sit between. One Undo restores the whole line.
- **Platform and one-way station edits** (`onetrack.rs:259`, `:296`): also right. On master, a platform edit at the only stop of a one-stop line already drops that stop, because its path is empty and `plan_bad` is true. It now loses its waypoints too. The stop loss is older than this change and may deserve its own task.
- **`end_line_at`** (`lines.rs:215`): needs three stops and keeps at least two, so it never empties a line.
- **Shift-click on an end** (`platforms.rs:1065`): the emptied copy is only scratch, because the simple-line candidates are built from the original `d`.
- **Old saves** (`load.rs:337`): only resets a rail line whose every stop was a port or BRT station. A line already saved with no stops but with waypoints keeps them, which is harmless.
- **Loops:** the reset runs after both branches, so a loop emptied in one go is covered.

**Undo and redo:** PASS
- The inverse is `RestoreLine` with the full old data (`ops.rs:825`), so waypoints, `one_way`, `only` and `xo_drops` all come back. Redo puts the emptied line back.
- Clicking the same station again after emptying does not bring the waypoints back, because `click_undone` needs a stored path (`put_back.rs:93`) and a one-stop line has none.

**Moving the only stop in one step:** PASS
- **Platform or paired-node move:** `move_visit` changes the stop in place and never calls `drop_stops`, in Exact mode too. Waypoints stay.
- **`set_stops`:** fills the runs directly and never empties them first. Waypoints stay. The app's three callers never send an empty list.
- **`toggle_stops` with [old, new]** (normal mode, clicks folded together): the line is empty between the two flips, so waypoints and `one_way` go. The same two clicks made separately do the same, so this is consistent. In the order [new, old] they stay.
- **Exact mode:** `toggle_stops` splits into single clicks, with the same result as above.

**What an emptied line still keeps that a new one lacks:** on the edge, not a fault
- **Settings that stay:** name, color, group, headways and train counts, weekend share, speed limit, distance fare, train type (Fast trains) and stops mode. The plan keeps name, color, trains and stops mode on purpose, and leaves train type to T-8203.
- **Hand-moved departures and an Exact daily timetable also stay** (`ops.rs:789-807`). They belong to the old route and would apply to the next one. The plan doesn't mention them. I would leave them here and let the orchestrator decide whether her "as if we just created a new line" covers them.
- **Platform choices** go with the stops, and the loop kind is cleared on write (`net/edit.rs:595`).

**Test:** PASS
- It would fail on master at the first pass. After `east` comes off, the row while work is owed still says ok 1, running 1, and the test expects zeros.
- The waypoint and `one_way` check at zero stops would fail there too.
- Not covered: a loop emptied in one go, a ferry down to one port, and the clearing of `only` and `xo_drops`. I checked those by reading only.

**Docs:** PASS. The R35 wording and the `movedPaths` comment match the code. The changelog line is accurate.

VERDICT: PASS
