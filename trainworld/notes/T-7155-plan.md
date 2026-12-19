# T-7155 plan: removing an exact line's turn stop keeps its runs joined

**Call made mid-build, 12-19 13:09 (orchestrator, to t7155):** review findings: artifacts/trainworld/claude-reviews/t7155-code.md (PASS). Orchestrator calls on its two PLAN CHANGEs: (1) the load step routes with the same call an edit uses for these runs, not a second router, so a loaded line and an edited line can't differ; first find why her Tashkent Line 2 loads broken (stops [5, 8], no path) and report the cause; if routing the edit's way joins it, good, else broken with its reason is the accepted end state. (2) The load re-route runs only for exact lines whose stored path is empty; lines that already have a path keep it (existing routes stay put). Close findings 2 and 3 (test gaps). Then run the full agent_cargo.py test, agent_cargo.py wasm and held-saves.mjs, gates.mjs, and report. Ask before changing any expected result, loosening or skipping a check, or changing a rule; fix everything else and carry on.

**Call made mid-build, 12-19 14:20 (orchestrator, answering t7155's question 1):** (A): guard migrate_runs.rs:209 so legacy pre-level-72 migration doesn't promote missing ends before reload_with/resplit_routed; L30 must keep the reference route T-7112 pinned today (turning at its last stop, no 442 m detour). No pin. Then rerun held-saves.mjs and the full tests, and report. Question: "held-saves.mjs passed 39/40 saves and 1848/1849 lines, failing only on trainsworld-helsinki-day-77.save (level 70 pre-LRS1) L30 Line 25 (exact=false, stops=[685,686,687,680]): new run 1 442 m off (len 589.2 -> 588.9 m). Our new settle_lines step only runs on exact empty-path lines, so the only changed code that ran on L30 is share_ends called from save/migrate_runs.rs:209. Promoting a missing end inside migrate_runs joined derive_legacy_runs incomplete runs so reload_with kept the saved 588.9 m path + 442 m east detour instead of resplit_routed routing it onto the north track (589.2 m) as base"

Planner, 12-19, read-only against master 95dddd32e. Diagnosis: notes/exact-stops-add-2026-12-19.md "Line 2, 11 stops". Paths
under `trainworld/sim/src/track/` unless they start with `app/`. Nothing was run.

**Differs from the brief (9c):** the brief's model is "store the turn stop once". This plan keeps the two stored copies and
makes one function own them. Storing once changes `Runs` itself: 253 reads of `runs[1]`/`line_runs` in 45 files, plus the
save blocks and a migration, so 4+ landings for no change a player sees beyond this one. Today the copies already have one
writer (`runs::share_ends`, run by `LineData::sync_stops` on every line write and at every load). The fault is in two
places that bypass it, so the copy drifts. With them fixed, the departing copy is fully derived from its pair by that one
owner. A store-once refactor stays possible later; not proposed as a task (nothing a player would see).

## Simplest model and invariant
- **Invariant (R22 as written):** on an open two-way line, run 1 starts at the station run 0 ends at, and ends at the
  station run 0 starts at, after every edit and every load.
- **Owner:** `runs::share_ends`. Today it only unifies ends whose stations already match. It also makes them match: where
  a run's end has no copy in the other run, it adds one (the rule `share_new_end` uses today, which goes).
- **Removal takes a shared end whole, by position.** `runs::remove_at` finds the other copy with `end_twin` (station and
  position, the same rule `pin_with_twin` uses), not with `same_plat`. Her Tashkent copies differed in side (one stored
  with no platform), so `same_plat` missed and only one copy went. `end_twin` is computed before the stop is removed, and
  only where both runs have 2 or more stops (as `departing`, runs.rs:224-230, reads a shared end). The one-stop "other
  side" state `[[A side 0], [A side 1]]` would otherwise match (platforms.rs:546 tests only `!runs[o].is_empty()`) and
  lose both sides. The guard sits in `remove_at`, not in `end_twin`, so `pin_with_twin` and `open_end` keep their reading
  of that state; the worker checks those two callers and moves the guard into `end_twin` only if neither relies on it.
- **The new turn after a removal:** the way back's next stop becomes the end (added to the way out), else the way out's
  last stop (added to the way back), else nothing and the line shows broken. That is `share_new_end`'s order, unchanged.
- **The added copy keeps the player's pick** when the stop is Pinned (R48 "every stop edit keeps the pick of each stop it
  keeps"): side, place and pin stay, but `one` is cleared (runs.rs:91 reads `one` as a player-set one-way side; a stop
  that becomes a shared end of a two-way line is no longer one-way, as `share_new_end`'s `one: false` at runs.rs:456 does
  today). An Auto stop's copy has no side (`EXACT_ONLY`, no place), so routing sets the turn platform, as today. Today
  `share_new_end` blanks a Pinned stop too, which loses a pick (Track 6).
- **Why nothing simpler:** fixing only `remove_at` leaves her saved line unjoined forever and leaves `drop_stops_where`'s
  copy of the rule. Fixing only `share_ends` undoes a `same_plat`-missed removal (it would add the removed copy back).

Track rules: rows added 0, removed 0. R22 already states the invariant; its Code column gains `remove_at`, `end_twin`
and its Check column the new test. That is the only sane reading of R22, so no wording change (her 12-16).

## Goals
Track 6 ("Anything you pick ... stays as you picked it") gets truer: a removal no longer blanks a kept stop's pick. No goal
gets less true; no refusal or rollback is added.

## Changes
- **runs.rs**
  - `end_twin` moves here from wasm/platforms.rs (one twin rule; platforms.rs imports it).
  - `remove_at`: the four `same_plat` branches for an open line become one `end_twin` lookup; the loop branches (reclose)
    stay; ends with `share_ends(runs, LoopKind::None)` when the line was open, so the candidate is joined before any
    routing reads it.
  - `share_ends`: on an open line where both runs have stops and not all at one station (the one-stop "other side" state,
    `[A side 0]` / `[A side 1]`, stays as is), make each end shared as above, then unify as today.
  - `drop_stops_where`: calls `share_ends` where it called `share_new_end`; `share_new_end` is deleted.
- **wasm/platforms.rs:** `end_twin` removed (imported). No other change.
- **world/load.rs `settle_lines`** (a new first step per line, before the `open` test at :261): the load path joins runs
  in `read_llt1` (save/blocks/late.rs:636) on `line_runs` alone, so her Line 2 would load with runs joined but `line_stops`
  still `[Bukhara St]`, an empty path and `line_broken` false. `settle_lines` skips it today: its `open` test needs a
  non-empty path (:262) and `invariant_line` (invariants.rs:159-165) returns false for an empty path, so :285 `continue`s;
  `reload_with` skips empty paths too (:79). New step: for a live rail line (not bus or ferry) whose `LineData::sync_stops`
  result differs from its stored `stops`, write it back with `set_line` (which runs `sync_stops`, net/edit.rs:463) so
  `stops` follows `runs`; then, if the line still has no path, route it as :302 does (`CycleInput::on_track` +
  `check_route_with` + `set_line`), and where that finds no route set `line_broken[l] = check_line(l).is_err()` so the
  panel says it is broken. A line that already routes is untouched (its stops already match), so held saves do not move.
- **docs/track-rules.md** R22: Code and Check columns only.
- **docs/test-scenes.md** "Her saves": add `artifacts/trainworld/scratch/d-stops/tashkent-1126.save`, her 12-19 11:26
  Tashkent, Line 2's runs came apart after a turn-stop removal (T-7155).

## Readers, from a search (owner: runs.rs)
- `end_twin`: wasm/platforms.rs:143 (`open_end`), :566 (`pin_with_twin`), :1438 (`plan_click`).
- `remove_at`: wasm/platforms.rs:452 (`remove_exact_stop`, the list's x), :1354 (A lit, removal), :1377 (`plan_click` Off).
- `share_ends`: net/cycle.rs:130 (`CycleInput::of`, on a copy after its joined check at :120), runs.rs:1135
  (`sync_stops`), save/blocks/late.rs:636 (`read_llt1`, changes `line_runs` only, not `line_stops`: the new `settle_lines`
  step above closes that), save/migrate_runs.rs:209, world/load.rs:291 (`settle_lines`, only for lines
  `invariant_line` accepts, i.e. with a path).
- `share_new_end`: runs.rs:443 only.
- `drop_stops_where` / `drop_station`: wasm/lines.rs:213 (`end_line_at`), :1616 (`removal_runs_in`), wasm/onetrack.rs:250,
  :288. (wasm/copy.rs:63, :277 are a different `drop_station`.)
- `departing` (reads the shared ends, unchanged): runs.rs:235, :278, :306, :318, :417, :794; wasm/gap.rs:349;
  wasm/platforms.rs:607.
- App: `ExactStops.tsx` `onDropStop(r.run, r.runIdx)` sends the row's first copy; unchanged.

## Deletes
- `runs::share_new_end` (folded into `share_ends`).
- The four `same_plat` twin branches in `remove_at`.
- `end_twin`'s copy in wasm/platforms.rs (moved, not duplicated).

## What the player will see
- The x on an exact line's turn stop takes that stop out and the line turns at the next stop instead, keeping that stop's
  platform. Before, it took out only one direction's copy and the line silently lost its route.
- Her 11:26 Tashkent Line 2 loads with its runs joined: the way out is Bukhara St, Mirabad St; the way back ends at
  Bukhara St, where it started (listed as stop 1, the shared start). It routes at load, or its panel shows it broken
  (the new `settle_lines` step).
- Normal lines: a one-way stop that becomes the line's end after a removal keeps a platform the player picked. Today it
  is reset to Auto. Rare.

## Not asked for
None.

## Edit time and derived state
- Edit time: `share_ends` gains two `contains` scans of one line's runs; it runs once per line write and per line at load
  (already). No whole-world scan, no cache skipped, no extra work per preview.
- Derived state: the departing copy of each shared end, kept by `share_ends` alone (as today, now without the two
  bypasses).

## Production files
- `sim/src/track/runs.rs#end_twin#remove_at#share_ends#drop_stops_where#share_new_end`
- `sim/src/track/wasm/platforms.rs#end_twin`
- `sim/src/track/world/load.rs#settle_lines`
- `sim/src/track/runs_tests.rs#*` (new tests appended)
- `docs/track-rules.md`, `docs/test-scenes.md`

## Done command, tests, fixtures
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs` (the load
  path changes; a held save should not move: a line that routes already has joined runs)
- `node trainworld/checks/gates.mjs --change fix`
- Tests (runs_tests.rs, shape from the diagnosis's rebuilt line, probe5.txt):
  - `t7155_turn_stop_removal_keeps_runs_joined`: way out `[A, T]`, way back `[T, N, ..., A]` with T stored on different
    sides in its two copies; removing T by either copy gives way out `[A, N]`, way back `[N, ..., A]`, N's pick kept.
  - Same, symmetric `A B C B A`: removing C gives `[A, B]`, `[B, A]`.
  - `share_ends` on her stored shape (way out `[Bukhara]`, way back starting and ending at Mirabad) joins both ends.
  - The one-stop "other side" state is left unchanged; `t6030_share_ends_one_stop_collapses_same_plat` still passes.
    Removing the stop from `[[A side 0], [A side 1]]` by either copy leaves the other side's copy (the `end_twin` guard).
  - A Pinned one-way stop (`one: true`) that becomes the line's new end through `share_ends` keeps side, place and pin and
    reads `one: false`.
  - Load (a world test beside the load tests): a line saved with joined-able runs and `stops` `[Bukhara]` and no path
    loads with `line_stops` equal to run 0's stations and either a path or `line_broken`.
- Her save, `#[ignore]`, path override by env var as `t6431_boblovespi_joins_meet` does: load tashkent-1126.save; Line 2's
  runs are joined, `line_stops` lists both stations, and it is either ok and running or `line_broken`. Run it with
  `-- --ignored --nocapture`.
- Stop rule: if her save's Line 2 still comes out unjoined, stop and report its stored runs after load.
- Budget: "Trip figures, sim" row, no `--full` (no route moves on a line that routes). No game run.

## Order, estimate, builder
- **First of the four exact-stop landings** (T-7155, then T-7152's three; notes/T-7152-plan.md). T-7152's list numbering
  relies on joined runs, and its unrouted adds must not grow an unjoined line.
- Overlap: none with open trees (t7139 edits `price_slots`; t7112 crossovers).
- About +60/-45 lines. Similar: T-7153 (+51/-22) 19 min; T-6207 (exact numbers, +160/-113). **45-60 min, Gemini Neon.**

VERDICT: simplest that lands in one; storing the copy once is the deeper model but 4+ landings with a save change for
nothing more a player sees.
