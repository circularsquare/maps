I've finished reading the code. The plan is below for the orchestrator to save as `trainworld/notes/T-5677-plan.md`. Nothing was edited, built or run, because this session is read-only. It is written against master fae8503d5, and paths are under `trainworld/sim/src/track/` unless they say otherwise.

# T-5677 plan: older saves convert through one table

## Simplest model and invariant
- **Model:** when an older save is read, its stop data goes into one table that only exists during loading. That data is the one-way stops (`LOS1`), the stand-ins (the per-stop picks) and the platform picks (`LPF1`/`LPF2`).
  - Loading turns the table into runs as its first step after the axis turn (`migrate_runs`), then empties it.
  - Until then, `encode` writes the table back exactly as it was read. That only happens inside `convert_frame`.
  - The three per-line copies (`line_ones`, `line_picks`, `line_plats`) are only ever views of the runs.
- **Invariant:** nothing reads a save's stop blocks except `migrate_runs` (and `encode` before any load), and nothing writes the three copies except from the runs.
- **Why nothing simpler works:**
  - Converting inside `decode` can't work. The conversion needs a derived network and T-5654's axis turn, and both come later (load.rs:35-39).
  - Converting inside `convert_frame` runs before that turn too. That is Carbon's finding, kept in the split plan.
  - Dropping support for older saves loses one-way stops and platform picks. It also leaves T-5861 nowhere to put the old platform slot numbers (her 12-08 input).
  - Keeping the copies as the conversion input, as today, is what blocks T-5678 and T-5680.
- **The order has to change.** Once the stop data moves to the table, `keep_backs` can no longer run before `migrate_runs`. It would judge an older save's returns with empty runs and empty copies. Today's T-5675 close-check gap is the picks-only version of that problem.
  - So `migrate_runs` goes first.
  - A line the save stored no return for takes the partner return as both its run 1 and its stored return. That is what `keep_backs` used to hand it before `migrate_runs` ran.
  - `migrate_runs` stores that offer only when it passes `check_route_with`; otherwise run 1 stays empty and no return is stored, as on master (Opus review finding 3, 12-09: `keep_backs`' open-line branch keeps an existing return without checking it, so an unchecked offer would survive where master stored none). The two checks judge different returns: this one a return the load writes, `keep_backs`' one a return the save stored. Moving both into `keep_backs` would drop modern saves' stored returns on broken open lines (worker t5677, 12-09), so the offer is checked where it is made.
  - `keep_backs` then checks every return against the real runs.
- **Names:** `LoadTable { lines: Vec<SavedStops> }` and `SavedStops { ones, picks, plats }`, on the field `Network::load_table`. Don't add any new name that starts with `old_` or `legacy_` or ends in `_old`/`_new`: `deletes.mjs` (line 16) flags those as rename dodges.

## Rules this enforces
- R18: one stop list per run.
- R22: a player's one-way stop stays pinned through the conversion.
- R44: `autofill` becomes the only stand-in writer at load too, because `old_picks` goes.
- E13 is unchanged. Precedence lines 1 and 2 also apply: picks and stored returns survive.
- No row is added or reworded.

## Steps
1. **net.rs, net/store.rs.**
   - Add `LoadTable` and `SavedStops` (Clone, Default, Debug, PartialEq) and the field `load_table`. It replaces `picks_due` (net.rs:1272-1273, store.rs:118).
   - Doc comment: filled by `decode`; flipped by the axis turn (until T-5861); taken by `migrate_runs`; written back by `encode` while present.
2. **save/decode.rs.**
   - Per-stop picks (:98-120): push into the line's row, sized with `resize_with(id+1)` in the line loop.
     - Code 0 reads as none. The `stored`/`picks_due` logic goes.
     - `set_line` gets `picks: vec![]` (:137). The restore at :136 and :140 goes; :139 stays.
   - `LOS1` (:477-478) goes to `row.ones`.
   - `LPF1` (:797) goes to `row.plats`.
   - `LPF2`: the stand-in filter (:1128) reads `row.picks`, and the dedupe and push (:1132) go to `row.plats`.
3. **save/encode.rs.**
   - New `fn stop_copies(net, l) -> (&ones, &picks, &plats)`: the line's table row if it has one, else the three views.
   - Its three users: the per-stop picks (:105-121, where `due` goes), `LOS1` (:457-461) and `LPF2` (:1126-1139).
   - T-5678 deletes the views half.
4. **world/ops.rs `Turned::stored_line` (:139-149).** It flips the runs (as now) and the line's table row (its `ones`, and its `plats` through `Turned::plat`), no longer the views. Update the doc at :136-138.
5. **perdir.rs.**
   - New `partner_offer(l, stops, path, rules, picks) -> Option<RoutedBack>`, taken from the top of `keep_backs`' `partner` closure (:919-923 and :937-940):
     - none for a line set to run once (`set_once`);
     - `partner_back`, otherwise;
     - none for a loop whose mapped lap leaves a cycle gap.
   - `keep_backs`' closure calls it, then runs its own run-1 comparison and `check_route_with`. Its logic doesn't change otherwise.
   - Delete `keep_old_picks` (:884-896), `old_picks` (:796-812) and `way_station` (:139-143). `way_station`'s only caller is `old_picks`, and `way_group(.., false, ..)` stays because `stand_in` uses it at :790.
6. **save/migrate_runs.rs.**
   - `migrate_runs() -> bool` takes the table (`mem::take`) and returns whether it converted any line.
   - A line with no runs reads its row. A lenient exact line being derived again reads its own views with `ones` emptied; this replaces the network write at :183-185.
   - `derive_legacy_runs` and `_raw` take `&SavedStops`.
     - `rules` becomes `StopRules { ones, plats, vias: line_vias(l), line: Some(l), run: 0 }`, and `picks` comes from the row (:96, :110).
     - They return `(Runs, Option<RoutedBack>)`.
   - At :155: `back = back_run(l)`, else `partner_offer(..)`. A partner return is stored in `line_back` with its run 1.
   - `refresh_line_views` stays at the end.
7. **world/load.rs `reload_with` (:44-50).**
   - New order: `let mut fill_ops = self.net.migrate_runs();` right after `loaded_crossovers.clear()`, then `fill_ops |= self.net.keep_backs();`.
   - The `keep_old_picks` call goes.
   - The existing `if fill_ops { derive }` (:78) then re-judges `line_broken` for the converted lines. The first derive judged them with no runs.
   - Fix the comments at :48-49 and the `turn_old_axes` doc at :187-191.
8. **runs.rs `refresh_line_views` (:857-870).**
   - Also write `line_picks[i] = tidy_picks(&picks_of(runs), line_stops(l), &line_ones[i])`, the same value `set_line` writes (edit.rs:415 after `sync_views`).
   - Drop the `no_runs` skip: no line's copies are input any more.
   - Fix the doc.
9. **bin/realsave.rs.** Delete :522-523 and :827 (`picks_due`). Those lines are built by `set_line` and already carry runs.
10. **Docs.**
    - docs/track-and-service.md:1564-1565: a save from before stored picks gets its stand-ins from the load's settle (R44), not `old_picks`.
    - docs/architecture.md:752: code 0 now means "none stored, read as none".
    - save/frame.rs:10: `picks_due` becomes "an older save's stop blocks (the load table)".
    - Module doc of migrate_runs.rs:2.
    - DECISIONS.md, one line under saves: the T-3960 rule goes; R44 picks the nearest serving station of the complex the same way, and one stand-in writer is simpler.
    - notes/T-5677.md with the Deletes block below.

## Readers, from a search (owner of each)
- **Load table (new).**
  - Owner: `decode` fills it; `migrate_runs` takes it.
  - Other users: `Turned::stored_line` (load-only flip), `encode::stop_copies`, and `decode`'s `LPF2` filter.
  - Today's places it replaces:
    - per-stop picks: decode.rs:98-120, :136-140; perdir.rs:886-895, :913; migrate_runs.rs:110; decode.rs:1128; encode.rs:107-121, :1128
    - `LOS1`: decode.rs:468-484; migrate_runs.rs:96, :110, :184; world/ops.rs:141-144; encode.rs:457-461
    - `LPF1`/`LPF2`: decode.rs:788-802, :1105-1137; world/ops.rs:145-147; encode.rs:1126-1139; migrate_runs.rs:110
    - `picks_due`: net.rs:1272-1273; store.rs:118; decode.rs:118-120; encode.rs:109; perdir.rs:889; realsave.rs:523, :827; frame.rs:10; save/tests.rs:233, :1353-1362, :1423
- **The three copies (shared, not moved).**
  - Owner: the runs, through `LineData::sync_views` (runs.rs:788-820, written at edit.rs:414-420) and `refresh_line_views` (runs.rs:860, called from derive.rs:301 and migrate_runs.rs:189).
  - Readers, unchanged: validate.rs:316; net/paths.rs:298, :438, :464, :478, :483, :620; perdir.rs:678, :731, :913; service/build.rs:126; vias.rs:256, :301; wasm/legs.rs:187; wasm/lines.rs:392, :1333; wasm/route_search.rs:339, :367, :405, :460; wasm/saves.rs:72; world/load.rs:56, :690; legacy.rs:289 (`line_pins`, only from `merge_old_stations`, after migrate); platgoal.rs:264, :286; wasm/links.rs:1261; wasm/onetrack.rs:216; world/impact.rs:47, :80, :370; world/ops.rs:63, :80; net/store.rs:632-634 (`line_data`)
  - Between decode and `migrate_runs`, only the first derive's `check_line` (derive.rs:304) reads them, and step 7's derive re-judges it.
- **Load order.**
  - Owner: `TrackWorld::reload_with`.
  - `keep_old_picks`: load.rs:46 only.
  - `keep_backs`: load.rs:47, wasm/oneleg_tests.rs:1057 (API unchanged).
  - `migrate_runs`: load.rs:50, runs_tests.rs:318.
- **Partner pre-check (new).**
  - Owner: `partner_offer`.
  - Readers: `keep_backs`, `derive_legacy_runs_raw`.
  - `partner_back`'s other caller, `part_back` (paths.rs:478), is unchanged.
- **`decode` without a load, in production:**
  - `convert_frame` (frame.rs:15-25 and :164) writes the table back unchanged.
  - Paste (wasm/copy.rs:153, :345-375) never encodes its clip. Its `set_line` rebuilds the copies from runs, so nothing changes there.
  - `save_points`, `save_stations` and `save_bus_points` (wasm/saves.rs:239, :259, :272) read none of the copies.

## Deletes
symbols: keep_old_picks, old_picks, way_station, picks_due
net lines: <= 0   (non-test source)

## What the player will see
Nothing in normal play. A save made before lines stored each run's stops still loads with its one-way stops, stand-ins and platform picks. That includes a save that first goes through the map-frame conversion older saves get. A line from such a save that never stored a return still gets the same mirrored return as now. The difference is that the return is now checked against the line's real stop list, stand-ins included. A save from before stored picks takes its stand-ins from today's rule, which picks the nearest serving station of the complex as the old rule did. There is no new text and no changelog item.

## Edit time
- `migrate_runs` and `keep_backs` run only when a save loads.
- Lines with no stored return in an older save get one `partner_back` from `migrate_runs`, and `keep_backs` repeats it. That is once per load.
- The only per-edit change: `refresh_line_views`, which runs on every derive and so every edit and preview, now also computes `picks_of` plus `tidy_picks` for each rail line, beside the plats and one-way stops it already computes.
  - The cost is linear in each line's stops.
  - It adds no whole-world scan inside a loop over stops, pairs or lines, and skips no cache.
  - The existing every-line loop goes with the copies in T-5680.

## Derived state
- Nothing new is derived. The table is the save's own data as read, held from decode until the load's first step.
- The three copies stay derived from the runs until T-5680. After this landing they have exactly two writers, `sync_views` (via `set_line`) and `refresh_line_views`.
- These four stop writing them: `decode`, `keep_old_picks`, `migrate_runs`' clear, and the load's axis turn.

## Production files
- Code:
  - sim/src/track/net.rs
  - net/store.rs
  - save/decode.rs
  - save/encode.rs
  - save/frame.rs (doc only)
  - save/migrate_runs.rs
  - world/load.rs
  - world/ops.rs
  - perdir.rs
  - runs.rs
  - sim/src/bin/realsave.rs
- Tests:
  - save/tests.rs
  - runs_tests.rs
- Docs:
  - docs/track-and-service.md
  - docs/architecture.md
  - DECISIONS.md
  - notes/T-5677.md
- Read only: net/paths.rs, wasm/copy.rs, wasm/mend_tests.rs, wasm/exact_tests.rs.

## Done command, tests, fixtures
- **Worker:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`. realsave is a binary and must compile too.
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`. List any line that stops running.
  - `node trainworld/checks/deletes.mjs trainworld/notes/T-5677.md`
  - `node trainworld/checks/line-limit.mjs`
  - `node trainworld/checks/gates.mjs --change refactor`
  - `node trainworld/checks/t1826-saves.mjs`. This is allowed in a tree for save changes; if Neon's allowlist refuses it, the orchestrator runs it at landing.
- **At landing (orchestrator):** one NYC figure diff beside the landing, not blocking it.
  - Reason: `line_picks` after a load now comes from the runs. A save whose stored picks disagree with its runs (old-rule picks carried along since T-3960) can shift part-built returns (`part_back`) and `way_beside`.
- **Existing tests to edit** (they read the copies straight after a decode, so they move to the table):
  - save/tests.rs:222-245: picks read from `load_table.lines[l].picks`; drop the `picks_due` assert.
  - :1117
  - :1178, :1194, :1196
  - :1262
  - :1353-1362 and :1423: drop `picks_due` and assert the row survives the round trip.
  - :1486 and :1510: put the pick in the table row.
  - runs_tests.rs:316-318: fill the row from the views before clearing the runs.
- **Expected to pass unchanged:**
  - exact_tests.rs:1275-1282: the byte-identical save after a stripped load needs step 8's picks.
  - t4910 :1054: decode then encode is still byte-identical, because the table is written back.
  - mend_tests.rs:96-117
  - The T-5600 fixture tests
- **New tests, in save/tests.rs:**
  - `t5677_older_save_keeps_its_stops_through_load`. Two scenes; each is saved, has `LRS1` cut off with `strip_lrs1` (:10), and is loaded as at exact_tests.rs:1276-1279. Each must come back with the same `stand_in_of`/`plat_of`, a running line and an empty `load_table`.
    - Stand-in and platform pick: copy the setup at save/tests.rs:986-1041. Set `line_back[l] = None` before encoding, then also assert a stored return after load. This is the close-check fix.
    - One-way stop: `scenes::double_line()` (wasm/tests/scenes.rs:115) plus `a.one_way_stop(line, mid)` (wasm/lines.rs:455). Mid must come back as a Pinned stop in one run, on the same side.
  - `t5677_frame_conversion_keeps_an_older_saves_stops`. Take the first scene's stripped `encode` bytes and convert them to Lcc and back to Merc, as in t5395 (:1394-1408).
    - The decoded table rows must equal those of the direct decode.
    - The load must equal the direct load.
- **Helpers:** `stand_in_of`, `plat_of` (wasm/tests/util.rs:90, :102).
- If a shape doesn't reproduce in 2 runs, stop and report the shape that's needed.
- **Budget:** "Trip figures, sim", without `--full`. Routes and capacity only move on loads of older saves.

## Estimate and builder
- Similar finished work, launch to landing:
  - T-5676 load pass: 52 min
  - T-5668 load fill: 53 min
  - T-5662 returns on load: 93 min
  - T-5654 load fix with a save-level bump: 107 min
  - T-5729 save flag plus migration: 111 min
- T-5677 is about +130 / -150 lines including tests: **80-90 min, Gemini Neon, flagged.**
- **Fallback split if it runs long.** If the worker reaches 60 minutes without starting the table:
  - It lands steps 5-7 alone: the order and the partner fallback, still reading the copies. That stands on master by itself and closes the T-5675 close-check gap.
  - It files the table (steps 1-4 and 8-10) as the rest of T-5677.
  - The table can't land alone: with `keep_backs` still before `migrate_runs`, older saves would load worse than today.

## On the edge, and gaps
- `stop_copies` has two sources, the table while present and the copies otherwise. That only exists until T-5678 deletes the copies half.
- `migrate_runs` storing a partner return exists only because `keep_backs` still exists. If the load's writer fill ever replaces `keep_backs`, the fallback goes. That isn't filed; the worker's report can offer it.
- An older-save line whose stored return fails today's check derives run 1 from that return first. Then `keep_backs` swaps in the partner return, and `settle_lines` moves run 1's Auto stops onto it. Today the swap happened first. The end state is the same except for a player's one-way stop on run 1, which the writer reroutes.
- A both-ways ring saved with no lap 1, whose partner lap then fails the check, keeps that lap as run 1 with no stored return. It runs once, as today: `back_run` is None, and `ones_of` skips a closed run 0.
- Two older gaps this landing doesn't change:
  - An older save's platform pick becomes an Auto stop. `derive_legacy_runs` pins only one-way stops; that was T-5416's choice.
  - Pasting an older clip still loses its one-way stops and picks, because `set_line` autofills. T-5861 plans that clip's conversion.
- **For T-5861:** it adds the old platform slot numbers per station to `LoadTable`, and replaces `Turned::stored_line`'s row flip with its own conversion. That conversion runs after the first derive, where `turn_old_axes` runs now, so before `migrate_runs`.

No question for Anita.

edit time ok
derived state: none new
visible: nothing in normal play
VERDICT: PASS (plan ready for Neon)
VERDICT: simplest
