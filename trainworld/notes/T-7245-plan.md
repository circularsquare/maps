# T-7245 plan: train lines drop their stops at BRT stations on load

**Call made mid-build, 12-20 13:17 (orchestrator, to t7245):** review findings: trainworld/notes/T-7245-review.md (Opus, two fixes, no plan change): derive stops with sync_stops instead of the hand-written retain/dedup/loop close, and clear the dropped station from d.only. Fix them, then finish the remaining steps: full agent_cargo.py test (--full), agent_cargo.py wasm, held-saves.mjs, the changelog item (--fix), and gates.mjs --change fix. A failing test: fix your own code and keep going; ask before you change a test's expected result, loosen a check or change a rule. Then report.

**Call before launch (orch 12, 12-20):** ferry ports too. Her answer to a-2026-12-20-37: "yes for train ine at ferry port". A train line's stop at a ferry port is dropped on load in the same place, and the existing test that keeps such a stop is reversed. Also decided: no load message; a line whose only stop was dropped loads with no stops (not deleted).

Written 12-20 against master d853138c7 (T-7206 landed). Paths are under `trainworld/sim/src/track/` unless they start with `app/`, `docs/` or `checks/`. Nothing here was run.

**Goals:** none made less true. Track 3 ("Trains run only on the track you can see") gets truer. No refusal or rollback is added. Track 6 lists picks that stay through edits; a stop is not in that list, and a load is not an edit. The only path a load replaces is an empty one, so no picked waypoint moves.
**Differs from her words:** no, with one note for the orchestrator. Her answer is about BRT stations. Ports are the same kind of stop (T-7206 refuses both through `Network::trackless`), but dropping them changes an existing test's expected result, so ports wait under "Not asked for". Until she answers, the build drops BRT stops only.
**Which load repair:** the brief points at the load repairs that already fix old-save lines. There are two: `TrackWorld::reload_with(load)` (world/load.rs: fills unserved runs, keeps returns, lays old loops) and the "line repairs" block in `TrackApi::load` (wasm/saves.rs: `reroute_against_ways`, `stop_every_pass`, `reroute_off_passing_sides`). This goes in the first one, inside its existing per-line loop. The reasons are under "Why nothing simpler works".

## What a pre-T-7206 save holds
- In 0.5.0.4, a stop click at a BRT station went `add_stop_with` → `best_runs` (only ports refused) → `refuse_no_insert` → `finish_stop_click(NoRoute)` → `commit_unrouted`. The line was saved with the BRT stop in its stops and runs, an empty path and no return (`unrouted`, wasm/platforms.rs).
- On load today, nothing routes a line with an empty path. `settle_lines` skips it (`invariant_line` needs a path), and `relay_load_lines` keeps only lines that pass `check_line`. So the line stays broken until the player edits it, and any edit that keeps the stop is refused `BrtStop`.
- A line whose only stop is the BRT station passes `check_route_with` (fewer than 2 stops and no path is fine). It loads unbroken but holds the stop.

## Simplest model and invariant
- **Invariant: a loaded save has no train or tram line with a stop at a BRT station.** The same rule T-7206 enforces at every stop edit now also holds at load. Together they make it always true, so nothing after load needs to repair it again.
- **One owner:** `TrackWorld::reload_with` with `load` set. Every way of opening a save passes through it once: `TrackApi::load` through `TrackWorld::opened`, and `TrackWorld::new`/`loaded` (tests, `realsave`, bench). It runs before anything judges the line: `running_before_repairs`, `lines_before_repairs`/`undo_worse`, the return fill, `settle_lines`, `relay_load_lines`.
- **No save level gate.** The step is a no-op on any save made after T-7206, so it runs on every load. That needs no level bump, and a beta save at any level is covered.
- **Why nothing simpler works:**
  - **Leave the stop and let the player take it off** (T-7206's choice). She said no on 12-20.
  - **Put it in `stop_every_pass`** (the "line repairs" block in `TrackApi::load`). That block runs after `lines_before_repairs`. `undo_worse` puts a line back whenever its pinned stops differ, and every stop on an exact line is pinned, so an exact line would get its BRT stop back. The block is also reached only from `TrackApi::load`, so `TrackWorld::new` loads (the T-7206 test, realsave) would still keep the stop: two load paths that disagree. And nothing in that block routes a line with no path.
  - **Drop the stop and leave the path empty.** The line keeps a "no route" break that only a player edit clears, and she asked for the line to work.
- **Track rules: 0 rows added, 0 removed.** This is a load repair for a bug fix. The rule lives in docs/track-and-service.md, where one clause changes.

## Changes
- **world/load.rs `reload_with`**, the first per-line loop (the one that calls `serve_unserved`, after `migrate_runs`):
  - Under `load`, check every rail line before the existing `line_exact` skip: alive, not bus, not ferry, exact or not. If its stops or the `serves` of any run stop name a BRT station (`Network::is_brt_station`), call the new helper below.
  - Exact lines then skip `serve_unserved` as they do today.
- **world/load.rs, new `TrackWorld::drop_brt_stops(&mut self, l) -> bool`.** It sits beside `reload_with`, so the ports question changes one predicate in one place.
  - It removes the station from `d.stops` and every run stop that serves it from `d.runs[0]` and `d.runs[1]`. It clears `d.back`.
  - **If the stored path is empty and 2 or more stops are left:** it routes once with `CycleInput::on_track`. It keeps the route only where `check_route_with` passes, the same test the return fill in this function already uses. A kept route also goes on `load_routed`, so `relay_load_lines` places its turnbacks as it does for other lines routed on load.
  - **If the stored path is not empty:** it leaves the path alone. `settle_lines`' existing `stops_off_path` reroute handles it after the derive.
  - It writes the line with `set_line` and sets `fill_ops`, so the loop's existing single derive covers it.
- **docs/track-and-service.md**, the `NoTrackStop` paragraph: "a save that has one still loads it unchanged" becomes: a save's BRT stop on a train or tram line is dropped when it loads, and a line left with no route is routed again on its track where that works; a port stop still loads unchanged.
- **Changelog:** one `--fix` item, area lines, with `--note "follows T-7206"`: "A train line saved stopping at a BRT station drops that stop when the game loads, and runs again where its track allows."

## Deletes
- The clause "a save that has one still loads it unchanged" (for BRT) in docs/track-and-service.md.
- The "kept, not broken" and refused-`set_stops` assertions of `a_saved_train_line_with_a_brt_stop_loads_and_can_drop_it`. Her 12-20 answer reverses them, and the test is rewritten below.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `reload_with` | world/load.rs:25 (`opened`), :31 (`reload`, load false); wasm/saves.rs:260 (old station ways, second pass is a no-op); wasm/tests/util.rs:155 | world/load.rs |
| `opened` / `loaded` | world/load.rs:14; wasm/saves.rs:247 | world/load.rs |
| `Network::is_brt_station` | net/store.rs:701 (def); bus.rs:579, :617, :619; service.rs:486; service/build.rs:616; wasm.rs:617; wasm/bus.rs:410-416 | net/store.rs |
| A loaded line's stops, written on load | world/load.rs:63-70 (`serve_unserved` loop), :79-128 (return fill, `load_routed` at :90), :259 `settle_lines`; wasm/saves.rs:43 `stop_every_pass`, :64 `reroute_against_ways`, :118 `reroute_off_passing_sides`; wasm/mend.rs:189 `relay_load_lines` (fed `load_routed`, saves.rs:312) | world/load.rs `reload_with` for the BRT drop |
| Tests of the old behaviour | wasm/bus_tests.rs:1774 (BRT, rewritten); wasm/ferry_tests.rs:360 (port, unchanged) | |
| The doc clause | docs/track-and-service.md:495 | |

## What the player will see
When a save loads in which a train or tram line stops at a BRT station, the line comes back without that stop. If its other stops have a route on the track as built, it runs again with its saved trains. That is the usual case, since the line ran before the BRT stop was clicked in. If they don't, the line stays broken as before, minus the BRT stop, and the next stop edit routes it as any edit does. A train line whose only stop was the BRT station loads with no stops. No message appears. The update card only shows when a 0.4 save converts, and 0.4 had no BRT stations, so it can't come up there. Bus and BRT lines, and train lines stopping at ferry ports, load as before. No new player text.

## Not asked for
- **Ports too?** A train line saved stopping at a ferry port is the same kind of stop, and T-7206 refuses it the same way. Dropping it on load is a one-word change in `drop_brt_stops` (`trackless` for `is_brt_station`, renamed `drop_no_track_stops`). It reverses ferry_tests.rs `a_saved_train_line_with_a_port_stop_loads_as_it_was`. I'd say yes.
- **A note when the load drops a stop?** It would name the line and the station. It would need the update card to show on loads that aren't 0.4 conversions. I'd skip it: there is one known report.
- **A train line left with no stops:** keep it, or delete it on load? I'd keep it. Deleting a player's line is a bigger step than dropping one stop.

## Edit time and derived state
- **Edit time ok.** The work happens at load only: one check per stop inside a loop over lines that already exists, plus one `on_track` for each line that had such a stop (none on a post-T-7206 save). Nothing runs per edit or preview, and no cache is skipped.
- **Derived state: none.** The station's kind (road) is stored, and the drop writes the line's stored stops once.

## Production files
- trainworld/sim/src/track/world/load.rs#reload_with#drop_brt_stops
- trainworld/sim/src/track/wasm/bus_tests.rs#a_saved_train_line_with_a_brt_stop_loads_and_can_drop_it
- trainworld/docs/track-and-service.md

## Tests, done command, fixture
- **Fixture:** wasm/bus_tests.rs, as `a_saved_train_line_with_a_brt_stop_loads_and_can_drop_it` builds it: `rail()` for a built train line, a BRT bus line, `add_brt_station`. Load through the game's path, `a.load(&a.save())`, as bus_tests.rs:105 does.
- **Rewrite that test as `a_saved_train_lines_brt_stop_is_dropped_on_load`.** It must show:
  - **(a)** A line written raw with stops `[st[0], brt, st[1]]`, empty path, no return (the shape `commit_unrouted` left) loads with stops `[st[0], st[1]]`, passes `check_line`, and its service is running.
  - **(b)** The one-stop line `[brt]` loads with no stops and unbroken.
  - **(c)** The BRT bus line still stops at `brt`.
  - **(d)** After the load, no line that is not a bus or ferry line has a stop where `is_brt_station` is true.
- **Saves:** no held save or library save is known to have such a stop. held-saves/reference.json and docs/test-scenes.md never mention BRT. The one 0.5.0.4 report (1797717541, notes/brt-questions-2026-12-19.md) has no save on disk. So the test above is the fixture, and the held-saves check only confirms that nothing else moves.
- **Stop rule:** stop and report if any of these happens:
  - ferry_tests.rs `a_saved_train_line_with_a_port_stop_loads_as_it_was` changes result (unless she said yes to ports);
  - the held-saves check shows any line change against its pins;
  - (a) loads routed but not running.
- **Done:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs`. world/load.rs is a load-path file, so gates.mjs asks for it.
  - `node trainworld/checks/gates.mjs --change fix`
- **Budget:** "App logic": no game run is needed beyond the held-saves check, and no benchmarks. Routes and capacity don't move on any save without such a stop.

## Estimate
- Similar: T-7206 (+52/-43, 46 min launch to landing, Neon), T-7194 (a load repair in wasm/saves.rs, +86/-2, 76 min).
- About 20 lines in load.rs, 35 in the test, and 1 doc clause: **about 45 min, Gemini Neon**, one landing. Add about 10 min if she says yes to ports (the predicate and the ferry test).

VERDICT: simplest
