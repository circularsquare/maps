Size: about 60-75 min, one landing (or none: see the top)

# T-6411 plan: a constructed bus line never runs over a planned busway

Read-only plan against master 3e9921a6c (T-7191 landed). Paths are under `trainworld/sim/src/track/` unless they start with `app/`, `docs/` or `trainworld/`.

## For Anita first: her pick is already in the game (9c)

Her 12-19 pick, "constructing it builds the busway", is what T-6427 built on 12-13 and shipped in 0.5.0.2 ("Constructing a bus line also constructs the planned busway it runs on. Until then the line waits."). The task's Context is from before that: `line_constructed` now checks the busways a route was drawn along (`net/paths.rs` `line_constructed_with`), and Construct builds them (`wasm/links.rs` `line_parts`). A line drawn on 0.5.0.2 or later can't run over a planned busway.

What's left is the case T-6427's plan left out on purpose, in its point 7, which she approved ("6427 looks good"): **bus lines drawn before 0.5.0.2 carry no busway marks, so they still run over a planned busway** (the Discord bridge report was this kind of line), until the player redraws that stretch. The same lines also miss T-7191's busway upkeep share, and a busway's panel doesn't list them (T-7169).

- **Simplest: close T-6411 as done by T-6427.** Nothing to build. Old lines stay as she approved on 12-13.
- **If she wants old lines fixed: the plan below.** One load step fills in the missing marks once. It can only find them by distance, and T-6427's design said "never guessed from distance". It is limited to lines saved before this update, but it carries one known mistake: an old line on a road right beside a planned busway (a median busway, within 8 m and running the same way) is held too.

Goals (9b): no goal gets less true. Track 3 ("Trains run only on the track you can see") gets truer for buses. No refusal or undo is added.

## Simplest model and invariant

**Invariant (unchanged from T-6427, now on every save):** a bus line runs exactly when `Network::line_constructed(l)` is true: its route is built, and so is every busway piece under its `K_BUSWAY` stretches. Construct builds those pieces. The route's stored bits are the only record of "this line uses this busway". They feed running, Construct, the busway's line list and upkeep shares.

**The gap is missing stored data, so the fix stores it.** Saves below the new level `save::BUSWAY_MARKS_LEVEL` get their marks once on load: on each bus line whose route has no `K_BUSWAY` bit, each `K_ROAD` stretch where a sample matches a live busway gets the bit. The match uses `Busways`' existing 8 m and 30 degree test (`BUSWAY_MATCH_M`, `BUSWAY_MATCH_DEG`), the test that already gives those lines busway speed. After that the marks are saved by the existing `LBS2` block, and nothing derives them again.

**Why nothing simpler works.** The bits can't be added from the save's level alone. The last level before 0.5.0.2 is 93 (T-6363), which 0.5.0.1 and 0.5.0.2 share, and every save re-saved since then is at 94 or above with its old unmarked lines still in it. So every save below the new level is converted, and only lines with no mark at all, since a route drawn on 0.5.0.2 or later is marked wherever the router took a busway. The release stamp in the save header (T-6353) has the same problem: it records the release that last wrote the save, not when each line was drawn. Checking at run time instead of storing ("treat unmarked stretches as marked") would undo T-6427 point 5 for every new line.

**Track rules: 0 rows added, 0 removed.** R56 already says "A line stays planned until ... its bus route and drawn busways, are built". The load step only makes old saves meet it. R103 (saved and loaded games stay the same) is about saves from the current build, and old saves are tested only for conversion (CLAUDE.md, her 12-14). The R56 test column adds the new test.

## Changes

- **bus.rs:** take the per-stretch sampling out of `route_busways` into one helper, `busway_samples` (a stretch's samples at most `SAMPLE_M` apart, with the heading and the matched piece `Busways::nearest` gives). `route_busways` calls it, with unchanged behaviour. The new step calls it too, so both use one rule for "this stretch lies along that busway".
- **net/paths.rs:** new `Network::mark_old_busways()`, next to `bus_busways`. It does nothing when no live busway exists (`live_busways`) or no bus line does. Otherwise it takes `self.busways()` once. For each `line_bus` route whose kinds have no `K_BUSWAY` bit, it ORs `K_BUSWAY` into the kind ending each `K_ROAD` stretch where `busway_samples` matches a piece. Straight stretches (no `K_ROAD`, from before T-2451) are left alone, because no router took them along a busway. Planned lines are marked too, so their Construct builds the busway.
- **save.rs:** `pub const BUSWAY_MARKS_LEVEL`, the level the new `save-levels/T-6411.level` file makes (104 if no other level lands first; at rebase, the worker sets it to the tree's `LEVEL`), with the `const _: () = assert!(LEVEL >= ...)` beside it, as `MET_PAIRS_LEVEL` has. Doc line: saves below it get their bus routes' busway marks once on load (no new bytes).
- **trainworld/sim/save-levels/T-6411.level:** first line "bus routes below this level get busway marks once on load (no new bytes)". No `blocks:` line.
- **wasm/saves.rs `load`:** `if level < save::BUSWAY_MARKS_LEVEL { self.w.net.mark_old_busways(); }`, beside the `MET_PAIRS_LEVEL` heal and before `self.w.rebuild_service()`, so the first service build already holds those lines. `touched.everything()` and `kept.everything()` are already set there.
- **Docs:** docs/track-and-service.md, Busways paragraph: one sentence ("Routes saved before level `BUSWAY_MARKS_LEVEL` get the bit once on load on each road stretch that runs along a busway (the speed test); routes that already carry one are left alone"). In the "Saves" line, "absent on older routes" becomes "filled in once on load for older routes". docs/track-rules.md R56: the test column adds the new test.

## Readers, from a search (one owner each)

- `K_BUSWAY` bit in `BusRoute.kinds`. The owner is the stored route. Its writers are the app router (`app/src/map/roadGraph.ts:194` `stretch`, thinned at `:891` `thinFlagged`, written by `app/src/map/busDraw.ts`) and, new, `mark_old_busways` for old saves only. Readers: `bus.rs:50` (`route_busways`), `net/paths.rs:154` (`bus_busways` early out), `wasm/kept.rs:459` (kept-check key), `net/store.rs:862` (route hash), `save/blocks/early.rs:139` (write) and `:172` (read, `BusRoute::new`), `wasm/bus.rs:42` and `:60` (set from the app), `wasm/bus.rs:284` (sent to the app, read back at `app/src/map/busDraw.ts:256` so legs left alone keep their bits).
- `bus_busways` / `route_busways` (owner `net/paths.rs:152`, `bus.rs:47`): `net/paths.rs:167` (`line_constructed_with`), `service/build.rs:695` (`build_bus` running), `wasm/links.rs:239` (`line_parts`: Construct and its price), `wasm/money.rs:382` (upkeep share, T-7191), `wasm/kept.rs:313`, `wasm/bus.rs:288` (a busway's line list, T-7169), `wasm/bus.rs:348` (`bus_quote`, drawn points, not affected).
- Load-heal level gates (owner `save.rs`): `wasm/saves.rs:263` (`MET_PAIRS_LEVEL`, the pattern copied), `save.rs:473`.

## Deletes

- docs/track-and-service.md "Saves" line: the clause "absent on older routes" (replaced).
- No code goes: `route_busways`' loop moves into `busway_samples`.

## What the player will see

Loading a game saved before this update: a bus line that was running over a busway that isn't built yet (a planned busway bridge, say) now shows as planned. It is drawn as a blueprint, its hover says "Not running yet", and its panel shows "Construct for $X", with the busway pieces in $X. Pressing Construct builds the route and the busway together, and the buses run at busway speed. Old bus lines on busways that are already built keep running. They now appear in the busway's list of bus lines and pay their share of its upkeep, with no road upkeep on those km, as lines drawn since 0.5.0.2 already do. A Profit figure on such a line moves a little. An old line on a road right beside a planned busway (within 8 m, same way) is held as well, because the game can't tell it apart from one on the busway. Constructing the busway, or redrawing that stretch of the line, ends it. Games saved from now on see no change. No new strings.

## Not asked for

- When a load holds old bus lines like this, show one notice listing them ("Bus 3 and Bus 7 run over busways that aren't built yet. Construct them to run again.")? Without it, the lines quietly turn into blueprints on load. Not in the build unless she says yes.

## Edit time and derived state

No edit or preview work is added: the step runs once, inside load, and only for saves below the new level that have a busway and a bus line. It samples each unmarked line's road stretches every 10 m or less against the cached `Busways` grid (`self.busways()`, one build), with no whole-world scan inside a loop over lines. Derived state: none new. The marks are stored data, saved by `LBS2`. The level gate makes sure the step never runs on a save this build wrote.

## Production files

- trainworld/sim/src/track/bus.rs#route_busways#busway_samples
- trainworld/sim/src/track/net/paths.rs#mark_old_busways
- trainworld/sim/src/track/save.rs#BUSWAY_MARKS_LEVEL
- trainworld/sim/src/track/wasm/saves.rs#load
- trainworld/sim/save-levels/T-6411.level
- trainworld/sim/src/track/wasm/bus_tests.rs#t6411_old_routes_get_their_busway_marks_once
- trainworld/docs/track-and-service.md (Busways paragraph, Saves line), trainworld/docs/track-rules.md (R56 test column)

## Tests and done command

- **Fixture:** copy `t6427_a_bus_line_needs_the_busway_it_was_drawn_along` (wasm/bus_tests.rs): its `plan`, `route`, `add`, `time` and `want`. It also shows the old-save shape: an unmarked `route(y, 0)` over a planned busway, constructed with `construct_line`, runs today. Load at an older level with `set_load_level`, as `wasm/mend_tests.rs` does with `MET_PAIRS_LEVEL`.
- **New test `t6411_old_routes_get_their_busway_marks_once`** must show:
  1. Saved and loaded at the current level, an unmarked constructed line over a planned busway keeps its kinds and still runs (no change for this build's saves).
  2. The same bytes loaded at `BUSWAY_MARKS_LEVEL - 1`: its road stretch carries `K_BUSWAY`, the line is not running, and `line_build_cost` includes the busway's blueprint price. `construct_line` builds every busway edge, and the line runs at `want`.
  3. In the same old load, an unmarked line on a road with no busway near keeps its kinds and runs, and a line that already has a `K_BUSWAY` bit keeps its kinds exactly.
  4. Saving after the old load and loading at the current level keeps the marks.
- Existing tests that must pass unchanged: `t6427_...`, `a_busway_costs_runs_buses_at_its_speed_and_saves`, `a_bus_line_pays_its_share_of_the_busway`, and `save/tests.rs` `every_written_block_is_listed_and_counted_in_the_level`. If one fails, stop and report.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `node trainworld/checks/held-saves.mjs` (the change touches the load path; her held saves must load with the routes pinned, and any save with busways and bus lines is named in the report with the lines it held), then `node trainworld/checks/gates.mjs --change fix`. No app files, so no WASM build or game run is needed. Budget row "Trip figures, sim" (no `--full`). No NYC figure diff: the real save has no busway.
- Changelog, bus area, `--fix`: "Bus lines from older saves that run over a planned busway wait for it to be built, and pay their share of built busways' upkeep."

## Estimate

About 35 production lines in the sim, 1 level file, 45 lines of test, 3 doc lines. Similar landed sim fixes: T-7169 (+28/-11, a busway lists its bus lines) took 72 min launch to landing. T-6427 (+166/-103) took one evening across the sim and the app. **About 60-75 min, Gemini Neon** (track work; the brief settles every call, and the load step copies the `MET_PAIRS_LEVEL` heal).

VERDICT: simpler exists: close T-6411 as done by T-6427, which already built her pick for every line drawn since 0.5.0.2. The plan above is the simplest way to also fix lines from older saves, if she wants that despite the median-busway mistake.
