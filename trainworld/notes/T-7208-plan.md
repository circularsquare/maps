# T-7208 plan (with T-7215): a bus line says why it skips a BRT station, and a Manual line may stop at a station twice

**Call made mid-build, 12-20 04:15 (orchestrator, to t7208):** Review findings: C:/Users/anita/projects/maps/trainworld/notes/T-7208-review.md (Opus, FAIL with one PLAN CHANGE). Mid-build calls, decided by the orchestrator: (1) the app's 'already a stop' check in busStops.ts is 'same point' (under 1 m from the pass's route point), not 200 m: a stop and its pass's route point come from the same s. Add a check that goes through pick, not only set_bus_stop, for adding a stop on a second pass 150 m away. (2) On a closed route, the gap between passes is measured around the loop, min(d, len - d), in passes_within's merge (with one wrap check merging the first and last entries) and in hand_stops' same_pass; the anchor check becomes the same around-the-loop gap. Add a test for a station near a loop's closing corner getting one entry. (3) Boarding-only and disembarking-only marks stay keyed by station: say in docs/track-and-service.md 6.7 that both passes share them. Then run your full tests (agent_cargo.py test), agent_cargo.py wasm and your planned play.mjs run with one screenshot of the skip note into artifacts/trainworld/review/, npm run check, i18n.mjs, gates.mjs --change fix, add your changelog items, and report. As always: ask before changing any test's expected result, loosening a check or changing a rule beyond these calls.

Written 12-20 against master b6f80469a (T-7191 landed; T-7206 building in t7206, not touched here). Paths are under
`trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Nothing here was run.

**One landing for both.** T-7208 and T-7215 change the same thing: what `bus::reach` hands back about the stations along
a route, and its one path to the app (`Plan::reach` -> `bus_reach` -> `ClockBus.reach` -> `busStops.ts`). Planned apart,
two workers would reshape that interface twice. notes/T-7215-plan.md points here.
**Goals:** none made less true. No refusal, rollback or undone edit is added. Track 6 ("anything you pick stays"): a Manual
stop placed near a station's second pass on an old save becomes that station's stop, moving at most 200 m along the
road to where the route passes nearest the station. That is the existing Manual rule (a placed stop within 200 m of a
station the route reaches is its stop; her 12-14 "the existing stop can just use the brt station"), now applied to each pass.
**Differs from her words:** her 12-19 yes was to "a warning", form not set. This plan shows it in two places: a note under
the bus panel's Stops heading (Auto and Manual), and a line in the Manual stop tag. T-7215 is as she said: Manual only, 1 km.

## Simplest model and invariant
- **Invariant: `bus::reach` is the one place that decides, for each pass of a route by a station within 200 m, whether a
  stop can be there, and if not yet, what is still to build (`why`). On a Manual line a station has one entry per pass at
  least 1 km apart along the road; on Auto and spaced lines one entry per station, as today.** Stops, the panel note and
  the Manual tag all read that one list. Nothing is stored; `Plan` is already worked out again on each edit.
- `why` is two bits, read from stored state inside `reach`: 1 the BRT station is in the blueprint (on a constructed
  line, `built_only`), 2 the line's BRT lanes are in the blueprint (`Network::brt_bp`). 0 means a stop can be there.
  A plain line (not on BRT, lanes neither built nor in the blueprint) still leaves BRT stations out entirely, and a
  constructed line still leaves out unbuilt train stations: neither is a "yet" (see Not asked for).
- Passes: one walker, `Poly::passes_within(x, y, within, sep)`: the nearest point of each run of stretches within
  `within` metres, runs closer than `sep` road metres merged into the nearer one. `reach` calls it with 200 m and
  `sep` = `REPASS_M` (1,000 m, her number) on a Manual line, infinity otherwise (which is exactly today's one nearest
  pass). A route that loops back keeps `project_passes` (three passes) as today, on any rule.
- **Why nothing simpler works:**
  - The app working out the reason (station built? lanes in the blueprint?) would be a second copy of `reach`'s filter
    and its 200 m projection, and would drift. `reach` already looks at every station; today it just drops these.
  - T-7215 in `hand_stops` alone (a click near a second pass looked up against the station again) is a second station
    lookup beside `reach`. With one entry per pass, `hand_stops`' existing nearest-entry lookup needs no new case.
  - Same pass by place, not by id: `hand_stops` drops a station repeated as the stop before or as an end by id today.
    By id, a Manual stop near the second pass of a station that is also the stop before would vanish on load; by pass
    (same station within `REPASS_M` along the road) it stays. One rule for all three checks.
- **Track rules: 0 rows added, 0 removed.** Bus stop rules live in docs/track-and-service.md 6.7, not the rules table,
  and `bus/` and `wasm/bus_tests.rs` are buses modules to checks/track-rules.mjs (`UNKEYED`), so no row names the tests.

## Changes
- **bus.rs**
  - New `pub const REPASS_M: f64 = 1000.0` beside `HAND_GAP_M`, and `pub struct Reach { node, s, why }` with the two bit
    consts. `Plan::reach` becomes `Vec<Reach>`: the entries `plan_by` keeps (after the loop's anchor is taken out) plus
    the skipped ones, in road order. Its doc says so.
  - `Poly::passes_within` (new), and `Poly::near_passes` becomes a call to it (`within` = nearest + `NEAR_PASS_M`,
    `sep` 0), so the stretch walk exists once.
  - `reach(net, poly, l, built_only, sep)`: reads the line's BRT state itself (`is_brt`, `brt_bp`), so callers pass
    no booleans. A station with a `why` skips the 100 m merge (only stoppable entries merge, as today) and is returned
    beside the rest. `plan_by` keeps `why == 0` in `kept`; `theirs` (the crossing check) filters `why == 0`.
  - `plan_by`: `sep` from the rule (Hand: `REPASS_M`, else infinity). On a loop the anchor's entries go only within
    `sep` of either end (all of them under infinity, so Auto loops are unchanged).
  - `hand_stops`: the first, last and previous-stop checks treat a station as the same stop only within `REPASS_M`
    along the road.
  - `lines_touched`: a constructed line on BRT or with lanes in the blueprint (`brt_any`) is touched by any station
    change near it, not only built ones, so a blueprint BRT station added beside it shows in its note at once.
- **wasm/bus.rs**
  - `bus_reach`: every entry, 6 numbers: node, station x, y, the route's point for that pass x, y (`at_road(s)`), why.
    Its doc says so.
  - wasm/bus_tests.rs `stops_by_hand_clear_the_automatic_ones_and_keep_through_undo_a_redraw_and_a_save`: its
    `bus_reach(b).len() / 3` becomes `/ 6` (row width only; the claim, one entry per station, is unchanged).
  - `bus_stop_edit`: the `first_off` start check takes the entry's own `s` (why 0 only) in place of projecting the
    station again.
- **app/src/workers/protocolState.ts `ClockBus.reach`**: each entry is a pass: node, the route point (x, y, lng, lat) and
  `why`. Filled for every bus line, not only Manual ones (a few numbers a line).
- **app/src/workers/clockDemand.ts `busRow`**: reads 6 a row; `reachAt` (a station stop's `at`) keeps the station's own place.
- **app/src/map/busStops.ts**
  - `load`: `reachOn` takes each entry's route point as sent (no `nearestOnRoute` for it) and keeps `why`.
  - `pick`: the nearest stoppable entry within 200 m snaps as today; else the nearest skipped one gives the tag its name
    and `why`, with no snap (the click still adds a plain stop where clicked, which becomes the station's once built).
    "Already a stop" compares by place: a stop at that station within 200 m of this pass's point, not any stop at it.
  - `hover`: a `why` adds the `stopMarkers.busSkip` line after the name.
  - `load`'s `lastOne` (a loop's last stop between, shown as an unremovable end): today `place` keys a station stop by
    node, so a closed Manual loop whose two inner stops are two passes of one station reads as one stop and marks both
    unremovable. Key a station stop by its own point on the route (as plain stops are), so two passes are two places,
    the same rule as `hand_stops`.
- **app/src/ui/inspector/BusInspector.tsx**: new `SkippedStations` under `StopsHead` (not on a ferry): the skipped
  stations once each, as up to two `note muted` lines, one per bit (a station with both counts in both). With more than one
  station the line's hover lists their names.
- **en.json, context.json**: the three new keys below. Other languages through the l10n pass.
- **docs/track-and-service.md 6.7**: "Stops by hand" and "Looping back" (a station passed twice at least 1 km apart
  along the road is a stop on each pass, Manual only; replace "stations still take the one nearest pass"); "BRT
  stations" (a constructed line that passes one it can't stop at yet says why in its panel and Manual tag).
  **docs/ui-building.md** "Stop spacing" (the note) and "Manual" (the tag line; the snap on each pass).
- **Changelog**, two items, area buses: "A constructed bus line says which BRT stations it skips until they or its BRT
  lanes are built." and "A Manual bus line can stop at a station on both passes when they are at least 1 km apart."

## Deletes
- `Poly::near_passes`' own stretch walk (it calls `passes_within`).
- The `if (hand)` around the reach rows in `busRow`.
- `nearestOnRoute` for reach entries in `busStops.ts` `load` (it stays for other lines' stops).
- The id-only same-station tests in `hand_stops` and the station re-projection in `bus_stop_edit`'s start check.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `reach` | bus.rs:519 (def), :729, :806; bus/tests.rs:391 | bus.rs |
| `Plan::reach` | bus.rs:302 (def), :895; wasm/bus.rs:209, :266 | bus.rs `plan_by` |
| `bus_reach` | wasm/bus.rs:264 (def); app/src/workers/clockDemand.ts:698, :701, :726-729; app/src/wasm/track/sim.d.ts:405 (generated) | wasm/bus.rs |
| `ClockBus.reach` | app/src/workers/protocolState.ts:464 (def); clockDemand.ts:724-736, :773 (ferry, empty); app/src/map/busStops.ts:145 | protocolState.ts |
| `project_passes` | bus.rs:369 (def), :494, :532, :622; bus/keep.rs:49 | bus.rs `Poly` (unchanged) |
| `near_passes` | bus.rs:378 (def), :620 | bus.rs `Poly` |
| `hand_stops` | bus.rs:666 (def), :836 | bus.rs |
| built filter in `lines_touched` | bus.rs:498-501 | bus.rs |
| `nearestOnRoute` | busStops.ts:67 (def), :145, :153 | busStops.ts |
| `bus_reach` row width (3 -> 6) in tests | wasm/bus_tests.rs:404 (`len() / 3 == st.len()`, becomes `/ 6`) | wasm/bus.rs |
| station stop "same place" by node | busStops.ts:167-168 (`place`, `lastOne`) | busStops.ts, by pass after |

## What the player will see
A constructed bus line that passes within 200 m of a BRT station it can't stop at yet has a short note under its Stops
heading: "Skips Elm St until it is built", or "Skips 3 BRT stations until this line's BRT lanes are built" (the BRT row's
Construct is just above it). Once the station or the lanes are built the note goes and the line stops there. In Manual stop
editing, hovering the route near such a station shows its name and "Buses stop here once the station is built" (or the
lanes' version) above "Click to add a stop"; the click still adds a plain stop, which becomes the station's stop once
built, as today. On a Manual line, a station the route passes twice, at least 1 km apart along the road, snaps and takes
a stop on each pass, and the stops list shows it twice. On an old save, a Manual stop already placed near such a second
pass becomes that station's stop (riders there shift a little). Auto and spaced lines stop as before.

New player text (for review), all new:
- `busInspector.skipsUnbuilt`: "{count, plural, one {Skips {name} until it is built} other {Skips # BRT stations until they are built}}"
- `busInspector.skipsLanes`: "{count, plural, one {Skips {name} until this line's BRT lanes are built} other {Skips # BRT stations until this line's BRT lanes are built}}"
- `stopMarkers.busSkip`: "{why, select, station {Buses stop here once the station is built} lanes {Buses stop here once this line's BRT lanes are built} other {Buses stop here once the station and this line's BRT lanes are built}}"

## Not asked for
- A plain bus line (not on BRT) near a BRT station: should the Manual tag say "BRT stations are for BRT lines"? I'd add it
  to the tag only, not the panel, where every plain line crossing a BRT road would carry a note.
- A constructed bus line passing a train station that isn't built yet skips it silently too. Same note for it? It's one
  filter in `reach`, but planned rail stations beside bus routes are common, so the notes could pile up.
- Should a skipped BRT station also be listed in the Issues list? I'd say no: nothing is broken.
- Should the station name in the note be clickable, opening the station's panel with its Construct? I'd say yes.
- The player's other ask: draw a BRT station's stop differently from a plain stop on the map. Worth its own task.

## Edit time and derived state
- **Edit time ok.** `reach` already scans the nodes in the route's box once per plan; `passes_within` costs what
  `project_passes` did (one pass over the route's points per station in reach). Skipped BRT stations are a few more
  projections, BRT stations only. `lines_touched` now replans constructed BRT lines for blueprint station changes near
  them, which is per touched station, not whole-save work. The panel groups a line's entries per render.
- **Derived state: none new.** `why` is read from the station's stored built flag and the route's stored `brt`/`brt_bp`
  on each plan. The one thing to keep right is which lines replan, `lines_touched` above.

## Production files
- trainworld/sim/src/track/bus.rs#REPASS_M#Reach#Plan#Poly::passes_within#Poly::near_passes#lines_touched#reach#hand_stops#plan_by
- trainworld/sim/src/track/bus/tests.rs#a_brt_station_between_two_close_train_stations_does_not_stop_them_merging
- trainworld/sim/src/track/wasm/bus.rs#bus_stop_edit#bus_reach
- trainworld/sim/src/track/wasm/bus_tests.rs#a_built_bus_line_says_which_brt_stations_it_skips#a_manual_bus_line_stops_at_a_station_on_each_pass#stops_by_hand_clear_the_automatic_ones_and_keep_through_undo_a_redraw_and_a_save
- trainworld/app/src/workers/protocolState.ts#ClockBus
- trainworld/app/src/workers/clockDemand.ts#busRow
- trainworld/app/src/map/busStops.ts#Hit#BusStopMarkers.load#BusStopMarkers.pick#BusStopMarkers.hover (load includes `place` and `lastOne`)
- trainworld/app/src/ui/inspector/BusInspector.tsx#BusInspector#SkippedStations
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json
- trainworld/docs/track-and-service.md, trainworld/docs/ui-building.md

## Tests, done command, fixture
- **Fixture:** wasm/bus_tests.rs `a_brt_station_serves_brt_lines_only` (its `line` closure, `add_brt_station`,
  `set_bus_brt`, `construct_all`), and `bus_reach` read 6 a row.
- **`a_built_bus_line_says_which_brt_stations_it_skips`** must show: a constructed BRT line (lanes built) lists a
  blueprint BRT station beside it right after the add with why 1 and no stop there; a constructed line with lanes in the
  blueprint lists a built BRT station with why 2, and an unbuilt one with 3; a plain line doesn't list it; after
  `construct_all` the entry is why 0 and the station is a stop.
- **`a_manual_bus_line_stops_at_a_station_on_each_pass`**, on a U-shaped route (out along one street, back along a
  parallel one 150 m away, the station between them, the two passes over 1 km apart): Manual clicks beside each pass make
  two stops at the station; `bus_reach` lists it twice; the same route on Auto stops there once; a station near the
  turn, its passes under 1 km apart, is one entry; two stops at one station with none between (passes over 1 km apart)
  both stay, the line runs (stop times for both) and survive a save and load.
- **Stop rule:** if any existing bus test changes result, above all bus/tests.rs
  `a_route_that_loops_back_stops_both_ways_on_its_way_out`, wasm/bus_tests.rs
  `stops_by_hand_clear_the_automatic_ones_and_keep_through_undo_a_redraw_and_a_save`,
  `a_brt_line_stops_at_each_of_two_close_brt_stations` or `bus_circle_and_loopback_street_stop_only_applies_to_all_visits`,
  stop and report (CLAUDE.md "A failing test"). Exempt: the `/ 3` to `/ 6` divisor in
  `stops_by_hand_clear_the_automatic_ones...` (planned above); its count must still match.
- **Done:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `npm run check --prefix trainworld/app`
  - `node trainworld/checks/i18n.mjs`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then one `node trainworld/checks/play.mjs` run: a
    constructed BRT line with a blueprint BRT station beside it shows the `skipsUnbuilt` note in its panel, and in Manual
    the hover near the station shows `stopMarkers.busSkip`.
  - `node trainworld/checks/gates.mjs --change feature`
- **Budget:** "App logic" plus the Rust tests; no `--full` (no train routes or capacity move). The orchestrator's NYC
  figure diff at landing, beside it, should show Auto bus lines unchanged; only Manual lines with a stop near a second pass move.

## Overlap
- t7206 edits wasm/bus_tests.rs (two new tests), en.json, context.json and another paragraph of track-and-service.md; no
  shared function. Launch after it lands, or expect a text-only rebase.

## Estimate
- Similar finished work: T-4069 (Ctrl-click exact stops, sim and app, about 39-41 min build), T-4380 (first stop off,
  67 min), T-7191 (+302/-139, bus sim and app, 130 min launch to landing with review).
- About 280 lines with tests and docs: **about 85 min, Gemini Neon**, near the 90-minute cap. If it runs over, split by
  landing: (a) T-7215, per-pass entries through `bus_reach` with `why` always 0; then (b) T-7208, `why`, the note and the
  tag line. Each half is about 45 min.

VERDICT: simplest
