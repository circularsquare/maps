# T-7699 plan: removing a port takes it off its ferry lines

Written 12-24 against master 869f627fe, from reading only: nothing was run. Paths in the text are under `trainworld/sim/src/track/` unless they start with `app/`.

Anita, 12-24: "when removing a port... the line loses that stop yes". Rule R35 (docs/track-rules.md) already says it: "Removing a stop, platform or station always succeeds, from every run that stopped there, even if the line then stops running."

**One thing to know first:** taking a port out in the line's panel (a click on its dot) searches the water again, so the boat takes the short way. Removing the port itself keeps the drawn route, so the boat still sails past where the port was, without stopping. See "Ask Anita".

## Simplest model and invariant

**A ferry route has one port point for each of the line's stops, and starts and ends at one. Removing a port takes its stops out and turns their points into plain route points; route left over past the first or last stop goes.**

The boat's water path is stored, not worked out, and the sim never sees the water (`ferry.rs`, top comment). So the way between the two neighbors is the way it already sails. **No new water path is needed, so "no water path between them" can't happen**, and nothing can refuse. It is also what trains do: the track stays and they run through.

Why nothing simpler works:
- Dropping only the refusal leaves a line whose stop is no station: `ferry::check` fails, the line breaks and the player has to redraw it.
- Searching the water again needs the basemap's water tiles, which only the page has. It is asynchronous, can fail, and would have to run per line before every removal, in the hover's trial too.
- Deleting the line isn't what she said.

Track rule rows: none added, none removed, none reworded. A port is a station, so R35 becomes true as written.

## How a train station does it, and where a port joins

All removals already meet in one place: `remove_station`, `delete_pieces`, `delete_parts` and `delete_pick` -> `apply_removal` -> `plan_removal` -> `post_split_removal_ops` (`wasm/links.rs`). There, each line that uses a removed station gets a new `Op::Line` before the `Op::Station { data: None }` ops, all in one batch. A ferry line is filtered out of that list (`d.ferry.is_none()`), so `Network::set_station` then refuses with `StationInUse`. The port joins at that filter. No second removal path.

| Case | Train station today | Port after this |
|---|---|---|
| Middle stop | line runs through | same; the point becomes `K_ROUTE` |
| End stop | line ends at the next stop | route cut back to the next port point |
| One stop or none left | line stays, inactive, no path, not broken (T-1242; `check_route_with`) | same: the route is that port's one point, or empty. The line keeps its name, color, boat and schedule |
| Same stop twice in a row afterwards (A B A, B goes) | merged (`without_stops`) | merged; the points between the two go, so no boat sails out and back for nothing |
| Loop loses its first stop | closes on its new first stop (T-3050) | same: the points are turned round to start there |
| Loop of three loses one | - | a line of two, as the panel already does (`FerryPorts`); of the two ways round it keeps the shorter |
| Undo | undoable, constructed or blueprint: one undo brings all of it back, free (R102, docs/ui-building.md) | same code |
| Money | no refund, no charge | same: the port's US$10M is not refunded. Boats no longer needed become spares |
| Several at once (box select, Delete) | one edit, one undo | same: every removed port is taken out of a line in one pass, so the order doesn't matter |
| Preview and question | `removal_rows` | already lists ferry lines (`others`); it was empty only because the trial was refused |
| Links and passages | go in the same edit (`Op::Station` in `world/ops.rs`) | already the same |

- **Shared with a train or bus station.** A port is its own station with no track (`Network::is_port`), so it never shares one with a train station. One joined by a passage loses the passage and the other station stays, as today. A bus line works out its stops from what is near, and hand-placed stops are let go in `world/ops.rs`, so buses need nothing.
- **Blueprint port.** Same path; it goes at once, undoable. If a ferry line loses a stop the player is asked first, as for a train station.
- **Several lines at one port.** Each gets its own `Op::Line`.

## Changes, by file and function

1. **`ferry.rs`, new `without_ports(net, stops, route, gone) -> (stops, route)`.** The only place that knows how a route loses stops. In order: mark the gone ports' points `K_ROUTE`; if the line was a loop (`is_closed`) and lost its first stop, turn the points round to start at the first stop left; cut both ends back to a port point; merge equal neighbors by dropping the points between; if first and last are now the same port with fewer than four stops, cut one end leg, the longer. `built`, `boat`, speeds and the player's waypoints on what is left stay. One stop left: that one point. None: no points.
2. **`ferry.rs#check`.** With fewer than two stops, the route is fine if it has one point per stop, at that port's berth. The same exemption rail has at the top of `check_route_with`. It must come before the length and point-count tests. `set_ferry_line` and `set_ferry_route` still refuse under two ports (`LineStops`), so that test moves to them: a drawn route is never this short.
3. **`wasm/links.rs#post_split_removal_ops`.** The list of users keeps ferry lines; a ferry line's op is `without_ports`, a rail line's stays `removal_runs` and `plan_removal_ops`. Bus lines stay out (nothing stored). Fix the comment in `removal_rows` that says a ferry's pass is separate "as before".
4. **`net/stations.rs#set_station`.** Delete the loop over all lines that raises `StationInUse`. A line left stopping at no station is still caught, by `StopNotStation` in `check_run` and `ferry::check`.
5. **Delete `Issue::StationInUse`** and its text (see Deletes).
6. **`app/src/ui/inspector/BusInspector.tsx#BusInspector`.** Its Construct button shows for every line with status "planned", and a line with one stop has that status. Show it only where `idleWhy` says "notBuilt", as `LineInspector` does.
7. **Docs.** `docs/track-and-service.md` 6.9: "a port a line stops at cannot be removed" becomes: removing a port takes it out of its lines, which keep their route; and the route paragraph's "at least 100 m" is for two stops or more. `wiki/ferries.md`: one sentence.

**Not changed, and why:** `drop_stop` and `end_line_at` stay rail only. A ferry's panel uses its own `setPorts`, which searches the water and works.

## Readers and callers

`StationInUse` (all go or change):
- `sim/src/track/net/stations.rs:917` raises it; `net.rs:999` defines it
- `sim/src/track/wasm/copy.rs:99`, `wasm/rebuild.rs:944` list it
- `app/src/game/issues.ts:46`; `issues.stationInUse` in `en.json:1258`, `context.json:1256` and 15 languages' `messages/` and `sources/`
- `sim/src/track/wasm/ferry_tests.rs:164` expects it
- `checks/t671-station-snap-check.mjs:65` uses the name as sample data: swap in another refusal's name

It is used nowhere else. For trains it can't be reached: `post_split_removal_ops` always takes the stop out first.

`Op::Station { data: None }`: made only at `wasm/links.rs:1472`; tests at `net/stations.rs:1988, 1994`, `world/impact_tests.rs:179`.

Callers of the removal: `app/src/workers/clockEdits.ts:279, 280, 311, 357`, `clockQueries.ts:93, 94` (preview), `app/src/game/remove.ts` (`removeThing`, `lineEffects`), `clockWordStations.ts:24` (no strokes for a ferry, fine), `StationInspector.tsx:383`.

Readers of a ferry's route, which now can have 0 or 1 points:
- `service/build.rs:686` `build_ferry`: returns an empty service under two stops. Fine.
- `ferry.rs` `ground_cum`, `limits`, `plan`; `net/store.rs:693, 705` `route_points`, `ferry_m`; `net/service.rs:844` `line_shift` (uses the first point if any; 0 with none). Fine.
- `wasm/service.rs:730, 992, 997`, `service.rs:1560`, `wasm/lines.rs:910`: behind a service that has a plan, which this line hasn't. Fine.
- `net/paths.rs:169` `line_constructed`: true for no stops, but such a line has no service, so it doesn't run.
- Saves: `save/blocks/early.rs` `write_lfr3`, `read_lfr` and `save/frame.rs:77` write and read any number of points. No format change.
- `net/costs.rs:45, 251`: 0 m of free route.
- App: `clockDemand.ts:692` `ferryRow` (its landing falls back to the berth), `busLayer.ts:651` (skips under two points), `northUp.ts:14` (takes undefined), `ferryDraw.ts#begin` (opens with the one port, so Edit route goes on from it; finishing still needs two), `BusInspector.tsx` (item 6). `diagram/busGraph.ts:52, 171`, `diagram/view.ts:378, 452`, `demandPack.ts:41` skip lines under two stops.

## Deletes

- `Issue::StationInUse`, its raise and the scan of every line in `set_station`
- "A line stops here. Take the station out of that line first." in every language: `node trainworld/checks/l10n.mjs drop issues.stationInUse`

## What the player will see

"Remove port" and the Delete tool now work on a port that ferries use. The question names each line, with the text train stations have. After a yes the port goes, and each line keeps running between its other ports, along the water it already sailed. At the old port the boat still goes slowly, since it is close to land, but doesn't stop. A line that loses an end port ends at the next one. A line left with one port stops running and stays in the Lines tab; Edit route adds ports to it.

**New player text: none.** Reused word for word: "Remove port", "Remove {the built station Whitehall}? Nothing is refunded.", "{line} will lose its stop at {station}.", "Removed {what}." One text goes (above). It says "station" for a port today ("the built station Whitehall"); left alone.

Changelog, one item, area `other`: "you can remove a port that ferry lines stop at. the lines keep running between their other ports"

## Not asked for

None. The Construct button (item 6) isn't an extra: a constructed ferry line with one port is a state this change makes possible, and without item 6 its panel would offer to construct it again.

**Ask Anita:** when a port is removed, should the boat keep its drawn route past the old port, or look for a shorter way straight away? I recommend keeping it: it always works, and editing the route later gives the short way.

## Edit time and derived state

- Edit time: `post_split_removal_ops` already walks the lines once per edit. `without_ports` is one pass over one route (8,000 points at most), only for lines at a removed port. The scan of every line per removed station in `set_station` goes, so a big box delete does less.
- Derived state: none.

## Goals

- Track 6 (what you pick stays): a ferry's waypoints stay, except on a leg that is cut off with its end port or merged away.
- Track 4 and 9: one refusal fewer, none added. Saves 1: no change, since no saved line changes.

## Production files

- `trainworld/sim/src/track/ferry.rs#without_ports#check` (`without_ports` is new)
- `trainworld/sim/src/track/wasm/ferry.rs#set_ferry_line#set_ferry_route`
- `trainworld/sim/src/track/wasm/links.rs#post_split_removal_ops#removal_rows`
- `trainworld/sim/src/track/net/stations.rs#set_station`
- `trainworld/sim/src/track/net.rs#Issue`
- `trainworld/sim/src/track/wasm/copy.rs#named`
- `trainworld/sim/src/track/wasm/rebuild.rs#*` (one match arm)
- `trainworld/sim/src/track/wasm/ferry_tests.rs#a_port_is_a_station_off_the_track#t7699_removing_a_port_takes_it_off_its_lines` (the second is new)
- `trainworld/sim/src/track/world/impact_tests.rs#*` (only if its raw op changes result, see below)
- `trainworld/app/src/game/issues.ts#*` (one entry)
- `trainworld/app/src/ui/inspector/BusInspector.tsx#BusInspector`
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`
- `trainworld/app/src/i18n/messages/ar.json`, `trainworld/app/src/i18n/sources/ar.json`
- `trainworld/app/src/i18n/messages/ca.json`, `trainworld/app/src/i18n/sources/ca.json`
- `trainworld/app/src/i18n/messages/de.json`, `trainworld/app/src/i18n/sources/de.json`
- `trainworld/app/src/i18n/messages/es.json`, `trainworld/app/src/i18n/sources/es.json`
- `trainworld/app/src/i18n/messages/fr.json`, `trainworld/app/src/i18n/sources/fr.json`
- `trainworld/app/src/i18n/messages/id.json`, `trainworld/app/src/i18n/sources/id.json`
- `trainworld/app/src/i18n/messages/it.json`, `trainworld/app/src/i18n/sources/it.json`
- `trainworld/app/src/i18n/messages/ja.json`, `trainworld/app/src/i18n/sources/ja.json`
- `trainworld/app/src/i18n/messages/ko.json`, `trainworld/app/src/i18n/sources/ko.json`
- `trainworld/app/src/i18n/messages/pl.json`, `trainworld/app/src/i18n/sources/pl.json`
- `trainworld/app/src/i18n/messages/pt.json`, `trainworld/app/src/i18n/sources/pt.json`
- `trainworld/app/src/i18n/messages/ru.json`, `trainworld/app/src/i18n/sources/ru.json`
- `trainworld/app/src/i18n/messages/tr.json`, `trainworld/app/src/i18n/sources/tr.json`
- `trainworld/app/src/i18n/messages/zh-Hans.json`, `trainworld/app/src/i18n/sources/zh-Hans.json`
- `trainworld/app/src/i18n/messages/zh-TW.json`, `trainworld/app/src/i18n/sources/zh-TW.json`
- `trainworld/checks/t671-station-snap-check.mjs`
- `trainworld/docs/track-and-service.md`, `trainworld/wiki/ferries.md`

## Other trees

t7618 rewrites how a rail stop edit picks and lays its route (`lines.rs`, `platforms.rs`, `vias.rs`, `turns.rs`, a new `stop_places.rs`). It doesn't touch `links.rs`, `ferry.rs` or `net/stations.rs`, and in its diff `removal_runs` and `plan_removal_ops` are called as on master, so this sits on top without a change of plan. T-7681's plan names none of these functions; both edit `en.json`, `context.json` and `track-and-service.md`. t5900 also changes `BusInspector.tsx` and `net/stations.rs`; t7671 changes `validate.rs`, which this doesn't. Start after t7618 lands and rebase.

## Tests

One new test in `ferry_tests.rs` (exempt from the rule-row check), its comment citing docs/track-and-service.md "6.9 Ferry lines". Fixture: that file's own `port`, `straight` and `ferry_line` helpers. It must show, on constructed lines after `settle_owed`:
1. Four ports, a middle one removed: accepted, the line runs, three stops, the same route points and length, and the trip is shorter only by that stop.
2. Its end port removed: the route ends at the next port's berth. A waypoint on a leg that is left is still there.
3. Two lines at one port, and two ports removed in one `delete_pieces`: both lines lose them in one edit, and `removal_report` named the same lines and ports before it.
4. A B A C without B gives A C, with no trip out to B. A loop that loses its first port is still a loop with the same length. A loop of three becomes a line of two on the shorter way.
5. Down to one port, then none: accepted, the line is there, not running and not broken, with its boat size. It saves and loads to the bit. `set_ferry_route` with two ports makes it run again.
6. A constructed port: cash unchanged, and one undo brings back the port, its lines' stops and routes, cash still unchanged. A blueprint port on a planned line: one undo restores port, stops and route exactly.

Expected results that change:
- `a_port_is_a_station_off_the_track`: `remove_station(p)` refused with `StationInUse` -> accepted, and the line has one stop. Move this to the end of the test or undo it, since the lines after it use the port.
- `impact_tests.rs` random edits: one case sends a bare `Op::Station { data: None }`, which `StationInUse` refused. No player edit does that. If it now differs, send it through `remove_station` and list it in the report.

Commands: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test ferry_tests`, then the `track::` tests; the typecheck; `node trainworld/checks/l10n.mjs`. One game run (app logic): two ferry lines sharing a port, removed from its panel, with a screenshot of the question and one of the map after it; then one line down to one port, its panel open. If a scene doesn't come out as described in two runs, stop and report the shape you need.

## Risks

- The route turned round for a loop: the closing port has a point at both ends, and one of them must go. Test 4.
- The answer comes before the services are worked out (`run_answered`), so test after `settle_owed`, and compare with the same save loaded.
- A line with one stop is new for ferries. The app readers above were read, not run; the one-port panel in the game run covers it.

## Estimate and builder

About 60 to 75 minutes, one landing: a guess from t6094 (30 minutes from launch to landing) and t7210 (60), both stop removals. About 80 lines of Rust, a few in the app, plus the test. Builder: Gemini Neon.

VERDICT: simplest

Settled in the review (12-24): Construct all and construct_line leave a ferry line with fewer than two ports planned, so building other track never marks it built. The one condition sits in construct_ops_with_plan.
