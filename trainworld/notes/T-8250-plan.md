# T-8250 plan: bus stops keep their names, and a Bus stops row in the naming settings

One landing, Rust and app. Written 12-29 from steps 4 and 6 of `trainworld/notes/T-8227-plan.md`, on master `782558fdc` (the T-8179
stack is in). Replaces the earlier T-8250 plan. Answers the gaps in `trainworld/notes/T-8250-check.md`. Line numbers are
from that master. No game, build or test was run for this plan. One script was: `artifacts/trainworld/scratch/t8250/cross.mjs`.

**Anita asked, 12-29:** "why is there no setting for new bus station names? is that still being worked on?"

## The rule

**A bus stop with no name gets one once, from the source picked in Settings, and keeps it.**

- Which stops: a route's two ends, every stop placed manually, and the automatic half-way stop of a Manual loop. These are the
  stops the bus panel names today (`BusInspector.tsx:128-146`). Automatic stops between stay a count ("5 street stops"), and a stop
  at a station shows the station's name.
- The name belongs to the stop. Moving the stop, redrawing the route, adding or removing others, changing the setting: it stays.
- Undo takes the stop and its name away together; redo brings both back.
- A name the player typed (a kept stop, T-4080) still wins. Clearing it shows the stop's own name again.

## Model: each stop holds a number, the names sit in one list

Don't put a `String` on the stop, and don't send the name with the edit. Both make trouble: `HandStop` stops being `Copy`, a
click waits for the lookup, and a name that arrives after the next edit is lost by an undo (a line edit saves the whole line record).

- `HandStop` gets `mark: u32`, `BusRoute` gets `marks: [u32; 3]` (start, end, half-way stop). 0 is "none yet".
- `Network` gets `stop_names: Vec<String>`, indexed by mark, "" while the name is on its way. It is outside undo: undo and redo move
  marks, which always point at the same name. A mark no stop uses is left there and not saved.
- **One place gives out marks:** where the network takes a line's record (`net/edit.rs:645`, `self.line_bus[i] = d.bus`): each mark
  still 0 gets the next number and an empty name. The same function runs once after a load. So no edit can forget it.
- `name_bus_stops(marks, names)` writes only where the name is empty. That is the whole "only once" rule.
- New read `bus_stop_marks(line)`, in `bus_stops`' order: the mark of each stop, 0 for a station's stop and an automatic stop. Manual stops are
  matched to the plan with `bus::placed_as` (`bus.rs:1166`). A stop two placed stops were joined into takes the first one's mark.
- **No tickets.** The page names whatever stop has a mark and no name. New stops, a redrawn end, a promoted half-way stop, old saves and
  a save made before the name arrived all go this one way.

Edits, each decided:

| Edit | Marks |
|---|---|
| Stop placed, both kinds of click (`put_bus_stop`) | new |
| Stop turned to one direction, the other, or both (`try_turn_bus_stop`) | kept (`..*h`) |
| A loop's half-way stop becomes a placed one (`wasm/bus.rs:360-366`) | takes `marks[2]`, which goes back to 0 |
| Route redrawn, placed stops (`set_bus_route`, `placed`) | kept (`..*h`); a stop the new route no longer passes goes, as today |
| Route redrawn, ends | an end takes the mark of the nearest old stop (end or placed) within 200 m (`STATION_REACH_M`, what placed stops use), each mark once; else new. This covers a reversed route and one cut back to a placed stop |
| Auto or spacing, then Manual again | kept in `hand_kept` for the session, as the stops are |
| Start taken out and put back (`first_off`) | kept in `marks[0]` |
| Line copied | same marks, same names |
| A station takes the stop, later deleted | the mark stays under it; the name returns, or is given then if it never had one |

## Which name

Extend `newStationName` in `map/stationNames.ts`, the single owner. `nameSource` returns `d.busNameSource` for `bus`, `port` and bus stops.
Preferred source first, then the others in today's order, then nearest place, then town, as for trams.

| | Real station | Cross street | Neighborhood |
|---|---|---|---|
| Street bus stop | within 150 m | the crossing street, below | as trams |
| Bus station | within 150 m, as today | the crossing street, along its heading | as trams |
| Ferry port | never, as today | nearest named street within 400 m, as today | as today |

- **Default: Cross street** (`T-8227-plan.md:51`). Ports with the default choose exactly as today. Bus stations change: street before
  real station.
- **Different from its neighbors:** a street bus stop avoids the names on its own line only (stops and stations). Avoiding every
  station's name in the world would refuse "Main St" because of another city. Bus stations and ports avoid all station names, as today.
- **Both directions of a pair:** a new stop within 50 m (`KEEP_M`) of a bus stop that has a name takes that name, whether it is on this line or
  another. So the two sides of a road match, and two lines at one corner agree. Not if another stop of this line further off already has it.
  Look only at this line's stops and at `busPlaces(w)`'s place, never at every stop.
- **Nothing found:** no name is written. The stop shows today's words ("End", "Bus stop near X", "Bus stop") and is asked again when the
  game is next opened. Never "Station N" on a street stop.

### The crossing street

**Data.** The basemap's zoom 14 tiles, the same ones the bus tool routes on (`map/busRoads.ts` `load`). They cover the whole world, and a
bus route can't be drawn before they load. Their `transportation_name` layer holds the named streets; `decodeRoads` skips it today.
The sim's own street data has speeds only, no names. So the crossing street works at any zoom, unlike the train and tram rule
(zoom 13 and what is on screen), which stays as it is.

**Test**, on the route's points up to 150 m along the road each way from the stop (a bus station: a straight line along its heading):
1. The bus's own road is every named line within 15 m of the stop and within 30 degrees of the route there. Leave out those names wherever
   they appear.
2. A crossing street is any other named line that comes within 10 m of those route points, more than 30 degrees off the route at that spot.
3. Take the one nearest along the road whose name is free. Use the existing name rules (`nameOf`, `endsInStation`, footbridges, `shorten`, language); share
   them, don't copy. Skip motorway, path, rail and ferry lines.

**Measured on one tile per place** (random stops on named roads over 400 m long, share with a crossing within 150 m):
Manhattan, Paris and Seoul 100%, London 99%, Plano 98%, Kowloon and Sao Paulo 93%, Jakarta and Mumbai 85%, Lagos 80%, Tokyo 71%, rural France
57%, rural Iowa 24%. The names reach the junctions: 6th Avenue x W 38th St, Argyle Street x Gullane Road. Tiles were 2 KB to 1 MB, 0-17 ms to
read. Caveats: the route used was the named line itself, a stop on an unnamed road wasn't tried, and a road in a tunnel counts as a
crossing (Central Kowloon Bypass under Ma Tau Wai Road), since the layer has no tunnel mark. Leave that; the player can rename.

**Where there is none:** the next sources, so real station within 150 m, then neighborhood, place, town.

**Cost.** Read a tile's names only when a stop is named, at most 4 tiles, keep the last 12. Don't add names to the route tool's own tiles (up to 500 kept).

## Old saves

- On opening, every end and placed stop has a mark and no name. Each gets **the name the bus panel shows today after opening**: small neighborhood,
  nearest place, town, stops in line order, avoiding all station names and the line's earlier stops. So the player sees no change, and
  from then on it stays. The one difference: stops within 50 m share a name.
- The setting, streets and real stations are not used for these, so the result doesn't depend on where the camera is. The same goes for a stop saved
  in the moment before its name arrived.
- How the page knows: the clock worker keeps the number of marks right after the load; a mark up to that number is from the save.
- **When:** on the page, after the load, never in `openSave`. Start once the first load is over (`loadProgress` in `game/loading.ts` is null then, but also
  before it begins: check which signal says it), lines in view first, one line at a time in
  `whenIdle`. Each zone's place list is fetched once, as now. The visible city never waits (goal Performance 3). A stop placed in this
  session goes before all of them.
- These names don't mark the game as edited; they go into the next save made. Closed without a save, the next opening gives the same ones.
- **A place list still loading:** the lookup waits for it (`placesNear` loads first) and the stop shows today's words until then. If the fetch
  fails, nothing is written.
- Player-typed names are in `LBK1` and aren't touched. Nothing of the old naming stays: delete `endNames`, `endKey`, `nameEnd`, `useEndNames`.

**Save block** `LNB1` (free on master; `LBN1` is taken): per line, slot and name for each named stop: 0 start, 1 end, 2 half-way, 3+k the
k-th placed stop, written like `LBW1` (`save/blocks/mid.rs:284`). Nothing named, no block. Last in
`BLOCKS`; `sim/save-levels/T-8250.level` with `blocks: LNB1`. Older builds then refuse the save, as for any level.

## Steps

1. **Rust.** The marks, the list, the one place that gives them out, `redrawn_marks` beside `redrawn_ends`, the block, `bus_stop_marks`,
   `bus_stop_name(mark)`, `bus_mark_count`, `name_bus_stops`. The last notes the lines changed as `name_new_stations` notes nodes
   (`wasm/stations.rs:588`), and no trips, path or service is worked out again. Check that no "did anything change" comparison of a
   `BusRoute` or `LineData` now sees a difference because of a mark.
2. **Clock worker.** `busRow` (`clockDemand.ts:648`) puts `mark` and `name` on `ClockBus.stops`, and `old: true` for a mark from the save. New message
   `busStopNames { names: [mark, name][], game }`, placed where `stationName` is in `clockFollowUpOrder.ts` and the message table, ignored
   for another game. Send the changed lines' rows at once, as a line rename does; `namePatch` sends only nodes today.
3. **Page, new `map/busNames.ts`.** On a new world, look at each `ClockBus` object not seen before (a WeakSet, so an edit looks at the lines it changed),
   queue marks without a name, remember those asked. One line's stops go in order, each avoiding the names just given.
4. **Streets, new `map/streetNames.ts`.** The tile read, the crossing test and the nearest street. `roadTiles.ts` gets the `transportation_name`
   reader beside `decodeRoads`, sharing its `Reader`. `nameFor` in `stationTool.ts` uses it for bus stations; `stationPort.ts` and `ferryDraw.ts`
   keep their calls.
5. **Readers.** `game/stops.ts` `namedBus`: typed name, else the stop's own, else today's words. `custom` stays for typed names only, so map labels
   don't change. The bus panel, Crowding, the stop's own panel and the map hover all read that one name. Today the first two and the last two disagree.
   In Crowding, placed stops then show names in place of "Stop 4".
6. **Setting.** `busNameSource` in `game/ui.ts` beside `tramNameSource`, starting on `street`, with the same check of stored values; the row in `SettingsTab.tsx`.
7. **Docs.** `track-and-service.md`: "Placing stations" (the bus row, ports, the crossing test) and "Stops by hand" (names, `LNB1`).
   `ui-inspectors.md`: the bus line panel's Stops, a bus stop's panel title. `ui-panels.md`: Defaults.

**Buses and ferries:** a ferry's stops are ports, which are stations and already keep their names. Only their source changes, through the row.
**Waypoints:** bus and ferry waypoints have no names. No change.
**Track rules:** no row added or changed. **Goals:** none further away; Saves 1 and Performance 3 are met as above.

## Player text

| Key | Where | Old | New |
|---|---|---|---|
| `settingsTab.nameBus` | Settings, Defaults, New station names, third row | (new) | Bus stops |
| `settingsTab.realStation`, `settingsTab.crossStreet`, `search.placeKind` | its choices | Real station / Cross street / Neighborhood | reused |
| `busInspector.end`, `world.busStop`, `world.busStopNear` | a stop with no name yet | End / Bus stop / Bus stop near {name} | reused |

`i18n/context.json`: the new key, and `crossStreet` ("a street crossing the track or the bus's road").

Changelog, two items: "choose what new bus stops, bus stations and ferry ports are named after" (area other, note: joins T-8227's item) and "fixed
bus stops changing names after loading a save or adding stops" (area other, `--fix`).

## Done when

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, with one new test beside the T-8198 one (`wasm/loop_tests.rs:361-433`): name both ends and two placed
  stops; add a stop between, undo, redo; a name that arrives after a later edit survives undoing that edit; redraw with one end within 200 m and one
  further; reverse; copy; save and load twice, the same bytes the second time. A line with nothing named writes no `LNB1`.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`
- One table test for the crossing test: a crossing, a parallel road, a bend in the bus's own road, its own name in a second piece, no named street.
- `node trainworld/checks/gates.mjs`, `node trainworld/checks/i18n.mjs`
- `node trainworld/checks/held-saves.mjs` and `node trainworld/checks/load-invariants.mjs` (the save format changes). Get master's result first if one fails.
- One game run on a new line drawn on Argyle Street, Kowloon (camera and helpers in `artifacts/trainworld/scratch/t8198/route.js`, `lib.js`): ends and two
  placed stops get crossing streets, also when zoomed out; a pair on both sides shares one; add a stop, save, reload: same names in the bus panel,
  stop panel, Crowding and hover; a typed name stays, and clearing it brings the first one back; changing the row renames nothing.
- The same run opens `artifacts/trainworld/scratch/t8198/argyle.save` (made before this) twice, with a save between: the names equal what master's bus panel
  shows, both times.
- One picture of Settings > Defaults.

**Stop and ask** if a saved name can only be sent to the page by reading every line again, or if naming old stops holds up the load.

**For the review, visible beyond the ask:** the stop's own panel, its hover and Crowding show the stop's name; stops within 50 m share one; bus
stations start on the cross street.

## Production files

- `trainworld/sim/src/track/bus.rs`
- `trainworld/sim/src/track/net.rs`
- `trainworld/sim/src/track/net/edit.rs`
- `trainworld/sim/src/track/net/store.rs`
- `trainworld/sim/src/track/save.rs`
- `trainworld/sim/src/track/save/decode.rs`
- `trainworld/sim/src/track/save/blocks/early.rs`
- `trainworld/sim/src/track/save/blocks/mid.rs`
- `trainworld/sim/src/track/wasm/bus.rs`
- `trainworld/sim/src/track/wasm/loop_tests.rs`
- `trainworld/sim/src/track/bus/tests.rs`
- `trainworld/sim/save-levels/T-8250.level`
- `trainworld/app/src/workers/protocolState.ts`
- `trainworld/app/src/workers/protocolEdits.ts`
- `trainworld/app/src/workers/clockDemand.ts`
- `trainworld/app/src/workers/clockNames.ts`
- `trainworld/app/src/workers/clockPatch.ts`
- `trainworld/app/src/workers/clockFollowUpOrder.ts`
- `trainworld/app/src/workers/clockSaveOpen.ts`
- `trainworld/app/src/workers/clock.worker.ts`
- `trainworld/app/src/map/busNames.ts`
- `trainworld/app/src/map/streetNames.ts`
- `trainworld/app/src/map/streetNames.test.ts`
- `trainworld/app/src/map/roadTiles.ts`
- `trainworld/app/src/map/stationNames.ts`
- `trainworld/app/src/map/stationTool.ts`
- `trainworld/app/src/map/busLayer.ts`
- `trainworld/app/src/main.ts`
- `trainworld/app/src/game/stops.ts`
- `trainworld/app/src/game/ui.ts`
- `trainworld/app/src/ui/SettingsTab.tsx`
- `trainworld/app/src/ui/inspector/BusInspector.tsx`
- `trainworld/app/src/ui/inspector/CrowdingPanel.tsx`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/checks/t5495-clock-msg-table.mjs`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-inspectors.md`
- `trainworld/docs/ui-panels.md`
