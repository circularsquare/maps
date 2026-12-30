# T-8250 plan: bus stops keep their names, and a Bus stops row in the naming settings

**Call made mid-build, 12-29 23:12 (orchestrator, to t8250):** Opus review: trainworld/notes/T-8250-review.md in the main checkout, read it whole. The model is right; five fixes, all in your files: 1. bus.rs:1044: an end takes a placed stop's mark only if that stop wasn't already hidden under the old end. The test cuts, then redraws a second time, also from the far end: the name stays. 2. busNames.ts: `shared` never copies a name the player typed; it reads only automatic names and answers. A lookup that finishes after another edit goes by the stop's mark, not its position. Test: two lines at one place, one stop typed "Home", clear it: each has its own name again. 3. bus.rs:352: slot 2 is written only when `hand` is set and the route is closed, as assign_marks asks. Test: Manual loop with a named half-way stop, switched to Auto, saved twice: the same bytes. 4. busNames.ts:78: wait for idle every few stops, and don't filter the whole world's zones per stop: one list of the nearby zones for a line. A 3,000-stop save must not stall a frame; say how much work one step does. 5. streetNames.ts:74 and stationNames.ts:310: only 404 and 204 mean an empty tile, as busRoads.ts:171 has it. Anything else leaves the stop unnamed and out of the cache, to be tried again later. Landing order: T-7193 lands first with save level 132; yours takes the next one at the landing. Then your test bus_stop_names_follow_the_stop, streetNames.test.ts, the WASM build and the typecheck, --min 2, up to 40 minutes of waiting for cores. Then one look: the player's bus line of the plan, names with each of the three settings, one picture. What doesn't get cores goes under Left.

**Call made mid-build, 12-29 23:38 (orchestrator, to t8250):** Yes: settle_owed() before reading the copy's service, as the sibling tests do. That is setup, no expected result changes. Rerun the test; other setup slips in it you may fix the same way, up to three runs. An expected value that looks wrong: stop and report. Then in this order, --min 2, up to 40 minutes of waiting for cores: agent_cargo.py wasm, the typecheck, gates, the load invariants. Then the look: the bus line of the plan on Argyle Street, names with each of the three settings, a cut and a second redraw, a typed name cleared, saved and opened again. One picture of the stop panel, one of the Settings row; full paths in the report. And count on player-big: how many stops get a name after opening, how long until the last one, the longest single step. The full Rust run and held saves are the landing's.

**Call made mid-build, 12-30 01:20 (orchestrator, to t8250):** Second Opus review: trainworld/notes/T-8250-review-2.md on disk in the main folder, FIX 2, both small, the rest passes. (1) app/src/map/stationNames.ts:308 and realStations.ts: naming a bus stop, bus station or port after a real station must wait until the list of real stations is loaded, on Cross street too where it is the fallback; a failed download is not 'no station': leave the stop unnamed, to be asked again, as street tiles do now. One rule for all three sources. (2) sim/src/track/bus.rs:1055-1058: skip the cut step for the start when new.first_off, so that a visible stop near a start that was taken out keeps its mark on every redraw; add that redraw to the loop test. (3) While there: 'typed, else stored' stands in four places (busLayer.ts:1451, BusInspector.tsx:467 and 472, CrowdingPanel.tsx:411): one helper. Then agent_cargo.py check, your filtered Rust test, WASM, typecheck, streetNames.test.ts. One game run, Real station picked, opened fresh and a bus line drawn at once beside a real station: the first stop takes its name. Five tasks wait for your files, so no more than this. No cores within ten minutes: Code written, with the commands under Left.

One landing, Rust and app. Written 12-29 from steps 4 and 6 of `trainworld/notes/T-8227-plan.md`, on master `782558fdc` (the T-8179
stack is in). Replaces the earlier T-8250 plan. Neon's check (`trainworld/notes/T-8250-check.md`, pass with fixes) is worked in. Line numbers are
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
- **One place gives out marks:** the start of `write_line_with_service` (`net/edit.rs:583`), on the new record, before anything is compared:
  each placed stop and end still at 0 gets the next number and an empty name, and `marks[2]` does on a closed Manual route only. The same
  function runs once after a load. So no edit can forget it. A `marks[2]` whose loop has no automatic half-way stop just now is unused and harmless.
- **Comparisons:** `LineData::same_service` (`net.rs:701`) clears the marks in its `bare`, as it clears `only`. `built_view` and `was != now`
  (`net/edit.rs:43`, `587`) then need nothing: a record whose stops didn't change carries the marks it had.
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
| A loop's half-way stop becomes a placed one (`wasm/bus.rs:360-366`) | takes `marks[2]`, which goes back to 0 and gets a new number |
| Route redrawn, placed stops (`set_bus_route`, `placed`) | kept (`..*h`); a stop the new route no longer passes goes, as today |
| Route redrawn, ends | an end takes the mark of the nearest old end within 200 m (`STATION_REACH_M`), each mark once, so a reversed route keeps both names; else that of a placed stop the new route dropped, within 200 m; else new. **Never the mark of a placed stop still in `hand` or `hand_kept`** (stops may be 50 m apart, so both would show one name), but for the next row |
| Route cut back to end at a placed stop | the placed stop is still in `hand`, but within 50 m of the end (`HAND_GAP_M`) the end takes its place. The end takes its mark and the placed stop gets a new one |
| Loop redrawn, half-way stop | keeps `marks[2]` while the route is closed and its half-way point is within 200 m of the old one; else 0, so a new number |
| Auto or spacing, then Manual again | kept in `hand_kept` for the session, as the stops are |
| Start taken out and put back (`first_off`) | kept in `marks[0]` |
| Line copied | same marks, same names |
| A station takes the stop, later deleted | the mark stays under it; the name returns, or is given then if it never had one |

## Which name

Extend `newStationName` in `map/stationNames.ts`, the single owner. `nameSource` returns `d.busNameSource` for a bus stop, and for `bus` and `port`
the same, except that `street`, the default, gives `real`: today's order (orchestrator's call, 12-29). Preferred source first, then the others in today's order, then nearest place, then town, as for trams.

| | Real station | Cross street | Neighborhood |
|---|---|---|---|
| Street bus stop | within 150 m | the crossing street, below | as trams |
| Bus station | within 150 m, as today | nearest street on screen, as today | as trams |
| Ferry port | never, as today | nearest named street within 400 m, as today | as today |

- **Default: Cross street** (`T-8227-plan.md:51`). It changes bus stops only. With it, bus stations and ports choose exactly as today: real station, then
  street, then neighborhood (ports without the real station). Any other choice in the row applies to all three.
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

**Test**, for street bus stops, on the route's points up to 150 m along the road each way from the stop:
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
- **When:** on the page, never in `openSave`. Start at `whenGameReady()` (`game/loading.ts:130`: this game is loaded and its first trips are in), lines
  in view first, one line at a time in `whenIdle`. Check on each step that it is still the same game. Each zone's place list is fetched once, as now. The
  visible city never waits (goal Performance 3). A stop placed in this session, also while the save still loads, is named at once and goes before these.
- **In a few batches:** collect the names and send one `busStopNames` when 500 are ready or none are left, never one per line: each message
  costs one state read.
- These names don't mark the game as edited; they go into the next save made. Closed without a save, the next opening gives the same ones.
- **A place list still loading:** the lookup waits for it (`placesNear` loads first) and the stop shows today's words until then. If the fetch
  fails, nothing is written.
- Player-typed names are in `LBK1` and aren't touched. Nothing of the old naming stays: delete `endNames`, `endKey`, `nameEnd`, `useEndNames`.

**Save block** `LNB1` (free on master; `LBN1` is taken): per line, slot and name for each named stop: 0 start, 1 end, 2 half-way, 3+k the
k-th placed stop, written like `LBW1` (`save/blocks/mid.rs:284`). Nothing named, no block. Last in
`BLOCKS`; `sim/save-levels/T-8250.level` with `blocks: LNB1`. Older builds then refuse the save, as for any level.

## Steps

1. **Rust.** The marks, the list, the one place that gives them out, `redrawn_marks` beside `redrawn_ends`, the block, `bus_stop_marks`,
   `bus_stop_name(mark)`, `bus_mark_count`, `name_bus_stops`. No trips, path or service is worked out again for a name.
   Comparisons as under Model.
2. **Clock worker.** `busRow` (`clockDemand.ts:648`) puts `mark` and `name` on `ClockBus.stops`, and `old: true` for a mark from the save. New message
   `busStopNames { names: [mark, name][], game }`, placed where `stationName` is in `clockFollowUpOrder.ts` and the message table, ignored
   for another game. **How names reach the page:** `name_bus_stops` notes the changed lines with `svc.note_edited` (`track/service.rs:1049`; a noted bus line
   always counts as changed, `wasm/touched.rs:188`), and the handler calls
   `later({ net: false, name: true, service: false, trips: false, path: false, early: false, ... })` as `stationName` does (`clock.worker.ts:1038`). That state
   read makes the bus rows of noted lines again (`stateRows.ts:916`) and no others. Send no patch: `namePatch` carries nodes only, and `movedPaths`
   (`clockPatchLines.ts:75-76`) skips a bus line whose path is the same and refuses one whose path isn't. `markEdited()` for new stops only, not for `old` ones.
3. **Page, new `map/busNames.ts`.** On a new world, look at each `ClockBus` object not seen before (a WeakSet, so an edit looks at the lines it changed),
   queue marks without a name, remember those asked. One line's stops go in order, each avoiding the names just given.
4. **Streets, new `map/streetNames.ts`.** The tile read and the crossing test. `roadTiles.ts` gets the `transportation_name`
   reader beside `decodeRoads`, sharing its `Reader`. Only bus stops use it; `stationTool.ts`, `stationPort.ts` and `ferryDraw.ts` don't change.
5. **Readers.** `game/stops.ts` `namedBus`: typed name, else the stop's own, else today's words. `custom` stays for typed names only, so map labels
   don't change. The bus panel, Crowding, the stop's own panel and the map hover all read that one name. Today the first two and the last two disagree.
   The hover (`busStopTip`, `map/busLayer.ts:1445`) reads the typed name, then the stop's own, then today's "End of line" or "Bus stop", not
   `stationNames`, which would say "Bus stop near X" on every automatic stop.
   In Crowding, placed stops then show names in place of "Stop 4".
6. **Setting.** `busNameSource` in `game/ui.ts` beside `tramNameSource`, starting on `street`, with the same check of stored values; the row in `SettingsTab.tsx`.
7. **Docs.** `track-and-service.md`: "Placing stations" (the bus row, bus stations, ports, the crossing test) and "Stops by hand" (names, `LNB1`).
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

`i18n/context.json`: the new key, and `crossStreet` ("a street crossing the track or the bus's road; for new bus stations and ports this choice keeps the usual order").

Changelog, two items: "choose what new bus stops, bus stations and ferry ports are named after" (area other, note: joins T-8227's item) and "fixed
bus stops changing names after loading a save or adding stops" (area other, `--fix`).

## Done when

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, with one new test beside the T-8198 one (`wasm/loop_tests.rs:361-433`): name both ends and two placed
  stops; add a stop between, undo, redo; a name that arrives after a later edit survives undoing that edit; redraw with one end within 200 m and one
  further; reverse; cut the route back to 60 m and to 190 m past a placed stop that stays (the end's mark differs from the stop's) and to the stop itself (the end
  takes its name); a loop's half-way stop promoted; no two stops of the line share a mark after any of these; copy; save and load twice, the same bytes the second time. A line with nothing named writes no `LNB1`.
  Its comment cites `docs/track-and-service.md` "Stops by hand".
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/map/streetNames.test.ts`, a table test of the crossing test: a crossing, a parallel road, a bend in the bus's own road, its
  own name in a second piece, no named street. Its comment cites `docs/track-and-service.md` "Placing stations".
- `node trainworld/checks/t5495-clock-msg-table.mjs`
- `node trainworld/checks/gates.mjs`, `node trainworld/checks/i18n.mjs`
- `node trainworld/checks/held-saves.mjs`. Not run on master for this plan: if it fails, run it with `--new <main tree's app/src/wasm/track>` to see whether master does too.
- `node trainworld/checks/load-invariants.mjs run --url http://localhost:<your port>/` (without `run` it checks nothing). Master passed at `464ba0490`, 12-29 18:12, both saves.
- One game run, on the default setting, on a new line drawn on Argyle Street, Kowloon (camera and helpers in `artifacts/trainworld/scratch/t8198/route.js`, `lib.js`): ends and two
  placed stops get crossing streets, also when zoomed out; a pair on both sides shares one; add a stop, save, reload: same names in the bus panel,
  stop panel, Crowding and hover; a typed name stays, and clearing it brings the first one back; changing the row renames nothing. A new bus station takes the real station's name on the default and
  a neighborhood once the row says so.
- The same run opens `artifacts/trainworld/scratch/t8198/argyle.save` (made before this) twice, with a save between: the names equal what master's bus panel
  shows, both times.
- If the line on Argyle Street or `argyle.save` doesn't give what is described above in 2 runs, stop and report what you saw and the shape you need.
- One picture of Settings > Defaults.

**Stop and ask** if naming old stops holds up the load, or if the state read turns out to read more than the noted lines.

**Settled, Anita has been told (12-29):** the stop's own panel, its hover and Crowding show the stop's name; stops within 50 m share one; bus stations and
ports follow the row, whose label stays "Bus stops".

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
- `trainworld/app/src/workers/clockFollowUpOrder.ts`
- `trainworld/app/src/workers/clockSaveOpen.ts`
- `trainworld/app/src/workers/clock.worker.ts`
- `trainworld/app/src/map/busNames.ts`
- `trainworld/app/src/map/streetNames.ts`
- `trainworld/app/src/map/streetNames.test.ts`
- `trainworld/app/src/map/roadTiles.ts`
- `trainworld/app/src/map/stationNames.ts`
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
