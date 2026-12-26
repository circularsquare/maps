# T-7848 plan: any city with track can be deactivated, with the lines that run there

**Checked 12-25**: `T-7848-check.md` (VERDICT: simplest, pass with fixes) and three reads (`T-7848-read-*.md`). What that adds, and it wins over the text below:
1. `trackCities(w)` is worked out again when `zonesIn()` changes as well as `w`, as `midZone` does: zone outlines load late.
2. `time.ts` is not the builder's: the orchestrator runs it. The builder's own check on load is the count of asks in `inactive_tests.rs`.
3. Opening the Deactivate mode must frame cities with only track too: `locateAllCities` (locate.ts, called by cityPicks.ts) fits stations only today. Add those two files to the change.
5. The wording is Anita's, 12-25 19:00: "Inactive because it runs through a deactivated city (Cheonan)" / "lets do". The notice changes the same way: "{line} is inactive because it runs through a deactivated city ({city})." No review needed for either.
4. Left out on purpose: a spreading terminal whose spare platform's crossover lies over the border in a deactivated city, while the station and the line's own track don't. Rare, and it costs only that crossover's upkeep.

Written 12-25 from the code on master and counts over 48 saves (the last section). Nothing is built. Paths are under `trainworld/`.

Anita, 12-25: "for city deactivation, we currently only show bubbles for zones that have stops. some zones dont have stops but do have track. theyre not disableable. so u just have to pay upkeep for their track. so i guess we should allow deactivating any zone with track?" Asked whether track that running trains use there keeps its upkeep: "if a line runs on track in a deactivated city, it should deactiate the line."

**The rule**: a city with built track or a built stop can be deactivated, and a built line is inactive while it stops in a deactivated city or its trains run on track there. So no train runs on track that costs nothing.

What each case does:
- **A piece of track over a border** belongs to the city its middle is in, halfway between its two ends. Upkeep already goes by that (`edge_inactive` in the sim, `edgeZone` in the app). A line has track in a city when its trains reach the middle of a piece whose middle is in that city. A line that ends at a border station keeps running.
- **Which track counts**: every piece the line's trains cross, both ways, crossovers at its ends included.
- **Buses**: the stops, as today, and busways, which are the player's track. A bus driving through on ordinary road keeps running and pays for its road outside the city, as today (`bus_paid`). No bus in the 48 saves uses a busway; buses driving through on road were not counted. **Ferries**: the ports only.
- **Blueprint track** costs no upkeep, so it gives a city no bubble. **Blueprint lines** stay "Planned", whatever city they cross.

## What the player sees
- Deactivate mode has a bubble for every city with built track too, in the same look, and "Deactivate all" and the box take them in.
- The bar counts lines that only run through a picked city. "Inactive lines also serving active cities" lists a line if it **stops** in an active city, and "no running lines left" goes by stops too: a city a line only runs through isn't served by it.
- A line made inactive by its track looks and behaves as one made inactive by a stop: faded, trains kept, no room taken on shared track.
- A track-only city gets no row in the Cities tab, active or not. It has none today.

Text, old -> new, one wording for both cases ("runs through" would be false for a line that ends there):

| Key | Old | New |
|---|---|---|
| `lineRunning.inactive` | Inactive because it stops in a deactivated city ({city}) | Inactive because it runs through a deactivated city ({city}) |
| `lineRunning.nowInactive` | {line} is inactive because it stops in a deactivated city ({city}). | {line} is inactive because it runs through a deactivated city ({city}). |

The other strings stay. Rewrite the two keys' notes in context.json, and those of `linesTab.inactive` and `citiesBar.alsoServe`. No changelog item: deactivating is unreleased, and c1084 ("their lines stop") stays true.

## How
**Sim, which decides.** `track/inactive.rs`: `stops_inactive` becomes `line_inactive(net, l, ls)`: the stops as today, then the piece of each entry in the live runs' `segs` (`d_piece`, each piece asked once), then a bus's `bus_busways` pieces. It stops at the first yes and returns at once with no inactive city. `edge_inactive` moves here from `wasm/money.rs`, so upkeep and lines ask the same function. `build_line` (service/build.rs:459) is the only caller, so capacity, trips, trains, load and undo follow with no change.

**App, which names the city and works out a pick.** The sim can only say yes or no about the list in force; the bar needs every line's cities under a list not in force yet. The page already has each piece's lines, way back and busways included (`w.edges[].lines`, `lineEdgesOf`).
- `game/regionRules.ts`: `trackCities(w)`, one pass over `w.edges` with `edgeZone`: the cities with built track, and each line's cities by its track. Worked out when asked and kept for that world object, so there is nothing to refresh.
- `game/lineRunning.ts`: `lineCities(w, l)` gives the cities a line stops in and all its cities. It replaces `lineStops` and `inactiveCityOf`. The panel, hovers, network diagram and notice name the first of them that is inactive.
- `game/pickCities.ts`: its own `lineCities` table is built from that function. A line is off if any of its cities is picked. `citiesToPick` adds the cities with built track.

In all 48 saves the page's pieces for a line equal the pieces the sim's trains cross (3,054 rail lines, 0 differ), and an inactive line keeps its rows (275 of 275), so the two sides agree.

Not touched: `placesUsed` already counts track, so a track-only city stays on the list after a load. The Deactivate button still needs one built stop.

## Time
- **No deactivated city**: no question is asked, on edits or on load.
- **An edit**: only the lines it rebuilds are asked, about 3 µs a piece. The longest line in the big save has 376 pieces (about 1 ms), the longest in any save 2,200 (Korea, about 7 ms). No scan of the world.
- **Load with deactivated cities**: at most one question per piece per line, 10,102 on the big save (about 30 ms). Upkeep and stops ask 24,427 there today (0.3 s, with a third of its cities off).
- **One click or the box**: sets of city ids only, as today. No geometry.
- **Opening the mode**: finding the city of all 7,965 pieces takes 0.17 s once on the big save, then 5 ms. The slowest save took 0.4 s.
- **Bubbles**: the big save goes from 92 to 95, the typical one from 3 to 6. The most is 252 to 316 (North America). Each is one page element placed as the map moves, as now.

## Old saves
Deactivated cities are not in the live game: 0.5.1.1 (d85d89fc7, build my1szh8z) has neither `inactiveCities.ts` nor `inactive.rs`; T-7505 landed on master on 12-24 (0579ee362). Of 1,775 save files here (32 unreadable), 3 have deactivated cities, all made by our own agents on 12-24 and 12-25, and in those 0 lines only run through one. So 0 player saves and 0 lines change.

**Pick: convert nothing, and land this before 0.5.2 goes out**, since 0.5.2 is the first release with deactivated cities. GOALS.md Saves 1 stays true. If 0.5.2 went first, a player who had deactivated Cheonan in the Korea save would find 16 lines that pass it without stopping inactive on opening, KTX Cheongnyong (Seoul to Busan) among them. Only then ask Anita: (a) let them go inactive, with the reason on each line (my pick then), or (b) make such cities active again on load. A game Anita has on 8800 with deactivated cities changes this way at its next load; its list is in her browser and wasn't counted.

## Reactivating, undo, edits
- **Reactivating** is the same save and reload. Every line is built again at load, so it runs with the trains it kept. A line through three deactivated cities needs all three active; the text names one at a time.
- **An edit that puts a line on track in a deactivated city** (a stop beyond it, a waypoint, a rebuild) makes it inactive with the notice above. **Undo** runs it again. Same path as for a stop today. Nothing is refused.

Left as it is, both rare and right again after the next load or state: a station placed on a piece that spans the border gives its halves to different cities, and other lines over it aren't rebuilt by that edit; a line just edited can read "Planned" for a moment (notes/T-7505.md).

## Production files
- trainworld/sim/src/track/inactive.rs, trainworld/sim/src/track/service/build.rs, trainworld/sim/src/track/wasm/money.rs
- trainworld/app/src/game/regionRules.ts, trainworld/app/src/game/lineRunning.ts, trainworld/app/src/game/pickCities.ts
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json
- Comments that say "stops in" only: trainworld/sim/src/track/mod.rs, trainworld/sim/src/track/service.rs, trainworld/app/src/game/inactiveCities.ts, trainworld/app/src/game/types.ts, trainworld/app/src/game/vehicle.ts, trainworld/app/src/workers/infoRows.ts, trainworld/app/src/workers/protocolState.ts
- trainworld/docs/track-and-service.md (6.5 "Inactive cities"), trainworld/docs/ui-panels.md ("Inactive cities"), trainworld/docs/ui-map.md (line 1198), trainworld/SPEC.md (line 413)
- trainworld/wiki/upkeep.md, trainworld/wiki/read/upkeep.md (through the wiki's own build): "any line that stops there stays parked" -> "any line that stops there or uses track there stays parked"

**Overlaps**: start after T-7852 is on master (it holds wasm/money.rs, protocolState.ts, types.ts, en.json, context.json). T-7727 and T-7806 share only docs/track-and-service.md, other sections, and T-7806 protocolState.ts, other lines. None of the three has inactive.rs or service/build.rs.

## Tests
Extend, add none. In `sim/src/track/service/inactive_tests.rs`:
1. `a_line_through_an_inactive_city_pays_nothing_for_its_track_there`, renamed `a_line_through_an_inactive_city_stops`. Expected results that change, approved here: it runs `[true, true]` -> `[true, false]`; its own upkeep share, own minus 4 km -> 0, before and after the waiting room. The whole upkeep stays 4 km lower. Add: loaded active again it runs as before; and with the city from 3,100 to 4,900 m, which holds no piece's middle, it runs.
2. `undoing_a_stop_in_an_inactive_city_leaves_the_line_running`: a second round with the city only between Mid and East, so the added stop is beyond it.

Every other expected result there stays; a changed one is a stop. In `app/src/game/moneyRules.test.ts`, beside the `placesUsed` case: `trackCities` finds a city with only built track, not one with only blueprint track, and gives a line its city.

## Checks
1. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test inactive_tests`, then `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` once after review.
2. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app src/game/moneyRules.test.ts` and the same for `src/game/pickCities.test.ts`, `node trainworld/checks/i18n.mjs`, `node trainworld/checks/gates.mjs`.
3. One game run (`node trainworld/checks/play.mjs start`) on player-typical.save: 6 bubbles (master 3), Shizuoka, Shiga and Kansai new. Pick Shizuoka alone: 1 city and 1 line, and the line is listed as also serving active cities. After Save and reload the line is inactive with the new text and the upkeep is lower. Active again: 7,294,746.65 rail trips a day and US$194.545M upkeep, as notes/T-7505.md has them for master. One screenshot of the mode.
4. `node trainworld/checks/edit-work.mjs <tree> --saves typical`: equal to master, as the save has no deactivated city. Then copy artifacts/trainworld/scratch/t7848/time.ts to your scratch folder, point it at your tree, and run it on scratch/t7817/big-B.save: the load asks at most 10,102 more than master's in the same run. More means lines are built twice: stop and report.

Rule rows: 0. Save level: unchanged. Derived state: `trackCities`, kept for one world object, nothing to refresh.
**Deletes**: `stops_inactive`, `lineStops`, `inactiveCityOf`. Estimate: 60 to 75 minutes, one landing.

## Where the numbers come from
artifacts/trainworld/scratch/t7848/: `heads.mjs` (save headers), `count.ts` with `out/*.json` (41 held saves, the big save, the 3 detour tour saves, the 3 with deactivated cities), `typical.json`, `time.ts`. Main tree's WASM of 12-25 18:29. In the big save 17 of 326 rail lines run through a city they don't stop in, and 12 of the 48 files have such a line.
