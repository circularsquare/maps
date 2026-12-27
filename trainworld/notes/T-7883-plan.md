# T-7883: cable cars as a kind of track, stage 1 of 6

Written 12-27 by reading master b289283db; nothing was run. Checked 12-27 (notes/T-7883-check.md): the simplest model; its fixes are folded in. **Anita said yes to its two new rule rows on 12-27: "cable cars: ok"** (a-2026-12-27-13; `--rules-ok` with those words). Second look 12-27 (notes/T-7883-check3.md) passed, its two fixes are in: **ready, starts after T-7998**. Design: notes/T-7883-track-design.md. Built after landing 4; read again 12-27 on master 11f77b597, with T-7928, T-7930, T-7984, T-7991, T-7760, T-7959 and T-7970 in: see "Read again" below.

**The rule:** a cable is two tracks, one each way, its cabins go round from one to the other at an end station, and they wait for nothing. Everything else is as on train track.

## Read again, 12-27 (this section wins where the text below differs)
**Order: right after T-7998, before T-7997.** Not beside T-8014, T-7996, T-7997, T-7998 or T-7999 (params.rs, app_tables.rs). If step 1's trial stops, T-7997 goes ahead without waiting.
- **What still holds**: every function and all 19 places of step 4 are where this plan says, except `find_crossings` (derive.rs:590, its Flat answer near 647), `build_cands` (propose.rs:251) and the kind's bits (encode.rs:326, decode.rs:513). Every crossover a click lays (T-7970) still comes from `build_cands` or `turn_need`, so the two guards are still enough. T-7984's picker is offered only for types in `TrainType::PICKS`, so a cabin gets none.
- **Numbers, with T-7998 in**: track kind 7 (the save's last 3-bit value; T-7999 then adds the fourth bit, as its plan says), family 5, join group 4, quote rows 12 and 15 (codes of their own, so the 15 that means tram cars elsewhere in the quote is no clash), fleet 10, `fleetCable` after `fleetRubber`. Where this plan says kind 6, family 4, join group 3, rows 11 and 14, fleet 9, read these. If a number is taken at build time, take the next free one.
- **`TrainType::Cabin`** goes last in `ALL` and both tables; `of_line` gets `5 => Cabin`. Its row needs T-7930's `brake` and `pull` too: 1.0 and the boats' `[1.0, 1.0, 1.0]`, since the rope gives the same pull at any speed. (My guess.)
- **`holds_track` and `min_gap_s` are columns of `TrainSpec`**, as T-7930 made boats rows: the three boats and the cabin are false. A bus line has no type and answers false.
- **The 1,000 vehicles are one shared file now**, app/src/game/maxVehicles.json. It stays; `most_trains` reads it.
- **App tables that don't compile without a row**, or throw: `strokeLooks` (map/trackStrokes.ts: 0, drawn as train track until stage 2), `LENGTH_ROW` (ui/Blueprint.tsx: `blueprint.lengthLevel`), `MODE_OF_TYPE` (game/trainTypes.ts, T-8001's: `"train"`), `FLEETS`, `TYPE_FLEETS` and `TABLE` (game/fleets.ts: `cableCars`, mode `"train"`), `fleetCostTip` (ui/MoneyTab.tsx: shares the `cars` case). All stand-ins until stage 4 gives the cable its mode and words, since no player can have one: no strings now. `specOf` needs the row in trackSpecs.ts, which is generated. No row in `TRACK_TYPES`, `STATION_KINDS` or `MODES`.
- **Upkeep**: track upkeep is regular's until stage 4 sets it with the price list. T-7997 comes after and gives the cable `upkeep_cut` 0 and the cabin `wear_train_km` 0. T-7996's station upkeep by riders counts a cable's stations as train stations.

## Where the design is wrong, or a simpler way exists
1. **The turn: right in kind, one part false.** The three places it names are the only ones that decide the turn, and what comes after them answers right as it is (table below). But "no crossover is laid or offered" does not follow: the router looks for crossovers on any piece of two tracks (net/propose.rs:225), and a Terminal lays scissors (wasm/turns.rs:1244). Two guards, step 3.
2. **No fourth save bit.** Take the next free kind number: 6 today. It fits the 3 bits, so no save code changes. Number 8 would need two empty rows in every table indexed by kind (`TrackKind::ALL`, `TRACK_SPECS`, `NEXT_TRACK_SPECS`), and the app's `specOf` (game/trackKinds.ts:15) looks a kind up by position and throws on a gap.
   The bit is the job of whichever of cable, rubber-tyred metro and maglev lands third.
3. **`holds_track()` is needed for the trial itself**, not only for tidiness: with a turn counted as a train's, one end takes a cabin every 240 s (`POOLED_TURN_MIN_S`, upgrades.rs), 15 an hour in place of 300.
4. **Nothing gives the 12 s floor today**: the only limit is 1,000 vehicles a line (world/settle.rs:222). Step 5 makes both one number.
5. **A 20 m ramp slows cabins**: a ramp's limit is 0.8 km/h a metre, so 16 km/h. At 27 m a level they keep 21.6. The row says aim 27, shortest 20.
6. **Already done:** `crush()` reads `car_crush` (service.rs:466), so a 10-rider cabin needs only its row.
7. A line always ends at stations; the cable itself may run on past the last one, bare. That works and stays allowed.

## The turn, place by place
A to B and back on one cable: out on track 1, round at B, back on track 2, round at A.

| Place | Today | Verdict |
|---|---|---|
| compile.rs:827 `build_node_tracks`, station at a node | a turn needs `x.track == y.track` | **change** |
| compile.rs:1461 `cut_from`, station inside a piece | same part, same track, other way | **change** |
| compile.rs:1481 `turns_into`, the cut half | same track only; its node half asks `turns_from` and follows | **change** |
| the router (net/steps.rs, cycle.rs, aims.rs), `check_line`, `steps_on`, `runs_gap`, `cycle_gap` | ask `turns_from`, or `turns_back` (validate.rs:736), which goes by side of the station; the cycle closes on the entry it started from | works |
| the saved path; `reverse_entry`, `partner_entry` (compile.rs:590), `partner_back` (perdir.rs:643) | the way back is each entry's partner track | works, and is exactly a cable's way back |
| net/stations.rs:855 `first_stop_point_as`, net/paths.rs:509 | a run's first stand is on the track it arrived on, by `turns_into` | works after the change |
| service/build.rs `rail_line`, `end_short`, round trip (service.rs:716) | by side; one turnaround an end | works |
| net/turn_end.rs:442 `end_turn` | `path_key(depart) != path_key(arrive)` gives no second platform and no reason | works, by luck; the test holds it |
| capacity.rs:509 | a turn holds the arrival platform | skipped by `holds_track()` |
| stub turns, shunts (stubturn.rs, shunt.rs) | start from single track, or a track that runs both ways | never on a cable |
| net/propose.rs:225 `build_cands` | offers crossovers on any 2+ tracks | **change** (guard) |
| net/turn_end.rs:168 `turn_need` (scissors, crossovers.rs:961, links.rs:282) | pairs the two tracks for scissors | **change** (guard) |
| wasm/gap.rs:854, order_table.rs, cut_off.rs, detour.rs, route_search.rs | by side, or through `turns_from` | works |
| wasm/polylines.rs:306, runrows.rs:48 `mirrors` | the way back is drawn on the partner track | works |
| app map/terminalBays.ts:303 | an end with one platform holds one train, the next waits short of it; a cabin stands on track 1, then starts on track 2 | **stage 3**: cabins would queue outside, and jump sideways |

- **Track running on past the end station**: the router turns at the stop (`turn_end`), at a cut or a node alike. A bare end gets no cable turn, so nothing goes there.
- **Can't be known without running**: that the router picks this turn with nothing else in the way, and that the settle leaves a line with no limits alone. Step 1.

## Steps
1. **The trial, alone, before anything else.** The track row, the cabin row, `ring` (step 2), the three turn places, the two guards, `holds_track()`, the 12 s floor, and the test below. Copy the scene of `t4485_monorail_cars_are_a_fleet_of_their_own` (wasm/tests/fleet_tests.rs:360) with `set_route_kind(6)`, 20 m stations and level +1.
   **Stop here and report** if, after 2 runs, the line has an issue or is broken, a crossover was laid, either end does not change track, or it does not run a cabin every 12 s. Send: both runs' entries (piece, track, way), `issues()`, the crossover count, round trip, trains, and which row of the table above was wrong. No second way of turning is tried.
2. **One column, `TrackSpec::ring`**, true for the cable alone: its two tracks are one ring. The turn, the crossover guards and the track checks read it; no code asks for the kind by name.
   One helper, `Network::turn_track(t)`: the partner on a ring, else `t`. compile.rs:827 becomes `station && y.track == turn_track(x.track)` for a ring (never at a bare end), else as now; `cut_from` and `turns_into` use the same helper.
3. **Guards**: `build_cands` returns nothing on a ring, `turn_need` returns None. `set_station_upgrade` (wasm/upgrades.rs:29) refuses a Terminal there, as on a one-track station.
4. **`LineSvc::holds_track()`**, false for a bus, a boat and a cable, from a `holds_track` column in the train type table (boats' rows take it over if T-7930 is in). It replaces `!is_bus()`, and `!ferry` beside it, in these 19:
   capacity.rs 393, 794, 1011, 1016; capacity/sections.rs 50; spacing.rs 186, 245, 272; nudge.rs 90; move_train.rs 114, 258; gap_pass.rs 547, 678, 891, 935; gap_pass/auto.rs 382; span/gaps.rs 113, 189, 213.
   - The design's list is complete. The other `is_bus()` readers ask "has it a track, a platform, a bus's size" and stay: boarding.rs 1079, boarding/hour.rs, service.rs, all of wasm/, world/history.rs 1849, sim/src/demand/network.rs 498.
   - timing.rs and overtake.rs have no such test: they start from shared capacity rows, and a cable has none.
5. **The floor**: column `min_gap_s`, 12 for a cabin, 0 for the rest. `most_trains(round trip, type)` in world/settle.rs is the smaller of 1,000 and round trip / `min_gap_s`; `fleet_for` and `count_caps` ask it in place of `MAX_VEHICLES`. `count_caps` gives no cap today where no track limits the line: it must for a cable.
   Callers of `fleet_for`: lattice.rs:582; settle.rs:239, 505, 578, 621. The app's copy (`headwayFloor`, `autoTrainsFor`, game/world.ts:410) follows at stage 4, when a player can set one.
6. **What a cable may be**, in `check_edge` and `check_node_with` (net/validate.rs), so every tool and automatic edit is refused in one place, with `Issue::Tracks`:
   - two tracks, one each way, partners (the test inside perdir.rs:185 `one_way_kept`, moved out and shared). This refuses add track, delete one track, one way, both ways, passing tracks, one-track drawing and hand-laid crossovers, with nothing in those tools.
   - at most two pieces at a point, on opposite sides, and no blueprint branch point on the piece (`Tracks::blueprint_nodes`: a planned branch doesn't split the piece, so counting pieces misses it).
   - Already refused by the join group: joining or retyping to another kind (`check_node_with`, `kind_ok`). Automatic flyovers and old-save loops skip it (family 0 or single track only).
7. **One line on a cable**: in `validate`'s loop over the edited lines, not in `check_line`, which also decides whether a standing line is broken: there, a second line would break the first.
8. **Crossings**: `find_crossings` (net/derive.rs:647) calls a hit Flat only where neither piece is a ring, else Bad. `crossing_issue` then answers `FlatCrossing`, whose words fit; `Crossing` talks about ramps. A cable crossing itself or another cable is covered.
   `flat_spans` reads levels, never kinds, so track drawn over a cable ramps over it and a cable over track, as they are.
9. **Levels**: `lowest_level: Lv::of(1)`; `check_edge` 271 already takes any value. bridges.rs needs nothing: `raise_end` and `bridged` act on ground level only, and `shaped` goes up first from +1. Its second try goes down to 0, which `check_edge` refuses.
10. **Water**: `WATER_SPAN_MAX` becomes the column `water_span_m`, 30,000 and 1,000. The constant stays, as the value of the rail rows: wiki/water.md reads it. Readers in the code: validate.rs 290, 367, 368, no others. Joined pieces share a kind, so the first piece's value serves the walk.
11. **Tables**: `trackSpecs.ts` regenerated (`write_track_specs`), `FLEET_ROWS` row 9 (`vehicle: 1`, so the blueprint's cost list counts cabins as train cars, as for monorail), `fleetCable` in saveFile.ts `FLEET_FIELDS` (clockPanic.ts:210 compares the two lengths), a pool row for number 9 in game/fleets.ts if T-7991 is in (its test asks for one), readers of a line's type in the app **(after T-7928)**.

| Row | Values |
|---|---|
| Track | family 4, join group 3, +1 and up, 21.6 km/h, platform 20 m only, ramp aim 27 and shortest 20 m, quote rows 11 and 14, not on sight, ring, water 1,000 m. US$7M a km on any ground (0.0933 at every level, terrain and water 0). Smallest curve 12 m, the busway's: the design gives none; stage 2 settles it with the slow turns |
| Cabin | 21.6 km/h, acceleration 1.0, 10 riders (scale 10/240), 1 car, 40 s stops, 60 s turning, US$0.30 a train-km and 0 a car-km, fleet 9 at US$0.1M, gap 12 s, holds no track. Same in both rule sets |

## 7,200 departures a day each way
- **Bounded, by the 12 s floor.** Work and memory go with trips times stops: at most 7,200 a run in each account, 14,400 worked through (a warm day first), 600 an hour in the drawn hour. At 10 stops the loads are about 0.3 MB a run and kind of day. A bus line may already be denser: its only floor is the 1,000 vehicles.
- **Loops over departures**: `simulate_with` (boarding.rs), boarding/hour.rs and day.rs, `run_deps` and `hand_over` (service.rs, sorted, no pair loop), `station_departures`, the app's drawn hour. **Skipped by the shared test**: spacing, gap pass, moved trains. The timing pass has no group to put it in.
- The trial prints cabins, trips and `Boarding::mem_bytes` beside a bus line of the same stops every 12 s in the same run. Reported, no pass mark.

## Saves
- Kind 6 in the bits that are there (encode.rs:306, decode.rs:461, blocks/mid.rs:741, pipeline/readsave.py:152): no reader changes. `save-levels/T-7883.level` with no block, so an older build refuses the save, as for monorail.
- A cable's line, type and cabins save as a train line's **(after T-7928)**. Old saves load as they were.
- If number 8 is wanted all the same: bit 11 was half of single track's joins in body levels under 4 (decode.rs:551) and must be 0 since (decode.rs:558), so it takes a new body level, that check and readsave.py.

## The other plan-check questions
- **A player sees** nothing: no button makes a cable, and `set_route_kind` is not called with 6. No strings, no changelog.
- **Exceptions to "as on train track"**, all from the design, all keep: +1 and up, no flat crossing, 1 km of water, one line on a cable, no branches, no Terminal. The last three follow from the ring. **Derived state**: none added; the turns stay in the compiled node table.
- **Edit time**: no new pass. The checks are a fixed amount per touched piece or node; the one-line check reads the lines on each piece of the edited line's path; the crossover search does less.
- **Penalties, limits and refusals removed**: none.
- **Goals**: none further away now, since nobody can draw one. **Before stage 4 Anita must word two**, quoted: "A track you draw is refused only in these cases" (Track 4) has no line for crossing a cable on its level, for a branch off one, or for 1 km of water ("more than 30 km of open water"). Track 8 wants fewer rules; this adds two.

## Track rule rows (Anita said yes 12-27, "cable cars: ok": `--rules-ok` with those words; the next free numbers)
**They go against goal Track 8, and she took them all the same**, which wants the list 30% shorter than the 118 rules of 12-15: 106 rows today, 83 or so wanted, 108 with these. **Tried first: putting the cable into rows that exist, by its kind's own values, as monorail went into R109.** That works for what a cable joins (R109), its curves (R108) and its levels, and not for these two:
- *The turn.* No row's value says which track a train leaves on. Today it is the one it stands on, and a cable's cabin leaves on the other. Two ways round it were looked at. A real loop of track laid at each end would follow the balloon rules, but the game would have to lay a 2 m curve at every end and take it away again when the cable is drawn on. One track in the simulation drawn as two is what Anita turned down on 12-26.
- *The crossing.* R10 gives every other pair of kinds a flat crossing where trains wait for each other. A cabin waits for nothing, so a flat crossing would have trains and cabins pass through each other, which she asked not to have (12-26).
One sentence for both would still count as two by the goal's own words, so they stay two plain rows.
- "A cable is always two tracks, one each way, and a cabin goes round onto the other track at the station ending its line." (24 words) Test 1.
- "No other track crosses a cable on its own level, and none branches off one." (15 words) Test 2.
- R109 already says any other kind joins only its own; its three params.rs tests gain the cable and lose nothing.

## Tests and what to run
1. `t7883_cabins_go_round_at_both_ends` (wasm/tests/fleet_tests.rs). One cable, two stations, a cabin every 12 s. Three shapes in one table: stations inside the piece with cable running past, stations at the piece's ends, and an end station where two pieces meet.
   Each: no issue, no crossover before or after a Terminal is asked for, run 2 is run 1's partner tracks backward, round trip is both runs plus 120 s, cabins are round trip / 12 rounded up, a headway of 5 s runs as 12, no capacity row names the line, and it saves and loads the same.
2. `t7883_what_a_cable_refuses` (wasm/edit_table_tests.rs, as a table): a third track, one track, a way set, a branch at a point and a planned branch mid-piece, a second line, ground level, 1.2 km of water, and train track across it on its level. Allowed: the same crossing a level up, both ways round.
3. Extended: `t4483_monorail_starts_at_ground` (each kind's lowest level), `t4484_on_sight_and_ramps_are_row_values`, the type row table at fleet_tests.rs:421 **(after T-7928)**, `t7691_a_lines_type_follows_its_stops_and_pick` (family 5), and `t7299_owned_fleets_replace_all_counts`, whose lists of 10 become 11 with T-7998 in (one more fleet, no other expected number changes). `trainPicks.test.ts` asks every train type for its words in two line panel strings: it skips `cabin`, as it does boats, until stage 4 writes them. Its comment says so.

Both new tests are named by the new rows, so the count of unnamed ones doesn't rise. Run `agent_cargo.py test write_track_specs --ignored`, then `test --full` once plain and once with `--next`; typecheck; `node trainworld/checks/held-saves.mjs --new <the tree's WASM>` (put master's result here at launch); `edit-work.mjs <tree> --saves typical` once, since the router's guard and the edge checks run on every edit. No game run: nothing to see.

## Production files
- `trainworld/sim/src/track/params.rs#TrackKind#TrackSpec#TRACK_SPECS#NEXT_TRACK_SPECS#TrainType#TrainSpec#WATER_SPAN_MAX`
- `trainworld/sim/src/app_tables.rs#render_ts`, `trainworld/app/src/game/trackSpecs.ts` (generated)
- `trainworld/sim/src/track/compile.rs#build_node_tracks#cut_from#turns_into#turn_track`
- `trainworld/sim/src/track/perdir.rs#one_way_kept`, `trainworld/sim/src/track/net/propose.rs#build_cands`
- `trainworld/sim/src/track/net/turn_end.rs#turn_need`, `trainworld/sim/src/track/net/derive.rs#find_crossings`
- `trainworld/sim/src/track/net/validate.rs#validate#check_edge#check_node_with#crossing_issue#bridged_water_through`
- `trainworld/sim/src/track/service.rs#LineSvc#holds_track`, `trainworld/sim/src/track/service/build.rs#rail_line#same_build`
- `trainworld/sim/src/track/service/lattice.rs`, `trainworld/sim/src/track/world/settle.rs#fleet_for#auto_trains#count_caps#auto_counts`
- `trainworld/sim/src/track/capacity.rs#running#line_active_rail#stretches`, `trainworld/sim/src/track/capacity/sections.rs#live_ports`
- `trainworld/sim/src/track/spacing.rs`, `trainworld/sim/src/track/nudge.rs#nudgeable`, `trainworld/sim/src/track/move_train.rs#move_range`
- `trainworld/sim/src/track/gap_pass.rs`, `trainworld/sim/src/track/gap_pass/auto.rs`, `trainworld/sim/src/track/span/gaps.rs#line_pats#shared_hops#groups`
- `trainworld/sim/src/track/wasm/upgrades.rs#set_station_upgrade`, `trainworld/sim/src/track/wasm/money.rs#FLEET_ROWS`
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs`, `trainworld/sim/src/track/wasm/edit_table_tests.rs`
- `trainworld/sim/save-levels/T-7883.level` (new), `trainworld/app/src/workers/saveFile.ts#FLEET_FIELDS`, `trainworld/app/src/game/fleets.ts`, `trainworld/app/src/game/fleets.test.ts`, `trainworld/app/src/game/trainPicks.test.ts`
- `trainworld/app/src/game/trainTypes.ts#MODE_OF_TYPE`, `trainworld/app/src/map/trackStrokes.ts#strokeLooks`, `trainworld/app/src/ui/Blueprint.tsx#LENGTH_ROW`, `trainworld/app/src/ui/MoneyTab.tsx#fleetCostTip`
- `trainworld/docs/track-rules.md`, `trainworld/docs/track-and-service.md` ("Track settings", "Trains and lines")

## Size, and one landing or two
About 400 lines, 130 of them tests; about 95 minutes, Opus (a guess, set beside maglev's 60). **One landing, with step 1 as a hard stop inside it.** Splitting off steps 6 to 10 would leave a kind on master whose rules aren't enforced, for no smaller risk: the risk is all in step 1.

**Done when** test 1 shows cabins every 12 s going round at both ends in all three shapes with no crossover, test 2 shows each refusal, the full suite passes under both rule sets, and held saves load as on master.
