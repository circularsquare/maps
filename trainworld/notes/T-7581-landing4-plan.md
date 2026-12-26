# Landing 4 of the new modes: the train type on a line

One plan, three tasks that land one after the other: A, B, C (ids at each heading). Written 12-26 by reading, against master 0fc8ea506 and t7692's tree.
Starts once T-7692 (acceleration), T-7694 (the switch) and T-7595 (one room number) are in.

**The rule:** a line stores one thing about its trains, the type the player picked, and every number about how they run comes from that type's row.

Today it stores `fast` (true or false), a stop time and a turnaround, and code in four places keeps the last two in step with the line's stops.

## The model

- `TrainType` gains `Metro` and `Intercity`. Their rows are new, so they hold her numbers from the start, the same const in today's and the next table; no player can pick them until landing 5.
  | Row | Top | Accel. | Stop | Turn | Riders a car | Longest | Runs for | Cars from |
  |---|---|---|---|---|---|---|---|---|
  | Metro | 100 | 1.2 | 25 s | 180 s | 160 (scale 1.0) | 12 | $4 a train-km + $2.50 a car-km | the train's pool |
  | Intercity | 160 | 0.9 | 60 s | 180 s | 140 (scale 0.875) | 20 | $4 + $2 | the train's pool |
- `LineData.fast` becomes `pick: TrainType`: the player's choice at train stations, `Train` for every other line. Allowed picks: Train, Metro, Intercity, HighSpeed. The check in
  `write_line_with_service` (edit.rs:526) reads: a pick other than Train needs a line whose stops are all train stations (family 0).
- `Network::line_type(l)` stays the one answer to "what runs here": the pick unless it is Train, else the stops' family's type. `TrainType::of_line(family, pick)`.
- **One stop time and one turnaround**: `Network::stands(&LineData) -> (f32, f32)` and `line_stands(l)`: a bus 30 and 120 s, a boat `Boat::dwell_turn()`, a train its type's row. It takes a line's
  data because route search asks about lines not yet saved (cycle.rs:206).

**Dropped as worse:** `fast` beside a type (two fields to keep in step); a save field for the line's whole type (the stops already say tram or monorail, and the two could disagree).

## Saves

- High-speed lines stay in `LHS1`, as today. A new block `LTY1`, right after it, lists the Metro and Intercity lines (count, then index and code: 1 metro, 2 intercity; written only when there is one). So a pick is in exactly
  one of the two, a save without the new types keeps its bytes, and no save level goes up now. This differs from the master plan, which retired `LHS1`: that would have raised the
  level of every save for no gain.
- A build from before this landing can't read `LTY1`. Until 0.6 only `?channel=next` games can have it, and T-7694's mark refuses those. **T-7795 (delete the switch) must raise the save level**, or an open 0.5 tab given a 0.6 file says it is
  damaged where it should say it is newer. Add that line to its row. An unknown code on load is that newer save too: refuse, never guess a train.
- The two times stay in each line's record, written from `line_stands`, so the layout doesn't move; a load reads past them. `bump_tram_dwell` goes.

**One thing moves in old games**, in C: older tram lines turn in 2 minutes, as new ones do, not 3. In the 44 smallest of the 109 Community saves we hold (read 12-26 with the game's own code), 80 of 111 tram lines still
turn in 3, among them all but 2 of those in saves below level 41. In the 58 smallest, every other line but one has its type's numbers. A round trip gets 2 minutes shorter, so a line needs the same trains or fewer. No line loses anything but one former tram line, now a train, that goes
from 2 minutes to 3.

## A: the pick in the sim (T-7929)

1. params.rs: the two rows, `ALL`, both tables, `of_line`. app_tables.rs writes them to trackSpecs.ts.
2. net.rs, net/edit.rs, net/store.rs, net/service.rs: `fast` to `pick`, `line_fast` to `line_pick`; `fit_kind`: a pick goes back to Train when the stops stop being train stations. rebuild.rs:785 the same.
3. save: `LTY1` and its place in `BLOCKS`; `write_lhs1` and `read_lhs1` on `line_pick`.
4. wasm/money.rs: `line_type(line) -> u8` (the type's place in the table; 255 for a bus or ferry) and `set_line_type(id, code) -> u32`; `line_fast` and `set_line_fast` go in B, when the app stops asking. passing.rs:183 asks for `HighSpeed` as it asks for `fast` today.
   wasm/service.rs `line_mode`: Metro and Intercity are 0 (train) until landing 9 orders the modes (her A2: they count as trains).
5. A type switch keeps the line's route: `set_line_type` runs the same `Op::Line` as `set_line_fast`, which leaves the path alone.

**Test**: `t7929_a_pick_round_trips_and_leaves_with_its_stations` (one test): four lines, one per pick, saved and loaded, come back with their picks; the bytes of a network with none of the two new types equal master's (a literal hash);
adding a tram stop to the Metro line makes its pick Train. `fleet_tests.rs`'s row table gets the two rows.

Files: `sim/src/track/params.rs#*`, `sim/src/app_tables.rs#*`, `sim/src/track/net.rs#LineData`, `sim/src/track/net/edit.rs#*`, `sim/src/track/net/store.rs#*`, `sim/src/track/net/service.rs#*`, `sim/src/track/passing.rs#*`,
`sim/src/track/save.rs#*`, `sim/src/track/save/blocks/early.rs#*`, `sim/src/track/save/decode.rs#*`, `sim/src/track/wasm/money.rs#*`, `sim/src/track/wasm/rebuild.rs#*`, `sim/src/track/wasm/service.rs#line_mode`,
`sim/src/bin/realsave.rs#*`, `app/src/game/trackSpecs.ts#*` (generated), the tests that set `d.fast` (capacity, overtake, track, tram: a rename), `docs/track-and-service.md`. About 200 lines, 50 minutes, Opus or Astra.

## B: the app asks for the type (T-7927)

1. `LineStats.fast` becomes `type` (a key of `TRAIN_TYPES`, none for a bus or boat), read from `line_type`. `tram` is worked out from it in one place, stateRowsParts.ts, and stays: 100 readers ask it.
   Readers of `fast` move to it: game/{bridge,fleets,format,lineFigures,money,moneyRules,newHeadway,regionRules,stretchMoney,vehicle}.ts, game/lineActions.ts and game/ui.ts (`newLine`), map/{aheadShow,lineAhead,lineTool,lineToolAhead,networkLines}.ts,
   LineInspector.tsx, workers/{clockEdits,clockDemand,stateRowsParts}.ts. `trainKind(m, type)` reads the running cost and pool from the type's row.
2. The edit `lineFast` becomes `lineType` with the type's key; editTraits.ts, buildSound.ts, lineToolAhead.ts and protocolEdits.ts follow. The panel's two buttons (Normal, High speed) send `train` and `highSpeed`. No string changes.
3. The high-speed stroke on a line, its fare and its 320 km/h stay high speed's own: they ask `type === "highSpeed"`.
4. **Riders a car in the trip model**: demandPack.ts:104 multiplies a line's cars by its type's `ridersScale`; `TRAM_CARS`' multiply in demand/api/service.rs:399 goes, and the everyday layer's (demand/intercity/setup.rs:615) with it. The line message keeps
   `fast` and `tram` as they are and gains `type` for the two new types alone, so no kept answer changes its key and no old game works out its trips again.
   `Network::bus_line` knows a bus by holding less than `TRAM_CARS` of a car: 0.875 is above it, so it holds.
5. wasm: `line_fast` and `set_line_fast` go, with their three checks (incremental-state-rows, t2793-figure-dips, t4170-one-path) and edit_fuzz.rs, frontier.rs moved to the type.

**Test**: in demandPack's unit test (or a new one beside it) a tram of 2 packs 1.5, a train of 8 packs 8, an intercity train of 8 packs 7. `tram_tests.rs:154` tested the multiply in the sim: its expected cars become what it is sent (list old and new).
One game run: a line switched to High speed and back shows its price, speed and cars as on master.

Files: the ones named above with `#*`, `sim/src/demand/api/service.rs#*`, `sim/src/demand/intercity/setup.rs#*`, `sim/src/demand/api/tram_tests.rs#*`, `sim/src/track/wasm/money.rs#*`, `app/src/workers/demandPack.ts#*`, `app/src/game/types.ts#*`. About 220 lines, 50 minutes, Opus or Astra.

## C: stop time and turnaround no longer stored (T-7928)

1. `stands` and `line_stands`; the bus numbers move from game/newLine.ts to params.rs, and the app's ferry ones go (the boat has them).
2. Readers move to it: capacity.rs:459, :539; gap_pass.rs:554; net/cycle.rs:206, :421, :1528, :1556; service/build.rs:275, :512, :603, :705, :797; service.rs:643; timing.rs:104, :227; wasm.rs:699, :712; wasm/snapshot.rs:346, :354. Each asks once per line, outside its loops:
   the answer reads the line's stops.
3. Gone: `LineData.dwell_s`, `.turnaround_s`; `line_dwell`, `line_turn` and their places in net/service.rs; the default pushes in store.rs; `fit_kind`'s and rebuild.rs's time moves; `bump_tram_dwell`; `set_ferry_boat`'s; `line_params`' two numbers; the two arguments of
   `set_line_with_trains`, `set_bus_line` and `set_ferry_line`.
   A type switch must wake what the stored times woke: `same_service` (net.rs:710) and the gap pass's key compare the pick and the stands.
4. **Tests that set odd times** (capacity/tests.rs:696, :761, :785, :806, :1415; gap_pass_tests.rs:235, :669, :688, :721) test rules about long stands, not the setting. One `#[cfg(test)]` field on the network, a line's times by id, read first in `line_stands`, keeps every one of them with its expected result.

**Test**: `t7928_a_tram_line_from_an_old_save_turns_in_two_minutes`: a saved tram line with 180 s loads with 120; a bus, a small and a large boat and each train type give their row's times.
**Changelog**: "Tram lines made in older versions now turn around in 2 minutes, not 3" (area trams, `--fix`), for Anita's review with the release text.

Files: the ones named above with `#*`, `sim/src/track/net.rs#LineData`, `sim/src/track/net/store.rs#*`, `sim/src/track/wasm/lines.rs#*`, `sim/src/track/wasm/bus.rs#*`, `sim/src/track/wasm/ferry.rs#*`, `sim/src/track/save/encode.rs#*`, `sim/src/track/save/decode.rs#*`,
`sim/src/bin/frontier.rs#*`, `sim/src/bin/realsave.rs#*`, `sim/src/track/bench.rs#*`, `app/src/game/newLine.ts#*`, `app/src/workers/clockEdits.ts#*`, `docs/track-and-service.md`, `wiki/stop-times.md` if it says the times can differ. About 230 lines, 60 minutes, Opus or Astra.

## For all three

- **Goals and limits**: none less true, none loosened. Track rules: none.
- **Edit time**: no new pass. `line_type` reads a line's stops, as `line_tram` does today at the same places.
- **Run**: `agent_cargo.py test --full` and once with `--next`; `agent_cargo.py test write_track_specs --ignored` (A); wasm, typecheck, the save checks near the save code (A and C); one game run (B). Edit speed: one count of the edits' work for C, tree against master, on the typical save.
- **Done when**: A and B leave every figure as on master, C moves only the tram lines above, and grep finds no `line_fast`, `dwell_s` on a line or `bump_tram_dwell`.
