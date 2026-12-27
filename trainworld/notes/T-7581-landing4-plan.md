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
- `LineData.fast` becomes `pick: TrainType`: the player's choice at train stations, `Train` for every other line. Allowed picks: Train, Metro, Intercity, HighSpeed. The refusal
  in `write_line_with_service` (edit.rs:526) goes: `set_line_type` asks it instead (a pick other than Train needs stops that are all train stations), and `fit_kind` and rebuild.rs keep picks right after every other edit.
  **This also fixes a fault players have today:** retype a planned high-speed line's track to tram, and undo is refused, because the line comes back before its track does and the write refuses it. (Read in the code 12-26, not run.)
- `Network::line_type(l)` stays the one answer to "what runs here": the pick unless it is Train, else the stops' family's type. `TrainType::of_line(family, pick)`.
- **One stop time and one turnaround**: `Network::stands(&LineData) -> (f32, f32)` and `line_stands(l)`: a bus 30 and 120 s, a boat `Boat::dwell_turn()`, a train its type's row. It takes a line's
  data because route search asks about lines not yet saved (cycle.rs:206).

**Dropped as worse:** `fast` beside a type (two fields to keep in step); a save field for the line's whole type (the stops already say tram or monorail, and the two could disagree).

## Saves

- High-speed lines stay in `LHS1`, as today. A new block `LTY1`, last in `BLOCKS`, lists the Metro and Intercity lines (count, then index and code: 1 metro, 2 intercity; written only when there is one). A save without the new types
  keeps its bytes. The master plan retired `LHS1`; keeping it changes nothing for the saves people have.
- The block comes with `sim/save-levels/T-7929.level`, as every block does, so an older build calls such a save newer. An unknown code on load is refused as newer too (`NEWER_FORMAT`), never read as a train.
- The two times keep their place in each line's record (part C): written as 0, read past. C has a level file of its own for it. Not written from `line_stands`: a save converted without its stations worked out would write a tram's as a train's.
  `bump_tram_dwell` goes.

**One thing moves in old games**, in C: older tram lines turn in 2 minutes, as new ones do, not 3. In the 44 smallest of the 109 Community saves we hold (read 12-26 with the game's own code), 80 of 111 tram lines still
turn in 3, among them all but 2 of those in saves below level 41. In the 58 smallest, every other line but one has its type's numbers. A round trip gets 2 minutes shorter, so a line needs the same trains or fewer. No line loses anything but one former tram line, now a train, that goes
from 2 minutes to 3.

## A: the pick in the sim (T-7929)

1. params.rs: the two rows, `ALL`, both tables, `of_line`. app_tables.rs writes them to trackSpecs.ts.
2. net.rs, net/edit.rs, net/store.rs, net/service.rs: `fast` to `pick`, `line_fast` to `line_pick`; `fit_kind`: a pick goes back to Train when the stops stop being train stations. rebuild.rs:785 the same.
3. save: `LTY1` and its place in `BLOCKS`; `write_lhs1` and `read_lhs1` on `line_pick`.
4. wasm/money.rs: `line_type(line) -> u8` (the type's place in the table; 255 for a bus or ferry) and `set_line_type(id, code) -> u32`; `set_line_type` also refuses a bus or ferry line (their stops read as family 0). `line_fast` and `set_line_fast` go in B, when the app stops asking; until then `set_line_fast` calls `set_line_type`, so it still refuses on a monorail line. passing.rs:183 asks for `HighSpeed` as it asks for `fast` today.
   wasm/service.rs `line_mode`: Metro and Intercity are 0 (train) until landing 9 orders the modes (her A2: they count as trains).
5. The same rename in bench.rs, touched.rs (`line_stamp`), wasm/bus.rs, ferry.rs, lines.rs and the tests that build a `LineData` or read `line_fast` (cycle, save, balloon, built_day, fleet).
6. A type switch keeps the line's route: `set_line_type` runs the same `Op::Line` as `set_line_fast`, which leaves the path alone.

**Test**: `t7929_a_pick_round_trips_and_leaves_with_its_stations` (one test): four lines, one per pick, saved and loaded, come back with their picks; the bytes of a network with none of the two new types equal master's (a literal hash);
adding a tram stop to the Metro line makes its pick Train. `fleet_tests.rs`'s row table gets the two rows. A second test, `t7929_undo_brings_back_a_high_speed_line_after_a_tram_retype`: a planned high-speed line, its track retyped to tram, one undo: the track, the pick and the route are as before.
Both cite docs/track-and-service.md "Trains and lines". Changelog: the undo fault, area track, `--fix`.

Files: `sim/src/track/params.rs#*`, `sim/src/app_tables.rs#*`, `sim/src/track/net.rs#LineData`, `sim/src/track/net/edit.rs#*`, `sim/src/track/net/store.rs#*`, `sim/src/track/net/service.rs#*`, `sim/src/track/passing.rs#*`,
`sim/src/track/save.rs#*`, `sim/save-levels/T-7929.level` (new), `sim/src/track/wasm/touched.rs#*`, `sim/src/track/save/blocks/early.rs#*`, `sim/src/track/save/decode.rs#*`, `sim/src/track/wasm/money.rs#*`, `sim/src/track/wasm/rebuild.rs#*`, `sim/src/track/wasm/service.rs#line_mode`,
`sim/src/bin/realsave.rs#*`, `app/src/game/trackSpecs.ts#*` (generated), the tests that set `d.fast` (capacity, overtake, track, tram: a rename), `docs/track-and-service.md`. About 200 lines, 50 minutes, Opus or Astra.

## B: the app asks for the type (T-7927)

1. `LineStats.fast` becomes `type` (a key of `TRAIN_TYPES`, none for a bus or boat), read from `line_type`. `tram` is worked out from it in one place, stateRowsParts.ts, and stays: 100 readers ask it.
   Readers of `fast` move to it: game/{boarding,bridge,fleets,format,lineFigures,money,moneyRules,newHeadway,regionRules,stretchMoney,vehicle}.ts, game/lineActions.ts and game/ui.ts (`newLine`), map/{aheadShow,lineAhead,lineTool,lineToolAhead,networkLines}.ts,
   LineInspector.tsx, LineTopSpeed.tsx, LineMoney.tsx, MoneyTab.tsx, diagram/graph.ts, workers/{clockEdits,clockDemand,clockSnapshot,stateRowsParts,protocolState}.ts.
   `GraphLine.fast` is optional, so the typecheck won't notice it missing and high-speed lines would lose their stripe on the diagram: make `type` required there. `trainKind(m, type)` reads the running cost and pool from the type's row.
2. The edit `lineFast` becomes `lineType` with the type's key; editTraits.ts, buildSound.ts, lineToolAhead.ts and protocolEdits.ts follow. The panel's two buttons (Normal, High speed) send `train` and `highSpeed`. No string changes.
3. The high-speed stroke on a line, its fare and its 320 km/h stay high speed's own: they ask `type === "highSpeed"`.
4. **Riders a car in the trip model**: the clock worker sends a line's cars times its type's `ridersScale` (clockDemand.ts:553) for every type but the tram, whose share the sim still takes (`TRAM_CARS`, demand/api/service.rs:399): today's tram row says 1.0 (T-7595), and the trip model
   counts 0.75 under both sets of rules. T-7795 (delete the switch) sends the tram's too and drops that multiply. No new field in the demand message: `fast` and `tram` stay, for fares and stairs.
   `Network::bus_line` knows a bus by holding less than `TRAM_CARS` of a car: 0.875 is above it, so it holds.
5. wasm: `line_fast` and `set_line_fast` go, with their three checks (incremental-state-rows, t2793-figure-dips, t4170-one-path) and edit_fuzz.rs, frontier.rs, ramp_speed_tests.rs, fleet_tests.rs, line_tests.rs and clockPatchLines.test.ts moved to the type.

**Test**: one line in the clock worker's demand test (or a new `demandCars.test.ts`, citing docs/track-and-service.md "Trains and lines"): a tram of 2 sends 2, a train of 8 sends 8, an intercity train of 8 sends 7.
One game run: a line switched to High speed and back shows its price, speed and cars as on master.

Files: the ones named above with `#*`, `sim/src/track/wasm/touched.rs#*`, `sim/src/track/wasm/money.rs#*`, `app/src/game/types.ts#*`. About 220 lines, 50 minutes, Opus or Astra.

## C: stop time and turnaround no longer stored (T-7928)

1. `stands` and `line_stands`; the bus numbers move from game/newLine.ts to params.rs, and the app's ferry ones go (the boat has them).
2. Readers move to it: capacity.rs:459, :539; gap_pass.rs:554; net/cycle.rs:206, :421, :1528, :1556; service/build.rs:275, :512, :603, :705, :797; service.rs:643; timing.rs:104, :227; wasm.rs:699, :712; wasm/snapshot.rs:346, :354. Each asks once per line, outside its loops:
   the answer reads the line's stops.
3. Gone: `LineData.dwell_s`, `.turnaround_s`; `line_dwell`, `line_turn` and their places in net/service.rs; the default pushes in store.rs; `fit_kind`'s and rebuild.rs's time moves; `bump_tram_dwell`; `set_ferry_boat`'s; `line_params`' two numbers; and the reading of them. The two arguments of
   `set_line_with_trains`, `set_bus_line` and `set_ferry_line` stay for now, read by tests alone: about 100 files pass them. A scripted sweep takes them out afterwards, in a commit of its own.
   A type switch must wake what the stored times woke: `same_service` (net.rs:710) and the gap pass's key compare the pick and the stands.
4. **Tests that set odd times** (capacity, gap_pass, timing, balloon, scope and world tests, and those passing odd times to the setters) test rules about long stands, not the setting. One `#[cfg(test)]` field on the network, a line's times by id, filled by the setters only when the times differ from the type's (and cleared when they don't, or a test that switches a boat's size would read the old ones), read first in `line_stands`,
   keeps every one of them with its expected result. order_table.rs reads both times too. `close_stands` asks `line_stands` once, not twice.

**Test**: `t7928_a_tram_line_from_an_old_save_turns_in_two_minutes`: (citing docs/track-and-service.md "Trains and lines") a saved tram line with 180 s loads with 120; a bus, a small and a large boat and each train type give their row's times.
**Changelog**: "Tram lines made in older versions now turn around in 2 minutes, not 3" (`--area scheduling --fix`), for Anita's review with the release text.

Files: the ones named above with `#*`, `sim/src/track/net.rs#LineData`, `sim/src/track/net/store.rs#*`, `sim/src/track/wasm/lines.rs#*`, `sim/src/track/wasm/bus.rs#*`, `sim/src/track/wasm/ferry.rs#*`, `sim/src/track/save/encode.rs#*`, `sim/src/track/save/decode.rs#*`, `sim/save-levels/T-7928.level` (new),
`sim/src/bin/frontier.rs#*`, `sim/src/bin/realsave.rs#*`, `sim/src/track/bench.rs#*`, `app/src/game/newLine.ts#*`, `app/src/workers/clockEdits.ts#*`, `docs/track-and-service.md`, `wiki/stop-times.md` if it says the times can differ. About 230 lines, 60 minutes, Opus or Astra.

## For all three

- **Goals and limits**: none less true, none loosened. Track rules: none.
- **Edit time**: no new pass. `line_type` reads a line's stops, as `line_tram` does today at the same places.
- **Run**: `agent_cargo.py test --full` and once with `--next`; `agent_cargo.py test write_track_specs --ignored` (A); wasm, typecheck, `node trainworld/checks/held-saves.mjs --new <the tree's WASM>` (A and C; master's result is put at the top of this plan at launch); one game run (B). Edit speed: one count of the edits' work for C, tree against master, on the typical save.
- **Done when**: A and B leave every figure as on master, C moves only the tram lines above, and grep finds no `line_fast`, `dwell_s` on a line or `bump_tram_dwell`.

Checked 12-26 (notes/T-7581-landing4-check.md, pass with fixes; reads: undo 1, saves 2, readers 3 missed), all folded in, with the simplification pass's points (notes/T-7581-simplify.md).
Second check 12-26 (notes/T-7581-recheck.md): pass with small fixes, folded in.
