# T-8203: each line stores its own mode

Brought up to master of 12-30 00:05 by the New modes session, by reading only: no test, build or game run. It replaces the plan of 12-28 (6c272b143); `T-8203-check.md` is about that one.

**Hers, 12-28 19:36:** "if we remove all the stops it should be as if we just created a new line. and the mode should be decided based on whatever sort of stop you click." The train type picker stays as it is.

## The rule
A track line's mode is stored on the line. Its first stop sets it, and it stays while the line has a stop. A line with no stops left is a new line again. Two acts change it in between, both as today: a train line that gets a tram stop becomes a tram line, and track converted between rail and tram under a line. Undo, copying and loading put back what was stored.

## Today (still true on 12-30)
- `Network::line_type` (`net/edit.rs`) works the type out from the stops' track (`run_type`, `TrainType::of_line`) and uses the stored `line_pick` only at train stations. `line_tram` is "any stop is a tram stop". So the one case a player sees: a tram line that loses its last tram stop turns into a train line and stops running over tram track. Monorail, rubber-tired, maglev and cable lines have only their own stations, so their type changes only when emptied.
- The save holds the pick alone (`LHS1` high speed; `LTY1` 1 Metro, 2 Intercity).
- `LineSvc` holds `bus`, `ferry`, `brt` and `train` side by side, and its `is_bus()` is true for ferries.

## What came in between
- **T-8388** (this round) does half of "emptied is new": `drop_stops` (`ring.rs`) resets the waypoints, `one_way`, `only` and `xo_drops` when the last stop goes. It leaves the mode. The mode's reset is one more line in that same block, and station deletions pass there too, which never reach `fit_kind`.
- **T-8055, T-8129**: stops live in the line's circuit, and `LineData::stops` is a list made from it when the line is stored (`sync_stops` in `set_line_with_service`). **`fit_kind` runs before that and reads `d.stops`, which can still be the list from before the edit.** Harmless today, as the type is worked out afterwards anyway; with a stored mode it would store the wrong one. See step 2.
- **T-8250**: a save block in `save/blocks/early.rs` and lines in `net.rs`, `net/edit.rs`, `save.rs`, `save/decode.rs`. Same files, other functions: land it first. **T-7193**: a save level, and a reader of `line_type`; nothing to do. **T-3377**: no code of this.
- **T-7911 landing 6** (read as `t7911m6` has it now): many of the same files, and no new place that works a mode out. In `aims`, `edit`, `validate`, `ring`, `gap` and `order_table` it changes other lines; `cycle`, `lines` and `platforms` I only searched for modes. Either order works; the second one merges.

## Landing 1: the stored mode, and all a player sees
The field keeps its name (`LineData::pick`, `Network::line_pick`) and now holds what the line runs: also Tram, Monorail, RubberTyred, Cabin or Maglev. `line_type(l)` and `line_tram(l)` keep their names and become reads of it, so everything that asks them needs no change. That is what makes it small.

1. **One rule**, in `net/edit.rs`: `type_with(line: Option<u32>, pick, stops) -> TrainType`. With `old` the line's stored stops (none for no line or a new one):
   - no `stops`: the pick if it is one of `TrainType::PICKS`, else Train;
   - no `old`: `TrainType::of_line(stops_family(stops), pick)`, today's rule;
   - the pick is one of `PICKS` and a stop is a tram stop: Tram;
   - else the pick.
   `run_type` goes; `line_stand_s`, `stands`, `stands_on`, `train_stands` and `fit_kind` ask this one. Asked again about a line already fitted, it gives the same answer.
2. **`fit_kind`** stores it for an existing line and keeps its cars rule (over the new type's most become `new_cars`). It takes the stops the line will have, by the same test `set_line_with_service` uses: where the circuit's runs differ from the stored line's, `d.stations(d.circuit.runs())`, also when that is empty; else `d.stops`. A platform the player picked counts as a stop too (`RunStop::node`), as `check_route_with` counts it today: in a joined station it can be the tram one.
   Its call sites stay. It stays off undo and load: undoing "emptied" would look like a first stop.
3. **A new line** gets it in `set_line_with_service`, after `sync_stops`, where there is no old line. So lines made by tests, bins and paste need no change of their own. `decode` also makes its lines there: set `line_pick` back to Train right after, so that the file alone decides.
4. **Emptied**: T-8388's block in `drop_stops` also sets the pick to Train unless it is one of `PICKS`.
5. **Readers that work it out from a list of stops**, each to `type_with` or the stored mode:
   - `net/aims.rs` `order_floor` (motion and tram); `net/cycle.rs` `CycleInput` (tram and motion from `type_with(id, d.pick, stations)`; `path_tram` goes) and the two places near 1523 and 1549; `wasm/order_table.rs` 72 and 707; `wasm/gap.rs` 594.
   - `net/cut_off.rs` `stands_tram`: also true where the line's mode is Tram. It must only err that way.
   - `net/validate.rs` `check_route_with`: `tram` is `line_tram(l)`. Every caller passes a stored line.
   - `wasm/lines.rs` `no_route` and `train_kept_off`: the line's mode with the clicked stop. `train_kept_off` takes the line, so its callers in `platforms.rs` and `stop_places.rs` pass it. `wasm/vias.rs` 258 follows `stands_tram`.
   - `wasm/money.rs` `line_type_op`: allowed where the line's pick is one of `PICKS`, instead of asking the stops.
6. **Converted track**, `wasm/rebuild.rs` `family_ops`: a line whose pick is in `PICKS` and that now has a tram stop becomes Tram; a Tram line that had a tram stop and whose last one this conversion took becomes Train. Cars as today.
7. **Save**: `LTY1` gets 3 Tram, 4 Monorail, 5 RubberTyred, 6 Cabin, 7 Maglev; `LHS1` stays. A save with only train types keeps its bytes, so the hash in `tram_tests.rs` holds. New `sim/save-levels/T-8203.level` and `LINE_MODES_LEVEL` (number at landing; 134 if T-7193 and T-8250 are in first).
8. **Old saves**, once: `decode` sets `load_table.modes_old` for a level below that. In `world/load.rs`, right after `home_saved` and before `migrate_runs`, each track line gets `of_line(stops_family(its stops, its saved way back's stops and its platforms), pick)`, today's rule. If that is still a train type and its saved path runs on tram track, Tram. An old line with no stops loads as its pick; the save never held more. Newer saves are never worked out.

**To confirm while building:** the autofill's own route search (`runs.rs` 884) has no line, so it takes a list without a tram stop for a train line's. If the test in step 1 of "Tests" doesn't run because of it, pass it the mode; that is why `runs.rs` is listed. Shared games: I expect them to open as saves do.

**Left alone** (they ask `line_type` or `line_tram`, or only carry the field): `passing`, `bench`, `net/{detour,service,store}`, `service/build`, `save/migrate_runs`, `world/ops`, `wasm.rs`, `wasm/{bus,click_path,crossovers,edits,ferry,mend,route_search,schedule,service,touched}`, the three bins, and `clockEdits.ts` (its `addLine` asks `stops_tram` of a new line's stops, which is the same rule, so a new tram line still starts with 2 cars).

**Time:** Opus, about 90 minutes. If steps 1 to 6 don't compile by then, hand back.
**Waits for:** T-8388 and T-8250 on master.

### Tests (extend the ones named)
- `tram_tests.rs`, the R26 test. **Changed expected results:**
  - after its only tram stop is dropped, old "the line has no path", new "it stays a tram line and runs";
  - `(line_pick, line_type)` of the Metro line given a tram stop, old `(Train, Tram)`, new `(Tram, Tram)`. The like assertion in `rebuild_tests.rs` the same way.
- There too: a tram line emptied stop by stop, by `set_stops` and by deleting its stations is a Train line each time, and undo gives Tram back; then a first stop at a train station gives Train, at a tram stop Tram. The first stop given by the circuit alone, with `d.stops` still the old list, gives the same.
- `fleet_tests.rs` `t4485` (monorail) and `t7883` (cable): emptied is Train and the next stop decides; save, load, copy and undo keep the mode.
- Those networks and the tram one, saved, then loaded with `set_load_level(LINE_MODES_LEVEL - 1)` and the `LTY1` codes from 3 up taken out: the same types and running lines.
- **Must stay:** a Metro line that loses stops stays Metro; a train line is refused over tram track; the save hash; `rebuilds_between_rail_and_tram` both ways with undo; `t5685_click_path_is_the_commit`; `t7210`.

### No line changes mode in the held saves
`held-saves.mjs --landing` doesn't look at types, and only at running lines. So once, by a script in the builder's scratch folder (nothing new in checks/):
- open each of the 42 saves in `artifacts/trainworld/held-saves/saves` and the two player saves with master's track WASM and with the tree's, each at its own level, the way `held-saves.mjs` does (`extract`);
- for every line, running or not, compare `line_type`, `line_tram`, whether it is broken, and its number of stops;
- save it from the tree, open that, compare again. This one proves the new codes.
- Print how many lines of each type there are. A type with none is covered by the fleet tests only; say so.

**Pass:** no difference. The one allowed kind, listed by save and line: a train line whose saved path runs on tram track and that now is a tram line, as step 8 says. Any other stops the landing. Then `held-saves.mjs --landing` and `load-invariants.mjs`, with master's result beside them.

### Rest of the landing
- `agent_cargo.py test --full`, the typecheck, `edit-work.mjs` with `--saves typical`, then `--saves big`. A stored read replaces a walk over the stops; `type_with` looks at one line's stops.
- One game run: a tram line of two rail stations and a tram stop between them, the tram stop removed: it keeps running as a tram line. Emptied and given a train station: a train line.
- Docs: `docs/track-and-service.md` (535-541, 1806-1808), the save blocks in `docs/architecture.md`, the **Trams** paragraph of `wiki/train-speed.md`. R26 stays true; no new track rule. No strings.
- Changelog (track), draft: "A tram line stays a tram line when you remove its last tram stop".

## Landing 2: one mode for everything else to read
No change a player sees. Sonnet, about 60 minutes.
- `enum Mode { Bus { brt: bool }, Ferry(Boat), Track(TrainType) }` from `Network::mode(l)`. A bus or ferry line's mode is its route, already stored; no second value beside it.
- `LineSvc`'s `ferry`, `brt` and `train` become `mode: Option<Mode>`, `bus` is renamed `plan`. `is_bus()` then means a bus line; `off_track()` means "has a plan, bus or ferry". Each reader moves to the one it means. A bus line with under 2 stops gets its mode too.
- `pick` is renamed `train` (`line_train`), `clockEdits.ts` `addLine` stops asking `stops_tram`: `set_line_with_trains` gives a brand-new line its type's `new_cars` in the same priced edit.
- T-8204 and T-8205 read `Network::mode`, so they wait for this one. **T-8314 needs only landing 1.**

## Production files
Landing 1:
- `trainworld/sim/src/track/net.rs#LineData`
- `trainworld/sim/src/track/net.rs#LoadTable`
- `trainworld/sim/src/track/params.rs#TrainType`
- `trainworld/sim/src/track/ring.rs#drop_stops`
- `trainworld/sim/src/track/runs.rs#autofill_in`
- `trainworld/sim/src/track/save.rs#LINE_MODES_LEVEL`
- `trainworld/sim/src/track/net/aims.rs#order_floor`
- `trainworld/sim/src/track/net/cut_off.rs#stands_tram`
- `trainworld/sim/src/track/net/cycle.rs#*`
- `trainworld/sim/src/track/net/edit.rs#*`
- `trainworld/sim/src/track/net/validate.rs#check_route_with`
- `trainworld/sim/src/track/save/decode.rs#*`
- `trainworld/sim/src/track/save/blocks/early.rs#write_lty1`
- `trainworld/sim/src/track/save/blocks/early.rs#read_lty1`
- `trainworld/sim/src/track/world/load.rs#reload_with`
- `trainworld/sim/src/track/wasm/gap.rs#line_runs_for`
- `trainworld/sim/src/track/wasm/lines.rs#*`
- `trainworld/sim/src/track/wasm/money.rs#line_type_op`
- `trainworld/sim/src/track/wasm/order_table.rs#*`
- `trainworld/sim/src/track/wasm/platforms.rs#dry_platform_stop`
- `trainworld/sim/src/track/wasm/rebuild.rs#family_ops`
- `trainworld/sim/src/track/wasm/stop_places.rs#refuse_no_insert`
- `trainworld/sim/src/track/wasm/vias.rs#*`
- `trainworld/sim/save-levels/T-8203.level` (new)

Landing 2, brought up to date when landing 1 is on master:
- `trainworld/sim/src/track/{boarding,bus,net,service}.rs`, `trainworld/sim/src/track/boarding/hour.rs`, `trainworld/sim/src/track/net/{edit,service,store}.rs`, `trainworld/sim/src/track/service/build.rs`
- `trainworld/sim/src/track/save/{decode,blocks/early,blocks/mid}.rs`, `trainworld/sim/src/track/world/history.rs`
- `trainworld/sim/src/track/wasm/{bus,crossovers,crowding,demand,kept,lines,links,money,rebuild,route_search,service,snapshot,touched}.rs`
- `trainworld/sim/src/track/bench.rs`, `trainworld/sim/src/joined_names.rs`, `trainworld/sim/src/bin/realsave.rs`, `trainworld/app/src/workers/clockEdits.ts`

VERDICT: simplest
