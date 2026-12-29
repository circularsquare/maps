# T-8203: each line stores its own mode

Written by reading only: no test, build or game run. Minutes are estimates. Line numbers are master's on 2026-12-28.

**Hers, 12-28 19:36 (counts over everything below):** "if we remove all the stops it should be as if we just created a new line. and the mode should be decided based on whatever sort of stop you click." So an emptied line has a new line's mode again, and its first stop decides. The train type picker stays as it is: a tram line that should become a train line loses its stops and gets new ones. The picker part of the old Landing 2 is dropped.

## General rule
A line's mode is stored on the line, set by its first stop, and stays while the line has stops. A line with no stops left is a new line again. Every check reads the stored mode; undo, copying and loading never work it out from stops.

## What the code does today (audit places 1, 5 and 7, checked in the code)
- **Place 1, true.** `Network::line_type` (`net/edit.rs:170`) calls `run_type` (178), which takes the highest track family among the stops and falls back to `line_pick` only when that is 0. `line_tram` (162) is "any stop is a tram stop". With no stops left, a tram, monorail, rubber-tyred, maglev or cable line becomes a train line.
- **Place 5, true.** `LineSvc` holds `bus: Option<Plan>`, `ferry`, `brt` and `train` side by side. Its `is_bus()` means "has a plan", so it is true for ferries; `Network::is_bus` (`net/store.rs:683`) is false for them.
- **Place 7, true.** The save holds only the pick: `LHS1` marks high-speed lines, `LTY1` has 1 Metro and 2 Intercity (`save/blocks/early.rs:63-100`). A line's tram or monorail mode is never written.

## Model
- `LineData::pick` becomes `LineData::train: TrainType`, and `Network::line_pick` becomes `line_train`. It holds what a track line runs, Tram, Monorail, RubberTyred, Cabin and Maglev included.
- A bus or ferry line's mode is already stored as its route (`line_bus`, `line_ferry` with its boat). A second value beside the route would be a new copy, so there is none.
- One enum that everything reads: `enum Mode { Bus { brt: bool }, Ferry(Boat), Track(TrainType) }`, from `Network::mode(l)`. `line_type` and `line_tram` become one-line reads of it.
- A **station's** family stays read from its track (`tram_stop`, `node_kind`, `turn_end.rs:453`, platform prices). That is a fact about the station.

## What sets the mode
One function, `fit_mode(old, new)`, replaces `fit_kind` (`net/edit.rs:533`). It acts when the edit adds a stop or takes the last one, so a rename or any other removed stop can't change the mode.

| Player's act | Today | After |
|---|---|---|
| New line, no stops | Train | same |
| Bus or ferry tool | its route | same |
| First stop on an empty line, or all stops replaced | the station's family | the station's mode; at a train station Train, or the train type the player had picked |
| Train line given a tram stop | becomes Tram, over 4 cars become 2 | same |
| Tram line given a train station | stays Tram (R26) | same |
| Stop of another family added to a line with stops | the highest family wins, usually with no route | mode stays; refused or unrouted as today |
| Some stops removed | mode worked out again from the rest | mode stays |
| All stops removed, or their stations deleted | becomes Train or the old pick | same: a new line's mode. A picked train type (Metro, Intercity, High speed) stays, it is the player's |
| Only tram stop of a tram line removed | becomes a train line and stops running over tram track | stays Tram and keeps running |
| Track converted, rail to tram | line that gains a tram stop becomes Tram | same, written by `family_ops` |
| Track converted, tram to rail | tram line left with no tram stop becomes Train | same, only when this conversion took its last tram stop |
| Type picker | train types, train stations only | same rule; Train is now refused on a line with a tram stop (today it is accepted and does nothing) |

- Conversion changes a family only between rail and tram (`kind_ok`, `wasm/rebuild.rs:418`; R109), so no other mode can be converted under a line. A train line left over tram track with no tram stop is still refused (R26).
- `family_ops` (`wasm/rebuild.rs:692`) already emits an op for every line on the changed track; it writes the new mode there.
- The hover must match the click (R36). Candidate lines in the platform click, exact add, `toggle_stops` and `stop_passed` paths go through `fit_mode` before they are routed or priced.
- `fit_mode` stays out of `sync_stops`, which also runs on load and inside undo batches.

## Every reader
- **`net/`**: `aims.rs:425`, `cut_off.rs:239-265`, `cycle.rs:199-214` and `1529`, `detour.rs:90`, `edit.rs:170-244`, `validate.rs:719`. `check_route_with` and `plain_cycle` take the mode as an argument, because some callers hold a candidate or no line at all.
- **`passing.rs:184`, `runs.rs:785`** (an autofill search with no line: its caller passes the mode), **`service/build.rs:523, 739`**.
- **`wasm/`**: `click_path.rs:172`, `gap.rs:584-594`, `lines.rs:122-133` and `1136-1195`, `money.rs:42, 313-320, 584-593`, `order_table.rs:67-73, 538, 707`, `platforms.rs:1335`, `route_search.rs:150`, `service.rs:1191`, `stop_places.rs:383`, `touched.rs:126`, `vias.rs:53, 290`, `schedule.rs:573, 720`, `wasm.rs:705`.
- **Builders that set `pick`**: `wasm/lines.rs:97`, `bus.rs:44`, `ferry.rs:64`, `save/decode.rs:138`, `bench.rs:217`, `bin/realsave.rs`, `bin/frontier.rs`, `bin/edit_fuzz.rs`.
- **App**: `clockEdits.ts` `addLine` asks `stops_tram` for a tram's 2 cars; it reads the new line's mode instead. `withAutoFast` switches only lines whose type is a pickable train type. `stateRowsParts.ts:280, 307` already read `line_type`.
- Drawing and sound belong to T-8204, the riders' side to T-8205. Both read `Network::mode` afterwards.

## Undo, copy, paste, blueprints, shared games
- **Undo**: `put_line_with_service` (`net/edit.rs:582`) puts the whole `LineData` back, so the mode returns with it. `fit_mode` never runs there.
- **Copy line**: `copy_line` clones `LineData`, mode included, even with no stops.
- **Copy, paste, blueprints**: a clip is save bytes with its own level, opened by `open_save`, so old clips convert like old saves. Pasted lines go in as a batch with their mode set.
- **Shared games**: I expect them to load as saves but did not trace it. The worker confirms.

## Saves
- `LTY1` gets codes 3 Tram, 4 Monorail, 5 RubberTyred, 6 Cabin, 7 Maglev. `LHS1` stays, so a save with only train types keeps its bytes and the hash test in `tram_tests.rs:140` holds.
- An older build refuses the new codes with its "newer format" error.
- Add `sim/save-levels/T-8203.level` and a `LINE_MODES_LEVEL` const with its assert, like `END_GAPS_LEVEL`. By my count the level is 126 if nothing lands first; take the number at landing.
- **Converted once on load**, in `world/load.rs` right after `home_saved` (149) and before anything is routed. For saves below that level each track line gets its stops' family, or its saved pick when that is 0. It also gets Tram if its saved path runs on tram track, which today can be let through.
- An old line with no stops loads as its pick, since the save never held more. That conversion is the only place the old rule survives.

## Copies that go away
- `line_pick` against `line_type`: one stored field. `run_type`, `TrainType::of_line`, `stops_family`, `stops_tram` for a line, `stands_tram` and the stands comparison in `same_service` go, except what the load conversion needs.
- `LineSvc`'s `ferry`, `brt` and `train` become one `mode: Option<Mode>`, copied from `Network::mode` when the service is built. `bus` is renamed `plan`.
- `is_bus()` then means a bus line only. `off_track()` means "has a plan, bus or ferry". Each of today's `is_bus()` readers moves to the one it means: mostly `off_track()` in `service.rs`, `wasm/money.rs`, `wasm/snapshot.rs`, `wasm/service.rs`, `demand.rs`, `crowding.rs` and `history.rs`.
- A bus line with under 2 stops gets a default `LineSvc` today, so it says it is not a bus. Its mode is now set there too.

## What a player sees
- A line keeps its mode while it has a stop left, so a tram line without its last tram stop keeps running. With every stop taken off it is like a new line: the next stop clicked decides. No new strings.

## After the check (orchestrator, 12-28; T-8203-check.md has the places)
- **A new tram line still starts with 2 cars**: the car count is chosen before the line exists, so `set_line_with_trains` gives a brand-new line its mode's `new_cars`, in the same priced edit.
- Also readers: `app_tables.rs`, `fleet_tests.rs`, `order_table_tests.rs`, and the tests that set `d.pick`.
- The save checks are `held-saves.mjs --landing` and `load-invariants.mjs`; give master's result beside the tree's.

## Edit time and derived state
- **Edit time: ok.** A stored read replaces a walk over the stops. `fit_mode` looks at one line's stops per edit, and `family_ops` already loops over the lines. The conversion runs only when an older save loads.
- **Derived state: none new.** `LineSvc.mode` is part of the built service and is replaced with it.

## Tests (existing ones extended)
- `tram_tests.rs`, the R26 test. **Changed expected result, lines 105-106**: after the only tram stop is dropped, old "the line does not run", new "it stays Tram and runs". Needs approval with this plan.
- Same test: a tram line emptied stop by stop, and one emptied by deleting its stations, is a Train line; undo gives Tram back; a first stop at a train station makes it Train with a train's cars, one at a tram stop Tram with 2 cars.
- `fleet_tests.rs`, `t4485` (monorail) and `t7883` (cable): with some stops left they keep their mode through save, load, copy and undo; emptied, the first stop clicked decides.
- Load each of those networks at the level before this one: same modes and same running lines as today.
- **Must stay the same**: a Metro line that loses stops stays Metro; a train line is still refused over tram track; the save hash; `rebuilds_between_rail_and_tram` both ways with undo; `t5685_click_path_is_the_commit`.
- Assertions on `line_pick` (`tram_tests.rs:154`, `rebuild_tests.rs:1204`) move to the stored type. `station_join_tests.rs:427` sets the type in its data, since it bypasses the edit path.
- Run `agent_cargo.py test --full`, the typecheck, the save checks, and `edit-work.mjs <tree>` with `--saves typical`, then `--saves big`.

## Docs and changelog
- `docs/track-and-service.md` (508-514, 1751-1755, 2718-2721), `docs/ui-building.md` (1101, 1155), the save blocks in `docs/architecture.md`, and `wiki/train-speed.md:23`. R26 stays true; no new track rule.
- Changelog: one raw item, a tram line keeps running as a tram line when its last tram stop is removed and it still stops at train stations.

## Landings
1. **Stored mode**: field, `fit_mode`, readers, save, conversion, tests, docs. Opus, about 90 minutes. If it runs over, stop after the readers compile and hand back.
2. **`LineSvc`**: one `mode` in `LineSvc`, `off_track()`. Sonnet, about 40 minutes.

T-7911 is changing platforms, crossovers and saves, so start after its current landing. Both land before T-8204 and T-8205. No goal becomes less true.

**For the worker to confirm**: the search in `runs.rs` near 785, how `StopPlaces::new` builds its candidate, and the hashes in `wasm/kept.rs:267-432`, which read the old flags.

## Production files
Landing 1 (Opus, 90 minutes):
- `trainworld/sim/src/track/{net,params,passing,runs,bench,save,wasm}.rs`
- `trainworld/sim/src/track/net/{aims,cut_off,cycle,detour,edit,service,store,validate}.rs`
- `trainworld/sim/src/track/service/build.rs`
- `trainworld/sim/src/track/save/{decode,migrate_runs}.rs`, `trainworld/sim/src/track/save/blocks/early.rs`
- `trainworld/sim/src/track/world/{load,ops}.rs`
- `trainworld/sim/src/track/wasm/{bus,click_path,crossovers,edits,ferry,gap,lines,mend,money,order_table,platforms,rebuild,route_search,schedule,service,stop_places,touched,vias}.rs`
- `trainworld/sim/src/bin/{realsave,frontier,edit_fuzz}.rs`
- `trainworld/sim/save-levels/T-8203.level` (new)
- `trainworld/app/src/workers/clockEdits.ts`

Landing 2 (Sonnet, 40 minutes):
- `trainworld/sim/src/track/{service,boarding,inactive}.rs`, `trainworld/sim/src/track/service/build.rs`, `trainworld/sim/src/track/boarding/hour.rs`
- `trainworld/sim/src/track/wasm/{bus,crossovers,crowding,demand,keeps,kept,lines,money,saves,service,snapshot,touched}.rs`, `trainworld/sim/src/track/world/history.rs`

VERDICT: simplest
