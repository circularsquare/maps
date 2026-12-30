# T-8203: each line stores its own mode

**Call made mid-build, 12-30 03:35 (orchestrator, to t8203):** Opus read landing 1a (main folder, trainworld/notes/T-8203-review-1a.md): no behaviour change found, FIX 1. (1) wasm/platforms.rs:1224 plan_lost_stop passes a bare View to plan_removal_ops, so the search takes Train and not the line's pick: give it view.with_pick(d.pick). (2) Remove the silent conversion From<View> that hid it, so the compiler finds every call without a pick, if that stays small (say in the report how many calls it named); a new line without a pick says Train in words. (3) EditFrom::pick goes, see_stops takes the pick as an argument, as the review's section 5 says; the picks at turns.rs:68 and 1435-1437 that nobody reads go too. (4) A test that deletes the first station of a one lap loop and checks that the search gets the line's pick. Still landing 1a only, no expected result changes. Then check, the tram, stops, autofill and removal filters, gates, WASM. The review of this is a short reading by the orchestrator; the full suite runs at the landing.

Third version, 12-30, after `T-8203-check-2.md` (FAIL, redo simpler). Every point of that check was looked up in the code and holds. By reading only: no test, build or game run. Paths are under `trainworld/sim/src/track/`.

**Hers, 12-28 19:36:** "if we remove all the stops it should be as if we just created a new line. and the mode should be decided based on whatever sort of stop you click." The train type picker stays as it is.

## The rule
A track line stores its mode (`LineData::pick`, `Network::line_pick`). Each time an edit stores the line, one function looks at that mode and the stops the line now has:
1. no stops: a type the player picks (`TrainType::PICKS`) stays, any other becomes Train;
2. a type the player picks, and a tram stop among them: Tram;
3. some stop can take the mode, or has no track: the mode stays. A train takes rail stations, a tram rail stations and tram stops, every other mode its own stations;
4. otherwise it is decided anew, as for a new line: `TrainType::of_line(stops_family(stops), pick)`, with Train for a mode that isn't picked.

It needs no old line and no list of cases: a new line starts as Train and 2 or 4 gives its mode; a pasted tram line without a tram stop keeps Tram by 3; an emptied line falls under 1. Asked twice, it answers the same. "Has no track" in 3 is for a stop whose track is gone or not laid yet in the same batch.

`Network::run_type(runs, pick)` is already this function in shape: a pick and two lists of stops in, a type out. It stays the only one.

## Three landings
| | What | Seen by a player | Who |
|---|---|---|---|
| **1a** | Every place that works out tram or type asks `run_type`, still worked out from the stops | nothing | Astra, about 60 minutes |
| **1b** | `run_type` becomes the rule above, the mode is stored, saved and converted | all of it | Opus, about 90 minutes |
| **2** | One `Mode` for bus, ferry and track | nothing | Sonnet, about 60 minutes |

The times are guesses. 1a can start now. 1b waits for 1a, T-8388, T-8250 and Anita's answer below. T-8314 needs 1b; T-8204 and T-8205 need 2.

T-7911's landing 6 changes other lines in many of the same files; the second one to land merges.

---

## After the check for landing 1b (12-30; wins over 1b's steps)
From T-8203-check-1b.md (Opus: simplest, pass with fixes). 1b starts only after Anita's yes (morning of 12-30).
1. **Old saves:** on opening, any track line whose path or way back runs on tram track is stored as Tram, whatever type its listed stops say (a joined station's listed stop can be a monorail platform while the trains stand at the tram one). The count before any code takes every type except Tram, over all held saves: how many lines, and that none stops running.
2. **Trials are priced like the stored line:** `CycleInput::of` and `net/cut_off.rs` take motion and turn time from the listed stops and the platforms, the same two lists as the store.
3. **The review's case gets its real test:** a tram line with no tram stop left, on a one lap loop partly on tram track, with a one way platform at a middle stop; delete its first station: it is Tram, has a route and the right stops. `From<View>` gives Train silently: list the callers left and why Train is right for each, or give them the pick.
4. `check_route_with` gets trial data of a stored line in onetrack.rs, mend.rs and load.rs: confirm one by one that the stored mode is right there.
5. **A line that loses all its stops** becomes as new (hers, 12-28): the cars go back to the new mode's usual number too, not only the mode. Test it.
6. Tests name their rule: autofill and added hop R26; mode, save and copy "Trains and lines" in docs/track-and-service.md.
7. The docs' paragraph on converted track (track-and-service.md, about line 2821) changes too.
8. `write_lty1` names every type, no `_ => None`.

## 1a: one function answers
**Done when** no code outside `net/edit.rs` asks `stops_tram`, nothing outside the list under "Stays" works tram out from stops, and no expected result changed.

Why nothing changes: `stops_tram(stops)` is "the highest family is 1", and `run_type(stops, pick) == Tram` is the same as long as no line stores Tram, which none does before 1b.

1. **Tram questions** become `run_type([..], pick) == TrainType::Tram`, each with the lists it uses today and the pick of the line it is about (`d.pick` where there is a `d`, else `line_pick`):
   - `net/edit.rs` `line_tram`; `net/aims.rs` `order_floor` (441); `net/cycle.rs` `CycleInput::of` (206, `path_tram` stays beside it), `plain_cycle` (1523), `fixture_path` (1549); `net/validate.rs` `check_route_with` (808, all three lists);
   - `wasm/gap.rs` `line_runs_for` (594); `wasm/order_table.rs` 72 and 707;
   - `wasm/lines.rs` `added_hop_refusal` (1139), `no_route` (1178), `train_kept_off` (1197). The last two take the pick as an argument; their callers in `stop_places.rs`, `platforms.rs` and `lines.rs` hold a `d`.
   - `TrackApi::stops_tram`, which the app asks for a new line, becomes `run_type` with Train. `Network::stops_tram` goes; `order_table_tests.rs` 81 calls it in its setup and follows.
2. **The autofill's search learns the line's pick.** `runs.rs` 884 calls `plain_cycle` with no line. Add `pick: TrainType` to `LineView` and `EditFrom` (`net/cycle.rs`): `edit_from` (`net/paths.rs` 298) fills it from the line, `see_stops` passes it on, `From<View>` gives Train. `plain_cycle` without a line uses it for the tram question **only**; motion and standing times stay Train's there, or a Metro line's autofill could choose otherwise than today.
   - Places that start from a bare `View` and have a line must fill it: `set_line_with_service` (555), `runs.rs` 1343, `wasm/crossovers.rs` 255, `wasm/mend.rs` 375, `world/load.rs` 248 and 347, `CycleInput::filled`.
   - Places that build a `LineView` by hand pass it on: `net/cycle.rs` 480, `wasm/order_table.rs` 147, `wasm/slot_price.rs` 303, `wasm/turns.rs` 63, 67 and 1394, `wasm/vias.rs` 459.

**Stays:** `tram_stop` as a question about a station (`turn_end.rs` 345, `stop_places.rs` 508), and `stands_tram` (`net/cut_off.rs`, `vias.rs` 258), which 1b changes. `fit_kind` isn't touched.

**Proof:** `agent_cargo.py test --full` with no expected result changed; `edit-work.mjs --saves typical`, then `--saves big`: the same counts as master, not merely close. No game run, strings, docs or changelog. If a count or a test moves, one of the places above got another list or pick than today: find it, don't adjust the test.

---

## 1b: the mode is stored
**First step, before any code:** with master's WASM, count over the 42 held saves (`artifacts/trainworld/held-saves/saves`) and the two player saves the lines that `line_type` calls a train and whose saved path runs on tram track. I expect none. More than a few: stop and report them by save and line.

1. **`run_type`** gets the four rules above. `line_type(l)` returns `line_pick` for a track line, `line_tram(l)` is `line_pick == Tram`.
2. **Stored in one place:** `set_line_with_service` (`net/edit.rs` 550), right after `sync_stops`: `d.pick = run_type([&d.stops, &all_nodes(runs)], d.pick)`. Where that changed the pick of a line that existed, and its cars are over the new type's most, they become its `new_cars`, as `fit_kind` does now. Undo, redo and put-back use `put_line_with_service` and skip it.
   - `fit_kind` loses its type and cars part; what is left clears a circle's `lit` and gets a name that says so. Its call sites stay.
   - Before removing it, check that nothing between a `fit_kind` call and the store reads `d.pick` or `d.cars` bare (`run_line_turnbacks_core` in `crossovers.rs` is the long one). `run_type(…, d.pick)` is fine there.
3. **Readers that lose a crutch:** `CycleInput::of` drops `path_tram`; `check_route_with` asks `line_tram(l)` (every caller passes a stored line); `stands_tram` becomes `run_type([stands, &[]], pick) == Tram` and takes the pick instead of the path; `refuse_no_insert` no longer looks for a tram stop to stand on; `plain_cycle` without a line moves as a tram where `run_type` says Tram.
4. **Converted track**, `wasm/rebuild.rs` `family_ops`, whose line ops come after the pieces: a line with a tram stop afterwards gets Tram; a Tram line that had a tram stop and has none afterwards gets Train. Set there, so cars stay as today.
5. **The picker**, `wasm/money.rs` `line_type_op`: refused where the line's type isn't one of `PICKS`.
6. **Save:** `LTY1` gets 3 Tram, 4 Monorail, 5 RubberTyred, 6 Cabin, 7 Maglev; `LHS1` stays. A save with only train types keeps its bytes. `sim/save-levels/T-8203.level` and `LINE_MODES_LEVEL`, number at landing.
7. **Old saves:** at the end of `decode_read_at` (`save/decode.rs`, after the `fold_manual` loop), for a level below `LINE_MODES_LEVEL`. That is before `reload_with` first derives, so `check_line` never sees a tram line stored as Train. Stations, their pieces and the pieces' kinds are all read by then.
   - Each track line gets today's answer, `of_line(stops_family(stops), pick)`; and Tram where that is a train type but its path or way back runs on tram track.
   - `decode` makes its lines with `set_line`, before all blocks are read: put `line_pick` back to Train right after, so only the file and this step decide.
   - An old line without stops loads as its pick; the save never held more.

### What a player sees change
- A tram line keeps running as a tram line after its last tram stop is taken off.
- **For Anita, before 1b:** a train or Metro line that gets a tram stop becomes a tram line, as today, and now stays one after that stop goes. Lean: keep.
- A train line given a tram platform at a joined station, also on its way back only, becomes a tram line. Today it may already run over tram track there, at a train's speed and with a train's cars.

### Changed expected results
| Test | Old | New |
|---|---|---|
| `tram_tests.rs` 104-106, the only tram stop taken off | no path | runs, `line_tram` true |
| `tram_tests.rs` 154, Metro given a tram stop, `(line_pick, line_type)` | `(Train, Tram)` | `(Tram, Tram)` |
| `rebuild_tests.rs` 1204, the same pair | `(Train, Tram)` | `(Tram, Tram)` |
| `tram_tests.rs` 224-229, a tram stop on an exact line's way back only | priced as the train line it was (180 s, 30 s) | priced as a tram line (120 s, 30 s) |

**Must stay:** the save hash in `tram_tests.rs`; a train line refused over tram track; a Metro line that loses stops stays Metro; `rebuilds_between_rail_and_tram` both ways with undo; `t5685_click_path_is_the_commit`; `t7210`.

### New tests, in the files named
- `tram_tests.rs`: a tram line emptied stop by stop, by `set_stops` and by deleting its stations is Train each time, undo gives Tram back, and the next stop decides.
- There too, the autofill: a tram line with no tram stop left, whose way runs over tram track, with a **one-way platform at a middle stop** (`way_limited`), given another stop: it finds its route. Two ordinary stations never reach that search.
- There too, `added_hop_refusal`: the same line takes a rail station joined only by tram track.
- `fleet_tests.rs`: one stop at a rail station, then a monorail station clicked, the first taken off, a second monorail station added: Monorail. The same for rubber-tired, cable and maglev in one loop.
- `fleet_tests.rs`: tram, monorail, rubber-tired, cable and maglev networks saved, then loaded with `set_load_level(LINE_MODES_LEVEL - 1)` and the codes from 3 up taken out: the same types, and no line broken.
- The copy tests: a tram line with no tram stop left, copied and pasted, is Tram.
- `edit_table_tests.rs`: a row for a train line refused a station joined only by tram track.

### No line changes mode in the held saves
By a script in the builder's scratch folder (nothing new in checks/), over the same 44 saves, each at its own level as `extract` in `held-saves.mjs` does:
- for every line, running or not, compare `line_type`, `line_tram`, broken or not and the number of stops between master's WASM and the tree's;
- save from the tree, open that, compare again. This proves the new codes.
- Print the count of lines per type. A type with none is covered by the fleet tests only; say so.

**Pass:** no difference but the lines counted in the first step, each named. Any other stops the landing. Then `held-saves.mjs --landing` and `load-invariants.mjs`, run on master too and both results given.

### Rest of 1b
- `agent_cargo.py test --full`, the typecheck, `edit-work.mjs` with `--saves typical`, then `--saves big`, the tree against master.
- One game run: a tram line of two rail stations and a tram stop between them, the tram stop removed: it keeps running as a tram line. Emptied and given a train station: a train line.
- Docs: `docs/track-and-service.md` (535-541, 1806-1808), the save blocks in `docs/architecture.md`, the **Trams** paragraph of `wiki/train-speed.md`. No new track rule, no strings.
- Changelog (track), draft: "A tram line stays a tram line when you remove its last tram stop".

---

## 2: one mode for everything else to read
Brought up to date when 1b is on master.
- `enum Mode { Bus { brt: bool }, Ferry(Boat), Track(TrainType) }` from `Network::mode(l)`. A bus or ferry line's mode is its route, already stored; no second value beside it.
- `LineSvc`'s `ferry`, `brt` and `train` become `mode: Option<Mode>`, `bus` is renamed `plan`. `is_bus()` then means a bus line; `off_track()` means "has a plan, bus or ferry". Each reader moves to the one it means.
- `pick` is renamed `train`, and `addLine` in `clockEdits.ts` stops asking `stops_tram`: `set_line_with_trains` gives a brand-new line its type's `new_cars` in the same priced edit.

## After the check (this wins over the steps), for landing 1a
notes/T-8203-check.md has file and line for each point.
1. **Only 1a is being built.** 1b waits for its own full check and one answer from Anita.
2. `world/impact.rs` (399) also calls `resplit` with a bare `View`: it passes the line's pick. `crossovers.rs` 255 already has a `LineView`: only the pick is filled there, if anything.
3. `resplit` takes `impl Into<LineView<'_>>`, no extra argument. `run_type` becomes `pub(in crate::track)`.
4. Where today several lists are asked one by one (`any` / `||`), keep it so: one `run_type` per list, joined by `||`. Joining the lists first would change the answer for a line that mixes a tram stop with monorail or busway stops.
5. `edit_from`'s early return (`net/paths.rs`, broken or empty line) sets the pick as well; `..EditFrom::default()` would lose it. `EditFrom::see` uses `d.pick`.
6. `HopTable::prepare_with`: a line that isn't live has no `line_pick`; take the view's pick then. The two `LineView`s that only serve `waits_on` pass Train.
7. Proof: build the tree's WASM first (`agent_cargo.py wasm`), then `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big`. Pass: the same work and no changed line in every step, as the tool judges it. Instruction counts may differ by the size of the extra field. `test --full` is the landing's.

## Production files
- `trainworld/sim/src/track/net/aims.rs#order_floor`
- `trainworld/sim/src/track/net/cycle.rs#*`
- `trainworld/sim/src/track/net/edit.rs#*`
- `trainworld/sim/src/track/net/paths.rs#edit_from`
- `trainworld/sim/src/track/net/validate.rs#check_route_with`
- `trainworld/sim/src/track/runs.rs#*`
- `trainworld/sim/src/track/wasm/crossovers.rs#*`
- `trainworld/sim/src/track/wasm/gap.rs#line_runs_for`
- `trainworld/sim/src/track/wasm/lines.rs#*`
- `trainworld/sim/src/track/wasm/mend.rs#*`
- `trainworld/sim/src/track/wasm/order_table.rs#*`
- `trainworld/sim/src/track/wasm/platforms.rs#plan_click`
- `trainworld/sim/src/track/wasm/slot_price.rs#*`
- `trainworld/sim/src/track/wasm/stop_places.rs#refuse_no_insert`
- `trainworld/sim/src/track/wasm/turns.rs#*`
- `trainworld/sim/src/track/wasm/vias.rs#*`
- `trainworld/sim/src/track/world/load.rs#*`
- `trainworld/sim/src/track/world/impact.rs#*`

## Files of 1b
- `trainworld/sim/src/track/net.rs#LineData`
- `trainworld/sim/src/track/params.rs#TrainType`
- `trainworld/sim/src/track/save.rs#LINE_MODES_LEVEL`
- `trainworld/sim/src/track/net/cut_off.rs#*`
- `trainworld/sim/src/track/net/cycle.rs#*`
- `trainworld/sim/src/track/net/edit.rs#*`
- `trainworld/sim/src/track/net/validate.rs#check_route_with`
- `trainworld/sim/src/track/save/decode.rs#*`
- `trainworld/sim/src/track/save/blocks/early.rs#write_lty1`
- `trainworld/sim/src/track/save/blocks/early.rs#read_lty1`
- `trainworld/sim/src/track/wasm/crossovers.rs#*`
- `trainworld/sim/src/track/wasm/edits.rs#fit_kind_op`
- `trainworld/sim/src/track/wasm/edits.rs#run`
- `trainworld/sim/src/track/wasm/edits.rs#run_answered`
- `trainworld/sim/src/track/wasm/money.rs#line_type_op`
- `trainworld/sim/src/track/wasm/rebuild.rs#family_ops`
- `trainworld/sim/src/track/wasm/stop_places.rs#refuse_no_insert`
- `trainworld/sim/src/track/wasm/vias.rs#*`
- `trainworld/sim/save-levels/T-8203.level` (new)

## Files of 2
About 25 files (`service.rs`, `bus.rs`, `boarding`, `save/blocks/mid.rs`, `world/history.rs`, 13 in `wasm/`, three bins, `clockEdits.ts`), listed when it is brought up to date.

If a landing doesn't work in 2 runs, stop and report the shape you need.

VERDICT: simplest
