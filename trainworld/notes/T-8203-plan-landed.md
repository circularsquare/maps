> Moved here on 2027-01-01. Landings 1a (1e9de382c) and 1b (5f01fce53) are on master and this is what they were built from; "The rule" and 1b's table of cases still describe the game. What is left, and its plan: `T-8203-plan.md`. Section 2 and `T-8203-2-plan.md` are out of date.

# T-8203: each line stores its own mode

**Call made mid-build, 12-30 03:35 (orchestrator, to t8203):** Opus read landing 1a (main folder, trainworld/notes/T-8203-review-1a.md): no behaviour change found, FIX 1. (1) wasm/platforms.rs:1224 plan_lost_stop passes a bare View to plan_removal_ops, so the search takes Train and not the line's pick: give it view.with_pick(d.pick). (2) Remove the silent conversion From<View> that hid it, so the compiler finds every call without a pick, if that stays small (say in the report how many calls it named); a new line without a pick says Train in words. (3) EditFrom::pick goes, see_stops takes the pick as an argument, as the review's section 5 says; the picks at turns.rs:68 and 1435-1437 that nobody reads go too. (4) A test that deletes the first station of a one lap loop and checks that the search gets the line's pick. Still landing 1a only, no expected result changes. Then check, the tram, stops, autofill and removal filters, gates, WASM. The review of this is a short reading by the orchestrator; the full suite runs at the landing.

Third version, 12-30, after `T-8203-check-2.md` (FAIL, redo simpler). Every point of that check was looked up in the code and holds. By reading only: no test, build or game run. Paths are under `trainworld/sim/src/track/`.

**Hers, 12-28 19:36:** "if we remove all the stops it should be as if we just created a new line. and the mode should be decided based on whatever sort of stop you click." The train type picker stays as it is.

## The rule
A track line stores its mode (`LineData::pick`, `Network::line_pick`). Each time an edit stores the line, one function looks at that mode and the stops the line now has:
1. no stops: a type the player picks (`TrainType::PICKS`) stays, any other becomes Train;
2. a type the player picks, a tram stop among them, and **the line has a route with it**: Tram (hers, 12-30);
3. some stop can take the mode, or has no track: the mode stays. A train takes rail stations, a tram rail stations and tram stops, every other mode its own stations;
4. otherwise it is decided anew, as for a new line: `TrainType::of_line(stops_family(stops), pick)`, with Train for a mode that isn't picked.

It needs no old line and no list of cases: a new line starts as Train and 2 or 4 gives its mode; a pasted tram line without a tram stop keeps Tram by 3; an emptied line falls under 1. Asked twice, it answers the same. "Has no track" in 3 is for a stop whose track is gone or not laid yet in the same batch.

`Network::run_type(runs, pick)` is already this function in shape: a pick and two lists of stops in, a type out. It answers what the stops would run as; only the store adds the route condition of 2.

## Three landings
| | What | Seen by a player | Who |
|---|---|---|---|
| **1a** | Every place that works out tram or type asks `run_type`, still worked out from the stops | nothing | Astra, about 60 minutes |
| **1b** | `run_type` becomes the rule above, the mode is stored, saved and converted | all of it | Opus, about 90 minutes |
| **2** | One `Mode` for bus, ferry and track | nothing | Sonnet, about 60 minutes |

The times are guesses. 1a, T-8388 and T-8250 are on master and Anita has answered. 1b starts once T-8370 is on master (same files: `net/cut_off.rs`, `net/cycle.rs`, `net/validate.rs`, `wasm/crossovers.rs`, `wasm/stop_places.rs`). T-8314 changes `net/edit.rs` too; the second one to land merges. T-8204 and T-8205 need 2.

T-7911's landing 6 changes other lines in many of the same files; the second one to land merges.

---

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
Rewritten 12-30 with Anita's answer and the points of `T-8203-check-1b.md` and `T-8203-check-1b2.md` worked in. This section is complete by itself.

**Hers, 12-30:** "maybe we could make it so that it has to be like, the line has to actually be runnable for it to convert to a tram line? so that an accidental click on an unreachable tram track (often people will have their networks separate) wont convert it?"

**First step, before any code:** with master's WASM, count over the 42 held saves (`artifacts/trainworld/held-saves/saves`) and the two player saves the lines of every type except Tram whose saved path or way back runs on tram track. I expect none. More than a few: stop and report them by save and line.

### What happens in each case
| Case | Answer |
|---|---|
| A Metro line, a tram stop it can't reach is clicked | As at an unreachable train station today: the stop is added, the line has no route and stops running. It stays Metro and keeps its cars. Taking the stop off, or undo, gives the running line back. Nothing new is refused |
| The same, and the stop can be reached | Tram in that edit; more than 4 cars become 2, as today |
| First stop of a new or emptied line is a tram stop | Tram, by rule 4: a train can't stop there |
| Blueprint track on the way | It is part of a route, as for every edit, so it can make the line a tram line. Where a running line's edit looks only at built track (`View::AsBuilt`), the line has no route yet and changes when that track is constructed |
| The line had no route before the click | It keeps its mode until the whole line has a route |
| It gets a route later (track joined or constructed, a crossover taken, a waypoint moved, a stop removed) | That edit stores the line again with its route (`Op::Line` or `Op::CarryLine`), so it becomes a tram line there, cars included, also when the edit was made elsewhere: it is what the player asked for with that stop (orchestrator, 12-30). Undo of that edit gives Metro and its cars back |
| A tram line loses its route | Stays Tram (rule 3) |
| Only the unreachable tram stop is left on it | Tram, by rule 4 |
| Paste, copy | The copy brings its mode and is stored by the same function |
| Exact stops | The same: the listed stops and the platforms of both ways are read |
| Waypoints | They work the same way for the route. A waypoint alone never changes a mode: on tram track it is refused for a line without a tram stop, as today. With one among its stops, it is allowed also while the line has no route |
| Monorail, rubber-tired metro, maglev, cable | Their track never joins train or tram track, so such a stop on a train line is always unreachable. Today it is added and the line then counts as that type; from now on the line keeps its own (rule 3) |

A line with a route and a tram stop is always a tram line. Extra work per click: none. The store reads the route the edit has already found.

### Steps
1. **`net/edit.rs`:** `run_type` gets the four rules without the route condition: what these stops **would run as**. Every search, trial, hover and price asks it. A small function beside it holds rules 1, 3 and 4 (`mode_unrouted`), and `run_type` is "rule 2, else that". `line_type(l)` returns `line_pick` for a track line; `line_tram(l)` is `line_pick == Tram`.
2. **Stored in one place:** `set_line_with_service`, right after `sync_stops`: `d.pick` becomes `mode_unrouted` where `d.path` is empty, else `run_type`, over the listed stops and the platforms of both ways.
   - **Cars, one rule for every change of mode**, whatever edit caused it: where the mode now differs from the one the line was stored with (`old`), cars over the new type's most become its `new_cars`, where it has one (only a tram's 2). Other types keep the stored number, as today: the service already runs no more than the type may have (`service/build.rs` 543), and picking Metro and then Train again must give the old number back.
   - A line that lost its last stop and changed mode by it gets a new line's cars in any case (hers, 12-28: "as if we just created a new line"): `new_cars`, else `NEW_LINE_CARS`. That 5 stands only in the app now (`workers/saveFile.ts` 46). It moves to `params.rs`, is written into `trackSpecs.ts` by `app_tables.rs`, and `saveFile.ts` takes it from there. It is not the player's last picked number, which only the app knows.
   - Undo, redo and put-back use `put_line_with_service` and skip it. Confirm that no other caller gives a stored line a route that way.
   - `fit_kind` loses its type and cars part; what is left clears a circle's `lit` and gets a name that says so. First check that nothing between a `fit_kind` call and the store reads `d.pick` or `d.cars` bare (`run_line_turnbacks_core` in `crossovers.rs` is the long one).
3. **Readers that must ask `run_type` on the line's stops, not the stored mode.** They decide whether a line may use tram track while it has no route; with the stored mode a Metro line could never find the way that converts it: `wasm/click_path.rs` `unjoined`, `wasm/gap.rs` `line_runs_for` (584), `wasm/vias.rs` `put_via_in` (45), `net/validate.rs` `check_route_with` (keeps its three questions, which also settles its callers with trial data in `onetrack.rs`, `mend.rs` and `load.rs`).
   - The stored mode is right for the panel (`touched.rs`, `money.rs`), `detour.rs`, `service/build.rs`, `passing.rs` and `route_search.rs` `turn_offers`, which all have a route or only show the type.
4. **Readers that lose a crutch:** `CycleInput::of` drops `path_tram`; `stands_tram` becomes `run_type([stands, &[]], pick) == Tram`, with the pick in place of the path; `refuse_no_insert` no longer looks for a tram stop to stand on; `plain_cycle` without a line moves as a tram where `run_type` says Tram. `CycleInput::of` and `net/cut_off.rs` (265) take motion and turn time from the same two lists as the store, so a trial costs what the stored line will.
5. **`From<View>`** (`net/cycle.rs` 114) goes. It gives Train without saying so, and `rederive_ops` (`world/impact.rs` 537, used at 560 and 602) would route a tram line without a tram stop as a train through it. Functions that hold the line's data take `d.pick` themselves; every other caller says its pick, `Train` in words where there is no line.
6. **Converted track**, `wasm/rebuild.rs` `family_ops`: its line that sets Train for a line with a tram stop afterwards goes; the store's rule gives Tram, with its cars (a train of 8 cars becomes a tram of 2, as when a tram stop is added; today the line kept 8 stored and ran 4). One case stays there: a Tram line that had a tram stop and has none afterwards gets Train.
7. **The picker**, `wasm/money.rs` `line_type_op`: refused where the line's type isn't one of `PICKS`.
8. **Save:** `LTY1` gets 3 Tram, 4 Monorail, 5 RubberTyred, 6 Cabin, 7 Maglev, and `write_lty1` names every type, no `_ => None`. `LHS1` stays. A save with only train types keeps its bytes. `sim/save-levels/T-8203.level` and `LINE_MODES_LEVEL`, number at landing.
9. **Old saves:** in `decode_read_at` (`save/decode.rs`), after all blocks are read and right **before** the `fold_manual` loop, for a level below `LINE_MODES_LEVEL`. `fold_manual` stores its lines with `set_line`, so they must have their mode by then, or that store would decide it and cut their cars:
   - Each track line gets today's answer, `of_line(stops_family(stops), pick)`; and Tram, whatever that says, where its path or way back runs on tram track (at a joined station the listed stop can be a monorail platform while the trains stand at the tram one).
   - The route condition is not applied here: an old line without a route and with a tram stop stays the tram line it was.
   - `decode` makes its lines with `set_line`, before all blocks are read: put `line_pick` back to Train right after, so only the file and this step decide. An old line without stops loads as its pick.

### What a player sees change
- A tram line stays a tram line after its last tram stop is taken off.
- A tram stop a train line can't reach no longer turns it into a tram line.
- A train or Metro line given a tram stop it can reach becomes a tram line, as today, and now stays one after that stop goes. Undo gives Metro back.
- A line stopped by a tram stop it can't reach becomes a tram line when the two networks are joined later.
- A line of more than 4 cars whose track is rebuilt as tram track gets 2 cars, as when a tram stop is added. Today it runs 4.
- A train line given a tram platform at a joined station, also on its way back only, becomes a tram line. Today it may already run over tram track there, at a train's speed and with a train's cars.

### Changed expected results
| Test (master's lines) | Old | New |
|---|---|---|
| `tram_tests.rs` 119-120, the only tram stop taken off | no path | runs, `line_tram` true |
| `tram_tests.rs` 168, Metro given a tram stop it reaches, `(line_pick, line_type)` | `(Train, Tram)` | `(Tram, Tram)` |
| `rebuild_tests.rs` 1204, the same pair | `(Train, Tram)` | `(Tram, Tram)` |
| `tram_tests.rs` 239-248, a tram stop on an exact line's way back only | priced as the train line it was (180 s, 30 s) | priced as a tram line (120 s, 30 s) |

**Must stay:** the save hash in `tram_tests.rs`; a train line refused over tram track; a Metro line that loses stops stays Metro; `rebuilds_between_rail_and_tram` both ways with undo; `t5685_click_path_is_the_commit`; `t7210`.

### New tests
`checks/gates.mjs` refuses new track tests that no row of `docs/track-rules.md` names, and R26 has room for 3 more. So two new tests, named in R26, and the rest goes into tests that exist.

**New, `tram_tests.rs`, `t8203_a_tram_stop_turns_a_line_only_with_a_route`:**
- The unreachable stop: a running Metro line with 6 cars given a tram stop on separate track has no route, is still Metro and has 6 cars; the stop off, and undo, each give the running line back; the same line saved and loaded is still Metro. The same on an exact line. The same with an unreachable monorail stop.
- Then joined: the tram track is joined to the line's track; the line is Tram with 2 cars after that one edit, and undo gives Metro, 6 cars and no route.
- A line already without a route, given a tram stop, keeps its mode; a waypoint on tram track is taken by the line with the unreachable tram stop and refused for one without.

**New, `tram_tests.rs`, `t8203_a_tram_line_without_a_tram_stop_keeps_its_ways`:**
- The review's case: a tram line with no tram stop left, on a one lap loop partly on tram track, with a **one-way platform at a middle stop**; delete its first station: Tram, has a route, the right stops. Then given another stop, its autofill finds the route.
- `added_hop_refusal`: a tram line without a tram stop takes a rail station joined only by tram track.

**Added to existing tests:**
- `tram_tests.rs` `a_tram_line_runs_onto_rail_track_and_a_train_line_keeps_off_tram_track`: a tram line emptied stop by stop, by `set_stops` and by deleting its stations is Train with 5 cars each time, undo gives Tram and its cars back, and the next stop decides.
- `rebuild_tests.rs` `rebuilds_between_rail_and_tram`: a line of 8 cars has 2 after its track becomes tram track; undo gives 8.
- `tests/fleet_tests.rs` `t7691_a_lines_type_follows_its_stops_and_pick`: one stop at a rail station, then a monorail station clicked, the first taken off, a second monorail station added: Monorail. The same for rubber-tired, cable and maglev in one loop.
- The same test: tram, monorail, rubber-tired, cable and maglev networks saved, then loaded with `set_load_level(LINE_MODES_LEVEL - 1)` and the codes from 3 up taken out: the same types, and no line broken.
- `tests/line_tests.rs` `copy_defaults_are_one_answered_edit`: a tram line with no tram stop left, copied and pasted, is Tram.
- `edit_table_tests.rs`: a row for a train line refused a station joined only by tram track.

### No line changes mode in the held saves
By a script in the builder's scratch folder (nothing new in checks/), over the same 44 saves, each at its own level as `extract` in `held-saves.mjs` does:
- for every line, running or not, compare `line_type`, `line_tram`, broken or not and the number of stops between master's WASM and the tree's;
- save from the tree, open that, compare again. This proves the new codes.
- Print the count of lines per type. A type with none is covered by the fleet tests only; say so.

**Pass:** no difference but the lines counted in the first step, each named. Any other stops the landing. Then `held-saves.mjs --landing` and `load-invariants.mjs`. Run both on master first and write its results in `notes/T-8203.md`; the report gives both sides.

### Rest of 1b
- `agent_cargo.py test --full`, the typecheck, `edit-work.mjs` with `--saves typical`, then `--saves big`, the tree against master.
- One game run: a Metro line given a tram stop on separate track (still Metro), then the track joined (Tram), then the tram stop removed (still Tram).
- Docs: `docs/track-and-service.md` 549-556 (tram lines), 1818-1823 (the pick and `fit_kind`) and 2821-2822 (converted track), `circuit.rs` 146's mention of `fit_kind`, the save blocks in `docs/architecture.md`, the **Trams** paragraph of `wiki/train-speed.md`. No new track rule, no strings.
- Changelog (track), drafts: "A tram line stays a tram line when you remove its last tram stop"; "A train line no longer turns into a tram line when you add a tram stop it can't reach".

---

## 2: one mode for everything else to read
Brought up to date when 1b is on master.
- `enum Mode { Bus { brt: bool }, Ferry(Boat), Track(TrainType) }` from `Network::mode(l)`. A bus or ferry line's mode is its route, already stored; no second value beside it.
- `LineSvc`'s `ferry`, `brt` and `train` become `mode: Option<Mode>`, `bus` is renamed `plan`. `is_bus()` then means a bus line; `off_track()` means "has a plan, bus or ferry". Each reader moves to the one it means.
- `pick` is renamed `train`, and `addLine` in `clockEdits.ts` stops asking `stops_tram`: `set_line_with_trains` gives a brand-new line its type's `new_cars` in the same priced edit.

## After the check (this wins over the steps), for landing 1a
notes/T-8203-check.md has file and line for each point.
1. 1a is on master (1e9de382c).
2. `world/impact.rs` (399) also calls `resplit` with a bare `View`: it passes the line's pick. `crossovers.rs` 255 already has a `LineView`: only the pick is filled there, if anything.
3. `resplit` takes `impl Into<LineView<'_>>`, no extra argument. `run_type` becomes `pub(in crate::track)`.
4. Where today several lists are asked one by one (`any` / `||`), keep it so: one `run_type` per list, joined by `||`. Joining the lists first would change the answer for a line that mixes a tram stop with monorail or busway stops.
5. `edit_from`'s early return (`net/paths.rs`, broken or empty line) sets the pick as well; `..EditFrom::default()` would lose it. `EditFrom::see` uses `d.pick`.
6. `HopTable::prepare_with`: a line that isn't live has no `line_pick`; take the view's pick then. The two `LineView`s that only serve `waits_on` pass Train.
7. Proof: build the tree's WASM first (`agent_cargo.py wasm`), then `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big`. Pass: the same work and no changed line in every step, as the tool judges it. Instruction counts may differ by the size of the extra field. `test --full` is the landing's.

## Files of 1a (landed, 1e9de382c)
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

## Production files
- `trainworld/sim/src/track/net.rs#LineData`
- `trainworld/sim/src/track/params.rs#TrainType`
- `trainworld/sim/src/track/params.rs#NEW_LINE_CARS`
- `trainworld/sim/src/app_tables.rs`
- `trainworld/app/src/game/trackSpecs.ts` (generated)
- `trainworld/app/src/workers/saveFile.ts#NEW_LINE_CARS`
- `trainworld/docs/track-rules.md` (R26's tests)
- `trainworld/sim/src/track/runs.rs#*`
- `trainworld/sim/src/track/net/opposed.rs#opposed_joint`
- `trainworld/sim/src/track/world/impact.rs#*`
- `trainworld/sim/src/track/world/load.rs#*`
- the other callers of `From<View>` the compiler names
- `trainworld/sim/src/track/save.rs#LINE_MODES_LEVEL`
- `trainworld/sim/src/track/net/cut_off.rs#*`
- `trainworld/sim/src/track/net/cycle.rs#*`
- `trainworld/sim/src/track/net/edit.rs#*`
- `trainworld/sim/src/track/net/validate.rs#check_route_with`
- `trainworld/sim/src/track/save/decode.rs#*`
- `trainworld/sim/src/track/save/blocks/early.rs#write_lty1`
- `trainworld/sim/src/track/save/blocks/early.rs#read_lty1`
- `trainworld/sim/src/track/circuit.rs#*`
- `trainworld/sim/src/track/wasm/click_path.rs#unjoined`
- `trainworld/sim/src/track/wasm/crossovers.rs#*`
- `trainworld/sim/src/track/wasm/gap.rs#line_runs_for`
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
