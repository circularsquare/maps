# T-8515: a rebuilt real network is compared with the one it replaces
Pipeline and one print-only option of `realsave`. No game rule, player text or changelog. **Land after T-8503 and T-8405, before the 63 are rebuilt.** Figures: 12-31, from saves on disk.

## What is wrong
1. `realauto.py#cmd_ship` refuses a city only for a lost route or station (`lost_service`).
2. **Seven of the 63 never meet that check.** New York, London, Paris, Tokyo, Seoul, Toronto and Sendai aren't in `realauto.json`, so `realauto.py ship tyo` says "not listed to ship". They go through `realnet.py ship`, which only copies (`t8248b/ship-hand.log`). T-8503's detour refusal misses them too.
3. `--force` ships everything named with it and skips the whole check.

## Rule
**No real network replaces a shipped one, by either command, while it has a big loss that isn't accepted by name. Gains never stop it.**

Both saves are opened by the same `realsave`, so a change in the game's timing counts for both. No trips are solved. High demand only.
- **Trains an hour decides, not trains:** a shorter trip needs fewer trains for the same service. Mexico City's last build has 232 -> 222 trains and runs 1% more an hour. Length isn't compared: it shows in the round trip, and T-8503 refuses detours.
- **Ask** (trains an hour the data wants): `<id>_real.json` `lines[index].tph[0]`, the index from `<id>_real_track.json`, both beside the new save and in its line order (checked on 197 lines in 4 cities). Files missing or counts different: no ask shown, and a loss counts.
- **Which line is which:** names change between builds, so pairs are made by most shared stop names (shared / all), then same route, then nearest place in the list, one to one. A line with no partner is named, not a stop: equal patterns often become one, and the route check covers a real loss.

| | Named in the table | Stops the city |
|---|---|---|
| City's trains an hour, summed | | over 10% fewer |
| Line's trains an hour | under 80% or over 125% | under 60%, and under 90% of the ask |
| Line's round trip | 10% and 5 min off, either way | over 25% and 5 min longer |
| Line's stops | any change in number | over a fifth fewer |
| Route or station lost | | any, as today |

**Tried on real pairs** (scratch script, trains an hour from each build's own files; saves under `artifacts/trainworld/scratch/`):
- Bad builds stop: Tokyo at 1,693 trains (`t8470/tyo-old`), city -22%; Mexico City at 169 (`t8470/mex-old`), city -27%; Shanghai with the extra lap (`t8474/out`), Line 4's trip 127 -> 165 min while the city is only 1% down.
- `t8474/out`'s Tokyo, Mexico City and Chongqing don't stop. In all four cities 7 of 197 lines are named.
- T-8248's good repair (`t8193/out` -> shipped, 1,466 lines): 4 cities would stop, all real cuts: Riyadh (-15%, a line gone) and 6 small lines in Melbourne, Moscow and Osaka. Other cities fell 0-5%, so a 5% limit would stop good builds.

## Steps
1. **`realsave --rates <track bytes> <level>`** (`sim/src/bin/realsave.rs`, about 20 lines): loads as `resave`'s `load` does (share it) and prints a JSON list: per live line its name, stop names, and from `TrackApi::lines_info` running, trains an hour, trains and round trip at high demand. Writes nothing.
2. **`pipeline/realcompare.py`**, new: `rates(exe, save)` (unzip, header, step 1, no window), `pairs`, `compare(old, new)` -> city sums, named lines, stops; `table`. `save_service` and `lost_service` move here and read the same rows in place of `readsave`.
3. **`realauto.py#cmd_ship`** is the one way in. It takes any of `realnet.SHIPPED`, with no ids all 63. It compares all (a line of progress per city), prints the table, then copies the cities with no stop or accepted. **`realnet.py ship [city ...]`** calls the same function; its copying part becomes `copy_shipped(cities)`, called in place of the subprocess. Both commands read their arguments with one function, so `realnet.py ship` takes `--accept` too. T-8473 landing 3 edits that function too: whoever lands second rebases.
   - **What must pass first.** A city in `realauto.json`: its `auto_<id>.json`, as now. The seven hand-made ones aren't built by `realauto.py build`, so nothing promises them that file (T-8248's had one only because its scratch script called `report`). For them the gate reads the build's own files in `$REALNET_OUT`: `<id>_real.save`, `_real.json`, `_real_track.json` and `_real_corridors.json`. It needs all four, every line of `_real.json` in the track file, and `refuses_detour` false on `detours(id, track)`. In `t8248b/out` all seven have the files, all lines and no detour over 2 km. For every city the save comes from `$REALNET_OUT` only, never `out_or_work`'s older copy.
4. **`--accept <id>="reason"`**, repeatable, replaces `--force` (removed). It takes that city past its stops, lost stations included, and prints the reason. An id not in the run or an empty reason is an error. Copy the reasons into the rebuild's note.
5. **`realauto.py compare [id ...]`** prints the same and copies nothing; `compare old.save new.save` takes two files. `--exe <path>` names the `realsave` to use, else `REALSAVE_EXE`; **`compare` never builds one** and stops with a message if it has neither. `ship` finds or builds it as `build` does (`simbin.exe`).
6. `docs/architecture.md` "Real networks": the rule and its limits, two sentences. The usage texts of both scripts.

**Replaces** `--force` and the one-off comparisons in scratch (`t8248b/report.py`, `t8474/compare.py`, `t8503/cmp*.py`). `t8508/join.py` stays: it gives causes.

**Printed:** stopped cities first, then those with named lines, the 3 worst lines each and "+4 more: compare sha"; untouched cities are one count. About 2-4 min for 63 on one core (guess: `resave` opens each twice in 4).
```
sha   trains/h 358 > 355 -1%   trains 637 > 607   lines 30 > 30   STOP
      4 Yishan Road: trip 127 > 165 min STOP, trains/h 6.6 > 6.2, asks 9.0
41 cities: nothing moved. 1 held: sha. To ship it anyway: --accept sha="why"
```
## Tests and proof
- `pipeline/test_realcompare.py`, plain rows, comment `# docs/architecture.md "Real networks"`: a line at half stops, at its ask it is only named; doubled trains only named; fewer trains on a shorter trip not named; a trip 30% longer stops; a city 11% down with no line under 60% stops; renamed and reordered lines pair up; an accepted city ships and its neighbor stays held; Tokyo, with no `auto_tyo.json`, is compared, and held when a file is missing or a detour is over 2 km; `compare` without a program doesn't call `simbin`. `test_route_codes_from_the_lines_own_ends` moves here with rows as input, same result. `test_realnet_world.py` calls `copy_shipped`. No Rust test: the proof runs the option.
- **Proof, by the worker** (refused today: the orchestrator adds `"compare"` beside `"report"` in master's `tools/worker_allowlist.py` before launch). Build the program in the tree: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py cargo build --bin realsave --features demand,track-api`, which writes `trainworld/sim/target/agent/realsave.exe`. Then `venv/Scripts/python.exe trainworld/pipeline/realauto.py compare --exe trainworld/sim/target/agent/realsave.exe trainworld/data/packs/real/<id>.save <new>`. `t8470/tyo-old/tyo_real.save` stops at about -22%; `t8470/tyo-ctl/tyo_real.save`: nothing moved; `t8474/out/sha_real.save` stops on Line 4 only; `t8474/out/mex_real.save` doesn't stop. Then the pipeline tests and `agent_cargo.py test --full`. Nothing is shipped or built.

## Production files
- `trainworld/sim/src/bin/realsave.rs`
- `trainworld/pipeline/realcompare.py`
- `trainworld/pipeline/realauto.py`
- `trainworld/pipeline/realnet.py#cmd_ship`
- `trainworld/docs/architecture.md`

## Added by the orchestrator (12-31 07:00, from notes/T-8547.md)
Round trips alone miss a loop on one hop (Rome's tram 19 rose only 4%). The comparison also takes each hop's length: a hop over 1.5 times the shipped one, over 1.5 times the straight way and over 300 m longer stops the city when it runs on track that isn't mapped (`off_graph`), and is only named in the report on mapped track (London's Elizabeth line at Heathrow, Southeastern Wateringbury - Aylesford). `--rates` prints the hop lengths for it. About 20 minutes more.
