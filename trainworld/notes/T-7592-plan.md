# T-7592 plan: no test judges on New York's network alone

**Goals:** none becomes less true. `GOALS.md:42` ("Opening a save and calculating trips are each within 20% of 0.4.7") is judged with the full speed test, whose normal ranges change in landing B. The track figure there is wider than 20% today (62%) and stays so (55%).

**Different from the task's words**
- `edit-size` is already gone (T-7824, `ARCHIVE.md:284`); `edit-work.mjs` covers it on both saves. Only the wording in `TASKS.md:457` is left, which is the orchestrator's.
- The 61 trips are out of 7.98 million, not 7.6.
- The noise limits need no new timing run. Six sets of three runs on the typical save are already on disk.
- The AWS fuzz run is deleted, not moved. It existed to build a usage history for a quota Anita stopped asking for (`DECISIONS.md:785`).

This plan starts no AWS run. I ran nothing: everything here is from reading code and logs.

## 1. Simplest model
**A test names a player's save or builds its own small network. A restart is judged whole solve against whole solve, to the trip.**

- Nothing simpler works for `t1174`. It is the only check with a real WASM panic in a demand worker (`demandKept.test.ts` uses fake workers), so deleting it loses the fault.
- Everything else is deleted unless it already runs on any save.
- Track-rule rows: 0 added, 0 removed.

## 2. The 61 trips
**What the log says** (`artifacts/trainworld/scratch/t7592/run2/t1174-panic-recover.final.log`, typical save, 2 solving workers)

| step | rail trips/day | gap |
|---|---|---|
| first result | 7,974,448 | |
| two more trains | 7,981,794 | |
| edit undone | 7,978,622 | +4,174 against the first |
| idle worker replaced | 7,978,683 | **+61** |
| worker replaced mid-solve | 7,981,884 | +90 against the edit |

**Cause, by reading**
- **The 61 and the 90:** an edit's figures are local. Its cities are solved against frozen loads (T-2188), and the idle refresh solves them whole 2 minutes later (`docs/demand-runtime.md:579-591`). A replaced worker has nothing kept, so it solves whole at once. The check compares the local figure with the whole one.
- **The 4,174, which nobody had noted:** most likely zone detail. A zone opened coarse goes fine when edited (`docs/demand-runtime.md:142`) and goes coarse again only at the refresh (`:152`).
- **New York** shows the same local gap mid-solve: +22 on 12-24 and +17 on 12-27. Its undo came back exact, so its idle case hid it.

**What to read first, in order**
1. `endHere` (marks periods local), `localHeld` and `dirty`: which periods a surviving worker keeps.
2. `solveAgain`: it sends the network without the refresh flag, so a survivor may keep local periods beside a replacement's whole ones.
3. `refreshNow` and `leave`: the refresh clears both leftovers.

**The run that settles it:** the rewritten check, with every zone held fine (`?lod=fine`, already there for checks) and each figure read after no refresh is owed.
- **All three cases equal the first result exactly:** cause confirmed. Write the answer in `notes/T-7592.md`. The game doesn't change.
- **Any case differs:** a real fault. Stop and report the version, zone detail and local periods of each solve from `twDemand.log`. Add no tolerance.

## 3. Landings
All three can start at once: they share no file.

### A. `t1174` on the typical save
Start from `artifacts/trainworld/scratch/t7592/t1174.patch`. It has the typical save, a station that answers, the viewed city in place of `nyc`, and a pack for the aux worker. Then:
- Open with `?lod=fine`.
- One wait helper: final, replacements done, no refresh owed. When one is owed it calls `refreshNow`, which saves the 2-minute idle wait.
- One reference, the first result, for all three cases:
  1. Idle worker 0 dies.
  2. Add two trains and settle. Arm the mid-solve panic, undo the trains, refresh.
  3. The aux worker dies.
- `docs/architecture.md` "Rust panics": one sentence saying a replacement can turn an edit's local figures into whole ones early.

### B. AWS runs and noise limits
**AWS**
- `SAVES` and the default run become `typical`. The big save isn't public and takes 8 minutes to load.
- `perf_bench` and `edit_bench` download the typical save themselves through `playerSave`, so it needs no bundling.
- New `benchdata/typical.txt`: the `asked` list in the newest `artifacts/trainworld/perfbench/saves/resaved/typical-*.save.json`. No run needed.
- `benchdata/nyc.txt` and `T-007-real-nyc.save` stay, because the smoke check (a kept check) reads them.
- Fuzz code goes from `bench.py`, `bench.sh` and `docs/aws.md`. `edit_fuzz` itself stays for use at home.

**Noise limits:** one range per figure, replacing the PC and laptop pair. No laptop record exists on a player's save. The value is the largest highest-minus-lowest gap within one build's three runs, from `compare-2026-12-24170502`, `-26191510` and `-27215004.json`.

| figure | PC now | laptop now | new |
|---|---|---|---|
| track shown | 62 | 15 | 55 |
| lines shown | 44 | 6 | 44 |
| trips calculated | 29 | 3 | 30 |
| edit shows up | 27 | 38 | 50 (0.4 to 0.6 s) |
| trips after the edit | 29 | 47 | 28 |
| processor time | 10 | 3 | 7 |
| highest memory | 5.2 | 8 | 3.6 |
| settled memory | 2.3 | 2 | 9.4 |

- Settled memory was held too tightly: one build differs from itself by 9.4%.
- On the laptop, small slowdowns in loading will now read "same".
- The builder recomputes the column from the three files and reports any difference.

### C. Rust tests
**Demand:** delete the seven tests that read the missing file, and `nyc_day` (prints only, asserts nothing). Delete the `XFER_OFF` switch, which only one of them sets, so transfers are always counted. Fix the two sentences in `docs/demand-views.md`.

**`places_tests.rs`**
- Delete the Woodside test.
- The other five require `--save`, as `places_real_save_route_joints_against_the_angle_rule` does. Rename the two called `places_nyc_*` to `places_real_save_*`.
- The line-order test loads with `load_on_map_plane`. Today it uses `load_real`, which centres the plane on New York, so its pixel sizes are wrong anywhere else.
- Remove the Woodside exemption and counts, and the Midtown printouts.
- If one fails on the typical save, report the place. Loosen and exempt nothing.

**What still catches each fault**

| deleted | caught by |
|---|---|
| `transfers_real_network` | `transfers_account_for_every_boarding_after_the_first`, `transfers_between_route_nodes` |
| `complexes_real_network` | `complexes_follow_merged_stations`, `complex_members_are_walking_transfers` |
| `left_behind_real_network` | `left_behind_waits_grow_with_the_overload` |
| `everyday_real_network` | `purpose_periods_cells_and_assignment_conserve_trip_legs` |
| `ferry_fans_real_cost` | `ferry_fans_ride_every_purpose`, `ferry_fans_change_to_and_from_the_ferry` |
| `intercity_real_network_outputs` | `no_intercity_trips_are_skipped`, and the landing's `figures --player` |
| `trip_real_network` | `pair_choice_reproduces_mode_choice`, `no_trips_are_dropped_on_the_small_city` |
| Woodside test | `places_bundle_holds_every_track_between_its_own`, the `places_order_*` tests |

**Two gaps on a big network**
- **Ferries:** nothing automatic checks them. `pack_save_net` leaves them out (`network.rs:475,493`).
- **Trip explorer:** its match with the solve is checked only on the small city. The deleted tests couldn't run either, so nothing working is lost.

## 4. Readers
| thing | readers | owner after |
|---|---|---|
| `nyc_real_track.json` | `api/tests.rs:1246,1374,1550`, `everyday/tests.rs:515,1312`, `intercity/tests.rs:1756`, `trip/tests.rs:507` | none in tests |
| `RealNet::load` | those seven, `bin/demand_mem.rs:162` | `demand_mem` |
| `XFER_OFF` | `assign.rs:90,97`, `everyday.rs:609`, `intercity/pass.rs:315`, `api/tests.rs:1255,1276,1309,1319` | gone |
| `transfers_real_network`, by name | `kernel/tests.rs:2544`, `docs/demand-views.md:47` | gone |
| `normal` | `perf_compare.mjs:128-137,143-153,165`, `perf_compare.test.mjs:46-54`, `perf_bench.mjs:997` | `FIGURES` |
| AWS save names | `bench.py:60-62,403,405,416,442,539`, `guard.py:226`, `docs/aws.md:50,54,60` | `bench.py` `SAVES` |
| fuzz | `bench.py:5,62-64,396-421,448,471-474,539,558,592`, `bench.sh:91-105`, `daily_fuzz.py`, `daily_task.ps1`, `docs/code-map.md:601` | gone |
| `playerSave` | `checks/lib/player-saves.mjs:25` | unchanged |

## Deletes
- `t1174`: the 0.001% tolerance and its comment, the edit-and-undo preamble, station 37, `REAL_SAVE`.
- `daily_fuzz.py`, `daily_task.ps1`, `--fuzz`, `FUZZ_SAVES`, `ONE_VCPU`, `FUZZ_TAIL_MIN`, the fuzz branch in `bench.sh`.
- The PC and laptop range pair, and the `machine` argument of `judge` and `report`.
- Seven Rust tests, `nyc_day`, the Woodside test, `XFER_OFF`, and imports left unused.

No old path is kept and no follow-up landing is needed.

## What the player will see
Nothing. No player text, no changelog item.

## Not asked for
Nothing a player would see.

## Edit time and derived state
Edit time: unchanged; landing C only removes a switch that is off outside tests. Derived state: none added.

## Production files
**Landing A**
- `trainworld/checks/t1174-panic-recover.mjs`
- `trainworld/docs/architecture.md`
- `trainworld/notes/T-7592.md` (new)

**Landing B**
- `trainworld/tools/perf_compare.mjs`
- `trainworld/tools/perf_compare.test.mjs`
- `trainworld/tools/perf_bench.mjs`
- `trainworld/tools/aws/bench.py`
- `trainworld/tools/aws/userdata/bench.sh`
- `trainworld/tools/aws/guard.py`
- `trainworld/tools/aws/benchdata/typical.txt` (new)
- `trainworld/tools/aws/daily_fuzz.py` (deleted)
- `trainworld/tools/aws/daily_task.ps1` (deleted)
- `trainworld/docs/aws.md`
- `trainworld/docs/code-map.md`
- `trainworld/docs/orchestrator/publish.md`

**Landing C**
- `trainworld/sim/src/demand/api/tests.rs#transfers_real_network#complexes_real_network#left_behind_real_network#nyc_day`
- `trainworld/sim/src/demand/everyday/tests.rs#everyday_real_network#ferry_fans_real_cost`
- `trainworld/sim/src/demand/intercity/tests.rs#intercity_real_network_outputs`
- `trainworld/sim/src/demand/trip/tests.rs#trip_real_network`
- `trainworld/sim/src/demand/kernel/assign.rs#*`
- `trainworld/sim/src/demand/kernel/tests.rs#*`
- `trainworld/sim/src/demand/everyday.rs#*`
- `trainworld/sim/src/demand/intercity/pass.rs#*`
- `trainworld/sim/src/track/wasm/places_tests.rs#places_nyc_px_steps_and_single_owner#places_nyc_woodside_is_one_bundle_until_it_opens#places_real_save_settled_lines_dont_overlap#places_real_save_zoomed_out_lines_keep_their_slots#places_real_save_traffic_covers_less_in_its_own_slots#places_nyc_table_closes_every_joint`
- `trainworld/docs/demand-views.md`

The four `#*` entries are one-line edits. I didn't confirm the enclosing function names, so the builder should narrow them.

## Done and tests
- **A:** `node trainworld/checks/t1174-panic-recover.mjs <tree's dev server>` passes twice on the typical save with 2 solving workers, so claim 3 cores. It must show the same trips after each restart, a station still answering and no console errors. The report gives its minutes.
- **B:** `node --test trainworld/tools/perf_compare.test.mjs`. It must show that one build against itself is "same", and that a change past the range with no overlapping runs is "slower". The orchestrator runs `guard.py`'s own test, since workers may not run anything in `tools/aws`.
- **C:** `agent_cargo.py test --full`, then the five `places_real_save_*` tests with `--save` on the typical save. A grep for `nyc_real_track` in `sim/src/demand` finds nothing. The landing's figure diff on both saves is zero.

## Estimate
| landing | minutes | builder |
|---|---|---|
| A | 60, plus any wait for cores | Opus: a mismatch needs a diagnosis |
| B | 35 | Sonnet |
| C | 50 | Gemini Neon |

Based on T-7824 (30 min), the two T-7592 runs on 12-24 (18 and 41) and T-7481 (34 and 30). T-7936 also edits `perf_compare.mjs`, so it goes after B.

VERDICT: simplest
