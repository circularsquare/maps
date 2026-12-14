# T-6463 plan: rebuild jobs keep trip recounts when only track code changed

**Check folded in (notes/T-6463-check.md, Neon, PASS WITH FIXES), build these too:**
1. `sim/build.rs` runs on the host, so test the target with `CARGO_CFG_TARGET_ARCH == "wasm32"`, never
   `cfg!(target_arch)`, and prove it: a demand WASM build still embeds a real `TW_SIM_SRC_HASH`.
2. `pipeline/world_run.py`'s `simbin` build of `trip_bands` is also a reader; it needs no change.
3. `sim/src/shared/`'s opening comment says "what demand reads, and what must stay beside it", since four upgrade
   figures are read by demand only and two flags by track only.

Written 12-14 against master e3f9b24ea (landing 1 is a6b8c0b29). One landing. Paths are under `trainworld/`. Nothing was built or run; the counts
below come from git. It replaces "L2" in notes/T-6461-plan.md, which moved five whole track files.

## Simplest model and invariant
**The pipeline's programs are built without the track model, so the compiler's own list of what they read (landing 1's key) holds no
track file. What both models need is written once, in `sim/src/shared/`, and both import it.** `sim/src/track/` is compiled only with the
`track-api` feature; a demand file that reaches into it fails to compile, so the boundary needs no list and no check of its own.

What changed from L2, after reading the code:
- **L2 moves too much.** `params.rs` is 920 lines of track prices, speeds and radii. Demand reads five constants of it. It had 12 commits since
  12-07; `frame`, `lv`, `upgrades`, `span` had none and `streets` one. Moving the file whole keeps those 12 in the key.
- **L2's five files don't compile by themselves.** `params.rs` reads `boarding::CRUSH_PER_CAR` and `roads::off_ground`, and two of its tests
  build a network.
- **Moving them is wide.** 147 distinct wiki figures name `sim/src/track/params.rs`, `upgrades.rs`, `streets.rs` or `boarding.rs` by path. About 30 name
  an item moved here.

| What the key covers | unchanged since the batch before, of 105 | of the last 23 |
|---|---|---|
| now | 35 | 4 |
| L2 as written (five whole files) | 85 | 20 |
| this plan | 93 | 23 |

(Counted from git as T-6461's plan did, with a third row that compares the moved items' own lines; the shape functions' bodies are unchanged since 12-07.)

Why nothing simpler works:
- Feature lines on 60 `mod` lines in `track/mod.rs` move no file, but leave `params.rs` in the key and let a new track file slip into the demand build.
- The other ideas (comparing program bytes, leaving out only `track/wasm`, a list kept by hand) were measured and ruled out in notes/T-6461-plan.md.

## Changes
**1. `sim/src/shared/` (new).**
- `frame.rs`: `track/frame.rs` moved whole, its own tests with it (`git mv`). `EARTH_R` moves into it from params.
- `mod.rs`: one flat file, about 150 lines, each item with its comment as it is now:
  - from `track/params.rs`: `PERIOD_HOURS`, `PERIOD_ROW`, `PEAK_HOUR_FACTOR`, `BUS_CRUSH`;
  - from `track/boarding.rs`: `PERIODS`, `SEATS_PER_CAR`, `RATED_PER_CAR`, `CRUSH_PER_CAR`, `WAIT_FOR_ROOM_S`, `Shape`, `SHAPE`, `shape_g`, `shape_cum`, `shape_strength`;
  - from `track/span.rs`: `SPAN_PASS`, `SPAN_NO_BOARD`, `SPAN_NO_ALIGHT`, `stop_span`, `span_clamped`; from `track/span/gaps.rs`: `SAME_RIDE_S`;
  - from `track/upgrades.rs`: the six station bits together (`TERMINAL`, `PARK_RIDE`, `WAITING_ROOM`, `PASSING`, `IN_BUILDING`, `BRT_STATION`; two files
    handing out bits could hand out the same one), `PARK_RIDE_MIN`, `WAITING_ROOM_WAIT`, `BUILDING_CHANGE`, `PASSAGE_MPS`. Prices and `ALL` stay;
  - from `track/streets.rs`: `CAR_TOWN_KMH`, `CAR_CITY_KMH`, `CAR_DENS50`, `CAR_FAR_KMH`, `CAR_OPEN_KMH`.
- The module's comment says what belongs there: only what both models read.

**2. Track keeps its paths.** Each file above re-exports what it gave up (`pub use crate::shared::{...}`), and `track/mod.rs` re-exports `frame`. No other track
file changes. `BOAT_CRUSH` stays in params and reads the shared crush.

**3. Demand imports from `crate::shared`** (readers below).
- `demand/api.rs` `SEATS_PER_CAR`, `RATED_PER_CAR`, `CRUSH_PER_CAR` become casts of the shared ones: two hand-kept copies today. In
  `a_boat_is_two_cars_and_no_bus` the `BOAT_CRUSH` line goes; the line above it checks the same figure.
- `pack_track_for_demand` and `PackedTrack` move from `demand/network.rs` to `track/wasm/exact_tests.rs`, their only user, under the same `demand` feature as that test.

**4. `sim/src/lib.rs`:** `shared` always; `track` and `progress` (only track uses it) behind `track-api`. Inside track the feature is then always on, so its lines go
from bench.rs (with the arm for the feature off), lv_tests.rs, mod.rs, net/paths.rs, net/validate.rs, pair_walk.rs, perdir.rs, runs.rs, world/impact.rs,
world/join.rs, world/remap.rs and world.rs. Nine lines sit in net/cycle.rs, world/history.rs and world/load.rs, which other trees hold (see Overlap).

**5. `sim/build.rs` `main`:** the hash of all sources is worked out, and the source folder watched, only for a wasm32 build. A native build gets a fixed word. Only the
demand WASM's corridor file, which outlives its process, needs the hash; natively just the tests make one. Without this every sim edit still moves the key through
`TW_SIM_SRC_HASH`. It also stops a track edit recompiling the native demand library where the target folder is kept between builds.

**6. `sim/Cargo.toml`:** `required-features` gets `track-api` on the nine programs that use track: realsave, demand_mem, frontier (beside `demand`), track_bench, edit_bench,
edit_fuzz, lanes_parity, and new entries for boarding_bench and branch_bench, which cargo finds by itself today.

**7. `pipeline/simbin.py`:** `build` and `exe` take `features`, by default `demand`, and always pass `--no-default-features`. realauto.py `cmd_build` and realnet.py's
`realsave` call pass `demand,track-api`. A build with track goes to a `track` folder inside the target folder: both builds write the library under one file name,
so sharing a folder could link a program against the other's. (Inside, not beside: `vs_head` and the ignore rules already skip `target`.)

**8. `tools/agent_cargo.py`:**
- `CHECKS`' third build also compiles the programs (`--bins`), so a pipeline program that reaches into track fails in the author's tree, not in a rebuild job at night.
- One list of demand's paths (`sim/src/demand`, `sim/src/shared`, `sim/Cargo.toml`), read by `demand_files_touched` and `demand_wasm_fresh`, which each keep their own today. This
  closes a gap: an edit to a constant demand shares skips demand's tests and WASM today, because it sits under track.
- `changed_test_filters`: a file in `sim/src/shared/` asks for the full suites, as `lib.rs` does.

**9. Path lists and text.** `shared` joins `WATCH` in checks/load-invariants.mjs and checks/walk.mjs, and the track area in tools/code_health.py. The wiki figures and "In the code" lines
naming a moved item take the new path (the three cars figures must: after step 3 their names are defined twice), then `wiki_build.py` writes `wiki/read/`. Docs and comments are in Files.

## Readers
Demand, each to import from `crate::shared` (`track::` paths on master):
- frame: api/islands_tests.rs:15; cross.rs:21; everyday.rs:79; intercity.rs:28; intercity/tests.rs:671; pack.rs:518; bin/joint_gravity.rs:59.
- params: api.rs:29, 37; network.rs:7, 11; everyday.rs:15; everyday/tests.rs:1362; intercity.rs:29; api/tests.rs:1546.
- upgrades, streets: kernel.rs:24 (used at kernel.rs:351-355; kernel/search.rs:120, 126, 129, 430; kernel/subzones.rs:113, 119; kernel/tests.rs:1274, 1280, 1383, 1648, 1943-1948, 1977,
  2032); api/service.rs:543; api/tram_tests.rs:171; busmerge.rs:146; network.rs:156; trip.rs:888.
- boarding, span: kernel/stalls.rs:39, 201; kernel/search.rs:247; kernel/tests.rs:817, 836; network.rs:197, 507.
- `pack_track_for_demand`: exact_tests.rs:576, 589, 600. `TW_SIM_SRC_HASH`: corridor_file.rs:17.

Track, unchanged through the re-exports. Owner of every item: `sim/src/shared/`.
- `PERIOD_*`, `PEAK_HOUR_FACTOR`: daily.rs:78, 102, 120; service/lattice.rs:230, 242, 258; service.rs:323; span/gaps.rs:12, 75, 163; span.rs:158, 159, 171, 173; params.rs:730, 734;
  boarding.rs:37, 104, 136, 172, 203, 215; wasm/crowding.rs:149, 222; wasm/trip_memo.rs:203, 238; tests.
- `EARTH_R`: geom.rs:24-43, 390; wasm/world_data.rs:19; merc_tests.rs. Crush and cars: bus.rs:113; params.rs:315; service.rs:364, 369; tests.
- Shapes: boarding.rs:137, 173, 207, 217; span.rs:9, 159, 160. `WAIT_FOR_ROOM_S`: boarding.rs:1293, 1375, 1786. Span marks: span.rs:315-317; tests. `SAME_RIDE_S`: span/gaps.rs:236.
- Station bits: net/stations.rs:935, 936, 1039, 1050; wasm/buildings.rs:210; wasm/upgrades.rs:33, 38; upgrades.rs:91, 92, 99; tests. Car speeds: streets.rs:51-73, 104; bus.rs:23; net/store.rs:652; tests.
- `frame`: 62 track files, through `track::frame`.

`simbin.build`, `exe`, `run`: pack_gate.py:848; t2213_packs_load.py:40; build_city.py:980; coarse_zones.py:43; cross_everyday.py:41; fit_board.py:225; intercity.py:121; light_pass.py:211; market_zones.py:991;
routes.py:1096; start_difficulty.py:160; zones.py:61 (all default features); realauto.py:844, realnet.py:1476 (with track).

## Overlap with the trees in flight
- **t6452** (route, draw, crossings, ends, lateral, tracks, decode): no shared code file. Its wiki page is tracks.md, not touched here.
- **t6460**: world/history.rs only, for six feature lines. wiki/train-length-and-cars.md too: it edits the "Cars cost money once" paragraph, this edits two others.
- **t6454c**: world/load.rs, for its feature lines. It may touch world.rs too, in other places.
- **t6324**: world/load.rs and net/cycle.rs, for their feature lines. Its load_timing_tests.rs reads `crate::progress`, which stays there for track.
- So the worker leaves the feature lines in history.rs, load.rs and cycle.rs. They are harmless (always true). At the landing's rebase, delete those whose tree has landed; the last of the three trees to land deletes the rest.
- A tree that adds a constant to params, boarding, span, upgrades or streets merges cleanly: those files only lose lines. t5900, an older tree, edits demand/everyday.rs and its tests away from the import lines.

## Deletes
- The second copies: `SEATS_PER_CAR`, `RATED_PER_CAR`, `CRUSH_PER_CAR` as figures in demand/api.rs; the second path list in agent_cargo.py.
- `pack_track_for_demand` and `PackedTrack` from demand/network.rs (now test code beside their test).
- The `track-api` lines inside sim/src/track, and bench.rs's arm for a build without it.

## What the player will see
Nothing. No text, no changelog item.

## Not asked for
Nothing.

## Edit time and derived state
- Edit time: untouched. Constants and small functions change file, not value.
- Derived state: none new. `data/work/market_rows.inputs.json` stays the one record. The first job after landing recounts every place once, because the build arguments are in the key.

## Files
- sim/src/shared/mod.rs#*, sim/src/shared/frame.rs#* (moved from sim/src/track/frame.rs#*), sim/src/lib.rs#*, sim/build.rs#main, sim/Cargo.toml
- sim/src/track/mod.rs#frame#wasm, sim/src/track/params.rs#PERIOD_HOURS#PERIOD_ROW#PEAK_HOUR_FACTOR#BUS_CRUSH#BOAT_CRUSH#EARTH_R
- sim/src/track/boarding.rs#PERIODS#SEATS_PER_CAR#RATED_PER_CAR#CRUSH_PER_CAR#WAIT_FOR_ROOM_S#Shape#SHAPE#shape_g#shape_cum#shape_strength
- sim/src/track/span.rs#SPAN_PASS#SPAN_NO_BOARD#SPAN_NO_ALIGHT#stop_span#span_clamped, sim/src/track/span/gaps.rs#SAME_RIDE_S
- sim/src/track/upgrades.rs#TERMINAL#PARK_RIDE#WAITING_ROOM#PASSING#IN_BUILDING#BRT_STATION#PARK_RIDE_MIN#WAITING_ROOM_WAIT#BUILDING_CHANGE#PASSAGE_MPS
- sim/src/track/streets.rs#CAR_TOWN_KMH#CAR_CITY_KMH#CAR_DENS50#CAR_FAR_KMH#CAR_OPEN_KMH, sim/src/track/wasm/exact_tests.rs#pack_track_for_demand#PackedTrack
- Feature lines: sim/src/track/bench.rs, lv_tests.rs, net/paths.rs#stop_places, net/validate.rs#validate_only, pair_walk.rs#placement, perdir.rs#WAY_WALK_M, runs.rs, world/impact.rs,
  world/join.rs#unjoin_near#unjoin_near_after, world/remap.rs#Cut#Uncut, world.rs#TrackWorld
- sim/src/demand: the files under Readers (imports), api.rs#SEATS_PER_CAR#RATED_PER_CAR#CRUSH_PER_CAR, network.rs#pack_track_for_demand#PackedTrack, api/tests.rs#a_boat_is_two_cars_and_no_bus; sim/src/bin/joint_gravity.rs
- pipeline/simbin.py, realauto.py, realnet.py, calib.py (its build line), frame_fixture.py (comment), test_simbin_cache.py; tools/agent_cargo.py, tools/test_agent_cargo.py, tools/code_health.py; checks/load-invariants.mjs, checks/walk.mjs
- docs/code-map.md, docs/code-tour.md, docs/demand-timing.md, docs/demand-kernel.md, docs/adding-a-city-by-hand.md (what redoes every row)
- wiki: ferries, full-trains, rush-hours, scheduling, station-buildings, station-upgrades, train-length-and-cars, waiting-and-changing, walking-to-stations, and their `wiki/read/` copies
- comments only: app/src/game/periods.ts, frame.ts, upgrades.ts, moneyTiming.ts, app/src/workers/demandClientSolve.ts (a console message), checks/lib.mjs

## Done
In the tree:
1. `agent_cargo.py check`: all three builds. The third is the proof that no pipeline program needs track.
2. `agent_cargo.py test --full --demand`: every test on master still runs and passes (frame's are now `shared::frame::tests`).
3. `venv/Scripts/python.exe -m unittest` on pipeline/test_simbin_cache.py and tools/test_agent_cargo.py. They must show:
   - the fixture crate with its track module on by default: an edit to that module leaves `build`'s key as it was (it moves today), and an edit to its shared module moves it;
   - `build` with track names a different folder from `build` without;
   - a path under `sim/src/shared/` runs demand's tests, rebuilds its WASM and asks for the full suites.
4. `wiki_build.py --check`, `npm run check --prefix trainworld/app`, and `gates.mjs --change refactor`.

By the orchestrator before landing, on the tree (release builds, a few cores claimed):
5. **The key on the real crate:** `simbin.build` of `market_pack`, then again with a comment added to sim/src/track/timing.rs, then again with one added to sim/src/shared/mod.rs.
   The first two keys must be equal and not None, the third different. Undo both comments.
6. **The rows:** master's `market_pack` and the tree's, both with `--root` the main tree and `--out` a scratch file, no pack changed meanwhile. The two files must be the same bytes. About 6-7 min each.
   A moved key after the timing.rs comment (check 5), or any different row, stops the landing.
7. One `realsave` build through realauto's path, to show it compiles with track in its own folder.

After landing: the first job says "every row, since the build inputs changed"; the next one after a track-only landing must count only its own places.

## Estimate
About 60-70 min for the worker, plus about 25 min of the orchestrator's checks. T-6041, a move-only refactor of demand over 18 files, took 81 min on Opus; this has one file move and
the compiler finds every missed import. Builder: Gemini Neon. It can start now; the four trees don't block it.
Saves the recount, 335-380 s, in every job that follows a track-only change. In the last 23 batches the key would not have moved once, against 19 times today.
The demand library should also compile faster without track (4m08 in Gran Canaria's job); read the gain from the first job's log, none is claimed.

## If something looks off
`python -I pipeline/world_run.py step market_zones --rows --full` counts every row. Deleting `data/work/market_rows.inputs.json` makes the next job do it. For good: revert the landing.

VERDICT: simplest
