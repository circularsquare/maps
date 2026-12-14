**Orchestrator calls 12-14 (world data orch 23), from the Neon check (notes/T-6461-check.md, pass with fixes; all its landing 1 gaps are to be fixed):**
(1) The gate's program goes by a new environment name, TW_TRIP_BANDS_EXE, everywhere; TW_EVERYDAY_EXE goes. A run started on the old code then
finds neither in the new pack_gate.py, which builds trip_bands itself, so landing beside a live run can't park its rows. (2) The gate passes the
packs folder it judges (`--packs-dir` and full paths), never the default. (3) A pack whose CSV has no everyday rows fails the gate by name, as a panic did.
(4) A None key recomputes, also when the stored key is None. Rust flags and profile overrides in the environment are part of the key.
(5) `simbin.build` raises on a compile error; build_everyday and everyday_exe keep their own handling. (6) Dropping everyday_purposes and always
requiring medical is agreed: the gate as a whole is as strict. test_pack_gate_sample's medical case changes with it, and joins the done command.
(7) Landing 2 is its own task, filed when landing 1 is in.

# T-6461 plan: rebuild jobs stop repeating the rates compile and the market rows

Written 12-14 against master 105b6e7fe. Two landings. L1 is `pipeline/` and `checks/pack_gate.py` only and can land
tonight: it keeps no old result, so it cannot keep a stale one. L2 changes `sim/` (main orchestrator) and is the one that
lets old market rows stand.

## Invariant
**A result is kept only when everything the compiler says it read to build the program is unchanged.** The compiler writes
that list itself at each build (its dep-info: files, and the environment values compiled in). Nobody maintains a list. To
make the list short, the code a small job doesn't need is left out of the build (L2); code left out cannot be used by
mistake, because the build then fails.

- L1 needs no "unchanged" test for the rates. The slow part was compiling the crate's whole test suite to run one test. An
  existing program, `trip_bands`, gives the same figures from the library the market step compiles anyway.
- Why nothing simpler works for the market rows. Each was measured on real batches:

| Idea | Result |
|---|---|
| Reuse rows when the built program's bytes match | Never matches. Three cached `market_pack.exe` from consecutive jobs all differ in machine code, also across 4a22 -> f14d, which changed track code only |
| Leave out only `track/wasm` (a flag that exists, no sim change) | Key unchanged since the batch before in 38 of 104 batches, against 35 today |
| One shared target folder, so dependencies are reused | Dependencies are 17-20 s of a 14 min build. Before T-6175 they were reused and the compile still took 10-16 min |
| A list of files demand needs | What the brief rules out |

## What was measured (scripts and output: artifacts/trainworld/scratch/t6461-plan/)
- Gran Canaria: rates test build 00:13:06 to 00:28:45 (15m40); `market_pack`'s library 4m08, its link 22 s, every row 380 s.
- `trip_bands --no-market --day weekday --csv` against the rates test on 32 packs (nyc, lon, tyo, lag, laz, gra and 26 spread
  over the list): errands, social, school, university and medical per resident are equal to every digit the test prints. 14.8 s
  against 12.3 s for all 32. `cmp_rates.py`, output `cmp1.txt`. That `trip_bands.exe` was the 12-13 build.
- 104 steps between batches since 12-07 (`batches.py`, HEAD's sim/ at each start). Unchanged since the batch before:

| What the key covers | All 104 | Last 23 |
|---|---|---|
| all of sim/ (rates test today) | 34 | 4 |
| `market_pack`'s files today | 35 | 4 |
| demand plus the five track files it uses (L2) | 84 | 20 |

## L1 (tonight): the rates come from trip_bands, and the rows' key covers all the compiler read
1. **`simbin.build`** (new, replaces the body of `exe`): builds one binary, optionally from a given sim folder and target with a
   log, and returns its path and its key. `exe` and `run` go through it.
2. **The key** (replaces `source_sha` and `_read_files`) covers:
   - every file in the binary's dep-info, plus Cargo.toml, Cargo.lock and .cargo/config.toml, which cargo reads for every build;
   - the `env-dep` lines of the binary's and the library's own dep files;
   - the cfgs and linked libraries the build script set (cargo's JSON output);
   - the compiler's version and the cargo arguments.
   - It is None, never equal to anything, when there is no dep-info or when a file it read was modified after the build began.
     Today a by-hand `market_zones` on the live sim/ can compile old code, hash a file saved meanwhile, and record old rows as new.
3. **`market_zones._main` and `plan_rows`** take path and key from the one call. A None key recomputes every row.
4. **`world_run.Run.build_everyday`** builds `trip_bands` from the frozen copy through `simbin.build`. Keep its name, the
   compile-error fault and TW_EVERYDAY_EXE, so its callers don't change.
5. **`light_pass.Run.everyday_exe`** the same, then copies the exe into the batch's log folder: that pass builds in the shared
   target and gates hours later.
6. **`pack_gate._everyday_rates`** runs `trip_bands` and reads the CSV:
   - rate = a purpose's trips over all bands / 2 (both legs) / residents (the sum of the pack's own `pop` array, not the CSV's
     `residents` column, which is the commute model's).
   - Attractions stay out, as in the test: point TW_GAME_JSON at the packs folder, which has no attractions.json. Say why there.
   - Without TW_EVERYDAY_EXE it builds through `simbin.build`, not `cargo test`.
   - A pack that doesn't open still panics with the same "panicked at" text. The batch then prints nothing, and
     `everyday_rates` already runs each pack alone.
7. **`everyday_purposes` goes; `every_purpose_trips` always asks for medical** as it does for social. The old count was 6
   exactly when the sixth purpose, medical, had sites, so the gate is as strict with one check fewer.

Tests (`test_simbin_cache.py`; a tiny crate in a temp folder, real cargo, no dependencies: a trip module, a shared module it
uses, a track module behind a feature, a build script that sets a value). They must show:
- an edit to the trip module moves the key; so does an edit to the shared module it reads;
- an edit to the module left out of the build doesn't, and does once the trip module uses it;
- a changed build-script value moves the key when the code reads it;
- a file modified during the build gives None, and `plan_rows` with None asks for every row;
- `Run.build_everyday` builds from the frozen copy and still faults on a compile error.
The freeze, prune and lease tests there stay.

Done, in this order:
1. `venv/Scripts/python.exe -m unittest` on test_simbin_cache, test_gate_chunks, test_freeze_app, test_run_no_park.
2. `cmp_rates.py`'s 32 packs with `trip_bands` and the rates test from the same cached frozen sim: the same figures at
   the digits the test prints. Any difference stops the landing.
3. The first queue job after it: its log shows the rates program built or fresh, and a gate with figures. No separate run.

Saves the 11-16 min test build (about 25 s of link instead), in 19 of the last 23 batches. The library build, 3-5 min, moves from the
market step to the job's start. Gran Canaria: about 15 of 53 min (28%). It saves nothing on market rows: the first job after
it recomputes every row once (the key's form changed), and later ones do as often as today.

## L2 (sim/, main orchestrator): the demand build contains no track model
1. New `sim/src/shared/`: `params`, `frame`, `lv`, `upgrades`, `streets` move there whole. New `riders` takes the few items demand
   uses from boarding and span: Shape, SHAPE, `shape_g`, `shape_cum`, `shape_strength`, WAIT_FOR_ROOM_S, boarding's PERIODS, the
   SPAN_ marks, `stop_span`, `span_clamped`, SAME_RIDE_S. `track/mod.rs`, boarding and span re-export them, so track code keeps
   its paths. The tests inside params that use the network sit behind `track-api`.
2. `lib.rs`: the whole `track` module behind `track-api`, as `demand` is behind `demand`. The demand WASM already builds without it.
3. `network.rs::pack_track_for_demand` and `PackedTrack` move into `track/wasm/exact_tests.rs`, their only user.
4. `corridor_file.rs`: the source hash is compiled in only for wasm32, a fixed word natively. Natively no file outlives its
   process. Without this every sim edit would still move the key, since build.rs hashes all of src/.
5. `Cargo.toml`: `realsave`, `demand_mem` and `frontier` require `track-api`.
6. Pipeline side, same landing: `simbin.build` passes `--no-default-features --features demand`. `realsave` asks for the default
   features and gets its own target folder, since both builds write the same library file name.

First step: time `market_pack`'s build before and after (two library compiles, about 10 min). My try without `track/wasm`
alone did not finish in 170 s on 2 cores of a busy machine, so the compile saving is not claimed here.

Done:
- `agent_cargo.py test --demand` and `agent_cargo.py check` (its third build is demand without track).
- **The one comparison on real data:** in two copies of the L2 tree, one with track-only commit 524101471 (timing.rs)
  reverted, build `market_pack`. The keys must be equal. Then both programs work out every row into scratch files, run side by side
  on today's packs with no pack changed meanwhile: the two files must be the same bytes. About 7 min of running. Different keys,
  or any different row, stop the landing.

Saves the 335-380 s of rows in about 16 of the last 23 batches, plus whatever the first step shows on the library build. Gran
Canaria's job would still have recomputed: a0f8d70d2 took four lines out of `params.rs`, a file demand reads, since the batch before.

## If something looks off
- Rows now: `python -I pipeline/world_run.py step market_zones --rows --full` works out every row.
- Rows in the next queue job: delete `data/work/market_rows.inputs.json`; a job with no record does every row.
- For good: revert the landing. No switch is added.

## Readers
**L1.** Owner of binaries and keys: `pipeline/simbin.py`. Owner of the rates: `checks/pack_gate.py`.
- `source_sha`, `_read_files`: simbin.py:376, 397, 404; market_zones.py:16 (doc), 996.
- `simbin.exe`, `simbin.run`: t2213_packs_load.py:40, build_city.py:980, coarse_zones.py:43, cross_everyday.py:41, fit_board.py:225,
  intercity.py:121, market_zones.py:991, realauto.py:844, realnet.py:1476, routes.py:1096, start_difficulty.py:160, zones.py:61.
- `build_everyday`: light_pass.py:209; world_run.py:350, 814, 877, 969-975, 1779; test_gate_chunks.py:151, 194, 308;
  test_simbin_cache.py:77-292; shared_lock.py:25 (doc).
- `sim_hash`: simbin.py:264 (the frozen copy's key, stays), 500, 546; test_simbin_cache.py:266, 267, 282.
- TW_EVERYDAY_EXE: pack_gate.py:8, 810, 855-865; light_pass.py:184; world_run.py:1407, 1882; sim everyday/tests.rs:1124 (doc).
- `everyday_purposes`: pack_gate.py:67, 676, 690; pack_gate_fleet.json:23; docs/world-run.md:301.

**L2.** `crate::track` in sim/src/demand, each to become `crate::shared` (or move, network.rs:506-589): api.rs:29, 37; api/islands_tests.rs:15;
api/service.rs:543; api/tests.rs:1546; api/tram_tests.rs:171; busmerge.rs:146; cross.rs:21; everyday.rs:15, 79; everyday/tests.rs:1362;
intercity.rs:27; intercity/tests.rs:671; kernel.rs:24; kernel/search.rs:247; kernel/stalls.rs:39, 201; kernel/tests.rs:817, 836;
network.rs:7, 11, 156, 197, 506, 507, 589; pack.rs:518; trip.rs:888. Also bin/joint_gravity.rs:59.

## Deletes
- L1: `simbin.build_everyday` with its `tw-everyday-<key>` copies and `sim-build-<key>` lock; `_read_files`, `source_sha` and its
  every-.rs fallback; the gate's `cargo test` command; the `everyday_purposes` check; the two build-once tests.
- L2: the test `every_pack_everyday`; the 25 `track-api` lines inside sim/src/track, always true once the module itself is gated.

## What the player will see
Nothing. No text, no changelog item. Not asked for: nothing.

## Edit time and derived state
- Edit time: untouched, game code doesn't change. L2 moves code without changing it.
- Derived state: `market_rows.inputs.json` stays the one record of what the rows were made from, written after the rows merge.

## Files
- L1: pipeline/simbin.py, pipeline/market_zones.py, pipeline/world_run.py, pipeline/light_pass.py, pipeline/shared_lock.py (doc line),
  checks/pack_gate.py, checks/pack_gate_fleet.json, pipeline/test_simbin_cache.py, docs/world-run.md, docs/adding-a-city-by-hand.md.
- L2: sim/Cargo.toml, `sim/src/lib.rs#*`, `sim/src/shared/*#*` (new), `sim/src/track/mod.rs#*`, `sim/src/track/boarding.rs#Shape#SHAPE#shape_g#shape_cum#shape_strength`,
  `sim/src/track/span.rs#stop_span#span_clamped`, `sim/src/track/span/gaps.rs#SAME_RIDE_S`, `sim/src/track/wasm/exact_tests.rs#pack_track_for_demand`,
  `sim/src/demand/network.rs#pack_track_for_demand`, `sim/src/demand/intercity/corridor_file.rs#SRC_HASH`,
  `sim/src/demand/everyday/tests.rs#every_pack_everyday`, the demand files above (paths only), pipeline/simbin.py,
  pipeline/realauto.py, pipeline/realnet.py, docs/code-map.md.

## Estimate
- L1: about 45 min, Sonnet. T-6175, the same files, took 23 min from launch to landing; this has more callers.
- L2: 70-80 min, Opus. T-6041, a move-only refactor of demand, took 81 min. Pick a moment when no track worker holds `params.rs`
  or `mod.rs`.

VERDICT: simplest
