# T-7385 plan: `demand_mem --save` packs bus lines via `TrackApi`

**Call made mid-build, 12-21 16:59 (orchestrator, to t7385):** Review findings in C:\Users\anita\projects\maps\artifacts\trainworld\review\t7385-T-7385-code-written-20261221165549378291-opus.md. Check each against the code, fix the real ones and name the others.

**Call made mid-build, 12-21 17:03 (orchestrator, answering t7385's question 1):** Option A, as a one-off proof: this test is new and yours, the packing is right and the snapshot is older than T-4256's rule, so checking catches against it only at street stops not next to a station is fair. Print how many catch points were compared and how many were left out. Once it has passed, delete bus30_save_net_matches_snapshot (an ignored test that needs files outside the repo and an exception for an old snapshot isn't worth keeping), keep the unit test pack_save_net_includes_buses, and put the counts in notes/T-7385.md and your report. Then the review's finding: name the .net file extracted from bus30.save, with its save level, in the landing.md command. Question: "bus30_save_net_matches_snapshot failed on bus 0 catch pt 29 (stop 14, adjacent to rail station stop 15): packed=[-74.01564, 40.70207] vs snap=[-74.01372, 40.70207]. Root cause: snap-after.json was captured 2026-11-21 (T-3924), 3 days before commit b6b8bcfddf (T-4256, 2026-11-24) changed bus.rs:997 so Auto bus street stops bound cover halfway to an adjacent rail-linked station instead of reaching past it. Options: (A) keep exact snap-after.json checks for bus count (30), line_n, catch_n, and all stop lon/lat, and check catch_ll against snap-after.json only on street stops not adjacent to a stat"

Written against current master. Single landing, one worker run (~40–50 min). No goal in `trainworld/GOALS.md` is touched or made less true (`goals: none further away`). No track rules in `docs/track-rules.md` are added or removed (0 added, 0 removed). Matches Anita's ask.

## Simplest model and invariant
- **Model:** Keep `TrackApi` alive in `demand_mem::save_net` (instead of consuming it via `into_world()`) and pack every running rail, tram, and bus line through one native helper (`demand::network::pack_save_net(&TrackApi)`) that calls the **exact same `TrackApi` methods the game's `clockDemand.ts` (`buildSnapshot`, `busSnapshot`) and `frontier.rs` call**:
  - **Car size:** `demand::network::BUS_SIZE_CARS[api.bus_size(l) as usize]` (`7/24` Standard, `0.5` Articulated — the one Rust table matching `app/src/game/buses.ts` `BUSES` and `clockDemand.ts` `vehicleCarCapacity`).
  - **Street stop positions:** `api.bus_stops(l)` (`sim/src/track/wasm/bus.rs`, 8-f64 rows `[id, x, y, s, kind, station, c0, c1]`). Stops with `station < 0` are street stops at `(c[1], c[2])`; stops with `station >= 0` use the station node's `(node_x[s], node_y[s])` (never `c[1], c[2]`, which is the route's nearest point, `sim/src/track/bus.rs:281-282`), matching `clockDemand.ts:786-793`.
  - **Catches:** `api.bus_catches(l)` (`sim/src/track/wasm/bus.rs`), unpacked into `catch_n` (parallel to `stops`, `0` on rail/tram and station bus stops, point count on street stops) and `catch_ll` (`frame.to_lonlat(x, y)`), both cleared when no bus catches exist — matching `clockDemand.ts:794-800` and `demandPack.ts:199-211`.
- **Invariant:** For any loaded save, `pack_save_net(&api)` emits the same bus lines, stop counts, stop `(lon, lat)` positions, `catch_n`, `catch_ll`, and `BUS_SIZE_CARS` car sizes as the game's `buildSnapshot` + `packService`.
- **Why nothing simpler works:** `save_net` currently drops `TrackApi` via `into_world()` and skips `ls.is_bus()`; removing the skip alone would panic indexing `node_x[s]` on street stop ids (`bus::STOP_ID_BASE`), assign `cars = 1` instead of `7/24` / `0.5`, and drop `catch_n`/`catch_ll`. Extracting `pack_save_net` into `sim/src/demand/network.rs` (feature-gated `all(feature = "track-api", feature = "demand", not(target_arch = "wasm32"))`) lets lib tests call it directly (`agent_cargo.py` forbids `#[test]` under `sim/src/bin/`) while keeping `demand`-only and WASM builds unaffected.

## Places that change
- **`sim/src/track/wasm.rs` (`TrackApi::world_mut`):** Move `world_mut(&mut self) -> &mut TrackWorld` from `#[cfg(test)] pub(crate)` into `#[cfg(any(test, not(target_arch = "wasm32")))]` as `pub fn world_mut`. (`TrackApi::world(&self)` is already `pub`.)
- **`sim/src/demand/network.rs` (`PackedSave`, `pack_save_net`, tests):**
  - Add `#[cfg(all(feature = "track-api", feature = "demand", not(target_arch = "wasm32")))]` struct `PackedSave` (`net: RealNet`, `ll: Vec<f64>`, `catch_n: Vec<u32>`, `catch_ll: Vec<f64>`, `at: Vec<(u32, usize, usize)>`) and `pub fn pack_save_net(api: &crate::track::wasm::TrackApi) -> PackedSave`.
  - Include running non-ferry lines (`!ls.running || ls.ferry || !w.net.line_ok(l) || ls.stops.len() < 2` skipped). For bus lines (`ls.is_bus()`), read street stop coordinates from `api.bus_stops(l)` (`c[5] < 0.0`), catches from `api.bus_catches(l)` converted via `frame.to_lonlat`, and car size from `BUS_SIZE_CARS[api.bus_size(l) as usize]`. Non-bus lines push `n` zeros to `catch_n`; if `catch_ll.is_empty()`, clear `catch_n`; else assert `catch_n.len() == stops.len()`.
  - Add unit test `pack_save_net_includes_buses`: builds a synthetic `TrackApi` with a rail line, a Standard bus line (size 0), and an Articulated bus line (size 1) passing a station and street stops; asserts `cars` are `[rail, BUS_CARS, 0.5]`, street stop positions come from `bus_stops`, station stop positions match `node_x/node_y`, `catch_n` is `0` on rail/station stops and `> 0` on street stops, and `catch_ll` matches `bus_catches`.
  - Add `#[ignore]` real-save comparison test `bus30_save_net_matches_snapshot`: loads `artifacts/trainworld/t3924/bus30.save` at its header level via `crate::track::wasm::mend::mend_tests::save_net`, runs `pack_save_net(&api)`, reads `artifacts/trainworld/t3924/snap-after.json`, identifies the 30 bus lines (`cars < TRAM_CARS`), and asserts for every bus line: equal stop counts (`line_n`), equal per-stop `catch_n`, matching stop `(lon, lat)` positions and `catch_ll` points within float rounding (`1e-5` deg), and `cars == BUS_CARS` (`7/24`, noting `snap-after.json` was captured 2026-11-21 before T-5950 changed `BUS_CARS` from `1/3` to `7/24`).
- **`sim/src/bin/demand_mem.rs` (`save_net`, `main`):**
  - Update `save_net` to keep `api` (using `api.world()` / `api.world_mut()` for `--no-gap`, `--auto-space`, move counts, `gaps::groups`, and `--meta`) and call `pack_save_net(&api)` instead of its own line-packing loop. Return `catch_n` and `catch_ll` alongside `RealNet`, `ll`, `gaps`, `meta`.
  - In `main`, forward `catch_n` and `catch_ll` from `from_save` into the existing `set_bus` / `set_bus_ll` calls (replacing `vec![], vec![]`), and update the doc comment at the top of `demand_mem.rs` and `save_net` to note buses are included (ferries still skipped).
- **Stop rule:** Stop and report if `bus30_save_net_matches_snapshot` finds any bus line count, stop count, `catch_n`, stop `(lon, lat)`, or `catch_ll` mismatch against `snap-after.json`, or if `T-007-real-nyc.save` (no buses) changes its rail trips or loads hash vs master in the same run.

## Readers, from a search
- **`TrackApi::world_mut` / `into_world`** (owner: `sim/src/track/wasm.rs`):
  - `sim/src/track/wasm.rs:724`, `:739`
  - `sim/src/track/capacity/tests.rs:1010`, `:1013`, `:1023`
  - `sim/src/track/spacing.rs:872`, `:919`, `:936`
  - `sim/src/track/tests.rs:111`, `:162`, `:2289`
  - `sim/src/track/wasm/mend.rs:319`
  - `sim/src/track/wasm/upgrades.rs:96`
  - `sim/src/bin/demand_mem.rs:370` (updated to use `world()` / `world_mut()`)
- **`TrackApi::bus_stops` / `bus_catches` / `bus_size`** (owner: `sim/src/track/wasm/bus.rs`):
  - `app/src/workers/clockDemand.ts:551`, `:644`, `:681`, `:689`, `:787`, `:794`
  - `sim/src/bin/frontier.rs:246`, `:254`, `:294`
  - tests: `sim/src/track/wasm/bus_tests.rs:34`, `:105`, `:107`, `:125`, `:519`; `ferry_tests.rs:153`; `keeps_tests.rs:41`, `:45`; `loop_tests.rs:15`, `:65`, `:69`; `scope_tests.rs:43`
- **`demand::network::BUS_SIZE_CARS`** (owner: `sim/src/demand/network.rs`):
  - `sim/src/demand/network.rs:14`
  - `sim/src/bin/frontier.rs:21`, `:294`
- **`demand_mem::save_net`** (owner: `sim/src/bin/demand_mem.rs`):
  - `sim/src/bin/demand_mem.rs:138`, `:361` (no other callers)

## Deletes
- Delete the `ls.is_bus()` skip and duplicated line-packing loop in `sim/src/bin/demand_mem.rs` (`save_net`), and the empty `(vec![], vec![])` catch placeholder in `main`. No old path or fallback is kept.

## What the player will see
Nothing. Only the native `demand_mem` comparison binary and Rust unit tests change; no browser code, WASM build, player text, or changelog item is touched.

## Not asked for
None.

## Edit time and derived state
- **Edit time:** ok (browser and WASM code untouched; `pack_save_net` is native-only).
- **Derived state:** none (packed directly from `TrackApi` on each call).

## Production files
- `sim/src/track/wasm.rs#TrackApi::world_mut`
- `sim/src/demand/network.rs#PackedSave#pack_save_net#pack_save_net_includes_buses#bus30_save_net_matches_snapshot` (all new)
- `sim/src/bin/demand_mem.rs#main#save_net`

## Done command, fixture, budget
- **Commands** (all allowed in `worker_allowlist.py` for Gemini workers; no WASM or `app/` check needed):
  1. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check` (verifies all 3 feature combos: track-only, track+demand, demand-only)
  2. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand` (runs `pack_save_net_includes_buses` and demand/track tests)
  3. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test bus30_save_net_matches_snapshot --demand --ignored --nocapture`
  4. Extract `bus30.save` (`venv/Scripts/python.exe trainworld/checks/save_net.py artifacts/trainworld/t3924/bus30.save <scratch>/bus30.net` and `--level`) and run `venv/Scripts/python.exe trainworld/tools/agent_cargo.py figures --zones nyc --market "" --save <scratch>/bus30.net --save-level <L> --rounds 2` to confirm `demand_mem --save` reports 139 lines (109 rail + 30 bus) and bus stretch points matching `snap-after.json` (on master: 109 lines, 0 bus stretch points).
  5. `node trainworld/checks/gates.mjs --change fix`
- **Fixture:** Existing `artifacts/trainworld/t3924/bus30.save` + `artifacts/trainworld/t3924/snap-after.json` for the real-save comparison; `TrackApi` bus-line test helper pattern from `sim/src/track/wasm/bus_tests.rs` for the synthetic unit test.
- **Budget:** "Trip figures, sim" (Rust tests + 1 native `figures` verification on `bus30.save`; no browser run, no benchmarks).

## Estimate
- **Similar work:** `T-5530` (`demand_mem::save_net` load-mend wiring, `landings.jsonl:56`, +18/-7 lines). T-7385 adds ~80–100 lines across 3 Rust files plus two tests: **about 40–50 min**.
- **Builder:** Gemini Neon (or Helium).

VERDICT: simplest
