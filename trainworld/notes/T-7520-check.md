1.
VERDICT: simplest
rule: none (internal download and bundling packaging only; figures and gameplay are unchanged); exceptions: none.
- Change 1 (`market-zones.bin` + index in `market-drives.bin`, fetched by Range per open market pack) avoids the circular rebuild loop that storing detours inside `.market.json` would cause ([market_zones.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/market_zones.py#L709-L731)) and avoids adding ~4,900 files across the pipeline/build/deploy lists. Old-layout decoding in [drives.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/drives.rs#L122-L141) is temporary only until the data release ships, then deleted (file/name that follow-up task at launch per Anita 12-20).
- Changes 2 (shared registry chunk) and 3 (store each `near` pair once) are store-once simplifications.

2. edit time ok
- All three changes run only at build time, pipeline time, initial load, or market-pack open/close ([demandClientPacks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPacks.ts#L1074-L1120), [demandClientMemory.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientMemory.ts#L288-L305), [drives.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/drives.rs#L75-L171)); none touch track edits, previews, or trials.

3. derived state: none
- `market-zones.bin` and the index in `market-drives.bin` are written together by one owner (`write_table` in [market_drives.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/market_drives.py#L828-L899)) and checked by length and hash. Per-place detours in `Drives` follow market-pack open/close lifecycle just like `MarketPacks.zones`, and existing cache keys ([demandClientPacks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPacks.ts#L1085-L1088), [vite.config.ts](file:///C:/Users/anita/projects/maps/trainworld/app/vite.config.ts#L300-L351)) are updated in place.

4. visible: as asked
- No UI, control, player text, or figure changes; strictly cuts download bytes as asked in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L102-L105).

5. limits: ok
- The 0.5 MB drop threshold ([T-7520-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7520-plan.md#L44)) is download bytes, not speed or memory; `perf_bench` is judged on bytes and memory only ([T-7520-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7520-plan.md#L106)), matching [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L189). No penalties, test limits, refusals, or track rules are changed.

6. gaps: several missed readers, an incremental-hash bug in Change 3, and caller/test updates needed:
- **Change 3 breaks incremental `plan_rows` hashing**: [market_zones.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/market_zones.py#L1020) loads `have = market_rows.load(ROOT)` and [market_zones.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/market_zones.py#L731) checks `_row_sha(have[i]) != was[i]["row"]`, while [market_zones.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/market_zones.py#L1042) records `_row_sha` of what `market_rows.save()` returns. If `save()` strips one copy of `near` and `load()` mirrors it back, the hashes will mismatch for every zone with a `near` pair on every run. Fix: keep `save()`/`load()` hash-consistent (or mirror `near` only in `longtrip_fit.py` and keep `market_rows.save`/`plan_rows` on the same representation).
- **Change 3 missed reader ([trip_bands.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/trip_bands.rs#L299-L309))**: reads `market-rows.json` directly and only inspects `row["near"]` on the requested `id` to build `need`; dropping one side of each pair will silently omit neighbors unless `trip_bands.rs` scans both sides.
- **Change 2 missed reader ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L19))**: imports `../game/registry.json` directly rather than through [cities.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/cities.ts#L8); route it through the shared registry module too so it isn't duplicated.
- **Change 1 missed callers and tests**:
  - [vite.config.ts](file:///C:/Users/anita/projects/maps/trainworld/app/vite.config.ts#L42) (`TW_MARKET_DRIVES`, used by [snapbuild-frozen.cmd](file:///C:/Users/anita/projects/maps/trainworld/checks/snapbuild-frozen.cmd#L6)) and [vite.config.ts](file:///C:/Users/anita/projects/maps/trainworld/app/vite.config.ts#L80-L90) serve `market-drives.bin` without Range support; `market-zones.bin` must resolve beside `MARKET_DRIVES` (or `PACKS`), serve 206 ranges in dev, and copy in `writeBundle` ([vite.config.ts](file:///C:/Users/anita/projects/maps/trainworld/app/vite.config.ts#L192)).
  - [freeze.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/freeze.py#L101-L102) must copy `market-zones.bin` into frozen `packs/` (not only check it in `publishable`); [deploy.py](file:///C:/Users/anita/projects/maps/trainworld/tools/deploy.py#L234) should check `market-zones.bin` in `live`, and [packzip.py](file:///C:/Users/anita/projects/maps/trainworld/tools/packzip.py#L173-L185) must pass through and verify `market-zones.bin` into `packed` because [deploy.py](file:///C:/Users/anita/projects/maps/trainworld/tools/deploy.py#L844-L848) excludes top-level `/*.bin` from raw upload.
  - [build_inputs.py](file:///C:/Users/anita/projects/maps/trainworld/checks/build_inputs.py#L53-L59) checks `market-drives.bin` and should also check `market-zones.bin` when present.
  - Existing tests ([test_freeze_carry.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_freeze_carry.py#L82), [test_freeze_moved.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_freeze_moved.py#L37), [test_pack_integrity.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/test_pack_integrity.py#L44)) construct synthetic `market-drives.bin` without `market-zones.bin` and will break unless updated or unless `pack_integrity.py` requires `market-zones.bin` only when the drives table carries the new index.
- **Commands / allowlist / deletion follow-up**:
  - Name the follow-up task to delete old-layout decoding in `drives.rs` once the data release ships.
  - Per [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L85), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L351), workers run Change 2's built-game check via `perf_bench.mjs build . --label <tree>` under `bench_hold.ps1` (not raw `npm run build`), while `corridor_file.mjs` and `deploy.py --verify` are orchestrator-run.

## Goals

goal P2 still untrue: T-7520 cuts ~11 MB of first-load downloads and ~14 MB of worker memory, but [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L37) ("Opening a save and calculating trips are each within 20% of 0.4.7, on players' big saves as well as the test saves") is still held by T-6260, T-6596, T-7519, T-6804, T-6805, and T-6807 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L81-L144)).

goals: none further away

CHECK: PASS WITH FIXES
