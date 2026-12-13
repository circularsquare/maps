## T-6385 (`trainworld/notes/T-6385-plan.md`)

VERDICT: simplest
Storing `uploaded` once in each freeze's `manifest.json` (at the moment `deploy.py` uploads a prefix from a frozen dist) and deriving the published freeze on demand from `../website` `HEAD` (`tw-data`) avoids a manual "published" flag that can go stale. Per-zone figures are read on demand from immutable freeze files rather than duplicating pack headers or market rows.

cost ok
Running `moved()` inside `freeze._freeze` ([freeze.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/freeze.py#L384-L442)) adds ~2–8 s warm per freeze (the plan's claim "so it needs no lock" is slightly imprecise because `_freeze` is already called under both `packs` and `registry` locks at [freeze.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/freeze.py#L374-L381), and a cold-cache full-world rebuild reading thousands of headers may exceed 8 s, still minor). `rotated()` and `list` add one `git show` pair on `../website` (~50 ms).

derived state: none
`moved.md` and manifest `moved` are point-in-time reports stamped with the freeze they compared against and never read back to decide anything; `uploaded` in `manifest.json` is primary state.

published: gap in gone-channel detection and `new_zones_map.py` channel default
- `freeze.published()` reads `HEAD:trainsworld/index.html` and `HEAD:trainsworld/beta/index.html` and picks "the newest of those freezes that still exists (by stamp)", saying when a newer published freeze is gone ([T-6385-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6385-plan.md#L41-L47)). A gone freeze (rotated out, or published from live `data/packs` with no `frozen.json`) has no stamp on disk; unless `published()` compares prefix dates (or warns whenever *any* channel's served prefix has no matching freeze), an older channel's freeze can be picked quietly.
- Folding `new_zones_map.py`'s `--before` default onto the *newest* published freeze ([T-6385-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6385-plan.md#L110-L112)) changes its baseline from `live` ([new_zones_map.py](file:///C:/Users/anita/projects/maps/trainworld/tools/release/new_zones_map.py#L55-L57)) to `beta` whenever beta is ahead of live, so a live release post after a beta would silently diff against beta instead of live unless it defaults to `live` (or adds `--channel`).

gaps:
- **Done command breaks on import order**: Landing 1's `python -m unittest pipeline.test_freeze_keep pipeline.test_freeze_carry` ([T-6385-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6385-plan.md#L136)) will fail with `ModuleNotFoundError: No module named 'freeze'` because [test_freeze_keep.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_freeze_keep.py#L6-L7) does bare `import freeze` without inserting `Path(__file__).parent` on `sys.path` (unlike [test_freeze_carry.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_freeze_carry.py#L17)). Fix `test_freeze_keep.py` (and ensure new `test_freeze_moved.py` does the same).
- **Bootstrap order in Landing 1 done**: [T-6385-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6385-plan.md#L137) runs `freeze.py list` before the bootstrap `freeze.py uploaded`; `list` won't show beta's freeze until after the bootstrap runs.
- **Same-manifest-entry skip on merges**: [T-6385-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6385-plan.md#L66-L67) skips reading a pack header when its manifest `[size, mtime_ns]` matches between freezes. That optimization is only safe for 1-to-1 same-id matches (`group == [z]`): if `old_b` merges into `old_c` (which stays `old_c` in new) and `old_c`'s header didn't change, skipping the header read would fail to sum `old_c + old_b`. Also look up both `packs/<id>.json` and `carried/<id>.json` ([freeze.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/freeze.py#L412), [freeze.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/freeze.py#L460)) and treat `files: false` carried zones as missing (`-`).
- **Readers of moved/deleted items**: verified by grep—no external callers import `new_zones_map.py`, `deploy.WEBSITE`/`deploy.SITE_DIR`, or read the website's `frozen.json` (only [deploy.py](file:///C:/Users/anita/projects/maps/trainworld/tools/deploy.py#L169) reads `dist/frozen.json`). Note for completeness that [r2_purge.py](file:///C:/Users/anita/projects/maps/trainworld/tools/r2_purge.py#L24-L34) and [export.py](file:///C:/Users/anita/projects/maps/trainworld/tools/opensource/export.py#L93-L95) also parse `tw-data` from `../website` (different needs: working tree + live URLs, so leaving them alone is fine).
- **Callers/tests**: [board/watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L381-L387) (`rotated_away`) is unaffected by keeping published freezes; `Root` patching `freeze.WEBSITE` keeps [test_freeze_keep.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_freeze_keep.py#L29-L31) isolated.

CHECK: PASS WITH FIXES

---

## T-6386 (`trainworld/notes/T-6386-plan.md`)

VERDICT: simplest
Reusing `freeze.py build` (with `--check` + `TW_LINK_PACKS=1` + `"check": true` in `frozen.json`) and `tools/perf_bench.mjs run` (with `key=path` saves and `rec.riders` from `STATE.trips`) avoids duplicating the game's zone/market-loading rules in a native runner, leaving only one small orchestration script (`tools/release/riders_check.py`).

cost ok
Never runs on every freeze or world run—only on demand or in publish prep when `freeze.py moved` flags a country with a real start. Running `perf_bench.mjs` also runs its fixed station-removal edit ([perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs#L511-L524)), adding ~5–10 s per save, negligible against 2–4 min loads.

derived state: none
Writes only `artifacts/trainworld/review/riders-<stamp>.md` and `perf_bench`'s run records (`--no-ledger`, so `notes/perf-ledger.jsonl` is untouched); both check dists are removed on completion.

published: inherits T-6385's `freeze.published()` gap
Relies on `freeze.published()` from T-6385 landing 1 (with `--against` override) and refuses when `new == against` or none exists; once T-6385's gone-newer-channel check is fixed, this is safe (and the report header prints the channel, prefix, and stamp used).

gaps:
- **`perf_bench.mjs#main` must normalize `names` for `key=path` saves**: Landing 1 lists `perf_bench.mjs#fetchSaves#runOnce` ([T-6386-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6386-plan.md#L86)), but [perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs#L704-L705) passes raw `names` to `measure()`, which uses `n` as the key in `SAVES[n]` and in the run filename `...-<n>-1.json` ([perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs#L683-L685)). `fetchSaves` must return the parsed keys and `main()` must replace `names` with them, or Windows file writes will fail on `key=C:/...`.
- **`perf_bench.mjs` import of `STATE.trips`**: [perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs#L31-L39) does not currently import `checks/lib/reads.mjs`; add `import { STATE } from '../checks/lib/reads.mjs'` and evaluate `STATE.trips` right after `rec.counts` ([perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs#L498)).
- **Carried/retired real-start zones**: `changed_zones(old, new)` catches added, retired, and carried zones, and all 41 `data/packs/real/*.save` files match zone ids; `pick_saves` should read each start's country from `old`'s registry (since a start's own zone could be carried and absent from `new`'s built packs).
- **Done commands**: Landing 1's (`pipeline.test_freeze_carry`, `node --check`, `gates`) is clean. Landing 2's done run ([T-6386-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6386-plan.md#L104), Tallinn save verified present) needs `newest != published`—if the newest freeze is the published one when Landing 2 runs, pass `--against <older stamp>` explicitly.
- **Readers of moved/deleted items**: none moved or deleted.

CHECK: PASS WITH FIXES
