Copied 12-14 from notes/T-6385-check.md (Neon checked both plans in one run, 12-13); its fixes are folded into the plan (6578b8d9b).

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
