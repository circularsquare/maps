**Live 0.5.2.1 & remaining readers/writers:**
- **0.5.2.1 live data is new-layout only:** 0.5.2.1 (`56ff0943c`) is built on freeze `20261225-120044` and reads R2 `v0.5.2` ([handoff.md](file:///C:/Users/anita/projects/maps/trainworld/notes/handoff.md#L7), [plan-0.5.2.1.md](file:///C:/Users/anita/projects/maps/trainworld/notes/plan-0.5.2.1.md#L121)), which ships both `market-drives.bin` (4.37 MB) and `market-zones.bin` (7.87 MB) ([T-7519.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7519.md#L35)). `data/packs` and all 7 freezes from `20261223-092806` onward have both files; only `data/frozen/20261223-051216` still has the 18.2 MB single-file table.
- **Nothing else writes or reads the old layout:** [market_drives.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/market_drives.py#L882-L893) writes only the new layout. The only readers of the old layout are the four in the plan (`drives.rs`, `marketRule.ts`, `pack_integrity.py`, `deploy.py`), and the only other old-layout bytes are synthetic test fixtures (`drives.rs`, `t4199.rs`, `test_pack_integrity.py`, `test_freeze_carry.py`, and `test_freeze_moved.py` via `make_drives`).

---

1.
VERDICT: simplest
Deleting the pre-T-7520 layout leaves one table format across Rust, TS, and Python.
rule: A drives table always ends in the index of `market-zones.bin` and anything else is refused as damaged (no table at all still uses the rule's drives); exceptions: none.

2. edit time ok — touches only drives-table decoding at load/pack-open and offline/deploy checks; no edit-path work.

3. derived state: none — removes `Option` on `Table::listed` ([drives.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/drives.rs#L59)) and `null` on `detours` ([marketRule.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/marketRule.ts#L216)).

4. visible: as asked — no player-visible changes, strings, or changelog items.

5. limits: ok — no fixed speed/memory stop rules, no track rules touched, and the expected-result change for unindexed tables is explicitly stated.

6. gaps:
- **Worker allowlist refuses two Checks commands:** [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L90) (`REFUSED_DIRS = ("ops", "aws")`, [L552-L556](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L552-L556), [L642](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L642)) refuses running anything under `tools/ops/` for both Gemini and Claude workers (`python -m unittest trainworld/tools/ops/test_pack_integrity.py` is explicitly tested as refused in [test_worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_worker_allowlist.py#L448)). **Fix:** mark `test_pack_integrity.py` and `pack_integrity.py` on `data/packs` as orchestrator/landing checks (the worker can run `checks/build_inputs.py` if it wants to exercise `drives_pair` on `data/packs`).
- **Missed test caller of `make_drives`:** [test_freeze_moved.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_freeze_moved.py#L11) imports `make_drives` and writes `market-drives.bin` at [L38](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_freeze_moved.py#L38) without writing `market-zones.bin` again. **Fix:** keep `make_drives(ids)` indexing empty `b""` (matching what `Root.registry` writes to `market-zones.bin`) and add `test_freeze_moved.py` to the worker's Checks.
- **Exact tail length in `detoursIn`:** [marketRule.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/marketRule.ts#L119-L133) should check `bytes.byteLength !== p + 4 + 8 * h.ids.length + 36 || h.v.getUint32(p, true) !== 0` and throw (matching [drives.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/drives.rs#L186-L189) and [pack_integrity.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/pack_integrity.py#L113-L116)), not only a non-zero first u32.

## Goals

- No goal tag on `T-7521` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L60)).
- goals: none further away.

CHECK: PASS WITH FIXES
