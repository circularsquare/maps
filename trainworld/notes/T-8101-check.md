# T-8101 (`trainworld/notes/T-8101-plan.md`)

VERDICT: simplest
- Hand-stated rates in [realauto.json](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realauto.json) wired through `realauto.py#cut`'s existing `lines` overrides ([realauto.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8094/trainworld/pipeline/realauto.py#L438-L441)) and `realnet.py#load_osm` ([realnet.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realnet.py#L574-L588)) avoids a fragile general rule that would break Berlin M4/S2/S3 and Madrid C-5.
- rule: offline real-network builder only (no player-facing rule); exceptions: none.

2. edit time ok
- Python pipeline only; no game, app, or WASM changes.

3. derived state: none
- Offline build only; no runtime cache or derived state.

4. visible: as asked
- Nothing ships in this landing and no UI or game behaviour changes.

5. limits: ok
- No fixed speed/memory stop rules; no track rules, penalties, or refusals changed.

6. gaps: two small code-level fixes needed in steps 2–4:
- **`interval:conditional` still read unless tags are bypassed:** [realnet.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realnet.py#L416-L453) (`osm_interval_tph`) reads `tags.get("interval:conditional")` at lines 443–452 even when `base` is `None`. To satisfy the rule ("its tags are not read"), `load_osm` must pass `{}` to `osm_interval_tph` (or skip tag parsing) when `src.get("split_tph") and ov.get("tph")`. Also check `base is not None and base > 0` (currently `if base:` at line 432 treats negative numbers as truthy).
- **`override(r)` matches only the child relation's `ref`, not `route_master`'s:** [realnet.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realnet.py#L490-L500) matches `label(r)` (`name | name:en | ref | r<id>`). If any child relation of `FKN` or `BEG` omits `ref` (having it only on `route_master`), it won't match `\| <ref> \|` and will keep running its own tag; match `route_master`'s `ref` too (or verify all child relations carry `ref`) and use `re.escape(ref)`. (Minor: `override` takes the first match, so putting `"tph"` rows before `heavy` would shadow `train_m`/`kmh` if a city ever combined both; Melbourne has `heavy_light_rail: 0`.)
- **Minor bookkeeping:** [T-8101-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8101-plan.md#L48) says `TASKS.md`'s goal needs new words, which are already updated in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L536).
- **Readers, allowlist & test docs:** `realauto.json` is only read by `realauto.py#listed` (`["cities"]`), so a top-level `"tph"` key breaks nothing. Worker commands (unit tests, `ruff`, `gates.mjs`) are allowed; `extract`/`net` stays with the orchestrator. [test_realauto_places.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8094/trainworld/pipeline/test_realauto_places.py#L1) already cites `docs/architecture.md "Real networks"`.

Goals: no `GOALS.md` id in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L534-L537) head tag; goals: none further away.

CHECK: PASS WITH FIXES
