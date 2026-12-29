VERDICT: simplest

1. Simplest model: opt-in `merged_ok=False` on [packio.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/packio.py#L61-L67) `replace_cell_arrays` used only by [tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L1715-L1790) `airports` when `_res9_copy(stem, header)` is `None`, res-8 support in [enrich_airports.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/enrich_airports.py#L468-L481) `cell_of`, in-place handling in [merge_cells.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/merge_cells.py#L584-L622) `through`, and dropping the res-9 filter in [light_pass.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/light_pass.py#L59-L95) only for `--airports-only`.
   rule: No player-facing rule; pipeline-only tooling (after the data pass, airports with counts in the table get airport trips on zones without a res-9 copy); exceptions: none.

2. edit time ok — pipeline-only change (`packio.py`, `tier0.py`, `enrich_airports.py`, `merge_cells.py`, `light_pass.py`, `work_from_home.py`); no app/sim edit path touched.

3. derived state: none — no new cache or derived table; reuses `_res9_copy` from [work_from_home.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/work_from_home.py#L86-L93) as a single shared helper.

4. visible: as asked — nothing player-visible from this landing; after the data pass, airport trips appear at Dublin, Islamabad, Phnom Penh and the other named airports.

5. limits: ok — [packio.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/packio.py#L65-L67) keeps its `T-1261` refusal by default for all other per-cell callers and only exempts `tier0.airports` on a merged pack with no res-9 copy in its own tree (with a neighbouring-case test that a merged pack without `merged_ok=True` is still refused, and that a merged pack with a res-9 copy is still refused). No fixed speed/memory numbers; no track rules touched.

6. gaps: one minor omission from the first check:
   - [light_pass.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/light_pass.py#L156-L158) has the same `"left res-9 in data/packs"` failure message as [merge_cells.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/merge_cells.py#L621) (and [docs/world-run.md](file:///C:/Users/anita/projects/maps/trainworld/docs/world-run.md#L603)); plan item 4 fixes `merge_cells.py` but item 5 omits `light_pass.py:157`. Fix that message too so it is accurate when an in-place merged zone fails.
   - Code checks on named areas:
     - `enrich_airports.cell_of` has 5 other callers ([enrich_airports.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/enrich_airports.py#L597), [tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L1583), [enrich_medical.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/enrich_medical.py#L258), [enrich_parks.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/enrich_parks.py#L191), [canada.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/canada.py#L775)), all passing `dict[int, int]` on res-9-only packs; keeping `cell_of` compatible with plain `dict[int, int]` (while handling multi-cell entries for split res-8 parents from `tier0.airports`) leaves all 5 callers unchanged.
     - `tier0.airports` ([tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L1740-L1787)) keeps `header["merged"]` intact and passes `stem` from `canada.pack_cells` (`<tree>/data/packs/<city>`), matching `_res9_copy`'s `pack.parent.match("data/packs")` check ([work_from_home.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/work_from_home.py#L89-L92)).
     - `merge_cells.through` ([merge_cells.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/merge_cells.py#L584-L622)) skipping `--undo` and re-merge only when `"merged" in header` and no res-9 copy exists preserves `stale()` refusal when a copy exists.
     - `light_pass.py`: `self.airports_only` ([light_pass.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/light_pass.py#L89)) must be read before `id_lists` (line 84) and `--with` (line 88); `market()` ([light_pass.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/light_pass.py#L164-L166)) already limits `market_zones` to `self.only` when `--ids` is passed, matching the Docs note.
     - Worker commands (`ruff check`, `node trainworld/checks/gates.mjs`, `unittest`, and a proof script in the worker's own scratch folder) are all allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L67) ([ruff_check_form](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L195), [scratch_run_dirs](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L288), [agy_checks](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L301)). Test comments cite [docs/world-run.md](file:///C:/Users/anita/projects/maps/trainworld/docs/world-run.md#L582) `"The light pass"`.

### First-check findings status ([T-8110-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8110-check.md))
- Opening `replace_cell_arrays` to all callers (items 1, 5, 6a): **settled** (`merged_ok=False` default; only `tier0.airports` opts in).
- `enrich_airports.cell_of` missing res-8 merged cells and split parents (item 6b): **settled** (plan item 3 + scratch proof on the 9 merged packs).
- Full `light_pass` running `--education`/`--everyday` on 2,577 zones without a res-9 copy (item 6c): **settled** (plan item 5 drops the filter only for `--airports-only`).
- `_res9_copy` signature mismatch / scratch-tree isolation (item 6d): **settled** (plan item 2 calls shared `_res9_copy(stem, header)` from `tier0.airports` and `work_from_home.py`).
- Inaccurate `gate` claim (item 6e): **settled** (removed).
- Minor items (item 6f): `docs/world-run.md` `"The light pass"` heading **settled**; `light_pass plan` log-folder bug **settled** (plan item 6); `"left res-9 in data/packs"` **half-settled** (`merge_cells.py:621` covered in item 4, `light_pass.py:157` still to add to item 5).

## Goals

- No goal id in `T-8110`'s head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L508)).
- goals: none further away — none of the goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) are made further away.

CHECK: PASS WITH FIXES
