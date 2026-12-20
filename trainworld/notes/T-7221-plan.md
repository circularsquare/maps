# T-7221 plan: Brazil's jobs counted once per municipio

**Call made mid-build, 12-20 06:14 (orchestrator, to t7221):** The one error is in your own new fixture (h3=None), so fix it yourself and carry on: give it a three-element h3 array, then rerun the named suite until it's green and report again. Asking first applies only before changing an existing test's expected result, loosening a check or changing a rule; your own new fixture isn't any of those. Leave the production rebuild, gate and solve to the orchestrator.

Written 12-20 against master 02184f592, from the rod diagnosis (scratch: `rod-diag/`). Paths are under `trainworld/`.
Nothing here was run except the read-only diagnosis. One landing, two parts. Part B could be its own task, but the
orchestrator steps below need it, because without it no Brazilian row can be rebuilt (see "Open question, answered").

## The fault
`plan_jobs` (pipeline/brazil.py) takes every municipio that has a census tract (by its representative point) inside
the row's outline, and adds that municipio's whole RAIS count. Population counts only the tracts inside.
- **rod:** one Cuiabá tract of 97 people brings all of Cuiabá's 360,494 formal jobs, 63% of rod's 568,992. The row
  ends at 0.792 jobs a resident and parks. Without Cuiabá it is 0.29 formal, topped up to Mato Grosso's PNAD rate, 0.518.
- **23 other rows** hold a sliver municipio. Their totals are hidden by the top-up to PNAD, but the sliver's jobs land on
  the edge cells: soc gets Itu's 69,030 on 382 residents, itb Jequié's 30,329 on 367, mau Manacapuru's 17,577 on 18,
  cbx Cáceres' 16,333 on 0. The others: alt arp bbx beo cbd cni cpd cpi imp jeq mnc pel poo saw sbn smi txx ubr umu.
- **Cause inside the code:** `_share` drops address cells outside the outline (`c < 0`) *before* it normalises. So a
  key with one address inside puts its whole job count there, and a CEP wholly outside falls through to the CEP
  prefix and municipio steps, which do the same.

## Simplest model and invariant
**Invariant: a RAIS job belongs to the CNEFE addresses of its key (CEP, CEP prefix or municipio), wherever they are.
A row keeps only the share at addresses inside its outline.** Outlines don't overlap, so across rows each municipio's
jobs are counted once. Jobs at addresses in no row (dead space) are counted nowhere, which is right.
- **Part A1, `_share`:** normalise over all of a key's cells, inside and outside, then drop the outside rows. A key
  "hits" when it has any address at all, so a CEP wholly outside the outline is used up at its own step and its jobs
  leave the row. The CEP, CEP-prefix and municipio steps are fixed with no other change.
- **Part A2, public and clients'-site jobs** (spread by weight over the municipio's cells): multiply each municipio's
  total by its inside share. That share is the same helper's sum over inside cells for key = municipio, weighted by
  CNEFE's all addresses. One helper and one concept.
- **Left as now:** "by weight" leftovers, for municipios with no CNEFE address at all. It was 0.0% in rod, and with
  no address there is nothing to measure.

**Why nothing simpler works:**
- *Keep only the municipios that are the row's plan units.* This is exact for whole municipios. But plan units are
  geoBoundaries ADM2 shapeIDs, with no IBGE code, so it needs a new spatial or name join. It also still overfills a
  row's own municipio that pokes out of the outline (Juscimeira: 11,480 of 11,678 residents in rod, 198 in cbx).
- *Scale by tract population inside over the municipio's population.* This needs whole-municipio populations, a
  second read of every state GeoPackage (SP is 182 MB), and it fixes A2 only. A1's normalisation would still be wrong.
- The address model uses data `plan_jobs` already loads (`cnefe_cells`, with `_cell_index` already giving -1 for
  outside). It is the same idea as Japan's `mesh_inside_share` (pipeline/japan.py).

## Part B: `--fresh "<why>"` on `world_run.py build|rebuild`
**Invariant: a row named with `--fresh` and not yet rebuilt for this task builds anew if it is shipped, parked,
built or gated.** It is backed up and set planned like any reset.
- **Needed because:** `row_inputs` (simbin.py) stamps a row's inputs with `code=""` on purpose, and
  `needs_build` returns False for gated rows (gate_record.py). A code fix re-gates a parked pack unchanged
  (test_parked_keeps_pack.py `test_code_fix_regates_parked_row_without_build`), and nothing rebuilds a gated row.
  The only other route, hold then unhold (setbuilt.py), is Anita's hold, and it refuses gated rows.
- **Retry-safe:** a retry of the same task skips rows already rebuilt for it (`rebuilt_already`).
- **`--why`:** `--fresh` fills `retry_unchanged` when `--why` is missing, so `skip_unchanged` doesn't drop a parked
  row and the reason is recorded.
- **Statuses:** a fresh reset applies to shipped, parked, built and gated rows. Planned rows build anyway, and held
  rows stay refused.
- **Not chosen:** putting hook code in `row_inputs`. It would rebuild every row of a country on any edit to its
  module, and still miss gated rows.

## Changes
- **pipeline/brazil.py**
  - `_share`: normalise over all cells and keep the outside rows marked. Its result also gives each key's inside
    share, the sum of its inside weights.
  - `plan_jobs`: the three steps drop outside rows after the merge, and "hit" means present in the share table at
    all. `pub` and `away` are multiplied by the municipio's inside share before `by_weight`. The printed line gains
    "N jobs of municipios mostly outside dropped" (the formal total before the outside drop, minus after).
  - Module docstring and the `plan_jobs` docstring: one clause, "a key's jobs follow its addresses; those outside
    the row are not the row's".
- **pipeline/rebuild.py**
  - `parse_kind` adds `--fresh` (a reason of at least WHY_MIN characters, as `--why`). When `--why` is missing,
    `retry_unchanged` takes `--fresh`'s reason, so `again=` (world_run.py:1039) records it.
  - `resets`: true for a fresh row not `rebuilt_already` whose status is shipped, parked, built or gated. Planned
    rows are left out: they build anyway, and a reset would back them up and stamp `rebuilt_from: planned`, against
    `test_a_row_planned_already_is_stamped_and_not_backed_up`.
  - `rebuild_rows`: under `--fresh`, gated is allowed on top of `REBUILD_FROM`, and the gated `continue` doesn't
    apply. Held and unknown statuses stay refused (docs/world-run.md: "Build and rebuild refuse held rows").
  - `skip_unchanged`: bypassed under `--fresh`, because `retry_unchanged` is filled.
- **tools/rebuildq.py** `run`'s launch pinning: add `--fresh` to the value-taking flags (`--root`, `--jobs`,
  `--why`) it skips when finding the names argument (rebuildq.py:269).
- **pipeline/world_run.py** `claim`: no edit. `reset` already sets planned and stamps `rebuilt_from`. Neon's check
  confirmed that a gated row reset to planned is unregistered at its region's start (`region_held`, "stale").
- **docs/demand-worldwide.md** "Jobs of the plan rows": one sentence, "a key's jobs are shared over its addresses
  inside and outside the row; only the inside share is the row's".
- **docs/world-run.md** "Backups and retries": one sentence on `--fresh`.
- **Tests**
  - pipeline/test_brazil_share.py (new, small): two outlines splitting one municipio's addresses 70/30, plus one CEP
    wholly outside both. The helper's inside shares sum to 1 across the two plus outside, and the wholly-outside CEP
    gives either row nothing.
  - pipeline/test_rebuild_rows.py `RebuildRows`: a gated row and an intact parked row named with `--fresh` reset to
    planned; a held row named with `--fresh` is still refused; a planned row is not reset (no backup); a retry of the
    same task does not reset them again; without `--fresh` both keep their status. Copy the
    fixture from `test_claimed_row_refused_and_gated_row_kept` and `test_a_retry_keeps_rows_already_rebuilt_for_the_task`.

## Readers, from a search
- `_share`: brazil.py:435 only. `_cell_index`: brazil.py:427 (attractions_osm.py:359 has its own `_cell_index`).
- `plan_jobs`: brazil.py:199 (`plan_hooks`, the tier 0 jobs hook), brazil.py:571 (`check`). Owner: brazil.py.
- `resets`: world_run.py:515 (`claim`), :614 (backup list); tests test_parked_keeps_pack.py:218, :225,
  test_rebuild_rows.py:62, :183.
- `parse_kind`: world_run.py:1670, osm_sweep.py:84, tools/rebuildq.py:254, test_freeze_app.py:66, test_rebuild_rows.py:58.
  Its value flags are listed again by hand at tools/rebuildq.py:269. That is a second copy of the list: name it in
  the report, and leave the fold to the code health review.
- `skip_unchanged`, `REBUILD_FROM`, `retry_unchanged`: rebuild.py:86-153, world_run.py:1039 (`again=`).

## Deletes
- In `_share`, the `c >= 0` filter before normalising goes (it moves after).
- No files, switches or probes. The diagnosis scripts stay in the scratch folder.

## Track rules and goals
No track rule rows added or removed. No goal less true: Demand and world data 1-5 are untouched. Nothing differs from
the task's Goal.

## What the player will see
Rondonópolis comes back in Brazil's next update, with about half as many jobs as its parked build. Itu, Jequié and
the other edge towns' jobs move from a hot spot at a zone's edge to where they are. Totals of the other 23 zones stay
the same. No new text. The changelog item is the orchestrator's call at the Brazil release, folded into T-6996's.

## Not asked for
None. Other countries' jobs builds are a separate look, not part of this plan.

## Edit time and derived state
Pipeline only. No game edit-time work, and no stored state to keep in sync.

## Production files
- pipeline/brazil.py#_share#plan_jobs
- pipeline/rebuild.py#parse_kind#resets#rebuild_rows#skip_unchanged
- tools/rebuildq.py#run (the value-flag tuple in launch pinning)
- pipeline/test_brazil_share.py#*
- pipeline/test_rebuild_rows.py#RebuildRows
- docs/demand-worldwide.md
- docs/world-run.md

## Done command and tests
Run from the tree root. It is read-only: `brazil.py check` is in worker_allowlist.py's `PIPELINE_READS`. It reads the
res-9 packs and `data/packs/<id>.boundary.geojson`, and writes nothing (every cache it uses is on disk):

    venv/Scripts/python.exe trainworld/pipeline/brazil.py check rod soc itb mau cbx alt sbn mnc arp bbx beo cbd cni cpd cpi imp jeq pel poo saw smi txx ubr umu

(Ids separated by spaces: `check` reads each argument as one id.)

**Read it as master against the fix in one run.** "jobs now" is the built pack (master's code), "RAIS" is the
tree's. Stop rules:
- rod's "a res." equals MT's PNAD rate, printed in the same run's state table (0.518). A higher figure means the
  sliver still counts.
- The other 23 rows show ratio 1.00. Their top-up to PNAD is unchanged, so any other ratio is a fault.
- Report each row's top cell before and after, and "moved". No threshold.

Then `venv/Scripts/python.exe -m unittest trainworld/pipeline/test_brazil_share.py trainworld/pipeline/test_rebuild_rows.py trainworld/pipeline/test_parked_keeps_pack.py`.

## Open question, answered
Does a brazil.py change make rod and the 23 rows rebuild rather than re-gate? **No.**
- `row_inputs` leaves code out (`code=""`).
- rod is parked with `built_sha`, and its `built_on` equals `row_inputs`, so `needs_build` is False. `build T-6996 rod`
  re-gates the same pack and it parks again. Under a new task tag `claim` only restamps `built_on` ("intact").
- The 23 are gated: `needs_build` is False and `rebuild_rows` skips them.
- So Part B lands with Part A.

## Orchestrator steps after landing
Nothing runs on Brazil. The T-6996 job stopped with exit 4 at wave 5's gated check, 06:00.
1. Rebuild the 24 rows under T-7221, so a retry skips rows already rebuilt for it. Run it as a rebuildq job or by
   hand, detached, with a core claim as brazil.ps1 does:
   `world_run.py build T-7221 rod,alt,arp,bbx,beo,cbd,cbx,cni,cpd,cpi,imp,itb,jeq,mau,mnc,pel,poo,saw,sbn,smi,soc,txx,ubr,umu --fresh "T-7221: jobs of a municipio counted once" --jobs N`.
   `world_run.py` takes its ids comma-separated. As a rebuildq job, the `--fresh` value is skipped when it pins the
   names (Part B). The run backs up the countries touched (the reset rule), unregisters, rebuilds and gates them. It does no solve, because
   kind `build` doesn't solve.
2. Check: `notes/T-3688/kit/gated.py` on all 178 of T-6996's rows (`$Rows` in the kit) exits 0. A parked row there
   goes through docs/adding-a-country.md section 6 first. Without this, the solve blocks that row's whole unit
   (`solve_places`).
3. `powershell -NoProfile -ExecutionPolicy Bypass -File artifacts/trainworld/scratch/t6996prep/kit/brazil.ps1 -From solve`,
   started hidden as the kit's header says. It takes the prejoin backup, runs `solve T-6996 BR`, checks shipped, then
   split_zones. The solve selects gated rows whatever their `rebuilt_for`, so the T-7221 tag doesn't matter to it.
4. After the freeze: `brazil.py check rod soc itb` (ids separated by spaces) on the shipped packs. "RAIS" now matches "jobs now" (ratio 1.00).

## Estimate and builder
About 60-70 minutes of one agent. T-3747's whole RAIS build took 64 minutes on Opus. This is about 40 minutes for
Part A and 25 for Part B, which copies the existing rebuild tests. **Builder: Claude Sonnet.** The brief settles the
design calls, and success is a printed table and unit tests. Move it up to Opus if the check's ratios don't match its
claims.

VERDICT: simplest
