# T-8110 plan, second landing: a light step on a zone with no res-9 copy

World data, 2026-12-28. The first landing (cdf38d749: 15 rows and Dublin's 0.95) is on master.

## Why

The airports step has to run on 13 zones to bring the new counts into the game. Nine of them (dub mul pes sia ghf wix sxm tcx sdd) are merged packs whose
res-9 copy was lost on 12-07 (notes/T-5725.md); only a row build makes a new one, which would also change people, jobs and commutes and solve whole
countries again. 2,577 of 4,944 zones are like that. Today such a zone is refused by the step and left out by the light pass without a word.

Proof that it can work: `artifacts/trainworld/scratch/orchestrator/t8110/prep/g_merged_proof.py` ran the airports step on copies of eleven merged packs.
`read_pack.check` passed and every array but `airport_trips` stayed identical.

## The rule

**A light step runs on the finest copy of a zone that exists: the res-9 copy, then merged again, or the merged pack itself when there is no res-9 copy.**

## What to build

1. `pipeline/packio.py` `replace_cell_arrays`: a merged pack's per-cell arrays are refused only when the zone has a res-9 copy (`built_dirs.res9()`). The
   refusal's text stays. The docstring says the rule. `work_from_home.py` `_res9_copy` already asks this question: one shared function, not a second copy.
2. `pipeline/merge_cells.py` `through`: for a merged zone with no res-9 copy, run the step on the pack in data/packs, with no undo and no merge, and print one
   line at the end naming how many zones ran that way. The pack keeps its `merged` header block. A zone with a copy goes exactly as today. A stale
   copy (`stale`) is still refused.
3. `pipeline/light_pass.py` `id_lists` and `--with`: drop the res-9 condition, so these zones are no longer left out silently. With `--airports-only` and `--ids`, the named
   zones all get the airports step, also one whose airport audit is missing or empty. An id in `--ids` that is not a shipped, registered zone stops the pass
   and is named.
4. `light_pass plan` is documented to write nothing, and creates and deletes its log folder, which would delete an existing batch's logs: make it write nothing.

The gate (`gate` step) covers only zones with a res-9 copy: say in the report what it does for the others and, if one line in `light_pass.py` makes it cover the zones the pass ran, do that.

## What the player will see

Nothing from this landing. After the data pass: airport trips at Dublin, Islamabad, Phnom Penh and others.

## Checks

- One test beside the existing pipeline tests: a merged pack without a copy takes a per-cell array and keeps every other array byte for byte; with a copy it is refused.
- One test for `id_lists`: a named zone without copy or audit lands in the airports list; an unknown id stops.
- `merge_cells.py --through` is not run on live data. No light pass, no solve, no freeze: world data runs the pass after the landing.
- ruff, gates, the pipeline tests once at the end.

## Docs

`docs/world-run.md` "The light pass": the rule above in a sentence, and that `--ids` limits the market step to the named zones too.

## Not in this task

Making res-9 copies again; the airports with no row; Sibu and Brunei (T-8162's build brings theirs).

## Production files

- `trainworld/pipeline/packio.py#replace_cell_arrays`
- `trainworld/pipeline/merge_cells.py#through`
- `trainworld/pipeline/light_pass.py#*`
- `trainworld/pipeline/work_from_home.py#_res9_copy`
