# T-8110 plan, second landing: a light step on a zone with no res-9 copy

**Call made mid-build, 12-28 23:04 (orchestrator, to t8110b):** The review is in C:/Users/anita/projects/maps/artifacts/trainworld/review/t8110b-T-8110-final-20261228225806544757-opus.md. Read it whole and fix findings 1, 2 and 3 as it says; the plan change in 3 is accepted: through goes in place only when the template is the airports step alone, every other template keeps the undo path and its refusal, with a test using a second template on the same zone. Finding 2: only plan-row ids go in failed.txt, failed hand-made packs are printed as a --with argument in the rerun command. Correct both documentation lines. Then ruff, gates and the pipeline tests once, and report. No live data: a rebuild job is running on data/packs.

**Call made mid-build, 12-28 23:12 (orchestrator, to t8110b):** The second review is in C:/Users/anita/projects/maps/artifacts/trainworld/review/t8110b-T-8110-final-20261228231114458177-opus.md. The step itself is right; only light_pass's recovery is left. Fix all three by its general rules, not flag by flag: (1) with --ids given, cross and market get self.only plus the --with packs, and an empty list means no zones, never every zone; test the ids both steps receive for a lone failed hand-made pack and for one of each. (2) Keep the pass's own args and print them back with only --from, --ids and --with replaced, values with spaces quoted; delete the hand-kept flag list. (3) through writes each failed pack's state on its FAILED line and light_pass reads it from there; delete light_pass's own guess. The docs lines say to use the printed command and name no flags. The result should have fewer lines than now. Then ruff, gates and the pipeline tests once, and report. No live data: a rebuild job is running.

**Call made mid-build, 12-28 23:19 (orchestrator, to t8110b):** Third review: C:/Users/anita/projects/maps/artifacts/trainworld/review/t8110b-T-8110-final-20261228231741644872-opus.md. All your fixes are in; one fault is left. Fix it exactly as it says: print the second command in full too, from the pass's own args with only --from replaced by cross, so the original --ids and --with stay; both documentation lines say 'the two printed commands'; a test that the second command carries the original ids file and not failed.txt. Also: cross and market print a line when they skip because the list is empty. Nothing else. Then ruff, gates and the pipeline tests once, and report.

**Call made mid-build, 12-28 23:26 (orchestrator, to t8110b):** Fourth review: C:/Users/anita/projects/maps/artifacts/trainworld/review/t8110b-T-8110-final-20261228232406981003-opus.md. One finding, and I choose a simpler fix than its own: don't rewrite the printed --steps list. Make --from work together with --steps instead: light_pass.py's todo is the chosen list (--steps, or all of STEPS) kept from the --from step on in STEPS order; without --from, --steps runs as given. The printed commands then stay as they are and are right. Print the second command only when a step after through is left to run. Test: --steps through,cross with --from cross runs cross alone, with --from through both, without --from as before, and --steps through prints no second command. Where the docs describe --steps and --from, one short clause. Nothing else. Then ruff, gates and the pipeline tests once, and report.

World data, 2026-12-28. The first landing (cdf38d749: 15 rows and Dublin's 0.95) is on master.

## Why

The airports step has to run on 13 zones to bring the new counts into the game. Nine of them (dub mul pes sia ghf wix sxm tcx sdd) are merged packs whose
res-9 copy was lost on 12-07 (notes/T-5725.md); only a row build makes a new one, which would also change people, jobs and commutes and solve whole
countries again. 2,577 of 4,944 zones are like that. Today such a zone is refused by the step and left out by the light pass without a word.

Proof that it can work: `artifacts/trainworld/scratch/orchestrator/t8110/prep/g_merged_proof.py` ran the airports step on copies of eleven merged packs.
`read_pack.check` passed and every array but `airport_trips` stayed identical.

## The rule

**The airports step, and only it, may run on a merged pack when the zone has no res-9 copy.** It writes one array and places a handful of points. Every other
per-cell step matches schools, parks or census cells to res-9 cells and would drop or misplace them on a merged pack, so it stays refused (the first plan opened
all of them; notes/T-8110-check-1.md item 6 shows why that is wrong).

## What to build

1. `pipeline/packio.py` `replace_cell_arrays`: a keyword `merged_ok=False`. A merged pack's per-cell arrays are refused unless the caller passes True. The refusal's text stays.
2. `pipeline/tier0.py` `airports`: passes `merged_ok` only when the pack it reads is merged and its own tree has no res-9 copy of it, asked with one shared function that takes the
   pack's stem, so tests and scratch trees never look at the real tree's copies. `work_from_home.py` `_res9_copy` already does that: move it to where both can import it, one copy.
   With a res-9 copy the step is refused on the merged pack as today.
3. `pipeline/enrich_airports.py` `cell_of`: on a merged pack a cell is a res-9 cell or a res-8 parent. Order: the res-9 cell holding the point, else the res-8 cell holding it
   (0 m away), else the nearest cell of either size within `limit`. The index of a pack that isn't merged holds no res-8 cell, so nothing changes there: say how you know. Look at how
   `airports` builds `index` when a res-8 parent is split across two zones or land parts (one id, two cells): the terminal must land on the cell of the part it stands in, or the nearer one. If that
   can't be told from the pack, take the one nearest by `x_m, y_m`, never the last written.
4. `pipeline/merge_cells.py` `through`: for a merged zone with no res-9 copy, and only when the step is the airports step alone, run it on the pack in data/packs with no undo and no merge. Every other step keeps the undo path and its refusal. Print at the
   end how many zones ran that way. The pack keeps its `merged` header block. A stale copy is still refused. The failure text "left res-9 in data/packs" must be true for these zones too.
5. `pipeline/light_pass.py`: with `--airports-only` the res-9 condition goes, for `--ids` and `--with`; every other pass keeps it, and prints how many shipped zones it leaves out for want of a copy. With
   `--airports-only` and `--ids`, the named zones all get the step, also one whose airport audit is missing or empty. An id in `--ids` that is not a shipped, registered zone stops the
   pass and is named. Its own failure text "left res-9 in data/packs" is made true for zones without a copy too. --airports-only is read before `id_lists` and `--with` use it.
6. `light_pass plan` is documented to write nothing, and creates and deletes its log folder, which would delete an existing batch's logs: make it write nothing.

## What the player will see

Nothing from this landing. After the data pass: airport trips at Dublin, Islamabad, Phnom Penh and others.

## Checks

- Tests beside the existing pipeline tests, their comment naming docs/world-run.md "The light pass": `replace_cell_arrays` refuses a merged pack without the keyword, and with it keeps every other array byte for
  byte; `cell_of` with a point in a res-8 cell, beside a res-9 cell, and on an index with res-9 cells only (same answer as before); `id_lists` with a named zone without copy or audit under
  `--airports-only`, the same zone without `--airports-only` (left out), and an unknown id (stops).
- On copies in the scratch folder, never live: run the airports step on dub mul pes sia ghf wix sxm tcx sdd as `artifacts/trainworld/scratch/orchestrator/t8110/prep/g_merged_proof.py` does (network
  off). Report per zone: the airport's cells, how far each is from its terminal, whether they are in the zone and land part the terminal stands in, the day's trips against
  the helper's table (dub 30,591, mul 1,386, pes 1,507, sia 642, ghf 970, wix 2,331, sxm 1,331, tcx 1,797, sdd 604), `read_pack.check`, and that every other array is identical.
- On two packs with a res-9 copy (isl, phn), also on copies: `cell_of` gives the same cells before and after your change.
- No light pass, solve or freeze on live data: world data runs the pass after the landing. ruff, gates, the pipeline tests once at the end.

## Docs

`docs/world-run.md` "The light pass": the rule in a sentence, and that `--ids` limits the market step to the named zones too.

## Not in this task

Making res-9 copies again; the airports with no row; Sibu and Brunei (T-8162's build brings theirs).

## Production files

- `trainworld/pipeline/packio.py#replace_cell_arrays`
- `trainworld/pipeline/tier0.py#airports`
- `trainworld/pipeline/enrich_airports.py#cell_of`
- `trainworld/pipeline/merge_cells.py#through`
- `trainworld/pipeline/light_pass.py#*`
- `trainworld/pipeline/work_from_home.py#_res9_copy`
