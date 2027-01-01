# T-6436: the OSM sweep frees downloads nothing will build from

**What goes wrong.** `osm_sweep.deletable` keeps an extract until every plan row using it is shipped, and never looks at an extract no row names. So a round of rows that passed
their checks and wait for the solve keeps downloads the solve doesn't read, and a stray file stays for good. Live example, 12-31: `asia_sea.osm.pbf`, 3.7 of the 4.1 GB on disk
(12-16; no row names it since `plan_sources.SUBSTITUTE` swaps asia/sea for asia/vietnam). The cap is 15 GB and the four data runs after 0.6 bring up to 9 GB of their own.

**The rule.** A download stays while something may still build from it. Two questions, asked in one place for the sweep and for a run's own clean-up:
1. May a row using the extract still build? `gate_record.needs_build(row, packs)`, which already says no for shipped, gated and held rows and for a parked row whose pack and inputs are intact.
2. Does a queued job name such a row, or can a queued job not be resolved, or does a live run hold the extract's lock or claim a row of it? As today.

**Changes**, all in `pipeline/osm_sweep.py` unless named
1. `_done_building(r, packs)` becomes `not needs_build(r, packs)`; `packs` is always given (`finished` and `deletable` pass the same folder), and the branch without it goes.
2. `deletable` starts from the files on disk (`on_disk`'s stems), not from the rows: a stem with no row has no user and goes unless its lock is held or the queue can't be resolved.
   The lock name and the stem use the same spelling (`/` as `_`).
3. `.admin.fgb` and `.poly` files stay, as now (not in `DOWNLOADS`).
4. Docstring and `docs/world-run.md`'s sentence on the sweep say the rule above.
5. Folded in, the end of T-5933: delete the temporary guard in `pipeline/built_dirs.py` (`_guard`, `_GUARD_GLOBS`, `_checked`), its tests and `notes/T-5933/move.py`. The move ran 12-11 and nothing is left in
   data/work (checked 12-31). T-5933 itself stays open for Russia's rows.

**To find out first:** who else reads `data/raw/osm` without the extract's lock (`routes.py`, `attractions_osm.py`, `japan_zones.py`, `parts_run.py`, `zone_borders.py`, `world_water.py`) and could lose a file between its
download and its read when another run's sweep goes by. Today such a file is safe only if a row of it is unshipped. If one can, it takes the lock the runs already use; no second mechanism.
`data/undo/keep-osm` holds second links to files a coming run needs: the sweep never looks there, and must not.

**From the plan check** (T-6436-check.md), all taken: `sweep` and `run` hand `packs` on to `deletable` (called at world_run.py:661); `deletable` keys rows by the file stem; the three calls of `finished(..., None)` in `test_rebuild_rows.py`
get a `packs` folder; both guard tests in `test_built_dirs.py` go with the guard, and so does the call at world_run.py:240 that only triggers it; both sentences in `docs/world-run.md` ("Clean up", "The 15 GB cap") change, and the
new tests cite that heading. `parts_run.py` reads a kept copy in data/raw/osm without the extract's lock: it takes the lock for that read, or, if that would make it wait on a whole run, downloads its own copy when the kept one is gone.

**Tests** (temp folders, network off; extend `test_osm_sweep.py`): a gated row frees its extract; a planned one, and a parked one whose inputs changed, keep it; an extract without a row goes; the same with its lock held, or with an
unresolvable job queued, stays. Existing expectations that change because gated or held no longer keep a file are approved: list them.
Then `osm_sweep.py --dry-run` on the live folder: expected asia_sea (3.71 GB) and asia_gcc-states (0.26 GB, two held rows), and not africa_nigeria (13 planned rows). World data runs this dry run at the landing (the worker may not); a figure other than these goes back to the builder.

**What the player will see:** nothing.

## Production files
- `trainworld/pipeline/osm_sweep.py`
- `trainworld/pipeline/built_dirs.py`
- `trainworld/pipeline/world_run.py#*`
- `trainworld/pipeline/parts_run.py`
- `trainworld/docs/world-run.md`
