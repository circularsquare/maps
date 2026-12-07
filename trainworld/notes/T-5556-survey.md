# T-5556 survey: where trainworld's disk goes (disk-survey, 2026-12-06 21:15-21:50 local)

On-disk bytes, hard links counted once (owner order: packs, freezes, data/work, artifacts, trees, Temp), compressed
files at compressed size, junctions not followed. Scripts: scratchpad disk-survey/scan.py, sub.py.

- C: is 999 GB (931 GiB); 961 GB used, 38 GB free at the scan. Trainworld held **about 208 GB, 22% of the used space**
  (plus about 6 GB of the shared maps/.git). It is not a third today, but it swings by 15-20 GB per agent tree: at 7 trees
  with Rust builds it reaches about 270 GB (28%), which matches her "a third". Free space went from 38 to 68 GB
  during the survey as one tree (16.5 GB) landed and other work ended.
- The trees' Rust build folders are the main problem (88 GB of 208), then rebuild-queue backups (21 GB).
- Top 5 savings, by GB per effort:
  1. Warm Rust copy takes only what the tree uses: **~8 GB per tree** (16 GB now, 56 GB at 7 trees). Small.
  2. Rebuild-queue backups deleted at job end, newest 2 kept: **~14 GB now**, caps a ~20 GB/day grower. Small.
  3. Leftover `_seed/staging-2216` from a failed warm-seed on 12-05: **7.4 GB**, and clean staging-* on each run. Tiny.
  4. Idle trees drop their Rust folder after 6 h with no agent: **13-19 GB per idle tree**. Small to medium.
  5. Hard-link the warm copy's big unchanging files instead of copying: **~5 GB more per tree**. Medium, needs a test.

## Where it is (GB on disk)

| Area | GB | Notes |
|---|---|---|
| .tw-trees, all | 87.8 | |
| ..t5544 / border-counts / fixture-builders / ofm-tile-style-cache Rust folders | 18.7 / 15.8 / 13.3 / 16.5 | ofm landed and went during the survey; checkouts are 0.15 each (sparse checkout works) |
| .._seed/target (the warm copy) + staging-2216 leftover | 14.8 + 7.4 | seed holds agent 7.9, wasm32 4.0, debug 4.2 |
| data/work | 55.5 | res9 11.0, terrain-fine-world 9.4, per-zone caches at top level 11.4 (40,600 files: outline.geojson 4.5, tier0_signals.npz 4.3, json 2.4), market_drives 0.8, target 0.3 |
| ..backups pre-T4656 5.0, pre-T3033 5.0, pre-T4647 3.9, pre-T4823 3.8, pre-T4659 2.9, pre-T4686 0.4, 5 small | 21.1 | five made today |
| data/raw | 30.9 | osm 11.6 (admin.fgb 6.9, build caches of recent regions 4.8), tier0 9.5 (ghsl 6.5, brazil 1.4), osmdata 2.1, mexico 1.3, worldplan 1.2, t196 1.2 |
| data/packs + 3 freezes + terrain-world-v2 | 7.3 + 3.1 + 0.8 | freezes are hard links: fine |
| artifacts/trainworld | 9.6 | perfbench 1.2 (dists hard links, 0.06 each), world_run 0.8, loose screenshots 1.2, t279 0.9 |
| Temp | 8.4 | claude scratch 3.4 (swept), tw-vite-cache 1.5, tw-* Chrome profiles about 3.5 |
| .tw-snap* 3.0, main sim/target 1.7, code 0.2, app/node_modules 0.1 | 5.0 | |
| maps/.git (shared with other maps) | 5.9 | 2.7 of it is an old pack a repack left behind at 21:27 (Windows keeps a pack another git process has open) |

## What grows

- **Trees.** 7 new tw/ branches today, 25 in all. A tree's first `agent_cargo.py` run robocopies the whole seed (16 GB).
  The seed is the Rust folder of the last removed tree, so it carries everything that tree built: `debug/` (4.2 GB, made
  by `agent_cargo.py cargo ...`, which passes no `--profile` and so builds the debug profile) and `wasm32/` (4.0 GB).
  border-counts and fixture-builders never touched either (same timestamps as the seed): 8.2 GB each copied for nothing.
  T-4121/T-4672 planned on 2.9 GB a tree; it is now 13-19.
- **Backups.** `rebuildq.py` hard-links packs into `data/work/pre-<task>/` before each job: free at first, then each
  holds the pack files later jobs replace, up to a full packs generation (7 GB). Nothing deletes them; world-run.md
  already says a backup goes without asking once a later state is checked clean. T-4656, T-4823, T-4659 are closed
  (11.7 GB); T-3033, T-4647, T-4686, T-3764 are open.
- **Per-zone and OSM build caches** grow with every new zone or region (data/work top level 3 GB in Oct, 8 in Nov).
- **Under control already, not worth chasing:** freezes (freeze.py keeps 3), perfbench dists (pruned after 3 days),
  world_run (old runs cut to reports), Temp\claude (3.4 GB), app/node_modules.

## Plan: budgets and where the cleanup goes

Budget about 125 GB (now 208): trees 35, backups 8, rest of data/work 32, raw 27, packs and freezes 11, artifacts 10,
Temp 6. `tools/ops/disk.py` prints each area against its budget; watch.py flags one over it.

1. **Slim warm copy** (`tools/agent_cargo.py` seed_target; `checks/agent-tree.mjs` where a removed tree's target
   becomes the seed): copy `agent/` only; copy `wasm32-unknown-unknown/` on the first `wasm` run; never copy or keep
   `debug/`. And make the `cargo` passthrough add `--profile agent` to build/test/run without a profile. Sonnet.
2. **Backups end with their job** (`tools/rebuildq.py` at job end, `tools/country/backup.py`): when a job ends clean and
   its commit is in, delete backups of tasks no longer open; keep at most the 2 newest otherwise. Sonnet.
3. **warm-seed cleans its own staging** (`agent_cargo.py` warm-seed: remove `staging-*` with no live reader at start,
   as it already does for `target.old-*`). Sonnet, with 1.
4. **Idle trees** (`agent-tree.mjs`, a `park` step; watch.py calls it): a tree with no running agent and a Rust folder
   untouched for 6 h loses `trainworld/sim/target`; the next `agent_cargo.py` run re-seeds it (1-2 min).
5. **Hard-linked warm copy** (`agent_cargo.py` seed_target): link third-party `deps/` and `incremental/` work products,
   copy fingerprints, `.d` files and the sim crate's own outputs (cargo rewrites small files in place; a shared sim rlib
   could pass as fresh in another tree, the T-4189 trap). rustc already hard-links work products between its own
   sessions, so they are never written in place. Needs a test: hash the seed, build and test in a tree, hash again. Opus.
6. Smaller, a few GB each: OSM build caches (osm.pbf, ways2.npz, areas/points/water/stations fgb) deleted once a
   region's rows ship (`pipeline/world_run.py`), 4.8 GB; compress.py over data/work's top-level json/geojson, maybe 3 GB;
   .git packs with no .idx over an hour old deleted at landing (`agent-tree.mjs`), 2.7 GB; Temp tw-* profiles and
   tw-vite-cache over a day old (`tools/scratch_sweep.py`, second root), about 3 GB.

## For Anita

- Ask Anita: may cleanup run on a schedule when no orchestrator runs (a hidden Windows task, hourly)? Nothing cleans between sessions.
- Ask Anita: may a region's OSM build downloads be deleted automatically once its rows ship (about 5 GB at a time,
  re-downloaded if rebuilt)? Country outline files (admin.fgb, 6.9 GB) stay.
- Ask Anita: res9, terrain-fine-world and the GHSL tiles (27 GB, hours to re-download) could go to an external drive, if she has one.
- Ask Anita: hiberfil.sys (27.5 GB, outside trainworld, asked 11-28) alone would cover the 60 GB rule; `powercfg /h /type
  reduced` keeps fast startup and frees part of it.
