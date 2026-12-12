# T-6250 plan: one fps run to close it

## Where it stands

- Fix landed 12-11 22:53 as 123929bdf (commit message has no task id): `app/src/map/trainGuard.ts` `holdForPlaces` groups
  trains by place once per frame instead of comparing every pair. Nothing has touched trainGuard.ts since.
- Already shown (reports r-470fc49d, r-0d7e92aa): 0 cap differences against master's old function over 955 frames of the
  Tokyo stand-in (about 880 trains a frame), so train positions are identical; time in the function 750 ms vs 21,718 ms
  (dev build, 30 s). That settles the goal's "identical train positions".
- Not measured: the frame rate. The worker's fps run was refused (bench_hold only runs edit_bench and perf_bench), and the
  T-6192 release bench run did no fps run. So T-6250 is a measurement only; code work comes back only if the run misses.

## Which script, and who may run it

- `tools/fps_bench.mjs` cannot measure this goal: it has no wide pan at z10.5 (only z15, z12 and a 11-16 zoom sweep),
  doesn't set the clock to speed 1, uses 3 demand workers instead of Auto, and blocks every outside host, so v0472
  (no local `basemap/` in its dist) never loads its style and draws an empty map (notes/fps-regression-diagnosis.md).
  It is also refused to workers outright: `fps_bench.mjs` is in `REFUSED_SCRIPTS` and not in `bench_forms`, and
  `bench_hold.ps1 -Run` takes only `edit_bench.mjs ...` or `perf_bench.mjs run|compare|build . --label <tree>`.
- Use the diagnosis's script instead, `artifacts/trainworld/scratch/t6250/fpsdiag.mjs` (wide pan z10.5, clock at
  speed 1, Cores on Auto, `--tiles` lets the basemap load). A builder may run `node <its own scratch folder>/<x>.mjs`
  directly (worker_allowlist `scratch_run_dirs`), not under bench_hold. Its Chrome then claims cores from the ledger
  itself through `checks/cores.mjs` (3 wanted, 2 minimum) and pins to them. The brief must say this direct form is the
  sanctioned one, so the builder doesn't read it as working around the earlier refusal.

## Dists

- live: `artifacts/trainworld/perfbench/dist/v0472` (v0.4.7.2; same guard code as the diagnosis's v0.4.7.3 live).
- master: `artifacts/trainworld/perfbench/dist/beta96ab`, built from 96ab62b68, which contains 123929bdf (checked
  with merge-base). It is the beta build players get, so no new master dist is needed for this run. Master's app
  commits since (column-name rows, distance helper, curved-track split and others) don't touch the guard or drawing loop.

## The builder run (Sonnet, `builder.py new t6250fps --new-tree --task T-6250 --model sonnet --brief <brief>`)

1. Copy `scratch/t6250/fpsdiag.mjs` and `scratch/t6250/prof.mjs` into its own scratch folder; change only `OUT` in
   fpsdiag.mjs to that folder.
2. Run back to back, live first (about 3 min each, most of it waiting for trips):
   `node C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6250fps/fpsdiag.mjs C:/Users/anita/projects/maps/artifacts/trainworld/perfbench/dist/v0472 live-tokyo C:/Users/anita/projects/maps/artifacts/trainworld/perfbench/saves/t3939-standin-13zones.save --profile --tiles`
   then the same with `.../dist/beta96ab beta-tokyo`.
3. `node <scratch>/prof.mjs <scratch>/<label>.cpuprofile <dist> 40 <scratch>/<label>.prof.txt` for each.
4. Report per run: `phases.wide_pan.fps` and `overlayDrawMs`, `phases.city_pan.fps`, `all.fps`, the cores the run
   pinned, and the guard's `update` and `holdForPlaces` inclusive ms (master before the fix: 4276 and 2919 ms, from
   `scratch/fps-diag/m8800-tokyo-t.prof.txt`).

## Stop rule

- Invalid, stop and report, no retry: either run has `wide_pan.draws` 0 or no `overlayDrawMs` (empty map), or the two
  runs pinned different core counts.
- Pass: beta96ab's wide-pan fps is at least 90% of v0472's from the same session. Close T-6250 (`done`, outcome with
  both figures). No changelog item: the slowdown never shipped (live v0.4.7.x has the old fast guard), so it is an
  unreleased regression fixed before the beta.
- Miss: no second run. Report the top of both profiles. The next step is the diagnosis's cause 2 (the guard's `update`
  own time, about +0.5 ms a frame: the following rule's `holdsBody`/`holdsPlat` -> `occupiedBack`, and `profileS` per
  train in `holdForPlaces`), planned as code work then.

Budget: 2 headless runs, about 8 minutes. No perf_bench or edit_bench runs.

Follow-up worth one line to file (not this run): make `fps_bench.mjs` the one fps tool (wide pan phase, clock at
speed 1, Auto cores, basemap for old builds) and add it to `bench_forms`, so fpsdiag copies stop living in scratch.
