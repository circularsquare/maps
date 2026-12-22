# T-7265 plan: on Auto, a save's own measurements let the first load share its biggest zone

**Call made mid-build, 12-21 03:37 (orchestrator, to t7265):** The review passed with no fixes: artifacts/trainworld/review/t7265-neon-review.md. Run the closing steps for this tree and fix what fails. Write the DECISIONS.md line you mention into notes/T-7265.md, word for word, at most 50 words with its source; I add it at landing. The timing against master is mine and runs beside you, so it is not left over from your side: if the closing steps pass, end with Fate: done.

## Step 0 is done: build it (orchestrator 2, 12-21)
boblovespi's New York day 489 on m-1221, four runs in turns, the same 16,429,157 rail trips in each: trips calculated in 97.7 and 94.7 s on Auto, 75.1 and 78.8 s with 3 workers. Busiest worker 75-79 s against 50. Peak tab memory the same within the spread (about 2,090 and 2,079 MB).

Rewritten 12-21 against master 2a3611a88; replaces the 12-20 version, which waited for T-7252 (now landed, bbe0a1ecc).
notes/T-7265-check.md checked the old version; its two gaps are settled below, the second one differently.
From the code, plus the pure planner (`demandPlan.ts`) run in Node on the `demandCosts` of real saves. No game was run.
Paths are under `trainworld/app/src/workers/` unless they start otherwise.

**This does less than the task's title, on purpose.** For a save with no measurements (a 0.4 save), one worker is
Anita's own choice of 12-06 (ask a-2026-12-06-10, option b, "conservative low memory on unmeasured first load under
Auto"; DECISIONS.md, T-5504). This plan keeps it and fixes the case it never meant: a 0.5 save that already carries the
measurement, which Auto ignores. No goal is made less true; P2 (loading within 20% of 0.4.7) gets closer.

## Is the lead true on master? Yes
1. **Worker count** (`coresByRule`, `poolSize`): 12 or more threads give 3, 6-11 give 2, fewer give 1. A browser that
   doesn't report memory gets at most 2; 4 GB or less gets 1. Then `capAhead` cuts a big save so that its estimate
   plus 0.2 GB a further worker stays within 2 GB (25% of an 8 GB budget).
   - This machine (16 threads, Chrome says 8 GB or more): 3. New York is estimated at 0.56 GB, so it keeps 3.
   - A typical 8 GB laptop with 8 threads: 2. With 12 threads: 3. With 4 threads: 1, where nothing can be shared.
   - Asianita and North America (1.8-2.1 GB): cut to 1 on either, so this task does nothing for them.
2. **The plan** (`stationsAhead` -> `Holding.seed`, `planRoom` sets `capped`, `planAll` -> `buildUnits` -> `laid`): it is
   made before any pack opens. `unsized` is Infinity while `work` is unset, and `seed` never sets `work`. So the hedge,
   the copy loop and `everywhere` all fail their room test, and every zone has one holder.
3. **With stored costs**: the row's cost is known, its MB goes to `mem`, `work` stays unset: one holder. `noteMeasured`
   works `work` out from the saved MB only when the pack opens, after the plan is made.
   **Without**: a guess, also unsized: one holder (her option b).
4. After the first whole solve `noteWork` sets `work`, and `maybeRedeal` copies the zone, downloading it again. So
   master reaches the shared plan one solve too late, on every load.
5. t5453-split-balance.mjs misses it because its `reload` calls `noteMeasured` before `planAll`, the reverse of the game.

**T-7252 and T-7305 don't change this.** T-7252 made `seed` drop rows from a partial solve and says nothing about MB.
T-7305 removed the second solve of the city in view by a separate worker; the main workers' plan is the same.

Busiest worker's seconds of passes, from each save's own costs (8 GB budget):

| Save | Workers | Master on Auto | Saved MB counted | Copies held |
|---|---|---|---|---|
| boblovespi NYC day 489 | 3 | 74.5 | 42.1 | 225 -> 322 MB |
| the same | 2 | 74.5 | 63.1 | 225 -> 322 MB |
| boblovespi NYC day 506 | 3 | 83.1 | 48.4 | 223 -> 318 MB |
| São Paulo day 926 | 3 | 8.6 | 8.6 (its row has no MB) | no change |
| Warsaw, Berlin, Leeds, Tashkent | 3 | under 2 | the same | no change |

So the gain is for saves the size of New York on 2 or 3 workers. Small saves have nothing to gain.

## What a copy costs in memory
- One more holder of New York: 95-97 MB by the saves' own figure. T-7252's runs agree: 2,341-2,418 MB peak in the tab
  with one holder, 2,430-2,521 MB with New York on all three (about 4% more).
- All copies stay inside the limit Auto already has (`planRoom`: 1,395 MB for 3 workers, 1,613 MB for 2). Belgrade's
  zone (about 650 MB a copy) is still held once.
- Master makes the same copies after its first solve, so the settled memory should not change; the peak comes sooner.
  This isn't a new trade of memory for speed, so there is no question for her.

## Step 0: prove the gain before building (one builder, about 15 min)
perf_bench can already run on Auto, by accident: `--workers auto` sends `demandWorkers=NaN`, which stops cores.mjs adding
its own count and which `workersAsked` reads as no count. No change is needed for this step. Dist `m-1221` (da5ec32b1)
has T-7252 and T-7305. With a count of 3, master already makes exactly the plan this fix would make on Auto for this save
(New York on 2 workers, 42.1 / 40.5 / 40.0), so master against itself shows the whole gain. Under the core hold, in one session:

    node trainworld/tools/perf_bench.mjs run artifacts/trainworld/perfbench/dist/m-1221 --label t7265-auto --saves boblovespi-nyc-day489 --workers auto --runs 2 --no-ledger
    node trainworld/tools/perf_bench.mjs run artifacts/trainworld/perfbench/dist/m-1221 --label t7265-three --saves boblovespi-nyc-day489 --workers 3 --runs 2 --no-ledger

- Read `threadsLoad` (first three), `marks.final`, `procPeak.renderer`, `memSettled`, `bytes.all`. `demandWasm` has one
  entry per solving worker plus one: 4 entries means Auto ran 3.
- **Stop and close the task** if Auto's busiest thread is within the runs' spread of the count-of-3 one, or trips are.
- **Stop and ask Anita** if the count of 3 peaks more than the copies above explain.

## Simplest model and invariant
- **Invariant: a zone is sized once anything has measured a copy of it, a solve or the save it came from. Auto copies
  only sized zones.**
- Store the whole copy once: `UnitMeasure` becomes `{ cost, open, held, copy }`. Today the save's figure sits in `mem`
  as if it were held bytes, and is taken apart later when the pack opens.
- Why nothing simpler: setting `work = 0` in `seed` is one line, but the open then replaces `mem` with the held part and
  `??=` keeps the 0, so a loaded zone counts for a fraction of its size (Belgrade's 6 MB of 656). Planning again after
  the packs open would download zones twice.
- Track rules: none touched. Rows added 0, removed 0.

## Changes
- **demandPlan.ts**
  - `UnitMeasure`: `mem` and `work` become `held` and `copy`.
  - `Holding#seed`: the row's MB is `copy`. (Partial rows are already dropped whole.)
  - `Holding#noteMeasured`: sets `held` only; the back-out goes.
  - `Holding#noteWork`: `copy` = held bytes, else the estimate (`memEst`), plus the working bytes it gives the unit. Set
    it for every solved unit unless that sum is 0. The old check said "only when the working bytes are above 0"; that
    would leave a solved zone that wasn't its worker's costliest unsized for good, which master doesn't do.
  - `Holding#unsized`: `capped` and no `copy`. `Holding#copyBytes`: `copy`, else held, else the fallbacks as now.
  - `Holding#savedCosts`: MB is `copy`. This also fixes rows like São Paulo's: a pack that opens without growing the
    memory has no `mem`, so its row is saved without MB today, and would stay unsized on every load.
- **tools/perf_bench.mjs**: `WORKERS` takes `auto` by name, sends `demandWorkers=auto` (as memory-breakdown.mjs does; never
  leave it out, cores.mjs would add a count), and the row says `"auto"`. An `auto` run implies `--no-ledger`, since the
  ledger compares rows by save alone. Header comment updated.
- **docs/demand-runtime.md** "Split zones and the holding plan": Auto makes no copy of a zone until a solve, or the save,
  has measured one.
- **DECISIONS.md**: one line on the known lie below.

## Deletes
- `UnitMeasure.work`, and `noteMeasured`'s back-out of the working part. Nothing reads an old field beside the new one.
- Save format unchanged (`[p0..p4, open, MB]`, MB already a whole copy since T-5504), so nothing to convert.
- Known lie: a beta save last written 11-30 to 12-06 has held-only MB, so one load may undercount its copies.

## Readers, from a search (owner of all of it: `Holding`)
- `seed`: demandClientPacks.ts:235; checks/t3373-plan.mjs:121, :144, :157; checks/t5453-split-balance.mjs:42, :118, :123, :136
- `noteMeasured`: demandClientPublish.ts:460; demandClientSolve.ts:479, :484, :490; checks/t3373-plan.mjs:131, :133,
  :165-169, :190, :225-230; checks/t5453-split-balance.mjs:128, :137
- `noteWork`: demandClientPublish.ts:461; checks/t5453-split-balance.mjs:127
- `savedCosts`: demandClientPublish.ts:462; checks/t3373-plan.mjs:130, :134, :136, :161; checks/t5453-split-balance.mjs:129, :142-143
- `capped`: demandClientMemory.ts:138; checks/t5453-split-balance.mjs:119, :135
- `mem`/`work` of `UnitMeasure`, `unsized`, `copyBytes`: demandPlan.ts only, :32, :61-62, :70-73, :89, :92, :95-97, :108, :134-135, :143-144
- `planAll`: demandClientPacks.ts:268. `redealPlan`: demandClientMemory.ts:380, :514, :579. `maybeRedeal`: demandClientPublish.ts:471
- `WORKERS`: tools/perf_bench.mjs:58, :497, :781

## Tests (what each must show)
- checks/t5453-split-balance.mjs: `reload` follows the game's order (seed, plan, then the packs open). On Auto Belgrade's
  zone is still held once, within the limit, and after the packs open its saved MB is unchanged.
- Same file, new case with New York's shape (boblovespi day 489's rows for nyc and the market): on Auto, loaded again,
  nyc has more than one holder and the busiest worker is below the held-once plan's. With the MB taken off the row, nyc is
  held once (her option b).
- Same file: a solved zone whose pack open measured no bytes is saved with an MB figure.
- checks/t3373-plan.mjs passes unchanged (it never sets `capped`).

## What the player will see
With Cores on Auto, a big one-city save made in 0.5 calculates trips sooner when it loads: roughly 30% off the wait for a
New York that size on 3 workers, about 10% on 2 (estimates from the table; step 0 gives the real figure). The zones
downloaded again after the trips (9.3 MB in T-7252's run) go away. The wait is one the player sits through when opening a
save file or a shared save, or on a new browser. Otherwise the kept figures show at once, and the calculation behind them ends
sooner. Saves from 0.4, small saves, the biggest saves and a picked count load as now. No in-game strings.

## Not asked for
Nothing. Sharing an unmeasured zone (0.4 saves) was her option (a); it affects one load per old save, so I wouldn't reopen it.

## Edit time and derived state
Edit time: unchanged, no new scan; plans are made at load, on a pool change and between solves, as now. Derived state: none.

## Landing bench and stop rule
Master's dist against the tree's, `compare <base> <head> --saves boblovespi-nyc-day489,nyc --workers auto --runs 2`. Land only if,
in that run: boblovespi's trips time and busiest thread are below master's by more than the spread; its downloads and
settled demand memory are not above master's beyond the spread; `nyc` (a 0.4 save) matches; rail trips a day are identical.

## Production files
- trainworld/app/src/workers/demandPlan.ts#UnitMeasure#Holding.seed#Holding.noteMeasured#Holding.noteWork#Holding.unsized#Holding.copyBytes#Holding.savedCosts
- trainworld/tools/perf_bench.mjs, trainworld/checks/t5453-split-balance.mjs
- trainworld/docs/demand-runtime.md (trees t7080 and t5900 also edit this file), trainworld/DECISIONS.md

## Done command
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/t5453-split-balance.mjs`, `node trainworld/checks/t3373-plan.mjs`
- `node trainworld/checks/gates.mjs --change fix`
- One changelog item, area loading: "With Cores on Auto, trips are calculated faster when a big city's save loads"

## Size
About 30 lines in demandPlan.ts, 5 in perf_bench.mjs, 40 in the check. Step 0: 15 min. Build: 25-30 min (T-7252's worker took
15, T-5504 was +86/-21); Astra or Sonnet, since it isn't track work. Landing bench: about 40 min with its build (T-7305's
took 44, T-7252's 30). About 85 min in all.

VERDICT: simplest

## From the plan check (orchestrator 2, 12-21)
`perf_bench.mjs` with `--workers auto` also refuses `--baseline` and `--published`, in the same guard that refuses them for `QUERY`: skipping the ledger alone still lets it overwrite `baseline.json`. Check: notes/T-7265-check.md.
