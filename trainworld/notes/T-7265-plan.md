# T-7265 plan: on Auto, a save's own measurements let the first load share its biggest zone

**Call made mid-build, 12-20 16:04 (orchestrator, answering t7265's question 1):** Stop here, before step 0: I launched this too early. It needs T-7252's code on master first. Report now with what you verified (header: nyc 97 MB, market 128 MB) and Fate: left: waits for T-7252 to land. I'll resume you on a rebased tree then; the step-0 bench goes to a builder at that point. Question: "T-7265 step 0 header verified nyc 97 MB market 128 MB. No T-7265 baseline record found. CLAUDE assigns the bench to a builder and the plan requires it before edits. Also T-7252 is absent here (seed accepts zero periods and solveDone calls noteWork unconditionally within the unitMs block). Should I stop for a builder baseline and T-7252 landing, or run step 0 myself and wait for an updated tree? I recommend builder first and resuming on T-7252 as the approved plan requires."

Written 12-20 against master e93998527, from the code and d7252's notes (notes/T-7252.md). Nothing here was run.
Paths are under `trainworld/app/src/workers/` unless they start otherwise.

**This does less than the task's lead, on purpose (her 12-19 rule: say so at the top).** The lead (d7252) says a 0.4
save and a 0.5 save alike get no copy on Auto. For a save with no measurements (a 0.4 save, a new game) that is her own
choice of 12-06 (ask a-2026-12-06-10, option b: "never copy a zone's estimated share under Auto until it's measured
(this also slows New York's first load on the bench)"). This plan keeps that choice and fixes only the case it never
meant: a 0.5 save whose header already carries the measurement (copy bytes in `demandCosts`), which Auto ignores today.
Reopening option b is a question under "Not asked for". No goal is made less true (P2 "Loading and editing are within
20% of 0.4.7" gets closer on 0.5 saves; nothing else moves).

## Step 0: measure on Auto first (the task's Context asks it)
- `tools/perf_bench.mjs` has no Auto: every run sends `demandWorkers=N`. Today `--workers auto` reaches the page as
  `demandWorkers=NaN`, which `workersAsked` reads as none, so it is Auto by accident. This landing makes it explicit
  (`--workers auto` omits the parameter; the ledger row says `"auto"`).
- Before building: one `run` of master's dist (m-63a92bef0) on `boblovespi-nyc-day489` (perfbench/saves, a real 0.5
  NYC save), `--workers auto --runs 2 --no-ledger`, under the core hold. First read its header's `demandCosts`: nyc and
  market rows must have 7 values (an MB figure). Then read the run record's busiest-worker CPU s and the loads after
  the trips (the post-load re-deal, as d7252 read them).
- **Stop (report, build nothing)** if any of: the rows have no MB; Auto ran 1 solving worker; or nyc's work was
  already split (busiest worker's CPU within the run's spread of the next one's). Each means the lead is wrong here.

## Simplest model and invariant
- **Invariant: a unit is sized once anything has measured a copy of it, a solve or the save it came from; Auto copies
  only sized units.** One stored figure, `copy` (the bytes a copy takes, held plus working), is what the plan reads.
- Today the save's figure is stored as `mem`, and a unit counts as sized only when `work` is set, which happens when
  its pack opens (`noteMeasured`'s back-out: `work ??= saved whole - held`). The load's plan (`stationsAhead` ->
  `planAll`) runs before any pack opens, so the saved figure never counts on the load it was saved for.
- Store the whole once: `UnitMeasure` becomes `{ cost, open, held, copy }`.
  - `seed`: a row's MB is `copy`.
  - `noteMeasured(mem)`: sets `held` only.
  - `noteWork`: `copy = (held ?? memEst) + the working bytes it gives the unit` (the same split of a worker's peak as now).
  - `copyBytes`: `copy`, else held (measured, else the spec's estimate, else `memEst`).
  - `unsized`: `capped` and no `copy`.
  - `savedCosts`: MB is `copy`.
- Why nothing simpler: seeding `work = 0` beside the whole makes the open's `??=` keep the held part only, so a
  reopened unit then counts a third of its bytes. Re-planning after the packs open would download units twice. Dropping
  `unsized` altogether is option (a), which she turned down.
- Track rules: none touched; rows added 0, removed 0.

## Changes
- **demandPlan.ts**
  - `UnitMeasure`: `mem`/`work` become `held`/`copy`; doc comment says what `copy` is.
  - `Holding#seed`: the row's MB goes to `copy`. A row `seed` treats as a guess (T-7252: a zero period) keeps no
    `copy` either; if T-7252 has not landed, this landing waits (below).
  - `Holding#noteMeasured`: `held` only; the `??=` back-out goes.
  - `Holding#noteWork`: writes `copy` for each solved unit.
  - `Holding#unsized`, `Holding#copyBytes`, `Holding#savedCosts`: read `copy`.
  - `buildUnits`, `planHolding`, `laid`, `copyMem`, `extra`: unchanged (they read `copyBytes`/`unsized`).
- **tools/perf_bench.mjs**: `WORKERS` takes `auto`; the page URL omits `demandWorkers` then; the ledger row and the
  header comment say so.
- **docs/demand-runtime.md** "Split zones and the holding plan": "Until a solve has measured a zone's working bytes
  (the first load of a save with no `demandCosts`)" becomes: until a solve or the save has measured a copy of it.

## Deletes
- `UnitMeasure.work` and `noteMeasured`'s back-out of the working part from a seeded whole (the only place a seeded
  `mem` meant something other than held bytes). No old field is read beside the new one.
- Save format unchanged (`[p0..p4, open, MB]`, MB already a copy's whole since T-5504), so nothing to convert.

## Readers, from a search
- `seed`: demandClientPacks.ts:238; checks/t3373-plan.mjs:124, :137; checks/t5453-split-balance.mjs:40, :116, :121, :134.
- `noteMeasured`: demandClientSolve.ts:480, :485, :491 (open ms, held bytes); demandClientPublish.ts:461 (cost);
  checks/t3373-plan.mjs:145-149, :170, :205-210; checks/t5453-split-balance.mjs:126, :135.
- `noteWork`: demandClientPublish.ts:463 (from `memCtrl.solveWork()`); checks/t5453-split-balance.mjs:125.
- `savedCosts`: demandClientPublish.ts:464 -> `reportDemandCosts`; checks/t3373-plan.mjs:141; checks/t5453-split-balance.mjs:127, :140-141.
- `capped`: demandClientMemory.ts:138 (`planRoom`, from `shareCapped`); checks/t5453-split-balance.mjs:117, :133.
- `UnitMeasure.mem`/`.work`, `unsized`, `copyBytes`: demandPlan.ts only (private), :27, :55-57, :66-69, :85, :88, :93, :104, :130-131, :139-140.
- `planAll` before any open: demandClientPacks.ts:273 (the load); `redealPlan`: demandClientMemory.ts:380, :514, :579;
  `maybeRedeal`: demandClientPublish.ts:473. All read sizes only through `buildUnits`.
- `--workers`/`WORKERS`: tools/perf_bench.mjs:9, :57-58, :497, :781.
- One owner for all of it: `Holding` (demandPlan.ts).

## Tests (what each must show)
- **checks/t5453-split-balance.mjs**, the T-5504 block: `reload` follows the game's order (seed, `planAll`, then the
  packs' `noteMeasured`). Under Auto, Belgrade's `beg` (656 MB copy) is still held once, within the cap.
- Same file, new case on New York's shape (checks/t3373-plan.mjs:27; nyc about 3/4 of the passes, its saved copy a few
  hundred MB, the market 300 MB): under Auto, reloaded, nyc is held by more than one worker and the busiest worker is
  under the held-once plan's; with rows of five values (no MB) nyc is held once (option b kept).
- Same file: after the packs open, `savedCosts` still writes the saved copy MB (the reopen does not shrink it).
- t3373-plan.mjs passes unchanged in meaning (its `seed` at :124 carries MB, so its plans may now copy under a capped
  Holding: it never sets `capped`, so no change expected).

## What the player will see
With Cores on Auto, loading a save made in 0.5 calculates trips sooner, because New York (or a save's biggest zone)
is solved by several workers from the start, not by one until after the load. From d7252's runs at 3 workers (one
holder 133 s, split 89.6 s), about 33% off the first load's trips calculation, 44 of 133 s; step 0 gives the real
Auto figure. The download after the trips that moved zones between workers (9.3 MB on that save) goes away. Saves from
0.4 and new games load as they do now. A count picked on the Cores slider is unchanged.

Memory on Auto: the demand workers hold nyc's copy on each extra holder (the save's MB figure for nyc, per copy),
within Auto's share (25% of the budget less the workers' floors, `planRoom`). Master reaches the same copies after its
post-load re-deal, so the settled memory should match master's; only the peak comes sooner. A beta save written before
12-06 (T-5504) has held-only MB, so its first load undercounts copies; the first solve corrects it (known lie, noted in
DECISIONS.md).

## Not asked for
- Should Auto also share the biggest zone on a first load with no measurements (0.4 saves, the NYC bench save)? Her
  12-06 option (b) says no; option (c), an estimate from the save's line count, was the untested alternative. I'd keep
  (b) until this landing's numbers are in.

## Stop rule (the landing's bench, by the orchestrator's builder)
- One `compare` of master's dist against the head dist, `--workers auto --runs 2`, saves `boblovespi-nyc-day489`
  and `nyc` (the 0.4 control).
- Land only if, in that run: boblovespi's trips time on head is below master's by more than the two runs' spread;
  head's MB downloaded is not above master's; head's settled demand memory is not above master's beyond the spread;
  `nyc` matches master within the spread; rail trips/day are identical on both.
- Otherwise stop and report the table.

## Edit time and derived state
- Edit time: unchanged. The plan runs at load, on a pool change and between solves, as now; no new scan.
- Derived state: none. `copy` is a measurement, stored once, saved in the header as today.

## Order and overlap
- {after:T-7252}: both change `seed`, and T-7252 makes a near-empty solve's rows (nyc 32 MB from a 63 ms solve) count
  as guesses. Without it this landing would size nyc by such a row's tiny MB and copy it too freely. T-7252 must also
  keep `noteWork` from a near-empty solve, or this landing moves `noteWork` under T-7252's gate in `solveDone`.
- No open tree is known to touch demandPlan.ts or perf_bench.mjs; check launches at start.

## Production files
- trainworld/app/src/workers/demandPlan.ts#UnitMeasure#Holding.seed#Holding.noteMeasured#Holding.noteWork#Holding.unsized#Holding.copyBytes#Holding.savedCosts
- trainworld/tools/perf_bench.mjs#WORKERS#runOnce#main
- trainworld/checks/t5453-split-balance.mjs#*
- trainworld/docs/demand-runtime.md (Split zones and the holding plan)
- trainworld/DECISIONS.md (pre-T-5504 saves' held-only MB)

## Done command
- `npm run check --prefix trainworld/app`
- `node --test trainworld/checks/t5453-split-balance.mjs trainworld/checks/t3373-plan.mjs trainworld/checks/t5382-aux-invariants.mjs`
- `node trainworld/checks/gates.mjs --change fix`
- Budget row "Loading, memory": the bench above, run by the orchestrator's builder. Changelog: one item, area loading
  ("With Cores on Auto, a 0.5 save calculates trips faster on its first load"). No in-game strings.

## Size
- About 30 lines in demandPlan.ts, 5 in perf_bench.mjs, 40 in the check, 3 in the doc. T-5504's landing, the
  nearest (same class, same check), was +86/-21. "Loading, memory" agents' median is 19 min.
- Step 0: about 15 min (bench builder, Sonnet). Build: 25-35 min (Sonnet: files, invariant and tests are settled).
  Landing bench: about 25 min.

VERDICT: simplest

## Plan check gaps (orch 14, 12-20)
- perf_bench.mjs: `--workers auto` passes `demandWorkers=auto` in the page URL (as memory-breakdown.mjs does), so workersInit doesn't inject `demandWorkers=3` and the run really measures Auto. Add trainworld/tools/perf_bench.mjs to Production files.
- noteWork sets `copy` only when bytes > 0, so an unmeasured unit stays unsized and copyBytes falls back as before.
