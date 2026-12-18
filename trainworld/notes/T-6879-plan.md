# T-6879 plan: each run earns on its own stops (board group is g332, not g319 as the task says; g319 is the box-select crash)

**Call made mid-build, 12-18 00:36 (orchestrator, to t6879):** Heads up: T-6900 is landing now and also changes app/src/map/trackHover.ts (its import lines). Before you report, rebase your tree onto master with node trainworld/checks/agent-tree.mjs rebase t6879 (resolve conflicts, then agent-tree.mjs continue t6879; never git add), keeping both changes.

**Call made mid-build, 12-18 00:40 (orchestrator, to t6879):** Fix the typecheck at fareEstimate.ts:63 (the purpose-demand row needs backCount for figuresFit). For the asymmetric test (expected 0.00002575, got 0.0000515, exactly 2x): don't change either side yet. Work out by hand from the rule, for the five-out four-back fixture, each run's passenger-km times the per-km rate plus its base share, and write the arithmetic in your notes. Then say which is right: if the code counts a run twice (for example the return folded in and also counted as its own run), fix the code; if the test's expected value left out one run, ask me with question.py, quoting the arithmetic, before changing it. Symmetric pins must stay exactly equal. Then gates and the Berlin game run, and report.

**Call made mid-build, 12-18 00:42 (orchestrator, answering t6879's question 1):** Explicit 1x: set scales {[EVERY]:1} on the asymmetric fixture so it isolates the run arithmetic, keep the expected 0.00002575, and keep your hand arithmetic in the notes. Good catch that the code was right. Question: "T-6879 moneyRules.test.ts includes both runs. Out 10 x 4 km x $0.20 + 10 x $2.50 = $33. Back 20 x 5 km x $0.20 + 20 x $2.50 = $70. At 1x $103 / 4h / 1e6 = 0.00002575 expected. No station records or scales means incomeScale(undefined) defaults to IN 2x, giving $66 + $140 = $206 / 4h / 1e6 = 0.0000515 observed, correct. No double count. May I set scales {[EVERY]:1} on the asymmetric fixture alone to isolate the run calculation and preserve the expected value, or do you prefer asserting the default 2x? I recommend explicit 1x."

Planner p6879, 12-18, read-only, against master 033742663. Diagnosis: notes/T-6879.md. Paths under `trainworld/app/src/`.

## Simplest model and invariant
- **Invariant: a line's demand figures are stored once, per run: run 0's stretches then run 1's, `(n0 - 1) + (n1 - 1)` loads and `n0 + n1` board/alight, with n0 and n1 each run's own stop count (`stopS[r].length`). No reader assumes both runs have n stops; every reader asks one helper whether the figures fit the line's runs and where run r's stretch j sits.**
- For every ordinary line n1 = n0 = n and run 1's stops are run 0's reversed, so the layout is byte for byte today's `2 (n - 1)` / `2 n`: nothing about those lines changes (proof below).
- Fares keep the wiki's rule (wiki/read/fares.md, docs/track-and-service.md "Fares and the ledgers": base share plus rate on passenger-km). Each run's passenger-km is its loads times its own stretch km and fare scales.
- Nothing simpler: the zero comes from the store (the fold drops the return's loads unless `pl.n === stops.length`) and from five copies of the "both runs have n stops" test. Patching income alone (say, padding run 1 to n stops) would invent stretches that don't exist and leave the copies.
- New helper `game/lineRuns.ts` (`runsOf`, `figuresFit`, run offsets): run 0 = `l.stops` and `stopS[0]`; run 1 = `LineStats.backRun` (new, only for an asymmetric exact line, read from `TrackApi.line_back_run_stops` beside `stopS` in the same heavy read) or else `l.stops` reversed, as `scalesOf` and `shareParts` already take it, and `stopS[1]`.

## Split (agents.md "Size": all of it is about 240 min, so two tasks, plus one for the sim)
- **T-6879 (lands first, about 150 min, Astra):** the store, the helper, every length guard, and the money readers on both runs. Changing the layout and its guards must land together, or a guarded reader silently drops the line.
  - Still zero after it: nothing in fares. Left run 0 only (as today) for an asymmetric line with n1 != n0: the map's line loads and hover, the complex map, one rider's sample, the sleeper achievement; the Profit view spreads the return's fares over its route by length, not by stretch; the boarding account's input keeps today's shape (`packRiders`/`packArrivals` send run 1 only where n1 = n0), so the panel's riders still count run 0's alone.
- **New task A (after, about 90 min, Astra):** the "guards only" readers below read run 1 on its own stops (demandLayers, trackHover, ComplexMap, riderSample, OneRider, achievements, demandSteps' station counts), and `stretchMoney.ts#stretchMoneyOf` places run 1's fares on its own stretches.
- **New task B (needs its own planner, sim/):** the boarding account takes per-run stop counts, so the return's riders board, crowd and show in the panel's riders. Worth it: the panel undercounts these lines' riders and their return trains run empty.

## Production files (T-6879)
- `game/lineRuns.ts#*` (new); `game/moneyRules.test.ts#*`; `docs/track-and-service.md` "Exact stops".
- `workers/demandSums.ts#dayViewsOf#purposeDemand`: fold an asymmetric line's return always, run 1 after run 0, sized `n0 + n1`; `#packDays#unpackDays` size each line by its two runs (the folded layout's back line gives n1); `#foldedLayout` gives that count.
- `workers/demandCache.ts#toStored#fromStored` (`fits`) and `workers/demandClientCache.ts`: run 1's count where it differs (absent means n0, so every stored cache reads as today).
- `game/moneyRules.ts#incomeLine#basePart#lineGeo#scalesOf#lineBaseScale`: `figuresFit` replaces both tests; km and `from` per run from each run's own stops; the alightings' mean scale per run.
- `game/carryLoads.ts#carryLoads#lineLoadsFor` and `game/demand.ts#lineFiguresIn`: take the line's runs; figures that fit are returned as they are; carrying onto edited stops stays for lines whose runs match (an asymmetric line mid-edit keeps its last income, T-2793).
- `game/fareEstimate.ts#curveChange`, `game/stretchMoney.ts#stretchMoneyOf`, `game/pointsRules.ts#pointsLine`, `game/regionRules.ts#shareParts`: the helper, both runs on their own stops.
- Guards only (read run 0 at offset 0, unchanged): `map/demandLayers.ts#stretchDay#lineNumbers`, `map/trackHover.ts#dailyRiders`, `ui/inspector/ComplexMap.tsx#ridersAt`, `game/riderSample.ts#purposeWeights`, `ui/inspector/OneRider.tsx#OneRider`, `game/achievements.ts#longestRide#demandFiguresOf`, `workers/demandSteps.ts#localStep`, `game/boarding.ts#packRiders#packArrivals`, `workers/demandClientPublish.ts` (fresh lines, runs from the layout), `ui/LinesTab.tsx#LinesTab`, `ui/inspector/schedule.tsx#LevelName`.
- `backRun` added: `game/types.ts` (LineStats), `workers/protocolState.ts` (ClockLine), `workers/stateRowsParts.ts#readHeavy#lineRowOf`, `workers/clockSnapshot.ts#toWorld`, `game/money.ts#sameShape`.
- Docs: track-and-service.md "Exact stops" lists as left for later "two runs that share no order (demand packs them as two one-way lines)". New: drop it from that list and add "Two runs that share no order are packed by demand as two one-way lines and their figures kept per run, each run's riders paying on its own stretches (T-4897, T-6879)." No fare rule changes (the per-run reading is the only sane one of the rule already there); track-rules.md rows: 0 added, 0 removed.

## Readers of the run-shaped figures (owner: `demandSums.ts#dayViewsOf` writes them, `lineRuns.ts` says how they fit)
moneyRules.ts:124,126,138-140,178-180,301,311,354,380 | carryLoads.ts:24,51,58,61,76 | demand.ts:113 | fareEstimate.ts:61-67 | stretchMoney.ts:122-124,159,168-174 | pointsRules.ts:109-126 | regionRules.ts:89,99-110 | achievements.ts:359,542,545 | riderSample.ts:56 | demandLayers.ts:67,71,104-107 | trackHover.ts:64 | ComplexMap.tsx:33-34 | OneRider.tsx:51 | LinesTab.tsx:648 | schedule.tsx:331 | demandSteps.ts:31-33,65,86 | boarding.ts:24-37,47-55 | demandClientPublish.ts:357 | demandCache.ts:239,246,279 | demandClientCache.ts:191,337 | demandSums.ts:486-533,712-755,844,920,931.
Not readers: demandQueries.ts:195,1009,1056 and demandPack.ts (the solve's one-way lines, before the fold); TrainInspector.tsx/TrainStops.tsx (the renderer's account trips, already per run on `stopS`).

## Deletes
- The five copies of `stopS[0].length === n && stopS[1].length === n` (moneyRules.ts:126,301; stretchMoney.ts:159; fareEstimate.ts:61; pointsRules.ts:109) and regionRules.ts:99's half of it.
- The `2 * (n - 1)` fit tests in moneyRules.ts:124, carryLoads.ts:76, demand.ts:113, demandCache.ts:239, stretchMoney.ts:124 (now `figuresFit`).
- Both folds' `if (pl.n === stops.length)`; the "Left for later" clause above.

## What the player will see
A line on exact stops whose way back stops at a different number of stations earns fares on both runs instead of $0, its Profit row and money chart show them, and the Profit view's stretches turn from red to their real colour. Ordinary lines earn exactly as before. An exact line with the same number of stops each way but different stations may move a cent where its way back crosses into another fare city (run 1 now pays its own stops' scales). Not asked for: none.

## Proof, tests, run
- **Bug test first (about 10 min, on master):** `moneyRules.test.ts` gains an asymmetric line row (5 stops out, 4 back, `stopS` and loads sized per run); `incomeFor` gives it 0 on master. After: above 0, equal to its base share plus rate times each run's own passenger-km.
- **Symmetric lines unchanged:** the same test runs the file's existing symmetric rows on master first and pins their `incomeFor` and `baseTrips` figures; after the change they must be equal (exact, no tolerance).
- Done command: `node trainworld/checks/gates.mjs --change fix`, typecheck, `npm run test:ts --prefix trainworld/app src/game/moneyRules.test.ts` (all three allowed for the worker).
- **One game run** (`checks/play.mjs`, own Vite): a fresh Berlin game, a rail line of 5 or more stops laid the player's way, switched to exact stops, one intermediate stop removed on the way back only. Before (master): riders show, the line's fares $0 and Profit = minus running and upkeep. After: fares above 0, run 1's stretches in the Profit view not $0. If it doesn't reproduce in 2 runs, stop and report the shape needed.
- Changelog: one `--fix` item in the money area. No player strings.

## Plan check
1. VERDICT: simplest (store per run once, one fit helper; padding or repair would be more).
2. edit time ok: `runsOf` is per line, O(stops); `lineGeo`/`scalesOf` stay cached per line, run 1's stations join the key.
3. derived state: `LineStats.backRun` mirrors the sim, read in the same heavy read as `stopS`, nothing new to refresh.
4. visible: as asked.
5. limits: ok (no thresholds; equality with master's figure on symmetric lines).
6. gaps: none (no goal tag on T-6879; the account's return riders are new task B).
