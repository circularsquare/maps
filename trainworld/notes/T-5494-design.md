I couldn't save the design anywhere: Write is turned off in this session, so the design below exists only in this message. Nothing was edited or run, and line numbers were checked against the current working tree.

# T-5494: fare income, points, region shares and stars worked out in the clock worker

## 1. Data flow now and proposed

**Now** the money loops through the page:
- Demand workers send results to `demandClient.ts:801` (`set days`), which fills the `mainDemandByDay` signal (`game/demand.ts:333`).
- Page computeds work out the money:
  - `incomeByDay` (`money.ts:159`, reads the page's `world` and `zonesLoaded`)
  - `lineShares` and `upkeepShares` (`regionMoney.ts`)
  - `fullPoints`, `lineCover` and `linePoints` (`points.ts:197-264`)
- `game/clockFeeds.ts` posts the results to the clock worker:
  - `income` (lines 56-103), with the `settledIncome` stand-in (49-79), which goes by `linesPending` (`lineFigures.ts:87-117`, a page `world.subscribe`)
  - `regionShares`, from an idle callback (108-125)
  - `points` (128-141)
  - `star` (149-159), held back while `marketWaiting`
  - `riders` (162-182)
- The worker's handlers (`clock.worker.ts:920-1014`) store these in `cs.*`, and `settle()` (`clockMoney.ts:421`) pays from them.

**Proposed:** demand workers → `demandClient` `set days` → one **`dayFigures`** message per kind of day, carrying plain demand data and no money → the clock worker works out income, shares, points and stars itself → `settle()` unchanged → the page reads the worker's per-line money back in the money state.
- What `dayFigures` carries:
  - `{day, world}`, where `world` is the version the figures were solved for
  - `railTripsPerDay`, `final`, `peakHourFactor`
  - per line: `ridersPerDay`, `boardings`, `loads`, `board`, `alight`, `arrive`, `fareX`, `baseX`, `stops`, `tph`, `cars`, `solvedFares`; plus `shareBoard`
  - `cities`: `[id, railTripsPerDay, final, splitTrain]` for each
  - `corridors`: `railFrom`, `railTo`, `longerRail`, `commuteRail`
  - `marketDue`
- It replaces `riders`. `packRiders` and `packArrivals` (`boarding.ts:31,55`) then run in the worker on the same data.
- On the saved-money path the page only passes demand data through: no money rule, effect, idle callback or stand-in.
- A direct demand-to-clock channel is out of scope. The merge that builds `mainDays` (local, market, cities, focus pool, cache, side jobs) lives in `demandClient`, and moving it off the page would be its own task.

## 2. How each item moves

- **Fare income.**
  - `incomeFor`, `incomeLine`, `ownMoney`, `baseTrips`, `basePart`, `lineGeo` and `scalesOf` (`money.ts:195-451`), plus `carryLoads`/`lineLoadsFor` (`demand.ts:129-141`), move to a signal-free `game/fareIncome.ts`.
  - Every input is passed in explicitly: lines, stats, fares, a station-to-zone lookup and the figures.
  - The worker calls it with its own lines (the rows `clockMain.ts:532` `buildState` already makes) and its own `fares`.
  - The page still calls the same functions for what-ifs (`stretchMoney.ts:99`, the `main.ts:1098` probe), so the rule stays in one place.
- **The `settledIncome` stand-in becomes a worker rule.**
  - When an edit is answered, any running line whose signature changed (`lineFigures.ts:97`: stops, tph, status, cars, fast, rounded round trip) is stamped with the current `version` (`clockMain.ts:35`).
  - Until a main-pool `dayFigures` with `world` at or past that stamp arrives, a line that was already running keeps its last income entry.
  - A new line is paid on its first figures, as T-4615 does now.
  - The page's `NO_SOLVE_MS` fallback (`lineFigures.ts:115`) becomes a `figuresCurrent{world}` note that `demandClient` sends when it sends demand no new network.
- **Region shares.** `regionMoney.ts` becomes pure functions in the same way. The worker works the shares out again when the figures, the network or the zones change, and calls `applyRunFactors()` itself (it is called from the handler at `clock.worker.ts:933` now). The idle callback goes.
- **Points.** `dayPoints`, `pointsLine`, `regsOf`, `railTripsOf`, `coverFor` and `assemble` (`points.ts:62-264`) become pure. `lineCover` reads the worker's `prices` and the run shares above.
- **Stars and goals.**
  - When an average-day `dayFigures` arrives with `marketDue` false, the worker runs `goalsDue` (`goalRules.ts:14`, already pure) on the cities.
  - It sets stars and goals exactly as `clock.worker.ts:939-952` does now, and the `star` message goes.
- **Achievements stay on the page.** `achievements.ts` is 693 lines that read UI state; they are saved but are not money. I'd make them a separate task if wanted.
- **Superholiday days** (`kindMade`, `awayNear`, `rushRun`) are worked out in the worker, which already has the holiday data and the clock (`clockState.ts:62-79`).

## 3. What gets deleted or shrunk

- **`clockFeeds.ts`:** the income, shares, points, star and riders effects go (lines 20-31 and 43-182), with `settledIncome`, the idle callback, `checkMerged` and most of `forgetSent`/`resendFigures`. What's left is the clock tick, `demandCosts` and transfers, about 50 lines.
- **`money.ts`:**
  - The rules move to `fareIncome.ts`.
  - `incomeByDay` becomes a reader of a new `MoneyState.lineMoney`, posted through `moneyPost`'s existing diff.
  - `moneyWorld` and `sameShape` (lines 119-153) go once nothing reads them.
- **`regionMoney.ts` and `points.ts`:** their computeds become readers of what the worker sends. The page readers stay as they are: `profitEstimate.ts:68,84`, `editNote.ts:172,205`, `fareEstimate.ts:104`, `account.ts:481`.
- **`protocolEdits.ts:486-502,512`:** `income`, `regionShares`, `points`, `star` and `riders` go; `dayFigures` and `figuresCurrent` are added.
- **`clock.worker.ts:920-952` and `1006-1014`:** replaced by one `dayFigures` handler.
- **T-5495:** `PASS_KINDS` (`clockFollowUpOrder.ts:18`) shrinks to `chargeShares` and `clock`, and `dayFigures` takes the place of `riders` at line 25. Its slice 1 can land before or after this; if before, this task deletes three of its entries.

## 4. Verification

Three stages:
1. Pull out the pure rules with no change in behaviour. Typecheck, and the existing DEV `checkPatches` checks still pass.
2. The worker works out all four alongside the page and compares in DEV against what the page still posts, within `SNAP_CHECK` (1e-5).
3. Switch over and delete the page side.

Parity on `T-007-real-nyc.save`:
- Load and wait for final figures. Read `incomePerHour`, `lineIncome`, `linePoints`, `lineShares`, stars and goals through `play.mjs`, before and after the switch. They should match to 1e-9 relative.
- Run 3 game days at a fixed rate and compare the cash, the day and hour ledgers (fares, rides, points, every region) and `lineDays`. Report any line that moves.
- Repeat on a small new game with ferries, a one-way line, fare zones, BRT, intercity off, 1 demand worker, and trips off.
- Save checks run in the tree. `boot-smoke` and `smoke.mjs` run at landing, by the orchestrator as CLAUDE.md says.

## Open trade-offs for Fable and Anita

- **Zone placement.** The page places stations with the fine zone outlines (`zones.ts:88` `placeAt`). The worker has only the coarse ones (`cityWithin`, `clockState.ts:65`), so region shares and fare scales could drift.
  - For exact figures, the page would send a `stationZones` table (station id to zone) whenever zone outlines arrive. That is data, not money, but it is one page input still on the path.
  - Moving the fine outlines into the worker is cleaner and bigger.
  - I'd send the table now.
- **Clock worker load.** The page's income, shares and points sums move into the worker that answers edits. They should run as a low-priority task after an edit is answered, with one NYC timing before the switch.
- **Edit timing.** The worker works from its current network; the page works from the network it last drew. At rest the figures are identical, but while an edit is being answered an hour can be paid on the new network a few game seconds earlier than now.

VERDICT (design grounded in code, figures unchanged at rest): PASS
VERDICT (fully one-way off the page): FAIL — demand results still reach the clock worker through `demandClient` on the page (as plain data), and zone placement needs a page-sent table unless the fine outlines move to the worker.

**For you** (Anita, via the orchestrator)

Questions
- For region placement, should the page send a station-to-zone table, or should the fine zone outlines move into the clock worker? I'd send the table now, which keeps NYC figures exact, and file the move separately.
- Should achievements stay on the page in T-5494? I'd say yes: they are saved but aren't money, and they read a lot of UI state.
