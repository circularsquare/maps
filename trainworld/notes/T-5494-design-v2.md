I couldn't save anything: Write is turned off in this session, so the revised note is only in this message, and nothing was edited or run. To apply it, replace the whole of `C:\Users\anita\projects\maps\trainworld\notes\T-5494-design.md` with the text between the two rules below. That also removes the stray first line the review flagged.

I checked every citation against the working tree, and `git status` shows no edits to these app files, so it matches master. The review's line numbers all hold. Four corrections to the old note:
- `moneyWorld` and `sameShape` can't be deleted, because the Profit view (`stretchMoney.ts:65`) reads them.
- `account.ts:481` reads `incomeByDay`, not the region or points computeds.
- `demandClient.ts` and `clockClient.ts` live in `workers/`, not `game/`.
- The `NO_SOLVE_MS` timer is at `lineFigures.ts:115-117`; the constant itself is at line 45.

---

# T-5494: fare income, points, region shares and stars worked out in the clock worker

Revised for the Fable review's findings 1-8 (`notes/T-5494-fable-review.md`). The rule behind every fix: **the page sends facts only it knows (demand figures, which lines are pending, the market gate, which holiday days are made). The worker sends back what it worked out from them, stamped with the inputs it used.** No money rule is kept in two places. No page reader pairs page figures with worker money made from older figures.

## 1. Data flow

**Now.**
- `set days` (`workers/demandClient.ts:801`) fills `mainDemandByDay` (`demand.ts:333`).
- Page computeds work out the money: `incomeByDay` (`money.ts:159`), `lineShares` and `upkeepShares` (`regionMoney.ts:46,222`), `fullPoints`, `lineCover` and `linePoints` (`points.ts:197-286`).
- `clockFeeds.ts` posts five messages:
  - `income` (56-103), with the `settledIncome` stand-in (49-91)
  - `regionShares`, from an idle callback (108-125)
  - `points` (128-141)
  - `star` (149-159)
  - `riders` (162-182)
- The worker stores these (`clock.worker.ts:920-952,1006-1014`), and `settle()` (`clockMoney.ts:421`) pays from them.

**Proposed.** One page effect posts **`demandFeed`**. It reads `mainDemandByDay`, `linesPending`, the market gate and the holiday kinds, so one signal batch gives one message. The worker works out income, shares, points, cover and stars, pays from them, and sends back **`workedFigures`**. `riders`, `transfers`, `demandCosts`, `chargeShares` and `clock` stay as they are.

What `demandFeed` carries:
- **`game`**, the page's game stamp. The worker drops another game's message, since line numbers repeat between games (`clockMain.ts:743-748`).
- **`seq`**, a counter that goes up with each post.
- **`days[k]`**, for each kind of day whose figures changed:
  - `final`, `version` and `railTripsPerDay`
  - only the lines whose `LineDemand` object changed since the last post, plus `order`, as T-4284 does now
  - per line, only the fields the rules read: `ridersPerDay`, `boardings`, `loads`, `board`, `fareX`, `baseX`, `stops`, `tph`, `cars` and the solved fares
  - no `alight`, `arrive`, `stations` or `purposes`: `riders` keeps carrying those to the boarding account
- **`regionRail[k]`**, the points input: `railTripsByRegion(d)` (`points.ts:55`). It is the raw trips plus corridor rail by region, sent when `cities` or `intercity` change. It replaces sending the corridor arrays.
- **`starViews`**, the stars input: `[zone, splitTrain, final]` from the average day's `zoneViews` (`demand.ts:388`), which includes within-place market trips (`:369-376`). It is kept apart from `regionRail` so points never count within-place rail twice (`points.ts:75`).
- **`starsWait`**: `marketWaiting(mainDemandByDay[AVERAGE_DAY])` (`demand.ts:383`), sent whenever it changes.
- **`made[k]`**: `kindMade(k, awayNear, rushRun)` (`days.ts:110`), sent whenever it changes.
- **`pending`**: `[lineNum, since][]` for the lines `linesPending` marks `"change"`. `since` comes from `lineFigures.ts:27`, which gets exported.

The `mainDays` merge stays in `demandClient`.

## 2. How each item moves

- **Pure rules.** These keep their bodies:
  - `incomeFor`, `incomeLine`, `ownMoney`, `baseTrips` and `basePart` (`money.ts:195-380`)
  - `regionMoney.ts`'s share functions
  - `dayPoints`, `pointsLine`, `regsOf`, `coverFor` and `assemble` (`points.ts:92-309`)

  The signals they read become one context argument (a zones counter, `placeAt`, terms, fares).
- **Worker inputs (finding 7).** The rules keep taking a `WorldView`. The worker builds its own with the page's converter `toWorld` (`workers/clockSnapshot.ts:497`, which the page calls at `clockClient.ts:948`). It runs that on each `ClockState` it builds (`clockMain.ts:532`, and the rows-only one at `:792`). Nothing is retyped onto `ClockLine`. Stage 1 checks that `clockSnapshot.ts`'s imports (`map/runRows`, `map/movePlan`) load in a worker, and times `take.toWorld` there on NYC.
- **Stand-in and release (finding 1).** The worker applies the page's `pending` list, so every release path comes with it unchanged:
  - cluster results (`demandClientPublish.ts:654`) and side jobs (`demandAside.ts:318`)
  - `finalWorld` moving with no new figures (`demandClient.ts:864,868`, through `lineFigures.ts:122`)
  - `demandStopped` (`:124`) and the load reset (`:105`)
  - the `NO_SOLVE_MS` timer (`:115-117`)

  The early returns at `demandClient.ts:837,842` change no pending line, so nothing is sent for them.

  The `settledIncome` block moves into the worker as it is, with one change. Each line keeps its last 3 worked-out entries, each stamped with the world version it was made on. A held line pays the newest entry made before its `since`. Pending and figures travel in one message, so a line is never released before the figures that released it arrive. The signature rule (`lineFigures.ts:97`) stays only on the page.
- **What is paid versus what is shown.** The worker pays the held entries. `workedFigures` carries the worked-out ones. `lineCover` reads the worked-out weekday income.
- **Stars (findings 3, 4).** The worker runs `goalsDue` (`goalRules.ts:14`) on `starViews` against its own `cs.stars` and `cs.goals` whenever `starViews` or `starsWait` changes, and sets stars as `clock.worker.ts:939-952` does now. A market that fails (`demandClient.ts:765`) flips `starsWait` with no new figures, so the star is still given.
- **Holidays (finding 8).** The worker uses the page's `made[k]`, with `PLAIN_KIND` for a kind that wasn't made (`money.ts:164-169`, `points.ts:256-261`). It never uses its own holiday data, which loads late. `riders` keeps the page's `awaySoon` and `rushSoon` gate.
- **Zones (finding 5).** The fine outlines move into the worker. `placeAt` (`zones.ts:88-100`) loses its signal and runs in both places on `workers/cityReach.ts`'s loader, each with its own counter. That places stations (`listScope.ts:55`), edge midpoints (`regionMoney.ts:209-216,230`) and bus route pieces (`:161-180`). Until a place's outlines arrive, `placeAt` already falls back to `cityWithin` (`zones.ts:97`). A new station in that window gets the coarse zone, as on the page now, never "outside every zone". The page keeps its own copy for the map, the lists and `chargeShares`.
- **Achievements stay on the page.**

## 3. What comes back, and the score (finding 2)

`workedFigures` is sent only when a result changes, never with the hourly money state.
- **Stamps:** `game`, `world` (the worker world version it used) and `seq` (the last `demandFeed.seq` it includes).
- **Per-line deltas, with `order`:** income per day (totals and lines), `lineShares`, `upkeepShares`, `linePoints` and cover, plus the `pointsBeforeCover` flag.

The page computeds become readers of it. A new computed, `moneyCaughtUp`, is true when `workedFigures.seq` equals the last `seq` posted and `workedFigures.world` has reached `moneyWorld`'s version. Three readers wait for it:
- `scoreSettled` (`points.ts:375-389`). Then `figures()` (`account.ts:467-489`) and the `lastFinal` latch (`:392-395`) never pair "solved" with the points and profit from before the edit.
- the settle step in `editNote.ts:220`
- `fareEstimate.ts:104`, which returns null until caught up

`moneyWorld` and `sameShape` stay, because `stretchMoney.ts:65` and the `main.ts:1098` probe still use `baseTrips` on the page.

## 4. Message size (finding 6)

Both directions send only lines whose objects changed. The worker keeps each line object until a newer one replaces it, so its per-line caches (`money.ts:208`, `points.ts:216-217`) still hit. Stage 2 measures these on NYC:
- the largest message each way, for one edit and one load (T-3803's was 2 MB)
- the bytes the worker holds for its copy of the figures

The Asia save is measured only if the brief names it. The old "about 50 lines left in `clockFeeds.ts`" estimate is withdrawn.

## 5. Load, rebuilt, game stamp

`restart()` (`clockMain.ts:729-748`) also clears the worker's figure copy, held entries and star inputs. `forgetSent` resets the page's delta bases, so the next post is a whole one. On `"rebuilt"` (`clockClient.ts:1171`, and the side flip at `clock.worker.ts:1046`), `resendFigures` posts a whole feed. Both directions drop a message from another game.

## 6. Protocol and follow-up order

- `protocolEdits.ts`: `income`, `regionShares`, `points` and `star` (489-502) go. `demandFeed` and `workedFigures` are added.
- `clockFollowUpOrder.ts`: `PASS_KINDS` (18) becomes `chargeShares` and `clock`. `waitsFollowUp` (25) adds `demandFeed` beside `riders`.
- If T-5495 slice 1 lands first, this task removes 3 of its entries.
- The worker's sums run as a low-priority step after an edit is answered.

## 7. Stages and verification

1. **Pull out the rules, with no change in behaviour.** Add the context argument, make `placeAt` signal-free, and get `toWorld` running in a worker. Typecheck, and the DEV `checkPatches` checks pass.
2. **Worker alongside (DEV).** The page still pays. Once `moneyCaughtUp` is true, the page compares every value within `SNAP_CHECK` (1e-5 relative). That is the target everywhere: `BASE_SNAP` (`money.ts:358-366`) makes results depend on call history, so 1e-9 can't hold. A DEV switch `?workerMoney=1`, removed in stage 3, makes the worker pay instead for the cash runs.
3. **Switch and delete** the page bodies, `settledIncome`, the star effect, the idle callback, and `checkMerged` for income and points.

Runs, in the same build, page paying against worker paying, with the clock paused until `wait.final()` before each timed stretch:
- **NYC (`T-007-real-nyc.save`).** Values match after the final. Then over 3 game days, cash, the day and hour ledgers (fares, rides, points, every region) and `lineDays` match within 1e-5.
- **Edit a long line spanning two clusters.** Cash matches across the whole solve.
- **A small new game.** Ferries, a one-way line, fare zones, BRT, intercity off and 1 demand worker, then trips off.
- **Two countries or time zones.** This tests the per-line path (`clockMoney.ts:402-414`).
- **A second game in the same page, and a side flip.**
- **A market that fails after local finals** (`fail()` from the dev console). The star is still given.
- **Zone outlines arriving late.** A station built in a zone whose outlines aren't loaded yet.
- **Superholidays.** The clock 9-20 days before one, and again within 8 days.
- **Clock worker load.** 1 `edit_bench` NYC run.
- **Save checks.** Stars, goals and ledgers now come from new inputs. `boot-smoke` and `smoke.mjs` run at landing.

This goes past the "App logic" testing row, so the orchestrator sets the row in the brief.

## Open questions for Anita

- **Zone outlines:** move them into the clock worker (as planned) or send a table from the page? I'd move them, since a table can't place edge midpoints or bus route pieces. The cost is a second copy of the outlines in memory, measured in stage 2.
- **Score timing:** may the score on screen and on the boards update a moment after the trip figures, after an edit? I'd say yes. It never shows the old score as final.
- **Edit timing:** just before the page reports an edited line as pending, the worker can pay that line on figures carried onto its new stops, for a few game seconds. OK? I'd say yes.
- **Achievements:** do they stay on the page in T-5494? I'd say yes.

## Self-check against the review

- Finding 1 (per-line release): PASS. The page's `pending` list travels with the figures, and the stand-in is picked by `since`.
- Finding 2 (board score): PASS. `moneyCaughtUp` gates `scoreSettled`, `editNote` and `fareEstimate`.
- Finding 3 (market gate): PASS. `starsWait` is the real gate, sent whenever it changes.
- Finding 4 (`cities` mixing two figures): PASS. `regionRail` feeds points and `starViews` feeds stars.
- Finding 5 (zones): PASS. The outlines move into the worker, with the `cityWithin` fallback while they load.
- Finding 6 (message size): PASS for the design. The byte counts are measured in stage 2.
- Finding 7 (adapter, 1e-9 target): PASS. `toWorld` runs in the worker, and 1e-5 is the target throughout.
- Finding 8 (holidays): PASS. The worker uses the page's `made[k]`.
- Smaller points (game stamp, rebuilt, cover, what comes back, stray line): PASS.

VERDICT: PASS (design revised for findings 1-8; the open questions wait for Anita)

---

**For Anita** (via the orchestrator)

Questions
- Zone outlines for region money (T-5494): move them into the clock worker, or have the page send a table? I'd move them; a table can't place track midpoints or bus route pieces. It costs a second copy of the outlines in memory.
- May the score on screen and on the boards update a moment after the trip figures, after an edit? I'd say yes, as long as it never shows the old score as final.
- After an edit, a changed line can be paid on its old figures, moved onto its new stops, for a few game seconds. OK? I'd say yes.
- Do achievements stay on the page in T-5494? I'd say yes.
