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
- **`world`**, the page's world version `W` that matches this feed.
- **`seq`**, a counter that goes up with each post under the current `gameStamp` (feeds posted between `restart()` and setting `gameStamp` are dropped without reply).
- **`days[k]`**, for each kind of day whose figures changed:
  - `final`, `version` and `railTripsPerDay`
  - only the lines whose `LineDemand` object changed since the last post, plus `order`, as T-4284 does now
  - per line, only the fields the rules read: `ridersPerDay`, `boardings`, `loads`, `board`, `fareX`, `baseX`, `stops`, `tph`, `cars` and the solved fares
  - no `alight`, `arrive`, `stations` or `purposes`: `riders` keeps carrying those to the boarding account
- **`regionRail[k]`**, the points input: `railTripsByRegion(d)` (`points.ts:55`). It is the raw trips plus corridor rail by region, sent when `cities` or `intercity` change. It replaces sending the corridor arrays.
- **`starViews`**, the stars input: `[zone, splitTrain, final]` from the average day's `zoneViews` (`demand.ts:388`), which includes within-place market trips (`:369-376`). It is kept apart from `regionRail` so points never count within-place rail twice (`points.ts:75`).
- **`starsWait`**: `marketWaiting(mainDemandByDay[AVERAGE_DAY])` (`demand.ts:383`), sent whenever it changes.
- **`made[k]`**: `kindMade(k, awayNear, rushRun)` (`days.ts:110`), sent whenever it changes.
- **`pending`**: `[lineNum, first][]` for the lines `linesPending` marks `"change"`. `first` is the world version the line first became pending at. `lineFigures.ts` keeps it in a second map beside `since` (`:27`). It is set only when the line is not already pending and deleted wherever `since` is (`:36`, `:105`). `since` keeps its job in the release rule (`:35`) and stays on the page.

The `mainDays` merge stays in `demandClient`.

## 2. How each item moves

- **Pure rules.** These keep their bodies:
  - `incomeFor`, `incomeLine`, `ownMoney`, `baseTrips` and `basePart` (`money.ts:195-380`)
  - `regionMoney.ts`'s share functions
  - `dayPoints`, `pointsLine`, `regsOf`, `coverFor` and `assemble` (`points.ts:92-309`)

  The signals they read become one context argument (a zones counter, `placeAt`, terms, fares).
- **Worker inputs (finding 7).** The rules keep taking a `WorldView`. The worker builds its own with the page's converter `toWorld` (`workers/clockSnapshot.ts:497`, which the page calls at `clockClient.ts:948`). It runs that on each `ClockState` it builds (`clockMain.ts:532`, and the rows-only one at `:792`). Nothing is retyped onto `ClockLine`. Stage 1 checks that `clockSnapshot.ts`'s imports (`map/runRows`, `map/movePlan`) load in a worker, and times `take.toWorld` there on NYC.

Stage 1 also needs a module split before a worker can load the rules:
- `stopsById` lives in `game/world.ts`, which imports i18n and page modules.
- `points.ts` imports i18n and `loading`.

The rules and `stopsById` move to files a worker can load, and the page modules re-export them.

`worldDiff` gets its changed ids from the page's `noteStep` (`clockClient.ts:952`). Without them it walks every node on each state (`worldDiff.ts:233`). The worker passes the ids its own state build already knows. Stage 1 times `toWorld` and the diff together on NYC.
- **Stand-in and release (finding 1).** The worker applies the page's `pending` list, so every release path comes with it unchanged:
  - cluster results (`demandClientPublish.ts:654`) and side jobs (`demandAside.ts:318`)
  - `finalWorld` moving with no new figures (`demandClient.ts:864,868`, through `lineFigures.ts:122`)
  - `demandStopped` (`:124`) and the load reset (`:105`)
  - the `NO_SOLVE_MS` timer (`:115-117`)

  The early returns at `demandClient.ts:837,842` change no pending line, so nothing is sent for them.

  The `settledIncome` block moves into the worker with its rule unchanged: a held line is paid what it earned before it was first held, and keeps that through later edits (`clockFeeds.ts:66-71`). The worker can't take "the last entry before this feed" as the page does, because it remakes entries from its own world (`money.ts:213`) before the page's `pending` arrives, and `demandFeed` waits behind a follow-up. So:
- Each worked-out line entry is stamped with `min(worker version, feed W)`, so pre-edit figures processed on a newer worker world still qualify as the stand-in.
- A line in `pending` with `first = F` is paid the newest entry made on a version below F. If there is none (a line just loaded, or after `restart()`), it is paid its current entry, as the page does now.
- Entries are pruned only by what the page has said (`W` from `demandFeed.world`), never by count:
  - When a feed shows a line not pending at page world version W, every entry older than its newest one at or below W goes.
  - While a line is pending, the worker keeps only the stand-in and the newest entry.

Pending and figures travel in one message, so a line is never released before the figures that released it arrive. The signature rule (`lineFigures.ts:97`) stays on the page only.
- **What is paid versus what is shown.** The worker pays the held entries. `workedFigures` carries the worked-out ones. `lineCover` reads the worked-out weekday income.
- **Stars (findings 3, 4).** The worker runs `goalsDue` (`goalRules.ts:14`) on `starViews` against its own `cs.stars` and `cs.goals` whenever `starViews` or `starsWait` changes, and sets stars as `clock.worker.ts:939-952` does now. A market that fails (`demandClient.ts:765`) flips `starsWait` with no new figures, so the star is still given.
- **Holidays (finding 8).** The worker uses the page's `made[k]`, with `PLAIN_KIND` for a kind that wasn't made (`money.ts:164-169`, `points.ts:256-261`). It never uses its own holiday data, which loads late. `riders` keeps the page's `awaySoon` and `rushSoon` gate.
- **Zones (finding 5).** The fine outlines move into the worker. `placeAt` (`zones.ts:88-100`) loses its signal and runs in both places on `workers/cityReach.ts`'s loader, each with its own counter. That places stations (`listScope.ts:55`), edge midpoints (`regionMoney.ts:209-216,230`) and bus route pieces (`:161-180`). Until a place's outlines arrive, `placeAt` already falls back to `cityWithin` (`zones.ts:97`). A new station in that window gets the coarse zone, as on the page now, never "outside every zone". The page keeps its own copy for the map, the lists and `chargeShares`.

The page and the worker load outlines at their own moments. For a while, the page's build split (`chargeShares`) and the worker's upkeep shares can place the same track in different regions. This moves only region ledgers, never cash, and it ends once both have the place's outlines. Accepted. Stage 1's worker-load check adds `game/boundaries.ts` with `dataUrl` and `patientFetch`, and the NYC timing includes the outline load.
- **Achievements stay on the page.**

## 3. What comes back, and the score (finding 2)

The worker answers **every** `demandFeed` with a `workedFigures`. That includes feeds where no result changed and feeds with no lines: a feed that changes only `pending`, `starsWait` or `made`, or brings equal figures, still gets the stamps back. The worker also sends `workedFigures` unasked after every new worker world (covering edits that post no feed, e.g. `"build"`-pending new lines or non-solve track moves) and after any of its own input changes. It is never sent with the hourly money state.
- **Stamps:** `game`, `world`, `seq` and **`inputs`**. `inputs` is one worker counter, bumped whenever the worker changes an input of the sums by itself: fares and other money terms, run prices, zone outlines arriving. The money state also carries its current value. Count only `seq` feeds posted under the current `gameStamp`.
- **Per-line deltas with `order`:** as before. They are empty when nothing changed.

`moneyCaughtUp` is true when all three hold:
- `workedFigures.seq` equals the last `seq` posted.
- `workedFigures.world` has reached `moneyWorld`'s version.
- `workedFigures.inputs` is at least the money state's `inputs`.

The same three readers wait for it as before (`scoreSettled`, `editNote.ts:220`, `fareEstimate.ts:104`). This also fixes the ambiguous citation: the latch is `points.ts:392-395`.

**Trains charge split (Stage 3).** The worker does it, and the page's `chargeShares` carries `build` only. `heldCharges` (`clockState.ts`, `clockDemand.ts`) stores the line number alongside each held trains charge; when `chargeShares` arrives, the worker splits the held trains charge (`clock.worker.ts:992`) by the line's run shares on its own world for that edit. If the line was built in that edit, the worker works them out on the spot. `build` is the fallback only for a line that isn't running. The page's read at `regionMoney.ts:308` goes.

**Display readers accept a round trip's lag**, since none of them feeds money or a save: `profitEstimate.ts:59,68,84`, `stretchMoney.ts:69`, `today.ts:242`, `LineInspector.tsx:405`.

`moneyWorld` and `sameShape` stay, because `stretchMoney.ts:65` and the `main.ts:1098` probe still use `baseTrips` on the page.

## 4. Message size (finding 6)

Both directions send only lines whose objects changed. The worker keeps each line object until a newer one replaces it, so its per-line caches (`money.ts:208`, `points.ts:216-217`) still hit. Stage 2 measures these on NYC:
- the largest message each way, for one edit and one load (T-3803's was 2 MB)
- the bytes the worker holds for its copy of the figures

The Asia save is measured only if the brief names it. The old "about 50 lines left in `clockFeeds.ts`" estimate is withdrawn.

## 5. Load, rebuilt, game stamp

`restart()` (`clockMain.ts:729-748`) also clears the worker's figure copy, held entries and star inputs. `forgetSent` resets the page's delta bases, so the next post is a whole one. On `"rebuilt"` (`clockClient.ts:1171`, and the side flip at `clock.worker.ts:1046`), the page sets `gameStamp` first and calls `resendFigures` after it, so the whole feed carries the new game's stamp. Today the resend comes before the stamp. With stamped feeds, the worker would drop the whole feed, and income and points would stay at zero after a side flip or a rebuilt model with no new solve. Both directions drop a message from another game.

## 6. Protocol and follow-up order

- `protocolEdits.ts`: `income`, `regionShares`, `points` and `star` (489-502) go. `demandFeed` and `workedFigures` are added.
- `clockFollowUpOrder.ts`: `PASS_KINDS` (18) becomes `chargeShares` and `clock`. `waitsFollowUp` (25) adds `demandFeed` beside `riders`. `chargeShares` still passes ahead, now carrying only the build split.
- If T-5495 slice 1 lands first, this task removes 3 of its entries.
- The worker's sums run as a low-priority step after an edit is answered.

## 7. Stages and verification

1. **Pull out the rules, with no change in behaviour.** Add the context argument, make `placeAt` signal-free, and get `toWorld` running in a worker. Typecheck, and the DEV `checkPatches` checks pass.
2. **Worker alongside (DEV).** The page still pays. Once `moneyCaughtUp` is true, the page compares every value within `SNAP_CHECK` (1e-5 relative). That is the target everywhere: `BASE_SNAP` (`money.ts:358-366`) makes results depend on call history, so 1e-9 can't hold.
3. **Switch and delete.** Switch the worker to pay directly (no `?workerMoney=1` switch needed in Stage 2; run the cash and scenario checks below against the pre-switch build or before deleting the page bodies), move the trains charge split (`heldCharges` line tracking) to the worker, and delete the page bodies, `settledIncome`, the star effect, the idle callback, and `checkMerged` for income and points.

Runs, in the same build, page paying against worker paying, with the clock paused until `wait.final()` before each timed stretch:
- **NYC (`T-007-real-nyc.save`).** Values match after the final. Then over 3 game days, cash, the day and hour ledgers (fares, rides, points, every region) and `lineDays` match within 1e-5.
- **Edit a long line spanning two clusters.** Cash matches across the whole solve.
- **A small new game.** Ferries, a one-way line, fare zones, BRT, intercity off and 1 demand worker, then trips off.
- **Two countries or time zones.** This tests the per-line path (`clockMoney.ts:402-414`).
- **A second game in the same page, and a side flip.**
- **A line edited twice while held**, with the second edit after partial results of the first. It is paid its pre-edit income throughout.
- **An edit that changes only pending or the market gate, and a fare change with no new figures.** The score and the edit note still settle.
- **A no-feed edit** (a `"build"`-pending new line or a non-solve track move). `workedFigures` arrives for the new worker world and `scoreSettled` unlocks.
- **A market that fails after local finals** (`fail()` from the dev console). The star is still given.
- **Zone outlines arriving late.** A station built in a zone whose outlines aren't loaded yet.
- **Superholidays.** The clock 9-20 days before one, and again within 8 days.
- **Clock worker load.** 1 `edit_bench` NYC run.
- **Save checks.** Stars, goals and ledgers now come from new inputs. `boot-smoke` and `smoke.mjs` run at landing.

This goes past the "App logic" testing row, so the orchestrator sets the row in the brief.

## Open questions for Anita

- **Region ledgers:** while zone outlines load at different moments in the page and the clock worker, a new track's build cost can sit in a neighbouring region for a moment. Cash doesn't change. Is that OK? I'd say yes.
- **Score timing:** may the score on screen and on the boards update a moment after the trip figures, after an edit? I'd say yes. It never shows the old score as final.
- **Edit timing:** a changed line can be paid on its old figures moved onto its new stops until the page reports it pending. Stage 2 measures how long that wait is. Is that OK? I'd say yes.
- **Achievements:** do they stay on the page in T-5494? I'd say yes.

## Self-check against the review

- Finding 1: PASS. The page sends the version each line first became pending at. The worker pays the newest entry made before it and prunes only on the page's word, with no fixed count.
- Finding 2: PASS. Every feed gets a reply, the `inputs` counter covers what the worker changes by itself, the worker does the trains split, and display readers accept the lag.
- Finding 3 (market gate): PASS. `starsWait` is the real gate, sent whenever it changes.
- Finding 4 (`cities` mixing two figures): PASS. `regionRail` feeds points and `starViews` feeds stars.
- Finding 5: PASS. The coupling between the two outline loads is accepted, and `boundaries.ts` is in the stage 1 check.
- Finding 6 (message size): PASS for the design. The byte counts are measured in stage 2.
- Finding 7: PASS. The module split and the `worldDiff` ids are named as stage 1 work.
- Finding 8 (holidays): PASS. The worker uses the page's `made[k]`.
- Smaller points (game stamp, rebuilt resend order, cover, what comes back): PASS.

VERDICT: PASS (design revised for findings 1-8; the open questions wait for Anita)
