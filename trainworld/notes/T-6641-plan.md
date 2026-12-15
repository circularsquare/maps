# T-6641 plan: achievements (and stars and goals) read one settled-figures signal

Written 12-15 against master e0bccf1e1 by p6641, after Neon's "redo simpler" on the first t6641 build
(artifacts/trainworld/review/T-6641-review.md). Paths are under `trainworld/app/src/` unless they start with `docs/`.
Nothing here was run.

**Settled 12-15 (orchestrator 11, from her ask a-2026-11-24-5 "Old figures while trips calculate: yes"):** while trips
are calculated after an edit, the achievement rings keep the last calculated figure, not a dash (the plan's dash is
replaced; about 10 more minutes). Achievements still count only the settled signal. Check gap folded (notes/T-6641-check.md item 5): in the `gameStamp`
effect, set `pub.settled = null` when the pool has failed (`this.failed`) before `showSettled()`, so a failed pool
never carries one save's settled figures into another.

## Simplest model and invariant
- **The demand client stores one thing: the newest whole final, with the network it is of** (`DemandClientPublish.settled`:
  that network's `svc` and the average day of the solve's own figures). Only the two places that make a whole final write
  it: `publish` at its final round (round `ROUNDS`, never rough: T-232) and `refreshDays` (the same final made again for
  other kinds of day). It takes `days` as `daysOf` returned them, **before** `withFocus` puts a zone refined aside back in.
- **One function makes it public**: `showSettled()` writes `settledDemand` (new, game/demand.ts) as that day when the
  stored network is the one demand holds (`latest()`) and no game load is waiting for its network (`gameLoadArmed()`),
  else null. Called after each write of `settled`, after demand takes a network (both branches of `submitNetwork`), and
  when a game load is armed (an effect on `gameStamp` in the client's constructor).
- **Invariant:** `settledDemand` is null, or the average day of the newest whole final of the network demand holds, in the
  game in hand. Nothing else writes it, so a refining round, a cluster's or the zone in view's round, an edit's steps or
  local result, new lines' first estimate, the side job's figures and a cached result can never reach it.
- **Readers judge only from it**: achievements' `demandFigures`, the profit effect's trigger and `metNow`'s old-save wait;
  and the stars and goals feed (`starsOf` in demandFeed.ts), which had the same fault (below). They keep
  `marketWaiting` (T-3699) on the settled day.
- **Why nothing simpler works:**
  - Today's rule, `mainDemandByDay[AVERAGE_DAY].view.final`, is derived from figures six writers change in place
    (`publishRefine`, `publishFocus`, `publishCluster`, `publishStep`, `publishNewLines`, `selectedRound`); each spreads
    `{ ...d.view }` and so keeps `final: true` on figures that are not final. Setting `final: false` in each is repair, and
    the next writer breaks it again.
  - Gating on progress flags (`demandUpdating`, `demandBehindFrom`, `refiningZone`, ...) was the failed build: round 0 of
    a zone refined aside still passed.
  - Keeping the last final across an edit (no `latest()` test) would judge the new network with the old one's figures: a
    line slowed past 12 hours earns Sleeper from riders solved at the old speed.

## The review's two failure-path cases, inside the model
- `fail()` leaves `demandBehindFrom` and `refiningZone` set: neither is read any more. `fail()` changes none of the rule's
  inputs: a failed pool takes no network (`submitNetwork` returns before `lastKey`), `marketComing` and
  `demandUpdating` go false so `marketWaiting` is false. **So the last settled figures keep counting after a failure,
  exactly as today.** `fail()` needs no edit.
- A refine pack that fails mid-relevel leaves no trace either: a relevel does not clear the signal. A coarse zone's
  whole final is a settled result (DECISIONS 2026-11-23, T-4117: stars and goals count coarse figures), and the fine
  figures arrive with the main pool's next whole final, which replaces it.
- **Nothing earnable today becomes unearnable.** What now waits: an edit's local result until its whole solve or the
  quiet refresh (T-2188, at most about 2 minutes idle plus the solve); a cached result at load until the load's own final
  (a cache can hold a local result, T-4260, or a stand-in's, T-4202); a pool that fails before any final of the network in
  hand earns nothing more until the game is reloaded, where today it judged an older network's or a cache's figures.
- A load of the same network (a reload of the same save, a side flip: `figuresKept`) gets its figures back the moment
  demand takes it: the same-key branch calls `showSettled()`, whose stored network is the one in hand.

## Not covered, on purpose
- An edit held by "Recalculate trips while paused" off, or for a moment by borders or station footprints loading, has not
  reached demand: the figures stay those of the network demand holds, as today. Not the reported fault, and closing it
  means a clear in `pauseHolds` and a restore when the edit is undone.

## What the player will see
Achievements, region stars and goals are earned only once trips are calculated for the network as built: never from the
first quick figures, a zone's refining rounds or a cached result. On weik's Singapore save, Transit city (20%) waits for
the figure that settles at about 14% and is not earned. Toasts that came during a calculation now come when it ends. In
the Achievements view, the rings of Cities served, Trips per day, Busiest station and Busiest line show "–" while
trips are calculated after an edit, as they already do while a game loads (they are the figures achievements are judged
on, unknown until then). No new text.

## Not asked for
- The rings' "–" during an edit's calculation is a side effect. I count it part of the fix; if she'd rather the rings
  keep the last calculated figure, that is a kept copy in achievements.ts, about 10 minutes. Ask Anita: while trips are
  being calculated after an edit, should the achievement rings show "–" or the last calculated figure?
- Idea, not built: a hover on a "–" ring, "Calculating trips".

## Changes
- **game/demand.ts**
  - New `settledDemand`, a signal of one `DayDemand` or null, with the invariant as its doc comment and its one writer named.
  - `mainDemandByDay`'s doc: what is kept reads it (money, the boarding account's riders, points); achievements, stars and
    goals read `settledDemand`.
- **workers/demandClientPublish.ts**
  - New field `settled` (`svc`, `day`) and method `showSettled()` (the rule above; peeks only).
  - `publish`: at a final, after `this.days` is set, keep `days[AVERAGE_DAY]` of the solve's own `days` (the `daysOf`
    result, not `withFocus`'s) with `s.svc` in `settled`, then `showSettled()`. Stale finals count (T-3699's wait stays
    in the readers).
  - `refreshDays`: the same after its `this.days = ...`.
- **workers/demandClient.ts**
  - Constructor: an effect on `gameStamp` that calls `pub.showSettled()`.
  - `submitNetwork`: `pub.showSettled()` in the same-key branch (before its `checkHold`) and after `send` in the new-key
    branch.
- **game/achievements.ts**
  - `demandFigures`: reads `settledDemand` instead of `mainDemandByDay[AVERAGE_DAY]`; keeps `marketWaiting`; drops the
    `final` test; its doc comment says so.
  - The profit effect (the one that sets `bestProfit`) and `metNow`'s old-save `settled`: `settledDemand`'s view instead
    of `mainDemandByDay`'s. Money is still the clock's 24-hour profit; only the re-ask follows settled results.
  - `mainDemandByDay` drops out of its imports.
- **game/demandFeed.ts** `attachDemandFeed`: `starsOf` and `starsWait` take `settledDemand`'s day; the riders, lines
  and rail sent stay `mainDemandByDay`'s. Same fault: `starsOf` sends each zone's `final`, which a refining zone inherits,
  and goalRules.ts `goalsDue` earns from it. With null it sends no rows, and nothing is earned until the next final.
- **docs/ui-panels.md** "Achievements", the Running bullet: demand figures come from the newest whole final of the
  network as built (never a zone's own round, a cluster's, an edit's local result or a cached result).
- **docs/demand-runtime.md** the side-job paragraph's "What is kept" sentence: achievements, stars and goals read the
  settled figures (`settledDemand`).

## Deletes
- `demandFigures`'s `!v?.final` test (every settled view is final).
- `mainDemandByDay` reads in achievements.ts (three) and the stars read in demandFeed.ts.
- The comment in `metNow` about "a cached result shown ahead of it", which no longer reaches the figures.

## Readers, from a search
| Thing | Reader (file:line) | Owner after |
|---|---|---|
| `mainDemandByDay` | achievements.ts:417, :603, :664 | moves to `settledDemand` |
| | demandFeed.ts:60 (`avg` for stars, `starsWait`) | moves to `settledDemand` |
| | demandFeed.ts:55, :102 (riders, lines, rail; stale check) | unchanged: running figures |
| | clockFeeds.ts:35, money.ts:123, points.ts:117, regionMoney.ts:34 | unchanged: running money and points, no judgement |
| | demandClientPublish.ts:97 | its writer, unchanged |
| `demandFigures` | achievements.ts:161 (Transfers world hover), :643 (`metNow`); ui/inspector/AchievementsView.tsx:19 (rings) | achievements.ts |
| `marketWaiting` | achievements.ts:420, demandFeed.ts:60 | demand.ts, unchanged |
| `figuresKept` | demandClient.ts:640 (writer), demandFeed.ts:58, :102 | unchanged |
| `settledDemand` (new) | achievements.ts (`demandFigures`, profit effect, `metNow`), demandFeed.ts (`starsOf`) | written only by demandClientPublish.ts `showSettled` |
| roughZones | checks/t4117-coarse-goals.mjs:35-37 asserts achievements.ts, goalRules.ts, clockClient.ts read none | still true |

## Edit time and derived state
- **Edit time ok.** `showSettled` is a few comparisons. `demandFigures` recomputes on settled results only, where today
  it recomputes on every round, cluster and step that lands: less work per edit, not more. No scan, no cache skipped.
- **Derived state: one.** `settledDemand` is derived from `settled`, `latest()` and `gameLoadArmed()` by `showSettled`
  alone, re-run at the three moments those change as listed. A same-value write is a no-op for a signal, so the
  same-key branch costs nothing. `settled` keeps one average day of the network before an edit until the next final:
  its Maps hold the same line and zone objects the shown figures held, so little memory beyond the Maps (not measured).

## Done command, fixture, budget
- Budget: "App logic": typecheck and one game run. No benchmarks, no unit test (the rule is four lines; the game run
  shows it).
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/t4117-coarse-goals.mjs` (seconds, no browser)
- Game run on the real save (T-007-real-nyc.save), the builder's own Vite: `node trainworld/checks/play.mjs start
  T-007-real-nyc.save --port <its port>`, then in `do` calls, reading the signals by importing `/src/game/demand.ts` in
  the page (the module the game uses on a Vite dev server):
  1. `wait.final()`: `settledDemand` is non-null and its view's version is the shown final's.
  2. An ordinary edit (a line's trains changed or a stop removed), then at once: `settledDemand` null while
     `mainDemandByDay`'s average-day view is non-null.
  3. `wait.final()`: `settledDemand` non-null again, with the new final's version.
  If a step does not show it in 2 runs, stop and report the step and the values.
- `node trainworld/checks/gates.mjs --change fix`
- Changelog: one item, area achievements with `--fix`: achievements, stars and goals are earned only once trips are
  calculated, never from early figures.

## Production files
- app/src/game/demand.ts#settledDemand#mainDemandByDay
- app/src/workers/demandClientPublish.ts#settled#showSettled#publish#refreshDays
- app/src/workers/demandClient.ts#constructor#submitNetwork
- app/src/game/achievements.ts#demandFigures#metNow#profitView
- app/src/game/demandFeed.ts#attachDemandFeed
- docs/ui-panels.md, docs/demand-runtime.md
- Read only: workers/demandAside.ts, game/loading.ts, game/goalRules.ts, workers/clockWorked.ts, ui/inspector/AchievementsView.tsx.

## Estimate and builder
- About 40 lines of code over five files and two doc sentences, then one game run on the real save (load and two finals,
  about 8 minutes).
- Similar finished work: Astra app-logic runs took 5-22 min (agent-tokens.jsonl, T-6272 7 min, T-6281 16 min, T-6315 22
  min); the first t6641 run took 7.5 min without a game run.
- **About 25 minutes. Builder: Astra** (app logic, no track work).

VERDICT: simplest
edit time ok
derived state: one (`settledDemand`, from `settled`, `latest()` and `gameLoadArmed()`, by `showSettled` only)
visible: earned only at a whole final; achievement rings show "–" during an edit's calculation (asked of her)
gaps: an edit held while paused (or for a moment by borders and footprints) keeps the old network's settled figures, as today
