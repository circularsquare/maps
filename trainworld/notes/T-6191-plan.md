# T-6191 plan: every wait counts down to one stored end (T-6184 landing 2)

## Call after the replay stop rule (orchestrator 16, 12-11 17:25)
The t3599 replay failed the stop rule (3 of 35 samples off by over a third against master's 1; mean error 43% vs 32%) because the old recordings carry no `ranN`, so edit waits are never bounded there. Accepted: the change has 0 rises against master's 3, and her 12-11 words ask for exactly that ("the 'be less optimistic' still holds ... show the full load time then jump to done"; her complaint was "a few seconds left" jumping to "4 minutes left"). The held edge keeps master's `end + (end - held.sentAt)`. The builder finishes with the two sampled game runs (does the end drop once `ranN` bounds the units live?), the ui-panels.md bullets and the changelog.

Read-only plan, 2026-12-11, against master 6d61bddc4 (T-6184 landing 1 is b1f469016). Paths are under
`trainworld/app/src/` unless they start with `trainworld/`. Nothing was run. Revised after Neon's check
(notes/T-6191-check.md): all three findings held against the code and are folded in, marked "(check)".

## What still re-derives a time each tick (read from master)
- **The running solve** (`zoneProgress` -> `solveLeft`): `solveStage` from LAST_SOLVE's `solveEstimate`, then
  `solveGuess`, then `nextLeft`, which swaps the count in one step for an estimate over 1.4x it plus 10 s, or any 5 s+
  one under 5 s: her "a few seconds left, then 4 minutes left" is that rule. T-3882's kept-result wait the same, from
  `pendingSince`.
- **A zone's bar** outside the card: `zoneShare` of download, opening and solve shares rebuilt each tick, its hover
  `solveLeft` or raw `units.ms`. **The status tag**: `nextLeft` into `editShown`, its bar falling back to `workShare` or
  `demandStep`, other waits on a local `timeShare(kind)`. **Two calibrations**: LAST_SOLVE beside `pace.solve`.

## Simplest model and invariant
- **Invariant: every wait that shows a bar or a time left is one `Wait` (its `since`, one stored `end`, its bar place).
  Time left is `end - now`; the bar is `loadShare(since, end, now)` through `barPlace`, bounded only by proven units.
  `end` is set once from the best figure at hand when the wait begins, then only lowered by proven units, raised when
  spent (`loadEnd`, as landed) or by an event that adds work (`replace`: the network's arrival on the card, a held edit).**
- One helper does it: `tickWait(w, {now, model, units, replace})` in loadBarCore (`loadEnd`, `loadShare`, `barPlace`;
  returns fraction and time left). Nothing else works out a time left or a share.
- One solve model, `solveMs(stops, zones, workers, round)`: T-6184's fit (or `SOLVE_MS.base` for an empty network) on
  the workers running, times the round share `(1 + round x later) / (1 + HOLD_ROUND x later)` (`later` from
  `loadPace`); every model is then multiplied by `loadPace().solve`. LAST_SOLVE goes.
- **The half cap stays** (`barPlace`, `keepPlace`, `guessShown`, `GUESS_TOP`, `BAR_POWER`; her 12-11). TASKS.md's
  Context lists `barPlace` among the deletes; that is a slip, T-6184-plan's landing 2 keeps it. Orchestrator: fix the line.
- **Why nothing simpler:** deleting `solveStage` but keeping `nextLeft` keeps the jump (its rise is a rule); one end
  for the whole page can't work, since a zone's download, the solve and the tag's run of edits end at different times;
  a blank until units are proven is T-4209's, which she rejected; dropping the cap is her 12-11 no.

## The waits and their one owner each
| Wait | Store | since | Set from | Lowered by | Raised by |
|---|---|---|---|---|---|
| Load card | demandProgress `job` (`LoadJob` extends `Wait`) | pick | as landed | proven units | spent; network arrival |
| Running whole solve (barrier, not rough, published < ROUNDS) | DemandProgress `solveWait` (`Wait` + version) | `s.sentAt` | since + `solveMs(stops of s.svc, s.cities, n, ROUNDS)` x pace | `unitsBound(s, n, now, "all")` proven | spent |
| T-3882 kept result, its solve not sent | the same `solveWait`, version -1 | first tick | now + `solveMs(stops of net, solveNeed(net) size, n, ROUNDS)` x pace | none | spent |
| A zone loading outside the card | DemandProgress `zoneWaits` (replaces `zonePlaces`) | first tick listed | now + (`dataLeft` of its items + `solveMs(..., ROUNDS)` if `solveNeed` has it) x pace | covering solve's proven units once it is open | spent |
| Zones left after the card (T-421 `unsettled`) | none: they read `solveWait` (best, time left), as job zones read `job.best` | | | | |
| Status tag's solve wait (T-3868, across one edit's solve after another) | StatusTag `tagSolve` (`Wait` + view end) | as `solvingSince` | first figure: `solveLeft`'s time left, else `editLeftOf(..., part)` | that figure when bounded, never while an edit is held (check: those units measure only the running solve and would undo the held rise; master unbounds them, StatusTag.tsx:109) | spent; held edge: `end + (end - now)` |
| Status tag's other waits (map, data, bubbles, click) | StatusTag `tagWait` (replaces `tagPlace`, `waitSince`, `placeKind`) | the kind's start | since + the last such wait (local `lastWait` map), 3 s the first time | none | spent |

A -1 `solveWait` is adopted by the barrier solve sent for it (keeps since, end and place, takes the version), so the
kept-result wait and its solve are one wait. The tag's wait reads the solve wait's figure as its input; it is not a
copy: it outlives that solve when an edit is held behind it.

## Changes (deleted pieces are in Deletes)
- **game/loadBarCore.ts**: add `Wait` (`BarPlace` plus `since`, `end`) and `tickWait`; header comment: every wait.
- **workers/demandProgress.ts**: `LoadJob` extends `Wait`. `jobProgress`: `tickWait` replaces its three calls; the
  solve term is `solveMs` (HOLD_ROUND for a game load, READY_ROUND otherwise), every model times `pace.solve` (a game
  load's figure is unchanged: round share 1). New module function `solveMs`; `dataLeft` takes an item list.
  `zoneProgress`: `solveWait` publishes `solveLeft` (1 s dedupe kept); zones from `zoneWaits`, unsettled zones from
  `solveWait`; no `cardUp` case (a wait keeps its since under the card; its `clock` and `quietLoad` imports go,
  check); `moving` while any wait lives.
- **workers/demandLoadModel.ts**: model comment names `solveMs` and `pace.solve`.
- **demandClientPublish.ts** `publish`, **demandClient.ts** `constructor` and `checkHold`, **demandClientMemory.ts**
  `grow`, `shrink`: drop the `timeRest` block, `setSolveWaves` calls and the `zonePlaces` delete.
- **demandClientCores.ts** `Solve`: drop `roundFirstAt` (unread once `solveStage` goes) and its write in
  demandClientSolve.ts `receive`. `Solve.setupMs` and its writes stay (check: tools/perf_bench.mjs:436, :502 read it
  from `twDemand.log` for `work.setupMs`, :590); only `setupOf` goes.
- **game/demand.ts**: `workShare` goes; `WorkPart.unitMs` is then unread, a worker message field: left, named in the report.
- **ui/StatusTag.tsx**: `leftNow`, `shownLeft`, `afterChangeLeft` read `tagSolve`, `timedShare` is its fraction,
  `solveShare` has no fallback: while `demandUpdating` holds and `tagSolve` has no end yet it returns share 0,
  unbounded, so the bar sits at 0 rather than falling through to `tagWait` (check); the three reset effects reset `tagSolve`;
  `placeFor`, `trackWait` and the local `timeShare` fold into `tagWait`; `slowLine` reads its since; terrain's counted
  share stays a plain bounded `barPlace`.
- **trainworld/checks/load-bar-model.mjs**: drop the T-2552 round replay, the `zoneShare` and `solveGuess` sections;
  add: a `Wait` with no model has no end, bar 0, no time; a set wait counts down with unproven units never read and its
  bar at half or under; proven units then lower it and the bar runs from its place to the top, never back; a held
  `replace` raises it once and it counts down after.
- **trainworld/checks/t3599-replay.mjs**: replays the edit estimate through `loadEnd` (set at the first figure, lowered
  by bounded ones, `editLeftOf`) instead of `nextLeft`; header line to match.
- **trainworld/docs/ui-panels.md**: the edit hover's "never climbing by degrees" becomes the set-once rule (a held edit
  adds once); the tag bar loses its units-done and rounds fallbacks; the T-6184 Loading bullet becomes every wait's
  rule with the solve and zone models; "Under the bar" loses the `solveGuess` sentence.
- **trainworld/DECISIONS.md** Saves and performance: T-6191 (every wait one end; LAST_SOLVE folded into `pace.solve`;
  the lie below); T-1654's `nextLeft` and T-793's per-round re-measure superseded.

## Deletes
```
loadBarCore.ts       solveGuess, STEP_CAP, timeShare, nextLeft, JUMP_OVER, HOLD_RATE, WAVE_SLACK, LAST_WAVE,
                     QUICK_LAND, waveRatio, solveStage, zoneShare
demandProgress.ts    pendingSince, timeRest, zonePlaces, the LAST_SOLVE block in jobProgress, zoneProgress's
                     st/guess/ofUnits/unitsShare/cardUp/per-zone dl-open-solve rebuild
demandLoadModel.ts   LAST_SOLVE, SolveRecord, lastSolve, rememberSolve, GUESS_STOPS, solveEstimate, solveModel,
                     SOLVE_MS.perStop, FINAL_FACTOR, solveWaves, setSolveWaves, setupOf
demandClientCores.ts Solve.roundFirstAt (and its write); Solve.setupMs stays for perf_bench (check)
demand.ts            workShare, UNIT_MS
StatusTag.tsx        editShown, solvingSince, solvePlace, tagPlace, placeFor, placeKind, trackWait, waitSince,
                     local timeShare, solveShare's workShare and demandStep fallbacks
browser storage      "anitabuilder-load-solve" (no longer read; left in place, as T-6184 left the old pace key)
```

## Readers, from a search
| Thing | Readers (file:line) | Owner after |
|---|---|---|
| `solveLeft` | game/loading.ts:469; workers/demandProgress.ts:96, :116, :117; ui/StatusTag.tsx:77, :102, :106 | DemandProgress `solveWait` |
| `zonePlaces` | demandProgress.ts:78, :126-128, :189; workers/demandClient.ts:498 | `zoneWaits` |
| `pendingSince`, `timeRest` | demandProgress.ts:76, :80, :109-113, :293; workers/demandClientPublish.ts:313-316 | gone |
| LAST_SOLVE (`rememberSolve`, `solveEstimate`, `FINAL_FACTOR`) | demandLoadModel.ts:98-144; demandProgress.ts:10, :94, :111, :163, :169, :291-292, :325; demandClientPublish.ts:43, :316 | gone (`solveMs` x `pace.solve`) |
| `solveStage`, `solveGuess`, `STEP_CAP`, `timeShare`, `zoneShare` | loadBarCore.ts:26-39, :111-163, :207-210; demandProgress.ts:7, :94, :100, :157, :163, :173; trainworld/checks/load-bar-model.mjs:7, :34, :59-63, :133-144 | gone |
| `nextLeft` | loadBarCore.ts:94; demandProgress.ts:104, :112; StatusTag.tsx:11, :111; load-bar-model.mjs:35, :145; trainworld/checks/t3599-replay.mjs:2, :11, :37 | gone (`loadEnd`) |
| `solveWaves`, `setSolveWaves` | demandLoadModel.ts:106-108, :142; demandProgress.ts:94, :163; demandClient.ts:96, :257; workers/demandClientMemory.ts:24, :582, :730 | gone |
| `setupOf`, `Solve.roundFirstAt` | demandLoadModel.ts:51; workers/demandClientCores.ts:242; workers/demandClientSolve.ts:665 | gone |
| `Solve.setupMs` (check) | demandClientCores.ts:249; demandClientSolve.ts:216, :270, :667; demandAside.ts:861; demandClientCache.ts:221; trainworld/tools/perf_bench.mjs:436, :502 | stays, unchanged |
| `workShare`, `UNIT_MS` | game/demand.ts:403-415; StatusTag.tsx:6, :247 | gone |
| `loadEnd`, `loadShare`, `barPlace` (now through `tickWait`) | demandProgress.ts:331-333; StatusTag.tsx:374; load-bar-model.mjs:7 | loadBarCore.ts `tickWait` |
| `LoadJob` best/anchor/since/end | demandClient.ts:657 (`submitNetwork` carry) | `Wait` |
| `SOLVE_MS` | demandLoadModel.ts:87, :103; demandProgress.ts:325 | `solveMs` (base only) |
Unchanged: `zoneLoads`/`zoneSteps` readers (map/zoneLoading.ts:144-181, StatusTag.tsx:54-77, demandTrace.ts:54-56).

## What the player will see
After the card goes on her New York save, the status tag's hover ("Trips in 5 cities being recomputed…") starts at
the solve's whole expected time and counts down; it no longer reads a few seconds and then minutes. A zone still
loading on the map counts down from its first figure, its download and the calculation after it in one time. After
an edit, "Calculating trips after your change…" starts at its first figure, drops when the workers prove their pace,
and grows once when a newer edit has to wait behind it. A city opened by a pan can read longer than it takes ("About
1 min left" for a quick one) and then jump to done: the one model is the whole game's solve, her "show the full time
then jump to done". The tag's bar sits at empty until there is a figure (a second or two) instead of moving on units
done. Bars keep the half-way cap. No new strings.

## Edit time and derived state
- **Edit time:** none. A few comparisons per wait per 100 ms tick or tag render; `dataLeft` runs once when a zone's
  wait starts, over its one or two items. Nothing per edit or preview, no scan.
- **Derived state:** less. Each wait stores one end; the LAST_SOLVE record, `timeRest`, `solveWaves`,
  `Solve.roundFirstAt`, `pendingSince` and the tag's five loose variables go. Nothing to keep in sync: the tag's wait takes the
  solve wait's figure as input each render.

## Production files
- `trainworld/app/src/game/loadBarCore.ts#Wait#tickWait#solveGuess#STEP_CAP#timeShare#nextLeft#JUMP_OVER#HOLD_RATE#WAVE_SLACK#LAST_WAVE#QUICK_LAND#waveRatio#solveStage#zoneShare`
- `trainworld/app/src/workers/demandProgress.ts#LoadJob#DemandProgress#zoneProgress#jobProgress#dataLeft#solveMs`
- `trainworld/app/src/workers/demandLoadModel.ts#LAST_SOLVE#lastSolve#rememberSolve#solveEstimate#solveModel#SOLVE_MS#FINAL_FACTOR#solveWaves#setSolveWaves#setupOf#GUESS_STOPS`
- `trainworld/app/src/workers/demandClientPublish.ts#publish`
- `trainworld/app/src/workers/demandClient.ts#constructor#checkHold`
- `trainworld/app/src/workers/demandClientMemory.ts#grow#shrink`
- `trainworld/app/src/workers/demandClientCores.ts#Solve`
- `trainworld/app/src/workers/demandClientSolve.ts#receive` (demandAside.ts and demandClientCache.ts dropped: check)
- `trainworld/app/src/game/demand.ts#workShare#UNIT_MS`
- `trainworld/app/src/ui/StatusTag.tsx#leftNow#shownLeft#afterChangeLeft#timedShare#solveShare#placeFor#trackWait#timeShare#slowLine#StatusTag`
- `trainworld/checks/load-bar-model.mjs`, `trainworld/checks/t3599-replay.mjs`, `trainworld/docs/ui-panels.md`, `trainworld/DECISIONS.md`
- **Overlap with t6180**: `trainworld/docs/ui-panels.md` (other bullets) and `changelog/next.json` (via `changelog.py`);
  no code file (its loading.ts, LoadingScreen.tsx, StartMenu.tsx are only read here). Launch after it lands.
  t5900, t6150, t6171, t6179 touch none of these files.

## Done command, tests, fixture
- `node --experimental-strip-types trainworld/checks/load-bar-model.mjs`; `npm run check --prefix trainworld/app`;
  `node trainworld/checks/gates.mjs --change fix`.
- `node trainworld/checks/t3599-replay.mjs T-007-real-nyc.json nyc2.json` (recordings in artifacts/trainworld/t3599/)
  on a master tree and on the change, same session. Stop rule: the change's shown time never rises inside a wait
  unless it was spent or a held edit began, and its "off by more than a third" count is no higher than master's
  printed in the same session.
- Two sampled game runs (budget "App logic", plus master's run beside it as landing 1 had): copy
  artifacts/trainworld/scratch/t6184/sample.mjs and summ.mjs to the worker's scratch, add the status tag's hover
  (`data-tip`) and each `zoneSteps` time left to each sample, run past the solve's final; her save
  artifacts/trainworld/scratch/t6147/fetched/trainsworld-new-york-boblovespi-day-506.save, cold, Auto, same cores
  claim, own ports. Stop rule: on the change, from the card going to the final, the tag's and every zone's time left
  never rise unless the count reached "A few seconds left" first; master's run in the same session shows what it did.
- Changelog, one raw item, `--fix`, area loading: "The time left for calculating trips and for cities still loading
  starts at the whole wait and only counts down."
- No perf_bench: the load's work is unchanged.

## Estimate and builder
About 60-75 min, Opus (per the task). Similar: T-6184's build 14.1 min (Sonnet, +161/-209, one function); T-4264, the
half cap across card, tag and zones, 36.9 min (Opus). This touches all three bars and two checks, mostly deleting;
the sampled runs and the replay are about 15 min of it. One landing.

VERDICT: simplest
