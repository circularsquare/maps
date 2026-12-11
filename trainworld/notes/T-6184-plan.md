# T-6184 plan: one estimate for a load, set once, only counted down

Read-only plan, 2026-12-11, written against master 665cd6bb0. Paths are under `trainworld/app/src/` unless they start
with `trainworld/`. Nothing was run. Measured sequence: artifacts/trainworld/scratch/v5826/samples.md (one cold load of
the boblovespi NYC day-506 save, `?new=1` then the file posted, 2 demand workers).

## Why the earlier fixes didn't reach her (read from the code)
Every fix since T-1195 changed one input of a figure that is re-derived from scratch on each 100 ms tick in
`DemandProgress.jobProgress` (game stage left + data stage left + solve left, each from its own model, then smoothed by
`nextLeft`). Each tick can pick a different source, so the figure jumps whenever the source changes. T-5826 removed one
source (the kept result's "download + 1.5 s") and made unproven units a floor-raiser; the other sources are untouched:
1. **The previous game's network sizes the new load.** Until the save's network reaches the pool, `this.h.latest()` is
   the last game's. `stops`, `sn` and `sameSize` read it, and `prior` is `sn?.size === 0 ? SOLVE_MS.base` (1000 ms) when
   that game was empty (the sample's 31.9 s "About 20 s left", solveLeft=1000), else `solveEstimate` of the last game's
   stops (a small game she had open gives seconds). A file has key "pending", so no remembered load guards it.
2. **The stations-ahead model counts a station as a stop and one zone** (T-5327, `aheadSize`): far under a solve that
   goes with the square of the stops.
3. **The network-in model is under on her machine**: `solveModelMs(1789, 5) x onWorkers` = 78.5 s against 126.1 s real
   (43.0 to 169.1 s), so "1 min" at 43 s. `pace.solve` corrects it only after a load of 10 s+ in that browser.
4. **Units replace it upward**: at 64.9 s the first units (189 s, not yet proven) win through `solveGuess`'s max: "3 min".
5. Each stage reports only its own time left while it is in hand (the game stage `GAME_MS` 4 s, then the data stage);
   the solve is added from a placeholder, so the first figure is a phase's own time.
The first card in the sample (0-18.9 s, "Loading city data 43% About 10 s left") is the `?new=1` new game play.mjs
opens before posting the file; she never sees it (a slot or a file she opens is one wait, `startGameWait`/
`holdForGameLoad`). The verdict reads the save's own card (`from=file`) only.

## Simplest model and invariant
- **Invariant: a game load has one stored figure, `job.end` (when its card is expected to go). The time left is
  `end - now`; the bar is `(now - since) / (end - since)`, never back, under 99% until done. `end` is set from the save's
  own information only, and after that only lowered, except once when it is spent with the load not done.**
- Set: at the pick, from this save's last full load in this browser (`lastWait(key).ms`, scaled to today's workers by
  the Cores slider's own rule, so the card and Settings' "a load takes about" agree). Else at the network's arrival:
  `now + data left (packs still to download and open, the existing per-item model) + solveModelMs(stops, zones) x
  onWorkers x pace.solve`. At the network's arrival a record whose `sameSize` no longer holds is replaced by that model.
  Until set: no time shown, bar at 0 (a first load, a few seconds: decode and network).
- Lowered: by proven units (`unitsBound(...).proven`): `end = min(end, now + units.ms)`. Unproven units are never read.
- Spent (`now >= end`, not done): `end = now + (units?.ms ?? 0.2 x elapsed)`, the one rise, and it only happens when the
  start was under.
- `pace.solve` becomes the one pace: (card end - network in) over the estimate made at network in at pace 1, from loads
  that ran their own solve past PACE_SOLVE_MS (T-3881 rule kept). A browser that has timed none uses FIRST_PACE = 1.6,
  measured on master (v5826: 126.1 s real against 78.5 s modelled). The lie: a fast browser's first load reads up to
  about twice long and ends with a jump to done (her "show the full load time then jump to done").
- **Why nothing simpler:** a floor on today's sum still re-derives per tick from five sources, so any source switch
  jumps; a blank until units are proven is T-4209's, which she rejected as "less optimistic" means a figure. Storing
  `end` once deletes the stage shares, the smoothing and the placeholders together.

## What the bar's figures pass through today, and what goes
| Piece | Where | This landing |
|---|---|---|
| Stage shares (`GUESS_SHARES`, `sharesOf`, `stagedFraction`, `StageMs`, `job.shares/modelled`) | loadBarCore, jobProgress | deleted |
| Per-stage time left (`GAME_MS`, `gameExp`, `dataExp`, `job.netAt/dataAt/modelData`, `pace.game/data`, `WaitRecord.stages`) | jobProgress, loadBarCore | deleted |
| Placeholders (`SOLVE_MS.base` on an empty last network, `solveEstimate(stops, true)` on a stale one, `aheadSize`) | jobProgress, demandClientPacks | deleted |
| Second worker-scaling rule for a record (`solveRate` on `was.demand`) | jobProgress | deleted; Settings' `scale` shared |
| Card's solve model per tick (`solveStage` on the card, `job.firstLand/solveRounds`, `solveGuess` on the card) | jobProgress | deleted (`later` measured from `s.roundAt` at the end) |
| Smoothing (`nextLeft` on the card, `job.left`) | jobProgress | deleted |
| Half-bar shift (`barPlace`/`guessShown` on the card, `job.anchor`) | jobProgress | deleted for the card (Ask Anita below) |
| Zones' and status tag's solve wait (`solveStage`, `solveGuess`, `nextLeft`, `barPlace`, `guessShown`, `GUESS_TOP`, `BAR_POWER`, `keepPlace`, `timeShare`, `STEP_CAP`, LAST_SOLVE, T-3882's stand-in) | zoneProgress, StatusTag | landing 2 |
A zone of the load in hand already copies the card (`job.best`); unchanged.

## Changes
- **game/loadBarCore.ts**: new pure `loadEnd(prev, {now, since, model, units, done})` holding the rules above (set,
  lower on proven, stretch when spent) and `loadShare(since, end, now)`; `FIRST_PACE`. `Pace` loses `data`, `game`;
  `WaitRecord` loses `stages`. Delete the pieces marked deleted above.
- **workers/demandProgress.ts** `LoadJob`: keep items, cities, startup, version, best, since, wait; add `end`, `netEst`
  (the network-in estimate at pace 1, for the pace). `jobProgress`: the done branch keeps its test and records
  (`rememberWait` without stages; `rememberPace` with `solve` from `netEst`, `later` from `s.roundAt`, `lateRate`
  as now); the running branch keeps the per-item download/open loop (data left), then `loadEnd`, `loadShare`, the
  stage text from three flags (network in, items loaded, solving). `barParts` keeps its debug role with `end`,
  `netEst`, `unitsMs`, `proven`. Non-game loads (a pan) take the same `end`, set when the job starts.
- **workers/demandClient.ts** `submitNetwork`: the carried fields become `best, since, end`.
- **workers/demandClientCores.ts**: export the whole-load scaling now local to `coresEstimate` (`loadOn(ms, from, to)`).
- **workers/demandClientMemory.ts** `coresEstimate`: use `loadOn`.
- **workers/demandClientPacks.ts**: delete `aheadSize`.
- **workers/demandTrace.ts** `loadOf`: `packsIn` from the step shown, not `j.dataAt`.
- **trainworld/checks/load-bar-model.mjs**: cases for `loadEnd`: a set estimate counts down with units unproven; proven
  units lower it and never raise it; spent, it rises once to the units' time; the share never goes back.
- **trainworld/docs/ui-panels.md** Loading: rewrite "The bar is three stages" and "Under the bar" as one estimate;
  "Every bar passes half" names the card as the exception.
- **trainworld/DECISIONS.md** Saves and performance: T-6184 (one stored estimate; FIRST_PACE and its lie); T-4347,
  T-5327 and the card part of T-4264 superseded.

## Deletes
```
loadBarCore.ts        GUESS_SHARES, GAME_MS, StageMs, stagedFraction, sharesOf, WaitRecord.stages, Pace.data, Pace.game
demandProgress.ts     LoadJob.anchor/shares/modelled/netAt/dataAt/pace/modelData/modelSolve/solveRounds/firstLand/left;
                      in jobProgress: was/stages, saveAhead, prior placeholders, solveStage + solveGuess on the card,
                      shares/parts/stagedFraction/barPlace, per-stage target, nextLeft
demandClientPacks.ts  aheadSize
demandClient.ts       anchor, shares in submitNetwork's carry
ui-panels.md          the three-stages bullet, the stage-by-stage "Under the bar" text, T-5327's stations sentence
```

## Readers, from a search
| Thing | Readers (file:line) | Owner after |
|---|---|---|
| `LoadJob` fields that go | demandProgress.ts:263-264, :277-288, :346, :352, :356, :371-372, :387, :389, :397-402, :409, :412, :422-427; demandClient.ts:657; demandTrace.ts:46 | demandProgress.ts `jobProgress` (`job.end`) |
| card's `fraction`, `leftMs` (`loadProgress`) | ui/LoadingScreen.tsx:112-113, :151; ui/StatusTag.tsx:334, :357; game/loading.ts:56, :173; demandProgress.ts:98, :146, :432; demandTrace.ts:43 | `jobProgress` |
| `lastWait`, `WaitRecord`, `sameSize` | loadBarCore.ts:61-75, :227; demandProgress.ts:343-345; demandClientMemory.ts:14, :814-815 | loadBarCore.ts |
| `loadPace` / `rememberPace` | demandProgress.ts:103, :172, :280-288, :346; demandLoadModel.ts:7, :62 (`lateRate`); demandClientSolve.ts:298 (`later`) | loadBarCore.ts |
| worker scaling of a load | demandProgress.ts:345, :351; demandClientMemory.ts:813, :818; ui/SettingsTab.tsx:494 (`loadMs`) | demandClientCores.ts `loadOn` |
| `solveGuess` | demandProgress.ts:109 (zones, stays), :383 (goes); StatusTag.tsx:103 (comment) | loadBarCore.ts |
| `aheadSize` | demandClientPacks.ts:65; demandProgress.ts:355 | gone |
| `GAME_MS`, `GUESS_SHARES`, `sharesOf`, `stagedFraction` | loadBarCore.ts:16-17, :39-49; demandProgress.ts:7, :284, :397, :401, :413 | gone |
| checks importing loadBarCore | trainworld/checks/load-bar-model.mjs:7 | |
No open launch lists these files (handoff.md, launches.jsonl: T-5826 landed).

## What the player will see
On her NYC save in a fresh browser: about 11 s of "Loading 0%" while the save is decoded and its network built, then
"About 2 min left" (126 s), counting down with the clock (1 min, 50 s, ... a few seconds), the bar filling with it, and
the card going with its bar full at about 137 s. If that machine runs slower than the estimate, the count reaches a few
seconds and is replaced once by the workers' own time. Reloading a save she has loaded before in this browser shows its
last full load from the first frame ("About 4 min left"), counting down, and a reload that uses its kept result jumps
to done a few seconds in. The figure never starts at seconds and grows. No new strings.

## Edit time and derived state
- **Edit time:** none: a few comparisons per 100 ms tick of a load; the per-item loop exists today. Nothing per edit.
- **Derived state:** less. `end` is the one stored figure, carried across the network's arrival in `submitNetwork`
  (the only place a job is rebuilt); eleven job fields and the stage records go.

## Production files
- `trainworld/app/src/game/loadBarCore.ts#loadEnd#loadShare#FIRST_PACE#Pace#loadPace#rememberPace#WaitRecord#GUESS_SHARES#GAME_MS#StageMs#stagedFraction#sharesOf`
- `trainworld/app/src/workers/demandProgress.ts#LoadJob#jobProgress`
- `trainworld/app/src/workers/demandClient.ts#submitNetwork`
- `trainworld/app/src/workers/demandClientCores.ts#loadOn`
- `trainworld/app/src/workers/demandClientMemory.ts#coresEstimate`
- `trainworld/app/src/workers/demandClientPacks.ts#aheadSize`
- `trainworld/app/src/workers/demandTrace.ts#loadOf`
- `trainworld/checks/load-bar-model.mjs`, `trainworld/docs/ui-panels.md`, `trainworld/DECISIONS.md`

## Done command, tests, fixture
- `node --experimental-strip-types trainworld/checks/load-bar-model.mjs`; `npm run check --prefix trainworld/app`;
  `node trainworld/checks/gates.mjs --change refactor`.
- Two sampled game runs (budget "Loading"; the orchestrator's builder runs them): copy
  artifacts/trainworld/scratch/v5826/sample.mjs and summ.mjs to the worker's scratch, point them at a master tree and at
  the change's tree (own ports), save `artifacts/trainworld/scratch/t6147/fetched/trainsworld-new-york-boblovespi-day-506.save`,
  one cold load each, same cores claim. Judge the `from=file` card only. Stop rule: on the change the shown time left
  never rises from its first figure to the card going unless the count was spent first, and its first figure is not
  under the real time left at that moment; master's run in the same session shows its rises (20 s, 1 min, 3 min).
  Verdict quoted against her words: no "a few seconds" before minutes.
- No perf_bench run: the load's work is unchanged.
- Changelog, one raw item, `--fix`, area loading: "The time left while a game loads starts at the whole wait and only
  counts down."

## Landing 2 (new task, after this one)
The solve still running after the card goes (zones T-421 released, a kept result's re-solve, T-3882) and the zones'
and status tag's bars read one figure the same way: `end` set from units once proven, else from the solve model, counted
down. Deletes `solveStage`, `solveGuess`, `timeShare`, `STEP_CAP`, LAST_SOLVE (`rememberSolve`, `solveEstimate`,
`FINAL_FACTOR`), T-3882's `pendingSince`, and with the edit waits `nextLeft`, `barPlace`, `guessShown`, `GUESS_TOP`,
`BAR_POWER`, `keepPlace`. About 90 min, Opus (zoneProgress and the StatusTag waits hold many cases).

## Estimate and builder
About 60-75 min, Sonnet (the calls are made here; mostly deletion plus one pure helper), with the two sampled runs.
Similar: T-5826 14.6 min, T-4347 23.7 min, T-4264 36.9 min (agent-tokens.jsonl); this rewrites more of `jobProgress`.

Ask Anita: the load card's bar would follow the clock against the one estimate, so it passes half on it (her 11-25
rule kept a guess at half). With the estimate starting at the whole wait, the bar can only sit near the end when the
machine runs slower than the estimate. OK to drop the half cap for the card? Keeping it costs one line.

VERDICT: simplest
