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
  `end - now`; the bar's fraction is `(now - since) / (end - since)`. `end` is set from the save's own information only,
  and after that only lowered, except once when it is spent with the load not done.**
- **The bar keeps the half-way cap** (her 12-11 answer, notes/T-6184.md: no 90% when only 10% of the time has passed).
  The fraction goes through `barPlace(job, fraction, bounded)` unchanged (T-4264): `bounded` is that same fraction once
  the units are proven, else null, so a guess shows at most half and never goes back.
- Set: at the pick, from this save's last full load in this browser (`lastWait(key).ms`, scaled to today's workers by
  the Cores slider's own rule, so the card and Settings' "a load takes about" agree). Else at the network's arrival:
  `now + data left (packs still to download and open, the existing per-item model) + solveModelMs(stops, zones) x
  onWorkers x pace.solve`. At the network's arrival a record whose `sameSize` no longer holds is replaced by that model:
  `loadEnd` takes an explicit `replace` input for this one event, since otherwise it only lowers a set `end`.
  Until set: no time shown, bar at 0 (a first load, a few seconds: decode and network).
- Lowered: by proven units (`unitsBound(...).proven`): `end = min(end, now + units.ms)`. Unproven units are never read.
- Spent (`now >= end`, not done): `end = now + (units?.ms ?? 0.2 x elapsed)`, the one rise, and it only happens when the
  start was under.
- `pace.solve` becomes the one pace: (card end - `netEst.at`) over `netEst.ms` (the network-in estimate at pace 1 and
  when it was made), from loads that ran their own solve (T-3881 guard, replacing `job.solveRounds`: `ofJob && needsSolve
  && !this.h.cache.cacheShown()` and `netEst` set) with `end - netEst.at > PACE_SOLVE_MS`. Stored under a new key,
  `anitabuilder-load-pace-v2` (as T-3881 did for LAST_WAIT): old records hold `solve` under the old meaning, often 1 from
  short loads, which would skip FIRST_PACE; `loadPace`'s validity test drops `data > 0 && game > 0`. `later` is measured at
  the end from the rounds of the solve that ended the card: `s.clusterRes?.get(s.ahead.key)?.roundAt` when a cluster
  solved ahead did, else `s.roundAt`. A browser that has timed none uses FIRST_PACE = 1.6,
  measured on master (v5826: 126.1 s real against 78.5 s modelled). The lie: a fast browser's first load reads up to
  about twice long and ends with a jump to done (her "show the full load time then jump to done").
- **Why nothing simpler:** a floor on today's sum still re-derives per tick from five sources, so any source switch
  jumps; a blank until units are proven is T-4209's, which she rejected as "less optimistic" means a figure. Storing
  `end` once deletes the stage shares, the smoothing and the placeholders together.

## Counting from the first frame (her 12-11 18:05, 18:08): not on a first load, yet
She asked for a count from the first frame only where the page can tell the open is going fine, else 0% as now.
- **Already counting from the first frame:** a save this browser has loaded in full before (its record, above), the
  case she reloads most. That needs no new signal.
- **Signals in the open path today:** the clock worker's `loadStep` messages (clock.worker.ts "saves in the browser",
  "reading the save"; clockSaveOpen.ts `openSave` "decoding the save", "kept trips' key"; clockGround.ts `openNetwork`
  "world water, terrain index and water masks", "network into the track model", "terrain under the network", "network
  open"), `stationsAhead` once decoded, `loaded`, and the packs' download bytes. The page records them only as "still
  moving" (`noteClockStep`, `markAlive`). The watchdog fails a load after 180 s with none (`QUIET_MS` in
  ui/LoadingScreen.tsx; 600 s once a bar is up).
- **Not enough to tell "fine" from "going wrong" early:** a step has no expected time, and nothing known at the pick
  predicts one. The save's bytes don't: two New York saves with about the same stops (1,756 and 1,789) are 75 KB
  (T-007) and 277 KB (boblovespi), and Belgrade at 324 KB loads in 700-1,285 s against about 140 s. A count from bytes
  calibrated on her save would give Belgrade about 160 s, the "seconds, then grows" fault again. `stationsAhead`
  (seconds in) has stations, not stops, so it is under on a stop-heavy save, as T-5327 was. The open's failures (memory,
  a worker that hangs) show only as silence, which the 180 s watchdog already handles.
- **So the plan keeps "Loading 0%" with no time until the network arrives** (about 11 s on her save) for a save this
  browser hasn't loaded before. What would make an earlier count honest: the decode step sending the save's stop count
  (no WASM function counts a save's line stops today, `save_stations` is the nearest), then `end` at decode from the
  same model. That is a follow-up (a Rust function plus one message field), worth it only if the 11 s still bothers
  her after this lands.

## What the bar's figures pass through today, and what goes
| Piece | Where | This landing |
|---|---|---|
| Stage shares (`GUESS_SHARES`, `sharesOf`, `stagedFraction`, `StageMs`, `job.shares/modelled`) | loadBarCore, jobProgress | deleted |
| Per-stage time left (`GAME_MS`, `gameExp`, `dataExp`, `job.netAt/dataAt/modelData`, `pace.game/data`, `WaitRecord.stages`) | jobProgress, loadBarCore | deleted |
| Placeholders (`SOLVE_MS.base` on an empty last network, `solveEstimate(stops, true)` on a stale one, `aheadSize`) | jobProgress, demandClientPacks | deleted |
| Second worker-scaling rule for a record (`solveRate` on `was.demand`) | jobProgress | deleted; Settings' `scale` shared |
| Card's solve model per tick (`solveStage` on the card, `job.firstLand/solveRounds`, `solveGuess` on the card) | jobProgress | deleted (`later` measured from `s.roundAt` at the end) |
| Smoothing (`nextLeft` on the card, `job.left`) | jobProgress | deleted |
| Half-bar shift (`barPlace`/`guessShown` on the card, `job.anchor`) | jobProgress | kept (her 12-11), fed by the one fraction |
| Stage names (`STAGES`, `stageInHand(done: StageMs)`) | loadBarCore, jobProgress | deleted; the step from three flags |
| Zones' and status tag's solve wait (`solveStage`, `solveGuess`, `nextLeft`, `barPlace`, `guessShown`, `GUESS_TOP`, `BAR_POWER`, `keepPlace`, `timeShare`, `STEP_CAP`, LAST_SOLVE, T-3882's stand-in) | zoneProgress, StatusTag | landing 2 |
A zone of the load in hand already copies the card (`job.best`); unchanged.

## Changes
- **game/loadBarCore.ts**: new pure `loadEnd(prev, {now, since, model, units, done})` holding the rules above (set,
  lower on proven, stretch when spent, `replace` at the network's arrival) and `loadShare(since, end, now)`;
  `FIRST_PACE`; `LOAD_PACE` key to `-v2`. `Pace` loses `data`, `game`; `WaitRecord` loses `stages`. Delete the pieces
  marked deleted above.
- **workers/demandProgress.ts** `LoadJob`: keep items, cities, startup, version, best, anchor, since, wait; add `end`,
  `netEst: {at, ms}`. `jobProgress`: the done branch keeps its test; its records use the guard and timestamps above
  (`rememberWait` without stages; `rememberPace` with `solve` from `netEst`, `later` from the card's rounds, `lateRate`
  as now); the running branch keeps the per-item download/open loop (data left), then `loadEnd`, `loadShare`,
  `barPlace`, the step text from three flags (network in, items loaded, solving). `barParts` keeps its debug role with `end`,
  `netEst`, `unitsMs`, `proven`. Non-game loads (a pan) take the same `end`, set when the job starts.
- **workers/demandClient.ts** `submitNetwork`: the carried fields become `best, anchor, since, end`.
- **workers/demandClientCores.ts**: export the whole-load scaling now local to `coresEstimate` (`loadOn(ms, from, to)`).
- **workers/demandClientMemory.ts** `coresEstimate`: use `loadOn`.
- **workers/demandClientPacks.ts**: delete `aheadSize`.
- **workers/demandTrace.ts** `loadOf`: `packsIn` from the step shown, not `j.dataAt`.
- **trainworld/checks/load-bar-model.mjs**: cases for `loadEnd`: a set estimate counts down with units unproven; proven
  units lower it and never raise it; spent, it rises once to the units' time; `replace` sets it either way; through
  `barPlace`, an unproven fraction of 0.9 shows at most half.
- **trainworld/docs/ui-panels.md** Loading: rewrite "The bar is three stages" and "Under the bar" as one estimate;
  "Every bar passes half" stays as it is.
- **trainworld/DECISIONS.md** Saves and performance: T-6184 (one stored estimate; FIRST_PACE and its lie; the half cap
  kept, her 12-11); T-4347 and T-5327 superseded.

## Deletes
```
loadBarCore.ts        GUESS_SHARES, GAME_MS, StageMs, STAGES, stageInHand, stagedFraction, sharesOf, WaitRecord.stages,
                      Pace.data, Pace.game, the "anitabuilder-load-pace" key
demandProgress.ts     LoadJob.shares/modelled/netAt/dataAt/pace/modelData/modelSolve/solveRounds/firstLand/left;
                      in jobProgress: was/stages, saveAhead, prior placeholders, solveStage + solveGuess on the card,
                      shares/parts/stagedFraction, per-stage target, nextLeft
demandClientPacks.ts  aheadSize
demandClient.ts       shares in submitNetwork's carry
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
| `STAGES`, `stageInHand`, `StageMs` | loadBarCore.ts:10, :12, :52; demandProgress.ts:431-432 | gone (`Stage` and `STAGE_TEXT` stay) |
| `LOAD_PACE` key | loadBarCore.ts:78, :88 | loadBarCore.ts (`-v2`) |
| checks importing loadBarCore | trainworld/checks/load-bar-model.mjs:7 | |
No open launch lists these files (handoff.md, launches.jsonl: T-5826 landed).

## What the player will see
On her NYC save in a fresh browser: about 11 s of "Loading 0%" with no time while the save is decoded and its network
built (as today: nothing known before then predicts the wait, so a figure there could be far too low), then
"About 2 min left" (126 s), counting down with the clock (1 min, 50 s, ... a few seconds), and the card going with its
bar full at about 137 s. The bar keeps the half-way cap: while the estimate is a guess it moves slowly (about a sixth
at half the time, half at nine tenths), and once the workers' units are proven it runs from there to the top with the
time left. If that machine runs slower than the estimate, the count reaches a few
seconds and is replaced once by the workers' own time. Reloading a save she has loaded before in this browser shows its
last full load from the first frame ("About 4 min left"), counting down, and a reload that uses its kept result jumps
to done a few seconds in. The figure never starts at seconds and grows. No new strings.

## Edit time and derived state
- **Edit time:** none: a few comparisons per 100 ms tick of a load; the per-item loop exists today. Nothing per edit.
- **Derived state:** less. `end` is the one stored figure, carried across the network's arrival in `submitNetwork`
  (the only place a job is rebuilt) with `best` and `anchor`; ten job fields and the stage records go.

## Production files
- `trainworld/app/src/game/loadBarCore.ts#loadEnd#loadShare#FIRST_PACE#Pace#LOAD_PACE#loadPace#rememberPace#WaitRecord#GUESS_SHARES#GAME_MS#StageMs#STAGES#stageInHand#stagedFraction#sharesOf`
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

## Landing 2 (T-6191, after this one)
The solve still running after the card goes (zones T-421 released, a kept result's re-solve, T-3882) and the zones'
and status tag's bars read one figure the same way: `end` set from units once proven, else from the solve model, counted
down, through `barPlace` (the half cap stays everywhere, her 12-11). Deletes `solveStage`, `solveGuess`, `timeShare`,
`STEP_CAP`, LAST_SOLVE (`rememberSolve`, `solveEstimate`, `FINAL_FACTOR`), T-3882's `pendingSince`, and with the edit
waits `nextLeft`. About 90 min, Opus (zoneProgress and the StatusTag waits hold many cases).

## Estimate and builder
About 60-75 min, Sonnet (the calls are made here; mostly deletion plus one pure helper), with the two sampled runs.
Similar: T-5826 14.6 min, T-4347 23.7 min, T-4264 36.9 min (agent-tokens.jsonl); this rewrites more of `jobProgress`.

Settled: Anita 12-11 keeps the half-way cap on the card (notes/T-6184.md). Neon's plan check (notes/T-6184-check.md,
item 5) folded in: `STAGES`/`stageInHand` deleted, the pace key bumped, the done branch's guard and timestamps named,
`loadEnd`'s `replace` input for a stale record.

VERDICT: simplest
