# T-5826 plan: the load's time left never promises less than what is still unknown

Read-only plan, 2026-12-11, written against master cfd8e0101. Paths are under `trainworld/app/src/` unless they start
with `trainworld/`. Nothing here was run. Her diagnostics from 12-08 (Downloads, "(16)") cover 76 s after the load,
not the load itself, so the cause below is read from the code.

## What actually happens (corrects the survey)
The survey says the solve's part of the time left is 0 until it is bounded. In master it isn't:
`jobProgress` starts `solveLeft` at `prior` (the slot's last load, else the model), never 0 on a game load. Two other
paths give her exact symptom (half the bar in seconds, "A few seconds left", then 1 min, then 3 min, about 4 min real):
1. **A kept result promised before it is checked.** `tryCache` calls `expectCache(log, true)` after the cheap
   pre-check (format, demand version, workers, flags), before the packs' digests and the network are compared. From
   then on `jobProgress` models the load as "download, then 1.5 s to show" (`viaCache`): the bar runs to half on the
   download alone and the time left is the download plus 1.5 s. When the digests then differ (any data run on 8800, or
   a release with new packs for a player), or the network found ahead differs from the one that arrives (`dropEarly`,
   any build that changes how the network is worked out), the read is withdrawn. The bar stays at half (a guess never
   goes back), and the time left jumps to the model (her "1 min").
2. **An unbounded units figure replaces the model.** Once every worker has reported units, `jobProgress` uses
   `units.ms` as the time left and `el / (el + units.ms)` as the solve's share whether or not the units bound it. Early
   units are timed from the first few that ended, so the figure can sit under the model and then climb (her "3 min").
   The same swap is in `zoneProgress` (`byUnits ?? st.left`) and in the status tag's hover (`leftNow`).

## Simplest model and invariant
- **Invariant: a load's bar and time left count only work that is known.** Until the solve's own units bound its time,
  its time left is never under the floor the load already has (the slot's last full load, else the model for this
  save's size, as `prior` picks today, counted down by `solveStage`), and its share is never over that floor's. A kept
  result counts for nothing until it is shown with its own network in, which is the moment the card goes anyway.
- **So the cache gets no model at all.** A kept result that holds ends the load early (`cacheDone`, with the 0.4 s
  full bar `endCardFull` already gives every ending). That deletes `viaCache` and everything that keeps it in step;
  nothing has to be undone on a miss.
- **One rule for "unbounded"**: a pure helper in `game/loadBarCore.ts`, `solveGuess(model, units)`. Bounded units
  win outright (T-4264 unchanged: only they take the bar past half, and they may lower the time at once). Unbounded
  units can only raise the time left (max) and lower the share (min). No units: the model.
- **Why nothing simpler:** dropping only the `viaCache` branch leaves path 2, which also hits a cold load; flooring
  only `jobProgress` leaves the zones' bars and the status tag's hover with the same fault. Arming `viaCache` later
  (after the digests match) doesn't help: in the normal path `applyCache` runs `checkHold` at once, so a checked cache
  never has a window left to model, and in the found-ahead path the network compare is still to come.
- **Rules kept:** T-4264 (half at most on a guess), T-1654 (always a figure, `nextLeft` never climbs by degrees),
  T-4347 (a figure from the start), T-3881 (only a load that ran its own solve is remembered), T-4211/T-4343 (the
  units' own late-round pace). T-2574's running-to-full bar on a cache hit is the fault and goes; its end beat stays.

## Changes
- **game/loadBarCore.ts**
  - New `solveGuess(model: {left, share}, units: {ms, bounded, share} | null)` returning `{left, share, bounded}` by the
    rule above. Comment: one line on why unbounded units are a floor-raiser only (T-5826).
  - Delete `CACHE_SHOW_MS`.
- **workers/demandProgress.ts**
  - `LoadJob`: delete `viaCache`, `cacheNet`, `cacheReadyAt` and their doc lines.
  - `jobProgress`: in the units block, feed `st` and `units` through `solveGuess`; `bounded` stays "units bounded and
    data stage done". Delete the `viaCache` shares branch, the `viaCache` parts, the `viaCache` target branch and
    `viaCache` in `barPlace`'s call and `barParts` (keep `barParts`' other fields; add `unitsMs` and `modelLeft` so a
    run can show both).
  - `zoneProgress`: `left` takes `solveGuess(st, units)` instead of `byUnits ?? st.left`.
- **workers/demandClientCache.ts**: delete `expectCache` and its three calls (`tryCache` twice, `dropEarly`).
- **workers/demandClient.ts** `submitNetwork`: the carried job fields lose `viaCache` and `cacheReadyAt`.
- **ui/StatusTag.tsx** `leftNow`: where `units` are unbounded and a load's `solveLeft` is set, the estimate is the
  larger of the two (through `solveGuess`'s left; an edit's solve with no `solveLeft` is unchanged).
- **trainworld/checks/load-bar-model.mjs**: one new case, "unbounded units never lower the time left": a model 60 s
  left and units 5 s unbounded give 60 s and the model's share; the same units bounded give 5 s.
- **trainworld/docs/ui-panels.md**: rewrite the "except after a cached result [T-2574]" sentences under "Every bar
  passes half" (the card fills only when it goes, a kept result included); in "Under the bar", one sentence: while the
  workers' units don't bound the solve, its time left is the larger of theirs and the model's.
- **trainworld/DECISIONS.md** (Saves and performance): T-5826, a kept result is not modelled; the cost is the hit case
  below.

## Deletes
```
loadBarCore.ts       CACHE_SHOW_MS
demandProgress.ts    LoadJob.viaCache, .cacheNet, .cacheReadyAt; the viaCache shares, parts, target branches; viaCache in barParts
demandClientCache.ts expectCache and its calls in tryCache (x2) and dropEarly
demandClient.ts      viaCache, cacheReadyAt in submitNetwork's carried job
ui-panels.md         the T-2574 "stages are the game, the download and the showing" sentences
```
`perfOff("cacheCard")` stays: `cacheDone` still reads it.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `viaCache` / `cacheNet` / `cacheReadyAt` | demandProgress.ts:21-22, :43-45, :399-403, :413-417, :421, :426-428, :439; demandClient.ts:657; demandClientCache.ts:144-147 | gone |
| `expectCache` | demandClientCache.ts:141, :194, :211, :447 | gone |
| `CACHE_SHOW_MS` | loadBarCore.ts:20; demandProgress.ts:7, :402, :417, :428 | gone |
| `unitsBound` | demandProgress.ts:111, :382 (changed); `unitsLeft` wrapper at demandLoadModel.ts:54, read by demandAside.ts:162, :535, demandClientSolve.ts:176 (edits and asides: unchanged) | demandLoadModel.ts |
| the card's time left (`loadProgress.leftMs`, from `job.left`) | ui/LoadingScreen.tsx:113; ui/StatusTag.tsx:331; demandProgress.ts:149; game/loading.ts:478 | demandProgress.ts `jobProgress` |
| `solveLeft` signal | ui/StatusTag.tsx:77, :102-103; demandProgress.ts:110, :128-130 | demandProgress.ts `zoneProgress` |
| `cacheDone` / `endCardFull` (kept) | demandClient.ts:467-488; game/loading.ts:47 | demandClient.ts |
| checks importing loadBarCore | trainworld/checks/load-bar-model.mjs:7 | |

## What the player will see
Loading a big save whose kept result turns out not to fit (after an update with new data, or on her dev build) no
longer shows the bar at half with "A few seconds left" a few seconds in. The card shows the whole load's time from the
start ("About 3 min left" on a New York-sized save), the bar stays under half until the calculation's own pace bounds
it, and then runs on. A reload that does use its kept result shows that same whole-load time for the few seconds
until the result is checked, then the bar fills and the card goes as now; on a big save whose result was found before
its network, that's the time the network takes to build. A fresh (cold) load (a new browser or device, a file, a phone)
looks as today from the start: a figure once the save's stations are read, from the slot's last load or the model. It
no longer dips when the first few pieces of the calculation finish quickly and then climbs; it can still rise once if
the calculation turns out slower than the model (as on Belgrade in T-4347), and it drops at once when bounded. The
"calculating trips" hover after the card goes follows the same floor. No new or changed strings.

## Edit time and derived state
- **Edit time:** none. Per tick, a few comparisons; no scan, no cache skipped, nothing per edit or preview.
- **Derived state:** less. The three job fields that had to follow the cache read (set, withdrawn, carried across a
  network arriving) go.

## Production files
- `trainworld/app/src/game/loadBarCore.ts#solveGuess#CACHE_SHOW_MS`
- `trainworld/app/src/workers/demandProgress.ts#LoadJob#zoneProgress#jobProgress`
- `trainworld/app/src/workers/demandClientCache.ts#expectCache#tryCache#dropEarly`
- `trainworld/app/src/workers/demandClient.ts#submitNetwork`
- `trainworld/app/src/ui/StatusTag.tsx#leftNow`
- `trainworld/checks/load-bar-model.mjs`
- `trainworld/docs/ui-panels.md`, `trainworld/DECISIONS.md`

No open launch lists these files (launches.jsonl, handoff.md searched).

## Done command, tests, fixture
- `node --experimental-strip-types trainworld/checks/load-bar-model.mjs` (all pass, the new case included)
- `npm run check --prefix trainworld/app`
- One game run (budget row "App logic"), `node trainworld/checks/play.mjs`, the real save `T-007-real-nyc.save`, Auto
  cores, `?debug=1`, fresh profile: load it into a slot (cold), then reload it (kept result). Sample
  `window.twDemand.client.bars.barParts` each second to the scratchpad. It must show: on the cold load, while
  `bounded` is -1, `leftTarget` is never under `modelLeft`, and no "A few seconds left" before the card goes; on the
  reload, the card ends with its bar full. A late-refused kept result is not staged (it needs a pack change): the
  deleted branch is the fix and the node check covers the rule.
- `node trainworld/checks/gates.mjs --change fix`
- Changelog: one raw item, `--fix`, area loading (or the closest): "The time left while a game loads no longer starts at
  a few seconds and then grows."

## Estimate and builder
About 40-50 min, Sonnet (the calls are made here; a small deletion plus one pure helper used in three places). Similar
finished: T-4347 24 min, T-4264 37 min, T-3881 63 min with its game runs (agent-tokens.jsonl).

Ask Anita: on a reload that does use the kept result, the card would show the whole load's time (say 3 min) for the few
seconds before the result is checked, then fill and go. OK, given her "be less optimistic"? The other way keeps today's
"few seconds" there and brings this bug back whenever the kept result is refused late.

VERDICT: simplest
