# T-6202 plan: every bar shows a live best estimate of the time left

Read-only plan, 2026-12-11, against master 491a62ee5 (T-6184 b1f469016 and T-6191 cb8c58c8f landed). Paths are under
`trainworld/app/src/` unless they start with `trainworld/`. Nothing was built. The design is Anita's approved
notes/load-bars-explained.md section 4 ("fix forward"); her 12-11 answers: the bar may pass 50% once there is a measured
estimate, and the time left may go up a little when a pass runs slow. Carbon's review
(artifacts/trainworld/gemini/load-bars-review.md) is weighed at the end. The run numbers below come from the three
sampled cold loads of her New York save (artifacts/trainworld/scratch/t6191/change.jsonl, t6184/, v5826/), read with a
scratch script.

## Simplest model and invariant
- **Invariant: a wait stores only when it began and its bar's place (`Wait` = `since` + `BarPlace`). Every 0.1 s its
  time left is worked out fresh from what is measured now, by one rule per kind of work; the bar is
  `gone / (gone + left)`, never back, and stops at 50% while the time left is a guess.**
- What counts as measured: the calculation's passes (crowding rounds) once pass 1 has landed, and the workers' bounded
  units for an edit. Everything else (a remembered load, the model times this browser's pace, a pack's opening time,
  the last such wait) is a guess.
- Two pure helpers in loadBarCore carry every countdown:
  - `leftOf(whole, gone)` = `max(whole - gone, gone / 5)`: a figure for a whole stretch, less the time spent in it, never
    under a fifth of that time (the existing floor, now in one place).
  - `passesLeft({start, roundAt, published}, to, later, now)`: null before pass 1; 0 once `published >= to` (check:
    else the floor would read a fifth of the time since, e.g. a card's last pass in with packs still opening); else
    `leftOf((to - published) x pass, now - roundAt[published])`, where pass is pass 1's time x `later` while only pass 1
    is in, then the last pass's own time.
- `tickWait(w, {now, left, measured})` returns `{shown, leftMs}`: no figure keeps the bar where it is with no time; a guess
  fills `min(GUESS_TOP, fraction)` (linear, no 1.7 power); a measured share goes through `keepPlace` as today.
- **Why nothing simpler:** a stored end (T-6184, T-6191) can only be repaired, which is what she rejected. Recomputing
  from the workers' units for every bar (Carbon's proposal) is one estimator but not as accurate on her card (see
  "Carbon's review"), and edits can't use passes because an edit's solve publishes no rounds before its final, so two
  measures stay: passes where rounds land, units where they don't.

## Where each wait's time left comes from (one owner each)
| Wait | Owner | since | Guess | Measured |
|---|---|---|---|---|
| Card, before the network | demandProgress `jobProgress` | pick | `leftOf(last load of this save here, scaled to today's workers, gone)`; none: no time, 0% | never |
| Card, network in | same | pick | packs: `dataLeft` + calc: `leftOf(solveMs(.., doneRound) x pace.solve, now - s.sentAt)` (full model while the solve isn't sent) | `passesLeft(card's rounds, doneRound)` once its pass 1 is in |
| Whole solve after the card, kept result (T-3882) | `zoneProgress` `solveWait` (version, adoption kept) | `s.sentAt`, else first tick | `leftOf(solveMs(.., ROUNDS) x pace, gone)` | `passesLeft(s, ROUNDS)` |
| A zone outside the card | `zoneProgress` `zoneWaits` | first listed | `dataLeft([id])` + (solves must cover it: the covering whole solve's left when it runs, else the full model) | when that solve's part is measured |
| Card's zones; zones left after the card (T-421) | copy `job` / `solveWait` | | as now | as now |
| Status tag, solve | StatusTag `tickSolve` (`tagSolve` keeps only since + place) | as now | `ms` = `solveLeft` while a load's solve runs, else `editLeftOf` units; unbounded, or a held edit (`ms` + `ms + (now - held.sentAt)`) | `solveLeft` measured, or units bounded, no held edit |
| Status tag, other waits | StatusTag `waitOn` (`tagWait`) | kind's start | `leftOf(last such wait or 3 s, gone)` | counted terrain downloads, as now |

The card's rounds are the cluster solved ahead when it covers the zones in view (the existing `a` local, what
`viewHasFinal` ends the card on), else the whole solve's. `later` is `loadPace().later` (this browser's last load);
`LATER_GUESS` goes from 0.5 to 0.6 for a browser that has timed none (New York, notes/T-1479.md; the three runs'
later-to-first ratio was 0.49, 0.49, 0.68), erring high so the first figure drops rather than rises.

## Changes
- **game/loadBarCore.ts**: `Wait` loses `end`. New `leftOf`, `passesLeft`. `tickWait` takes `{now, left, measured}`.
  `barPlace(bar, fraction, measured: boolean)`: the guess branch is `min(GUESS_TOP, fraction)`; its callers change with
  it (check): StatusTag.tsx's terrain share becomes `barPlace(wait, counted, true)`, and load-bar-model.mjs's T-4264
  block passes `false` for its guess ticks and `!lapsed` with the bounded `t / T` share (a number left there would not
  be caught: the Node run doesn't typecheck). `LATER_GUESS` 0.6. Header and
  `loadPace` comments: the live rule; `pace.solve` is the solve's own time over its model.
- **workers/demandProgress.ts**
  - `LoadJob` loses `end`, `recorded`, `netEst`.
  - `jobProgress`: per tick, the step's time left from the table (record before the network, every tick; it no longer
    replaces anything at the arrival). Units aren't read. `measured` is the passes' and `netIn && allLoaded` (check: as
    `proven` was gated today), so packs still opening after pass 1 keep the card at half. `barParts` drops `netEstMs`, `unitsMs`, `proven`, adds
    `measured`. Done branch: `pace.solve` = (card end - `s.sentAt`) / `solveMs(stops, zones, n, doneRound)`, worked
    out there; the T-3881 guard loses its `job.netEst` term (it keeps `ofJob && needsSolve && !cacheShown`).
  - `zoneProgress`: `solveWait` and `zoneWaits` per the table; one whole-solve figure per tick feeds `solveLeft`, the
    covered zones and the unsettled ones. `zoneWaits` loses `solve` and `replace`. `solveLeft.bounded` now means
    measured (passes); the 1 s dedupe stays.
- **workers/demandLoadModel.ts**: `unitsBound` folds into `unitsLeft` (ms only); its `proven` latch goes.
- **workers/demandClientCores.ts** `Solve`: `unitsBounded` goes (its only writer and reader was `unitsBound`).
- **workers/demandClient.ts** `submitNetwork`: the carry is `best, anchor, since`.
- **ui/StatusTag.tsx**: `SolveWait` loses `held`; `tickSolve` works out `ms` each call as in the table; the module
  effect that clears `tagSolve.all.end`/`view.end` goes (`solveRestarted` and `behind` still start a new place);
  `waitOn` sets no `end`; `StatusTag` passes `leftOf(lastWait.get(kind) ?? DEFAULT_WAIT_MS, now - since)` (the tag's own
  map of each kind's last wait) for its own wait.
- **trainworld/checks/load-bar-model.mjs**: drop the T-2638 power-curve block and the T-6184 `loadEnd` block; keep the
  T-4264 never-back and units blocks and the pace-key cases. New: `passesLeft` on the T-6191 run's rounds (sent 19 s,
  passes at 76, 119, 154 s; `later` 0.6) gives 68.4 s at 76 s and 43 s at 119 s, the fifth floor once spent, and 0 once
  the last pass asked for is in; `leftOf`;
  `tickWait` with a guess stops at 50% (a fraction of 0.6 shows 0.5) and with a measured share runs to the top, never
  back; no figure leaves the bar where it is.
- **trainworld/checks/t3599-replay.mjs**: shows `editLeftOf`'s figure each tick (no `loadEnd`); header to match.
- **trainworld/docs/ui-panels.md**: Status (about :229-231 "one wait with one expected end", :244 "bounded once the
  workers' units bound it"); Loading bullets "Every wait has one expected end" (:1830), "Every bar passes half" (:1854,
  the 1.7 power and "90% at half" go) and "Under the bar" (:1872, "never climbs but the once" goes). **DECISIONS.md**
  Saves and performance: T-6202 line (live estimate; passes measure the card; units measure edits; the lies below;
  supersedes T-6184's and T-6191's stored end and T-2638's power curve).

## Deletes
```
loadBarCore.ts       loadEnd, loadShare, guessShown, BAR_POWER, Wait.end
demandProgress.ts    LoadJob.end/recorded/netEst; jobProgress's arrival/replace/model block and units read;
                     zoneWaits' solve flag and replace; unitsBound reads in zoneProgress
demandLoadModel.ts   unitsBound (folded into unitsLeft), the proven latch
demandClientCores.ts Solve.unitsBounded
demandClient.ts      end, recorded in submitNetwork's carry
StatusTag.tsx        SolveWait.held, the held replace, the effect clearing tagSolve ends, tagWait's stored end
load-bar-model.mjs   the T-2638 block, the T-6184 loadEnd block
T-6196               not landed: close it as replaced by T-6202, remove tree t6196 with checks/agent-tree.mjs
```

## Readers, from a search
| Thing | Readers (file:line) | Owner after |
|---|---|---|
| `tickWait` | workers/demandProgress.ts:108, :137, :279; ui/StatusTag.tsx:139, :313; checks/load-bar-model.mjs:5, :79-108 | loadBarCore.ts |
| `loadEnd`, `loadShare` | loadBarCore.ts:30-31; load-bar-model.mjs:5, :116-147; checks/t3599-replay.mjs:3, :12, :38 | gone |
| `barPlace`, `guessShown`, `GUESS_TOP` | loadBarCore.ts:32, :105, :115; StatusTag.tsx:11, :314; load-bar-model.mjs:15-71 | loadBarCore.ts (`guessShown` gone) |
| `Wait.end` | loadBarCore.ts:30-32; StatusTag.tsx:108, :136, :186; demandClient.ts:651 | gone |
| `LoadJob.end/recorded/netEst` | demandProgress.ts:231-240, :264-281; demandClient.ts:651 | gone (pace from `s.sentAt`) |
| `unitsBound`, `Solve.unitsBounded` | demandLoadModel.ts:52-62; demandProgress.ts:9, :106, :136, :260; demandClientCores.ts:246 | `unitsLeft` only: demandAside.ts:162, :535; demandClientSolve.ts:176 (unchanged) |
| `solveLeft` | game/loading.ts:469; demandProgress.ts:113-114; StatusTag.tsx:77, :127 | `zoneProgress` |
| `lastWait`, `sameSize` | demandProgress.ts:268-276; demandClientMemory.ts:810-811 | loadBarCore.ts; `sameSize` keeps only the Settings reader |
| `loadPace().later` | demandProgress.ts:34; demandClientSolve.ts:298 (`job.later`, unit sizes on a load) | loadBarCore.ts (0.6 only with no load timed) |
| `roundAt` | demandClientSolve.ts:650, :673 (writes); demandProgress.ts:237 | read now also by `passesLeft` |
Unchanged: `loadProgress` readers (ui/LoadingScreen.tsx, StatusTag.tsx, demandTrace.ts), `zoneSteps`/`zoneLoads` readers
(map/zoneLoading.ts, StatusTag.tsx, game/loading.ts:478).

## What the player will see
Her New York save, T-6191 run's timings, a browser that has never timed a load (pace 1.6, later 0.6):
- 0-9 s: "Loading 0%", no time. (A save loaded before in this browser: "About 3 min left" from the first frame,
  counting down, its bar stopping at half.)
- 9 s: "Loading city data 6%, About 2 min left" (packs 10 s + calculation 126 s; expected end about 145 s).
- 19 s: "Calculating trips 13%, About 2 min left", counting down with the clock; "About 1 min" from 55 s. The bar
  reaches 50% at about 73 s and waits there.
- 76 s: pass 1 lands after 57 s: time left 2 x 57 x 0.6 = 68 s (end 144 s). "About 1 min", 53%: nothing jumps. Then
  "About 50 s", 40, 30.
- 119 s: pass 2 lands after 43 s: time left 43 s. The text goes up from "About 30 s left" to "About 40 s left", the
  load's only rise. The bar keeps its place and spreads the rest.
- 119-154 s: 40, 30, 20, 10 s; the card goes at 154 s with "About 10 s left" showing; the bar fills.
- Then "Calculating trips in 10 cities…", hover "Less than a minute left" (pass 4, 35 s at most), ends about 174 s.
- The T-6184 run's timings: the estimate drops at pass 1 (74 s left to about 62) and is on time at pass 2 (card at 114 s).
- Cities on the map in the card's load show the card's bar and time; after the card, the cities still calculating show
  the "Calculating trips" one. A city opened by a pan: its download plus the model, stopping at half, until the solve
  covering it lands pass 1, then the passes.
- "Calculating trips after your change…": the workers' own time left every 0.1 s, as before T-6184. It can go up when
  a unit runs over; the bar passes half only while the workers' timing holds.
- No string added or dropped (T-6196's "Almost done" never landed).
- The lies (DECISIONS): before pass 1 the figure is the model x this browser's pace, so a fast browser's first load reads
  long and drops at pass 1; on a save whose later passes run at another ratio than the last one loaded here (all-China
  0.26, Japan 0.8), the figure moves at pass 2, by up to (ratio gap) x pass 1 x passes left; a pan's city reads the
  whole game's model until its pass 1; a load solved ahead in clusters (the Asia save) is priced whole until the
  cluster's pass 1.

## Edit time and derived state
- **Edit time:** none. A few arithmetic steps per wait per 0.1 s tick while a bar shows; `dataLeft` per zone per tick
  as now; the record read only before the network (at most about 100 reads of a 12-entry key). Nothing per edit or
  preview, no scan.
- **Derived state:** less. Gone: `Wait.end`, `LoadJob.end/recorded/netEst`, `zoneWaits.solve`, `SolveWait.held`,
  `Solve.unitsBounded`. Left: each wait's `since` and bar place, which nothing derives from; `pace` and the per-save
  record, measurements written once at a load's end.

## Production files
- `trainworld/app/src/game/loadBarCore.ts#Wait#tickWait#leftOf#passesLeft#barPlace#loadEnd#loadShare#guessShown#BAR_POWER#LATER_GUESS#loadPace`
- `trainworld/app/src/workers/demandProgress.ts#LoadJob#DemandProgress#zoneProgress#jobProgress`
- `trainworld/app/src/workers/demandLoadModel.ts#unitsLeft#unitsBound`
- `trainworld/app/src/workers/demandClientCores.ts#Solve`
- `trainworld/app/src/workers/demandClient.ts#submitNetwork`
- `trainworld/app/src/ui/StatusTag.tsx#SolveWait#tickSolve#waitOn#StatusTag` (plus the module effect clearing the ends)
- `trainworld/checks/load-bar-model.mjs`, `trainworld/checks/t3599-replay.mjs`, `trainworld/docs/ui-panels.md`, `trainworld/DECISIONS.md`
- Overlap: tree t6196 (loadBarCore.ts, loadBar.ts, StatusTag.tsx, en.json) is removed first; no other open tree lists these files.

## Done command, tests, fixture
- `node --experimental-strip-types trainworld/checks/load-bar-model.mjs`; `npm run check --prefix trainworld/app`;
  `node trainworld/checks/gates.mjs --change fix`; `node trainworld/checks/t3599-replay.mjs T-007-real-nyc.json nyc2.json`
  (printed, not a gate: edits now show the units' figure live, as before T-6191).
- One cold game run on the change and one on master in the same session (budget "App logic" plus master's beside it,
  as T-6184 had): copy artifacts/trainworld/scratch/t6191/sample.mjs and summ.mjs to the worker's scratch, add
  `measured` to the sampled parts, save artifacts/trainworld/scratch/t6147/fetched/trainsworld-new-york-boblovespi-day-506.save,
  Auto, same cores claim, own ports, run past the final. Stop rule: on the change, from the network's arrival to the
  card going, the shown time left rises only in the sample a pass lands, and the bar passes half only after pass 1;
  report the card's expected end against the real one at each pass landing beside master's same-session figures.
- Changelog: one raw item, area loading, `--fix`, `--note "supersedes c540, c543 (unreleased T-6184, T-6191)"`:
  "The time left while a game loads and while trips are calculated is worked out again from how far the calculation
  has got, so it can go up a little when a step runs slow."
- No perf_bench: the load's work is unchanged.

## Neon's check (notes/T-6202-check.md)
All three fixes held against the code and are folded in above, marked "(check)": `barPlace`'s callers with the new
boolean, `passesLeft` at 0 once the last pass is in, and the card measured only with every pack loaded.

## Carbon's review, finding by finding
1. **Facts in the explainer**: right that the "previous game's 1 s" start came from the check posting a file into a
   `?new=1` page, and that the pre-T-6184 half stop followed momentary `bounded`, not the `proven` latch. Neither
   changes this plan (the arrival logic and the latch both go). The explainer's sections 1-2 could note it; not
   edited here.
2. **"One unit-based estimator for all four bars is simpler"**: not taken. The runs show the units' figure for the
   whole solve (`barParts.unitsMs`) is not as close as the passes on her card, and scoping it to the card's rounds only
   subtracts more:
   - T-6191 run, 58 s in: units 82 s to the whole solve's end, while the card alone really had 95 s left, so no
     scoping can bring it up to the card. Taking pass 4's real 21 s off (the units' own share for it isn't sampled):
     139 s at 36 s (real 117), 61 s at 58 s (real 95), 56 s at 104 s (real 49), 23 s at 140 s (real 13).
   - T-6184 run, 44 s in: units 153 s with the card 70 s from going: over double, about 138 s even scoped.
   - Last 15 s before the card: units 31-44 s for the whole solve with 1-15 s left, about 10-25 s scoped, in both runs.
   - Passes: within about 7% of the real end from pass 1 in all three runs (section 4).
   If taken, she would see on the T-6191 load: a figure from 36 s ("About 2 min", the bar past half from then), a drop
   to "About 1 min" at 58 s, then the count stuck near "About 1 min" until about 104 s (the figure climbing back as fast
   as the clock runs: her "sits at About 1 min" complaint again), "About 20 s" at 140 s and "About 10 s" when the card goes.
3. **Derived state**: taken. `Wait.end`, `recorded`, `replace`, `zoneWaits.solve`, `SolveWait.held` go; `tagSolve`
   stays only as the tag's bar place (its wait spans several edits' solves, T-3868), with no figure of its own. Not
   taken: folding `afterChangeLeft` into `leftText`; the walkthrough she approved keeps "Less than a minute left" on
   the tag, and an edit's coarser words were chosen for a rougher figure.
4. **Risks**: 1 worker: not a stop at half for half the wait; pass 1 is about half the card's wait at later 0.5-0.6 on
   any worker count, so the bar reaches half about when pass 1 lands. Multi-cluster: taken in part (the card reads the
   ahead cluster's passes); the model before it stays whole (a lie, above). Cross-save `later`: real, bounded to one
   correction at pass 2 (a lie, above). Small saves: the model's 34 s base now lasts only until pass 1, seconds in.
5. **Fix forward**: agreed.

## Estimate and builder
About 50-65 min, one landing, Opus (many waits with quiet failure modes). Similar: T-6191's build 33.2 min (Opus,
+243/-559, same files), T-6184's 14.1 min (Sonnet), each plus its game runs (about 10 min for two here).

VERDICT: simplest
