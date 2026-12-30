# T-8333 package J: the progress bars add up the solve's pieces twice a second, not twenty times

**Call made mid-build, 12-29 21:07 (orchestrator, to t8380):** Review: trainworld/notes/T-8380-review.md in the main copy (Neon, FIX 1): unsent() shares the key 3:false with the whole solve and drops its kept sum on every tick; call wholeLeft directly there. Also keep serviceSizes' single kept entry from being swapped twice per tick on that path, if it takes a line or two; otherwise say what it costs. A test for that path: a whole solve with all plans in and a new city still fetching adds up at most twice a second. Then typecheck, demandKept.test.ts, load-bar-model.mjs, gates. The big save's counts stay under Left: the look agent runs your command.

12-29, from reading master and CPU profiles saved before T-8327. No new run. Not in the scans: their agents left these files unread.
## What exists
- While trips are calculated, `progress()` (workers/demandProgress.ts:71) runs every 100 ms: `jobProgress`, then `zoneProgress`. Each can call `wholeLeft`, whose `loadLeft` (game/loadLeft.ts:95) goes over every worker's every piece (each city's commutes and everyday trips in each period, each group's), once for the speeds and once per pass still to run. Two bars, so up to twenty sums a second.
- `packsLeft` (:348) goes over all items of the load and looks up their files, also when all are open.
- Measured on the page: 3-8 ms a call, p90 up to 9.8, once 41. 10% of busy time while placing track (280 of 2,853 ms), 20% in the Profit view (991 of 5,045). `loadLeft` was about 610 of those 991, `packsLeft` 191. On Anita's save trips calculate nearly all the time. T-8327 has since put its own 250 ms gate on the trips bar, but the sums still run each tick.
## Rule
The bars keep ticking every 100 ms. The sum over pieces is split in two: the sum itself (`partsOf`), kept, and the time gone since (`leftAt`), worked out each tick. `now` enters `loadLeft` only through the piece in hand, `min(top, now - max(at, from))`, so per pass and worker the kept row is `{ ms, top, since }` and `leftAt` is a loop over at most 4 passes x the workers (twice that with a group ahead).

## What is kept, and what drops it
One kept result per `to` and `only`, on `DemandProgress`, none in `wholeLeft`.
| What changes | What happens |
|---|---|
| a piece ends, a rest is told (`notePiece`, `noteRests`) | summed again once the kept one is 500 ms old. Dropping it at each would save little if pieces end faster than ticks, which I haven't counted |
| another solve or none (the `Tally` object), a worker's plan told (`notePlan`), plans cleared by a new deal (`dealPeriods`, demandClientMemory.ts:123) | dropped at once: compare the tally and each `tally.plans[w]` by identity |
| the network, the zones, trips guesses (`Sizes` object) | dropped at once |
| a pass comes in (`Passes.at`, `.ahead`: `published`, `roundAt`, `sentAt`), `computeN` | dropped at once, compared by value |
| a plan still missing for some worker (guesses from `dealt`, which reads the holding plan, changed in place) | not kept: summed each tick, as now |
| the next speed to begin at (`startSpeed`) | read when summed |

`packsLeft` keeps nothing: it goes only over items not loaded when every size is known (`downloaded`), and returns 0, 0 when all are loaded. Same numbers by its own formulas (keep `markets` counted over all items).

## Steps
1. loadLeft.ts: split into `partsOf(...)` and `leftAt(parts, now)`; `loadLeft` = `leftAt(partsOf(...), now)`, so there is still one rule. Keep the order of the additions, so results are the same to the bit.
2. demandProgress.ts: a `left(s, sizes, to, now, only)` with the table above, called at :118, :123 and :311. `wholeLeft` in demandLoadModel.ts hands out its inputs for it and stays exact for demandClientSolve.ts:187 and the tests.
3. `packsLeft` as above. Wrap `progress` and `partsOf` in `timed("bars.progress")` and `timed("bars.parts")` (game/stepTimes.ts).

## Not left unchecked
Under `?patch=check` every kept answer is compared with a full `loadLeft` for the tally as it was when summed (a copy of `last`, `first`, `at`, `rest`, `told`, `is`, `was`, `pass`), and an error is logged on any difference. If it were wrong, a player would see a bar that stands still or jumps back, a wrong time left, or a loading card that goes late. The card's going does not read this number (`solved && allLoaded`). A piece's end shows up to 0.5 s later: docs/ui-panels.md:1260 records Anita's "worked out fresh", so the coordinator should confirm that still fits.

## Tests, no expected result changed
- checks/load-bar-model.mjs: random plans, pieces, rests and passes, `leftAt(partsOf(t), now)` at several later `now` equals `loadLeft` at that `now`, bit for bit.
- workers/demandKept.test.ts: one case per row of the table, each checking that the next tick reads the new state. Existing lines 650, 1041, 1130 stay as they are.
- Commands: typecheck, `npm run test:ts --prefix trainworld/app src/workers/demandKept.test.ts`, `node trainworld/checks/load-bar-model.mjs`, 1 game run.

**Done when**, over 10 s of a whole solve with all plans in, `twSteps()` shows `bars.parts` at most 2 a second per bar plus one per drop, against one per call now, and `bars.progress` total ms at most a third of master's on the same save. About 90 minutes, Sonnet.

## After the check (this wins over the steps)
All of T-8380-check.md's points are taken.
- **No ms against master.** Counts only: `timed("bars.progress")` isn't on master, and this row allows no timed runs.
- **`timed("bars.parts")` goes round the call** in `DemandProgress.left`, never inside loadLeft.ts, which imports nothing. The full `loadLeft` of `?patch=check` is outside it, so it isn't counted.
- **Test comments** cite docs/ui-panels.md "Time left and bars". That text gets one sentence: a finished piece shows within half a second, all else at the next tick. The orchestrator confirmed the half second.
- **The game run**: `play.mjs start artifacts/trainworld/perfbench/saves/player-big.save --port <yours> --banner-task T-8380 --query 'patch=check'`, then `twSteps()` read twice, 10 s apart, while the save's first whole solve runs with every worker's plan in (`do --file` with a probe in the scratch folder).
- **Done when (replaces the one above)**: in those 10 s `bars.parts.n` is at most 20 for each `to`/`only` in use plus one per drop (a pass in, a plan told, a new solve), `bars.progress.n` is still about 100, and no `?patch=check` error is logged.
- **Commands, each allowed by worker_allowlist.py for Gemini and Claude**: `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/workers/demandKept.test.ts`; `node trainworld/checks/load-bar-model.mjs`; `play.mjs` start, do, `do --file` and stop.

## Production files
- `trainworld/app/src/game/loadLeft.ts`
- `trainworld/app/src/workers/demandLoadModel.ts`
- `trainworld/app/src/workers/demandProgress.ts`
- `trainworld/app/src/workers/demandKept.test.ts`
- `trainworld/checks/load-bar-model.mjs`
- `trainworld/docs/ui-panels.md`
