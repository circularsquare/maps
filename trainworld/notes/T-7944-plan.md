# T-7944: an edit during a load doesn't restart its trips

Calls made mid-build, 2026-12-26 (orchestrator): the measurement (46% on the typical save) is over the plan's 40% line, so the 40% rule holds on every device and "never restart" is dropped. The shared "side worker can run" test is only in `startFocus`. Added after the review: a solve whose worker ended is marked `dead` in one place (`stopWorker`), and `scriptFailed` finds its helper worker after the pool was cut. Also changed: demandClientMemory.ts, demandClientCores.ts. The changelog says "no longer keeps restarting".

Written 12-26 by reading master at 5f82903f1. Nothing was run but `demandKept.test.ts` (ok). Seconds are from two logged loads on 3 workers
(`artifacts/trainworld/load-time-left/`, other work on the machine): player-big, solve sent at 66 s, passes end 144, 269, 400 (card goes) and 575 s after that.

## The rule

**A whole calculation that is running is finished, and an edit made meanwhile is calculated on top of it.** Master keeps this after an edit (T-1734, T-3925) and drops it wherever a
solve runs in step (`barrier`: a load, a kept result being checked, a city just reached). It is broken in:

1. `firm()`: false for every such solve, so each edit restarts it, and so does a market or city that opens meanwhile.
2. `dispatch`: calls the next solve a load's again while the hold is up or no final is *shown*. The last pass is in some time before its final shows (`daysOf`), so an edit in that gap would run the whole load again. It also doesn't carry `restartFrom` for these solves.
3. `publish`: sends what waited only after an edit's solve.
4. `holdDone`: false while anything waits, so the card and clock would stay for the edit's solve too.
5. `loadSolveAhead`: reads "hold and something waiting" as "the load's solve is not sent yet"; a held edit would let a selected city change level mid-load.
6. `refineIn`, `refineAside`: nothing is calculated aside during the hold. `quickHold` can also delay it up to 10 s, taking the solve for one with a local stage.
7. `flush` sets `editHeld`, which makes the tag double the time left. After a load the held edit is local, so that is wrong by minutes.

## What the player sees

- **Before the load's calculation is sent** (packs opening): the edit just joins it, as today.
- **During it, in the city in view** (`activeCity`): the side worker calculates that city alone with the edit, 1 s after the last edit, as it does after a load. The new line shows "calculating trips…" with a first estimate
  beside it, that city's riders only. Expected 15-35 s on player-big (Cairo, its biggest, is about 31 s of one worker a pass, and the first estimate is one period of five). With no figures on the map yet it shows just after the load's
  first pass: **at worst about 150 s, for an edit made as the calculation starts. Today that edit waits a whole first pass from the edit, so this is never later than today.**
- **Its real figures** (label gone, or for an edit between cities as after a load): after the load's final plus its local solve, about 45 s for Cairo by its pass times over 3 workers. So at worst about 620 s after the calculation started,
  whenever the edit was made. Today: 635, 875 or 1,075 s for an edit at 60, 300 or 500 s, and later with each further edit.
- A new line of 20 minutes or more is an edit between cities: another whole calculation follows, as after a load. That is its own part.
- **An edited line outside the city in view, or an earlier edit elsewhere**: label with no estimate until those real figures. Only one city is calculated aside, as after a load.
- **Phones, 4 GB devices, 32-bit browsers** have no side worker. There an edit in the first 40% still restarts, limited by `restartFrom` to about one calculation in all; after that it waits, up to 60% of the calculation plus its local solve. Goal met only in part there, and better than today's unlimited restarts.
- **Card and clock**: both go when the load's own figures are ready (`HOLD_ROUND`), edit waiting or not. The clock is then capped at 4x and the new line's money held, as after any edit.
- **Time left**: the card counts the load alone, so it no longer jumps back at an edit. T-7916 redoes the figure itself.

Other cases:
- **Several edits**: only the newest waits, one solve in the end. Each restarts the side worker, so its estimate comes once the player pauses, and the next load pass can drop a new line's estimate until then.
- **Undo**: the network is the load's again; the solve after it finds every cluster kept and ends at once.
- **One worker**: the same; the load is never restarted, so an unknown time left (`unitsLeft` null) doesn't matter.
- **Pan**: an unreached city opens bare as today; the side worker stays on the edited city unless the new one is edited.
- **Cities switched off or on**: applied by saving and reloading the page (`pickCities.ts`), so never during a load.
- **A changed border table** still restarts at once (T-4617). **A worker that died** still solves the newest network (`flush(true)`).

## Steps

1. **Measure on master first** (15 min, both saves through play.mjs `start --cores 3 --query debug=1`, `twDemand.log`). Load to the final, then one `across` edit in the city in view. Note pass ends, `clusters`, `ahead`, and the edit's local and final times over the load's.
   *Changes the plan*: if the local result takes more than 40% of the load's calculation on either save, holding early edits costs more than restarting; use the 40% rule on every device (drop "never" in step 3). If the edit isn't solved locally after the load, stop and report.
2. **One fact, `gameSolved`** on the client: false when a game's network comes in (where `versionBeforeGame` is set), true when a solve of this game that isn't rough has its last pass in (`receive`). `dispatch` uses it for `showEstimates` (neither solved nor a kept result shown) and for the hold's part of `barrier`.
   `holdDone` becomes: the viewed zone is open, and `gameSolved` or the hold's own solve has the view's figures; its `waiting` test goes. `checkHold` marks no city unsettled once `gameSolved`.
3. **`firm` covers every whole solve**: the `barrier` test goes, `wholeRuns` is true for a solve in step, `quickHold` false. `restarts`: before `gameSolved`, never where a side worker can run, else the 40% rule; after it (a city just reached) the 40% rule. `dispatch` carries `restartFrom` over these solves.
   **Guard instead of T-7920**: `firm` is false when the solve's version is not above `versionBeforeGame`, so a game put in the same page never waits for the last one's solve. No clock.worker.ts.
4. `publish` flushes whenever something waits. `loadSolveAhead` asks whether the hold has a version yet, not whether something waits. `editHeld` is not set before `gameSolved`.
5. **Aside during a load**: `refineIn` and `refineAside` drop the hold test for a held edit (a level change still waits). `startFocus`'s device test becomes a small function that `restarts` reads too. With nothing shown yet `publishRefine` keeps its result, and `publish` asks for it again after the load's first figures.
6. **Docs**, demand-runtime.md: "An edit's solve runs to its end", the sentence "A solve with the barrier … is still cut short", "The focus pool" (cached figures only) and "The zone in view aside" (outside a load).

Derived state: `gameSolved`, one place each way; it replaces three guesses from the shown view, the hold and `waiting`. Edit time: nothing added per edit; the side worker is one city on one worker, as after a load.
Quiet risks: an edit never sent (every end of a solve must flush: `publish`, `keepLast`), and the load solved twice (the gap in 2). Both are in the test.
Track rules: none. Goals: none further away; Performance 3 nearer.

## Proof (row "App logic")

- `demandKept.test.ts`, one block on its `page()`: an edit mid-load sends nothing, the hold goes at `HOLD_ROUND`, and the final sends it once, not in step; the same for an edit after the last pass but before its final shows; a border change goes at once; a new game's network isn't held;
  a city just reached restarts under 40% and holds past it; with no side worker the load does too; an aside result from before the first figures shows after them. Existing expectations stay; the fixture gets `gameSolved`. Ok on master.
- Typecheck, then **one game run on player-big** (about 15 min), card closed: an `across` line in the city in view just after the solve is sent, a second one after the second pass, undone, then a train change. Expect one load solve in `twDemand.log`, the hold gone at its third pass, an estimate for the first line by the first pass, one local solve after the final, and no line left on "calculating trips…".
  Note the side worker's memory. No benchmark.

Opus (a wrong condition fails without a sound), 75 minutes, one landing. Save format and strings: none.
Changelog, area performance: "Building while a save loads no longer restarts its trip calculation."

## Production files

- `trainworld/app/src/workers/demandClient.ts#submitNetwork#holdDone#checkHold#loadSolveAhead`
- `trainworld/app/src/workers/demandClientSolve.ts#flush#firm#wholeRuns#restarts#quickHold#dispatch#receive`
- `trainworld/app/src/workers/demandClientPublish.ts#publish`
- `trainworld/app/src/workers/demandAside.ts#refineIn#refineAside#startFocus#publishRefine`
- `trainworld/app/src/workers/demandKept.test.ts#*`
- `trainworld/docs/demand-runtime.md`


## Fixes from the check (T-7944-check.md, 12-26; they win over the text above)

1. **The gap between the last pass and its final showing**: `dispatch`'s `unshown`/`newZones` also makes a solve run in step while the first final's days are still being worked out, even with `gameSolved` true. Once `gameSolved`, a city of that solve counts as shown. And `publish` clears `unsettled` for the load's solve even when a newer solve is already the current one.
2. **`receive` sets `gameSolved` only when the solve's version is above `versionBeforeGame`**, so a late last pass of the game before a repair doesn't count.
3. **One test, "the side worker can run"**, read by `refineAside`, `startFocus` and `restarts`: not a small device, not address limited, detail on auto, and memory not run short in this page. Without the last, a side worker that ran out of memory during a load would be started again at once. Where it says no, the 40% rule holds, as on phones.
4. **Money**: line 30's "the new line's money held" is wrong. As after a load today, only a changed line's figures are held back; a new line earns by its first estimate once the clock runs, and by its real figures after. Keep it so, change nothing in demandFeed.ts.
5. The side worker runs all its rounds, so it takes cores from the load on a computer with few: in step 1 note the load's length with and without an edit's side estimate if a run shows it anyway; no extra run for it.
6. Two short master runs and one proof run are fine for this one: the measurement decides the design. Keep each to one load.

VERDICT: simplest
