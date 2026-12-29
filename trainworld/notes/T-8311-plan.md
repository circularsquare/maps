# The turn of a period: do only the work that changed

**Call made mid-build, 12-29 14:37 (orchestrator, answering t8311's question 1):** Leave the game run out: the computer is full, and our own checker looks at it in the game with the others before it lands. Report now, with what the look should show (which save, what to do, what number to read). Question: "T-8311 unit tests, typecheck and gates passed. Hosted game on 6107 failed with no core from the ledger after 30 minutes waiting, before a game opened. Can you relaunch the hosted game, or should I use a temporary t8311-probe.mjs against the existing Vite on 6107 with the standard ledger claim, or leave game verification to landing? I prefer a relaunched game for the required one run with play.mjs."

**Call made mid-build, 12-29 14:45 (orchestrator, to t8311):** One fix from the review: in demandLayers.test.ts the ?patch=check comparisons only call console.error, so a broken patch would still pass. Make the test fail on a console.error during the buildLayers calls. Run that test and the gates, report in 4 lines, Fate: done. The game look is ours.

**Calls after the check (12-29, T-8311-check.md); where the text below differs, these hold.**
- Done is counted, not timed: at a period turn `fillWork.whole` doesn't grow and a cached mark makes no new pass over the stations; both asserted in unit tests. No fixed 33 ms rule and no edit-work run. The timed look on Anita's save, against master in the same run, is ours.
- `checkPatches()` is in `map/demandLayers.ts`; switch it on in `demandLayers.test.ts` for the new case. Its comment cites ui-map.md "How full".
- The trouble list's test is `ui/troubleList.test.ts` (new; export `itemsOf`), citing ui-panels.md "Trouble list", with a small made-up set of stations and marks. The cached lookup reads `w.save.stations`, so the key and the scanned list are the same object.


T-8267's third order: after the map moving in a view that colours the track, and the pointer. Measured 12-29 on Anita's North America save (268 lines, 3,304 stations, 16x), with a profile lined up to the page's clock.

## Cause

At a turn one gap of 67-117 ms, all of it page work, none of it waiting for the graphics card. 0 KB goes up for the colour layers and the strokes are not the cause.

| At a turn | ms | Does the period change its answer? |
|---|---|---|
| The trains' fill in `buildLayers` (`fillRow`) and the comparison that finds nothing new (`differs`, trainSlots.ts) | 39-49 | no: each value is "no figures" or "none yet", so only whether a line HAS figures matters |
| The trouble list (`itemsOf`), at about half the turns | 17-21 | yes, but nearly all of it is `nearestStation`, a pass over every station, up to twice a row |
| The capacity marks (`CapacityMarkers.set`) | 14-16 | yes, but up to 7 ms are hover texts nobody reads |
| The next hour's trips (`sync`) and the Lines tab | 8-25 | yes; left alone |

## Rule

What is kept from the last build is dropped when something it was made from changes, and only then. A period is not something the fill was made from.

## Changes

1. `buildLayers` (demandLayers.ts): leave `period` out of the condition that decides whether the last fill may be reused (`was`). `sameFill` and `pending` already find the lines that gained or lost figures. One condition, 39-49 ms.
2. `itemsOf` (TroubleList.tsx): use the row's own nearest station for the name too (same 3 km limit), and keep each mark's nearest station until the stations change. About 10 lines, about 17 ms.
3. `CapacityMarkers.set` (capacityMarkers.ts): make the hover text when it is shown. About 10 lines, up to 7 ms.

Left after the three: 30-45 ms, by adding up, not measured. If a turn is still over 33 ms, let the trouble list follow one frame later; don't build that first.

## What could break, as a player sees it

- Trains of a line that just got its first figures stay striped, or a line without figures loses its stripes.
- A trouble row names the wrong station after one is built, renamed or deleted.
- A capacity mark's hover shows the last period's figures.

## Tests

- demandLayers.test.ts: two builds that differ only in the period give the same `fill` object; a line with figures in one period only gets just its own rows made again; the test's own patch check (`checkPatches`) stays on.
- Trouble rows on a save with several troubles, equal before and after; again after renaming the nearest station.
- Edit speed: typecheck, one game run, and the `edit-work.mjs` count.

## Done when

A game day at 16x on the North America save, trips not calculating, has no frame over 33 ms at a turn, and `fillWork.whole` doesn't rise at a turn.

T-8312 needs its own plan: the two share no code.

## Production files

- `trainworld/app/src/map/demandLayers.ts`
- `trainworld/app/src/ui/TroubleList.tsx`
- `trainworld/app/src/map/capacityMarkers.ts`
