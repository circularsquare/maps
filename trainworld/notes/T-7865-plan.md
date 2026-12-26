# T-7865 plan: points appear once trips are calculated

**At the top**
- One landing, TypeScript on the page only: three small places. No Rust, no WASM, no strings.
- The cause below gives exactly the reported picture and was shown on a held save. Whether it is the reporter's own case can't be told
  without their save (New York, 136 lines, no version given).
- 0.5.1.1 has it, and nothing in 0.5.2 so far cures or worsens it: the condition is the same line of code in both, and T-7857 and
  T-7858 don't touch it.

**After the check (12-25, notes/T-7865-check.md, PASS WITH FIXES); these win over the text below:**
- Points and the edit note both read `linesCalculating` (T-7857), not `linesPending`: points then never miss intercity riders, and the note already waits for the whole solve through `demandUpdating`.
- The `NO_SOLVE_MS` timer stops by `gameStamp` (as editNote.ts does), not by comparing world versions, which a newly loaded game can already have passed.
- Starts when T-7857 is on master.

## Cause (shown on one save)

`scoreSettled` (`app/src/game/points.ts`) asks, for every running line, that the stops its figures are for equal the line's own stop list.
They can differ for good:

- The line's own list (`WorldView`) is the **listed** stops, `TrackApi::line_stops`.
- Demand is given the stations the **way out** really stops at: `line_fwd_stops`, where one isn't the listed stop (`clockDemand.ts`
  `buildSnapshot`, T-3960). That happens where a stop has a stored pick: the other leg of a split, or the station beside a one-track one.
- `demandClientPublish.ts` `daysOf` writes demand's list on the figures (`d.stops`).

One such line in the whole network keeps `scoreSettled` null however often it is solved. Trips and profit don't ask it, so they show.
`demandLayers.ts` `stretchDay` already knows the lists can differ; `scoreSettled` and the edit note don't.

**The run** (8800's build, a headless game, `play.mjs`): `artifacts/trainworld/feedback/discord/bug-reports/1581374730730999848-1-trainsworld-melbourne-sandbox-day-336.save`.

| | Final | Trips | Profit | Points | Hover |
|---|---|---|---|---|---|
| As saved: 4 of 8 running lines differ (for example station 279 listed, 282 used) | yes | 410k | $18.7M | – | calculating trips… |
| Those 4 lines removed, solved again | yes | 240k | $18.7M | 8.29M | the ordinary one |

**How common:** 2 of 65 player saves opened have such a line (the Melbourne one and `1579565518879457281-2`, 1 of 25 lines). 41 more, and those over 0.45 MB, weren't
reached. The two held New York saves have none. Script: `artifacts/trainworld/scratch/t7865/fwd.mjs`.

**Same fault, two more effects** (read, not run):
- The game's score is never sent to the leaderboards: `account.ts` `figures` returns null while `scoreSettled` is null.
- The note after an edit never settles: `editNote.ts` `solvedForNow` makes the same comparison, so the note is given up after 5 minutes.

## Other ways it could stay a dash, most likely first

None of these fits the report as well: the first three also leave "calculating" elsewhere on screen.

| Path | For good? |
|---|---|
| Edits or load steps keep replacing the whole solve | No, only while they go on. After one final the last score stays |
| A final never covers what is needed (a zone or market still opening), so it is solved again each time (`flush`, `covers`) | Possible in reading, no case known; `demandUpdating` stays on |
| Edited while paused with "Recalculate trips while paused" off, before the first final | Until the game runs, as meant |
| A running line demand left out (`packService`: a stop it wasn't given) | Yes. No rail line in the 26 saves checked for it; buses and ferries not checked. **The fix covers it** |
| Worker failed, or trips off | Yes, but then no trips show either, unless it failed after some figures came |
| Blueprint, broken or inactive lines | No: only running lines are asked |
| Tab in the background | No: timers slow down, nothing is lost |

## The fix

The rule: **a line's figures are behind it while the line is pending** (`linesPending` in `lineFigures.ts`: set the moment a line's stops,
trains or times change, cleared by the final that has the change in it). Points and the edit note ask that, and stop comparing stop lists.
It also catches what the comparison missed (trains, cars, times).

1. `points.ts` `scoreSettled`: drop the loop over the running lines. In its place:
   - null while `linesPending.value.size` is over 0;
   - null while `demandStopped.value` is set, after the "idle" return. The comparison held the score back when demand stopped with an edit
     unsolved, and `linesPending` is emptied when demand stops, so this keeps it held. A score already shown stays (`lastFinal`).
   - Everything else stays: `moneyCaughtUp`, `demandUpdating`, `demandHeld`, `loadProgress`, `finalWorld`, `dv.final`. The comment says the new rule.
   - "None missing" isn't needed for a game opened over another: `moneyCaughtUp` is false until the new game's figures are fed (T-5494).
2. `editNote.ts`: delete `solvedForNow`; the effect reads `linesPending.value.size` where it was called. T-7857 leaves `linesPending`
   as it is, so the note comes when it does today. Don't use `linesCalculating`: it would hold the note to the whole solve.
3. `lineFigures.ts` `startLineFigures`, the `NO_SOLVE_MS` timer: it gives up if a solve is running when it fires, so a line could stay
   pending with nothing left to clear it. Harmless for points before, not after step 1. While `demandUpdating` or `demandHeld` is on, it
   sets itself again for `NO_SOLVE_MS`. It stops once `networkWorld` reaches the change's world, or the world's version is below it (another game).

Not chosen: giving demand's lines the listed stops as well. That is four files of plumbing, and a line demand leaves out would still blank the points.

**What changes for players:** games with such a line get their points and start counting on the leaderboards. One accepted difference:
if a solve is refused twice for a hole in its figures, points follow the kept figures like every other panel, where an edited line held them back.

## Check

- Typecheck.
- One game run on the Melbourne save above, from the builder's own Vite:
  1. after the final, with all 8 running lines kept, points in the Cities tab are a number and the hover isn't "calculating trips…";
  2. change the trains on a line: the last points stay until the new final, then move, and the edit note settles with trips and profit;
  3. move or add a stop on a line: the points don't change before the new final.
- No standing check: a run costs a load and a solve on every task, and the comparison that broke is gone.

One changelog item (a fix). Draft: "Fixed points never showing in some games". Docs: no rule changes (`docs/ui-panels.md`, points in the Cities list, already
says this).

About 30 minutes to build and check.

## Production files
- trainworld/app/src/game/points.ts#scoreSettled
- trainworld/app/src/game/editNote.ts#solvedForNow
- trainworld/app/src/game/editNote.ts#startEditNote
- trainworld/app/src/game/lineFigures.ts#startLineFigures
- trainworld/changelog/next.json
