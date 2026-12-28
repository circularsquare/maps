# T-8155 plan: a new line gets riders without a second edit

**Call made mid-build, 12-28 14:52 (orchestrator, to t8155):** Anita said yes to the shared Boston game: it is at C:\Users\anita\projects\maps\artifacts\trainworld\scratch\t8155\3jez86gn.save (0.3 MB, revision 3, day 439). After your own reopen test, do the plan's run on a copy of it ('The one game run'): the Lines tab at once, then the final figures with byLine, and say for the Green Line tram and the Orange Line whether they have riders, sit at 0, or have no entry. A line honestly at 0: don't change the game, use the plan's Ask Anita text in your report.

Written 12-28 by reading master (e510e4464, with T-7944, T-7920, T-7606 and T-8127 in). Nothing was run: no test, build or game.
Paths are under `trainworld/app/src/` unless they start with `trainworld/`.

**Differs from the task's reading:** the Boston report's picture points at a line whose trips were not calculated yet, with nothing saying
so. It doesn't look like the 3-tram-stops rule. So the demand rules stay as they are, and nothing needs asking before the build.

## What the Boston picture shows
`artifacts/trainworld/feedback/discord/general/1586572230047834264-1-image.png` (12-26, version 0.5.2 going by the date):
- Two lines have an **empty space** where riders and money go: GL-A "Green Line - A - Oak Sq" (tram, 37 stops, 15 trams) and Orange Line (17 trains). Every other line has figures. Neither says "calculating trips…".
- A line that was calculated and got nobody reads **0**, with a money figure: `demandSums.ts` gives every line of the solved network an entry, 0 riders included; `game/boarding.ts#packRiders` sends each entry on, the sim keeps an account for it (`trainworld/sim/src/track/boarding.rs`, `boarding/day.rs#window`), and the Lines tab writes the account's count.
- So empty means no entry: the figures on screen were made without these two lines. The comment over `game/today.ts#profitKnown` ("a line with no riders gets no demand entry") is wrong on master.
- Not proved: the picture was posted beside the later bug report, whose own picture (message 1586596898486100070) is not on disk, and that the player had reopened the game is my inference.

## What is still wrong on master

**1. A reopened game shows new lines empty, with no reason, until its whole calculation ends.** Step by step:
1. The player builds a line and leaves before its trips are in.
2. `demandClientCache.ts#writeStandIn` (T-5453; 20 s after the edit, or when the tab is hidden) keeps the figures on screen under the new network. The new line is not in them.
3. On reopening, `applyCache` shows those figures as a final, and the real calculation starts (minutes on a big game).
4. "calculating trips…" is given only to lines that change after the game's first world (`game/lineFigures.ts#startLineFigures`, `prev` null). The new line was there from the start, so it gets none: empty riders, empty money, beside lines with full figures.
5. An edit to the line puts the label back, and riders come at the end of that calculation. That reads as "it needs a second edit".

Before T-7944 every edit also restarted that calculation. Nanjing's report shows exactly this: kept figures on screen ("shown v0 final", v0 is the kept result) and no calculation finished in 13 minutes. T-7944 fixed the restarting. The missing label is still there. The same happens with no kept figures: all lines are empty then.

**2. The label can go early after an edit.** `startLineFigures`' check drops it after 8 s (`NO_SOLVE_MS`) if no network has reached the page and nothing is being calculated. The network can be later than that when the clock worker is still busy with edits (`clockDemand.ts#armSnapshot` waits for `quiet`) or a zone boundary is loading (`demandClient.ts#submitNetwork` returns before `networkWorld` moves). The line is then empty through its whole calculation, and gets its riders at the end by itself. Not seen in a report.

**3. A calculation refused twice for bad numbers leaves its new line out for good.** `demandClientPublish.ts#keepLast` ends it with the old figures. A refresh follows only if an edit's local result was on screen (`refreshOwed`), and the same network is never sent again. This is the only path found that really needs another edit. Rare: it needs a hole twice in a row (T-7606). twstats counts it as "hole in figures: ..., last figures kept"; the count was not looked up.

Neon's other claims (T-8155-cause.md), against master:
- "A city edit can end with nothing solved": not for a new line in an open city's view. Any new line changes the length of the arrays `demandView.ts#viewDiff` compares, so the city is solved. A line that no open city sees gets its riders at the idle refresh, 2 minutes after the last edit.
- "Within noise drops it": no. The noise test needs the same lines and stops.
- "What waited is never sent after a final": fixed by T-7944.

## The rule
**A running line with no entry in the figures shown is still owed a calculation: it says "calculating trips…" while one is under way, and no calculation ends for good without it.**

Nothing simpler works: the label can't be put back from the edit that made the line, since that edit was in an earlier visit. "No entry" is already stored in the shown figures, so nothing new is kept.

## The change
1. `game/lineFigures.ts#linesCalculating`: besides the lines pending and owed, every running line with trains at some level that has no entry in `demandView`, while `demandUpdating` or `demandHeld` is on. Kind "build". It returns the same map as today when no line is missing, so its readers don't run again for nothing.
   - `linesPending` is not touched. It holds the clock and fares, and those must not change.
   - An entry with 0 riders is not missing: the line reads 0.
2. `workers/demandClientPublish.ts#refreshOwed`: also true while the solve in hand was refused for good and was not itself a refresh (`cur.refused`, `cur.refresh`, both already stored). `refreshNow` must then dispatch, whatever `localEdits` says. `keepLast` already calls `refreshSoon`, so one refresh comes 2 minutes later. A refused refresh owes no other, so it can't go round for good; keep the comment there true.
3. `game/today.ts#profitKnown`: correct the wrong sentence in its comment. No code change.
4. Docs: `trainworld/docs/ui-inspectors.md` (the paragraph on a line whose riders are being worked out: also a line the shown figures don't have), `trainworld/docs/demand-runtime.md` ("Figures with a hole never replace finished ones" and "The idle refresh": the one refresh after a twice refused solve).

## Readers
`linesCalculating` (owner `game/lineFigures.ts`), from a search:
- `game/today.ts:247` `pendingOf`, which feeds `ui/LinesTab.tsx:230` and `ui/inspector/schedule.tsx:628`: get the label, no edit needed
- `map/networkTips.ts:39,59`, `map/trackHover.ts:540`, `diagram/view.ts:1349`: hovers get the same label
- `ui/LinesTab.tsx:531`: renders again
- `game/editNote.ts:207`, `game/points.ts:116`: already wait on `demandUpdating` and `demandHeld` beside it, so nothing new waits

`refreshOwed` (owner `demandClientPublish.ts`): `:561`, `:595`, `:606`, and the dispatch test at `:613`.
`Solve.refused` (set only at `demandClientSolve.ts:347`): `demandClient.ts:643`, `demandClientMemory.ts:441,449`, `demandClientSolve.ts:250,573,600`: unchanged.

## Deletes
None. No old path is replaced.

## Same fault elsewhere
- The crowding dots in the line panel already say "calculating trips…" for a line with no figures (`rowDot`), so list, hovers and dots will agree.
- The 8 s check stays: it is what ends the label for an edit that demand doesn't read. With the rule above the label comes back as soon as the network arrives. The gap in between is left, no report names it.
- Stops and waypoints: not touched.

## What the player will see
Reopen a game right after building a line: the line says "calculating trips…" where it was empty, then gets its riders. When a game opens with no kept figures, every running line says it until its first figures. No new text, no new control. Riders, fares and the clock don't change.

## Not asked for
None.

## Edit time, derived state, goals, track rules
- One pass over the lines each time the world, the shown figures or the calculating state changes. No scan inside a loop, nothing per preview.
- Derived state: none stored.
- Goals: none made less true. Track rule rows: 0 added, 0 removed.

## Tests
- **New `game/lineFigures.test.ts`** (start it as `game/rowDot.test.ts` does, set the signals directly). It must show, for a running line there from the first world: calculating and no entry gives the label (**fails today**); an entry with 0 riders gives none; nothing calculating gives none; a line that isn't running gives none; with no line missing the map is the same object as before.
- **`workers/demandKept.test.ts`**, a block copied from "a second hole with the workers in step", with no local edit counted: after the second hole a refresh is owed (**fails today**); run it, and the same network is asked for as a refresh; refused twice again, none is owed. The existing hole blocks must pass unchanged.

**Done command:** `npm run check --prefix trainworld/app`, then `npm run test:ts --prefix trainworld/app src/game/lineFigures.test.ts` and `npm run test:ts --prefix trainworld/app src/workers/demandKept.test.ts`.

**Stop rule:** if an existing block of `demandKept.test.ts` needs a changed expected result, stop and report it. If part 2 needs a new stored field, leave part 2 out and report why; part 1 lands alone.

## The one game run (also settles Boston)
The share is `https://anita.garden/trainsworld/s/3jez86gn` (58 lines, 1,010 stations). It is not on disk. **The orchestrator fetches it first**, since builders don't download: `https://market.anita.garden/trainworld/community/3jez86gn` gives its `rev`, and `/3jez86gn/<rev>/save` the file, as `checks/player-saves.json` lists for the typical save. Put it at `artifacts/trainworld/scratch/t8155/3jez86gn.save`.
1. `node trainworld/checks/play.mjs start artifacts/trainworld/scratch/t8155/3jez86gn.save --port <the brief's> --cores 3`, the game paused.
2. At once, before the final: screenshot the Lines tab. No kept figures come with a file, so every running line without an entry must say "calculating trips…".
3. `do 'wait.final()'`, asked again until it answers. Then `sim trips '{"byLine": true}'`, and read GL-A, Orange Line and every line at 0.
4. Don't edit anything and don't calculate a second time: an opened file is calculated from nothing, so this is the whole answer.
   - GL-A and Orange Line have riders: the report was a wait with nothing saying so. Close it.
   - One is at 0: it is honest under today's rules. Send the question below.
   - One has no entry at all: a calculation leaves it out. Stop and report, with its stops and status: a path this plan didn't find.

The shared game may have changed since the picture; say so if GL-A is gone.

## A line honestly at 0 (no change in this task)
By reading, a whole tram line at exactly 0 because of the 3-stop rule should be very rare. `trainworld/sim/src/demand/kernel/access.rs` keeps a home's 6 nearest stations, at most 3 of them tram-only. A stop is among the nearest for the homes right beside it, so every stop of the line would need 3 closer tram stops for all homes around it. More likely honest reasons: a line beside a faster or more frequent one with the same stops, or no homes and jobs along it. How common it is can't be read from the code; step 3's list of lines at 0 is the first count.

Send this only if the run finds a line honestly at 0:

> Ask Anita: A player's Boston game has a finished line that nobody rides, and the game shows a plain 0 with no reason. Each home only considers its 6 nearest stations, at most 3 of them tram stops, so a line beside better ones can end up with nobody. Leave the 0 as it is, or add a short reason in the line's panel (I'd draft the words for you)? I'd leave it unless more players ask.

## Overlap
T-7911 (`clockBays.ts`, `clockPatchLines.ts`, `clockPatch.ts`, `clockPost.ts`, `stateRowsParts.ts`) and T-8179 (`clockMain.ts`, `clockSnapshot.ts`): no shared file or function. This plan edits no clock worker file.

## Production files
- trainworld/app/src/game/lineFigures.ts#linesCalculating
- trainworld/app/src/game/today.ts#profitKnown
- trainworld/app/src/workers/demandClientPublish.ts#refreshOwed#refreshNow#keepLast
- trainworld/app/src/game/lineFigures.test.ts#* (new)
- trainworld/app/src/workers/demandKept.test.ts
- trainworld/docs/ui-inspectors.md
- trainworld/docs/demand-runtime.md

## Changelog
`venv\Scripts\python.exe trainworld/tools/changelog.py add "new lines say calculating trips after reopening a game, instead of showing no riders" --area demand --fix --task T-8155 --by t8155`

## Estimate
About 45 minutes, the game run included. This is a guess from the size (T-7606 and T-7944, both larger, changed 195 and 151 lines); `landings.jsonl` holds no minutes. Builder: Sonnet or Neon, one worker; app logic row, one game run, no benchmark.

VERDICT: simplest
