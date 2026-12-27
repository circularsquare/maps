# T-8029 plan: the line panel's file and its import loop

**Correction (12-27, T-8045):** counted from the landing log, LineInspector.tsx had 14 fixes in 14 days: 3 of the 7 commits below were fixes, and 11 more have no fix word in their subject. The task stays closed for the other reasons: the loop never caused a fault, the edits fall in `RailLineInspector`, which the moves don't shorten, and the split adds lines.


Read 12-27 on master (1984c2a4f). Nothing was built or run in the game; the import loops were counted with a throwaway script. Paths without a folder are in
`trainworld/app/src/ui/inspector/`.

**Not worth it: close the task.** The split moves about 650 lines and leaves the part that keeps changing as it is. The import loop is real, but has never caused a fault
and can't as the code stands. A smaller change that removes only the loop is written out below, in case the loop ever gets in the way.

## What the finding claims, checked

| Claim | On master |
|---|---|
| 1,014 lines, `RailLineInspector` 400 | 1,000 and about 405. T-8031 took the marks reader out |
| Four import loops, with six neighbours | One loop of 8 files: LineInspector, BusInspector, ExactStops, CrowdingPanel, SchedulePanel, schedule, TrainMove, TrainTable. GroupInspector isn't in it: nothing there imports it back |
| The loops force agents to load several panels at once | Not shown. An import says where a function lives, and one function can be read by itself |
| 7 fix commits in 14 days | None is marked a fix. `FIX_WORDS` in `tools/code_health.py` matched "broken" (4) and "no longer" (3) in the subjects |
| 95df2d375 (T-7739 taken out) had to edit this file | It didn't touch it. It changed `schedule.tsx` |

**What the 7 commits have in common.** Five (759c9d687, 0cb2a6cce, 4bc27bb26, a2b56adcd, 6e4e105cc) edit the alerts near the top of the panel, mostly the one for a broken line.
"Broken" is the feature's name there. Its reasons and words are already kept in one place outside the panel (`game/routeFaults.ts`, `game/lineRunning.ts`). 32dd32edc gave
the summary line a class, and 3c5ac64e5 changed one line of `spotsFrom` and moved that test to `game/capacityKinds.ts`. Only that last one touches code the finding wants moved.

**Where the changes land.** 40 commits touched the file since 12-13. 26 edit `RailLineInspector` itself. The next are `TrainLength` (5), `TrainType` (4) and `RoundTrip` (4).

## Has the loop caused a fault?
No record of one in the archive, the decisions or the notes. Loops elsewhere in the app have, three times:
- T-4133: two clock worker files. The production build didn't start, while the dev server was fine.
- T-5054: `world.ts`, caught by `boot-smoke.mjs` before landing.
- T-6088: shader constants, in a test.

All three had a file that reads the other's value **while it loads**. In this loop I read every top-level constant of the 8 files: none uses anything imported from another
file of the loop. The two shared signals (`scheduleShown`, `crowdingShown`) are read only inside functions. The app has 17 other loops (not checked for this), so
removing this one doesn't make the app free of them.

## Why the split doesn't pay
- **The long function stays long.** Taking the decoders, shared parts and train controls out removes none of `RailLineInspector`'s lines.
- **`StopRow` as its own component is worse.** The row is 77 lines and reads about 20 values from around it (the line, its figures, the flipped and turned order, the open chip,
  the marks, four edit functions). They would all become props, which is a longer list to keep right than the closure is now.
- **Fewer clashes? No.** `checks/overlap.mjs` compares functions, not files, so two tasks can already change `TrainType` and `RoundTrip` side by side.
- **More lines, not fewer.** The finding says 20 to 40 fewer. Four new files each bring their own imports and nothing is a copy, so I expect 30 to 50 more.
- **Later changes**: only an edit to a train control or a decoder opens a shorter file.

## The smaller change, if it is ever wanted
Do it when a file of the loop needs another's value while it loads, or when a new shared part can't find a home. T-8031 met this and just made `lineMarks.ts`.

**Rule:** what several panels share lives in a file that imports no panel.

1. **New `panelOpen.tsx`**: `scheduleShown`, `crowdingShown`, their types (`ScheduleShown`, `CrowdingShown`, `CrowdingView`, `DayChoice`, `SingleInterval`, `IntervalChoice`), and the
   buttons that set them (`ScheduleButton`, `GroupChartButton`, `CrowdingButton`, `ScheduleButtons`) with `scheduled` and `charted`.
2. **New `lineParts.tsx`**: what other panels take from LineInspector: `rowsIn`, `capsFrom`, `limitsFrom`, `Spot`, `Spots`, `NO_SPOTS`, `LoopDirection`, `RoundTrip`, `selfTransfer`,
   `transferLines`, `TwoRows`, `StopTransfers`, `stretchLooks`, `StretchHalf`, `StopToday` and their constants.
3. `spotsFrom`, `waitSpotsFrom`, `heldFrom` and the train controls stay: only the line panel uses them.

Moves only, no props added. Both files are needed: with only the first, LineInspector, BusInspector and ExactStops still form a loop; with only the second, all of the neighbours do.
With both, none is left (worked out on the import list, not built). `CrowdingPanel` may keep importing `useEndNames` from BusInspector.

Traps:
- `lineParts.tsx` takes `vehicleOf` from `game/vehicle`, and `Limit` from `schedule` as a type only.
- Message keys stay `lineInspector.*`. `checks/l10n.mjs` finds a key's folder by its file name, and both are in the same folder.
- `wiki/stop-times.md` names `LineInspector.tsx` for `RoundTrip`, and `docs/code-map.md` lists the folder's files.

Readers of what would move (grep, imports):
- `scheduleShown`: CrowdingPanel.tsx:38, schedule.tsx:36, StationInspector.tsx:55, TrainInspector.tsx:24. Owner: `panelOpen.tsx`.
- `crowdingShown`: SchedulePanel.tsx:38, schedule.tsx:35, ui/TroubleList.tsx:29. Owner: `panelOpen.tsx`.
- Buttons: LineInspector.tsx:57, 58, BusInspector.tsx:43, GroupInspector.tsx:39. Owner: `panelOpen.tsx`.
- `RoundTrip`, `StopToday`, `StopTransfers`, `StretchHalf`, `stretchLooks`: BusInspector.tsx:43. `StopToday`: ExactStops.tsx:18. `transferLines`: CrowdingPanel.tsx:36.
  `TwoRows`: GroupInspector.tsx:38. `capsFrom`, `limitsFrom`: SchedulePanel.tsx:29. Owner: `lineParts.tsx`.

About 220 lines moved, 15 to 25 more in all (two import blocks). Both are estimates. Sonnet, about 35 minutes, judged by T-8031, a change of about the same size.

## Deletes
Nothing is replaced. No dead code turned up in the file.

## What the player will see
Nothing, either way. No strings, no changelog item, no track rule rows, no goal touched.

## Edit time and derived state
No change to either.

## Order
**None of the waiting plans names a file of the loop.** Their production files:
- T-8011 and T-8017: the simulation. T-8017 opens one line's panel as a check.
- T-7998 (in tree t7998 now): `Blueprint.tsx`, `MoneyTab.tsx`, and nothing changed under `inspector/` so far. T-7883: the same two.
- T-7997: `TrackInspector.tsx`, which isn't in the loop. T-8016: `ToolNotes.tsx`.
- **T-7783** has no plan yet and is the one that will edit this panel: `removeStop`, `stopEditAt`, `takeOut` and `dotClick`, with the group view's copy. Its shared helper fits in
  `stopEdits.ts`, which imports no panel, so it doesn't need this task.

If the smaller change is ever made, any time T-7783 isn't being built will do. The only open tree with changes to files of the loop is t5900, whose last commit is from 12-12.

## Proof (smaller change only)
Typecheck; the loop count again, showing the 8 files gone from it; one game run on the typical save opening a rail line, a bus line, a group, the schedule window and the
crowding window from their buttons, with no page errors and one screenshot. One production build that starts, since the dev server hides this kind of fault.

## Production files
trainworld/app/src/ui/inspector/panelOpen.tsx
trainworld/app/src/ui/inspector/lineParts.tsx
trainworld/app/src/ui/inspector/LineInspector.tsx#use#rowsIn#capsFrom#limitsFrom#Spot#Spots#NO_SPOTS#LoopDirection#RoundTrip#STOP_CHIPS#selfTransfer#transferLines#TwoRows#StopTransfers#STRETCH_MIN_PX#StretchLook#stretchLooks#StretchHalf#PANEL_MARK_FLOOR#StopToday#ScheduleButtons
trainworld/app/src/ui/inspector/BusInspector.tsx#use
trainworld/app/src/ui/inspector/ExactStops.tsx#use
trainworld/app/src/ui/inspector/GroupInspector.tsx#use
trainworld/app/src/ui/inspector/CrowdingPanel.tsx#use#DayChoice#SingleInterval#IntervalChoice#CrowdingView#CrowdingShown#crowdingShown#CrowdingButton
trainworld/app/src/ui/inspector/SchedulePanel.tsx#use#ScheduleShown#scheduleShown#scheduled#charted#ScheduleButton#GroupChartButton
trainworld/app/src/ui/inspector/schedule.tsx#use
trainworld/app/src/ui/inspector/StationInspector.tsx#use
trainworld/app/src/ui/inspector/TrainInspector.tsx#use
trainworld/app/src/ui/TroubleList.tsx#use
trainworld/docs/code-map.md
trainworld/wiki/stop-times.md

## Test files
None.

## For the next code health review
"Broken" and "no longer" in `FIX_WORDS` count ordinary feature work as fixes, so the fix counts in the other findings of 12-27 may be too high as well. Read the subjects before ranking by them.

VERDICT: simplest (leave it as it is)
