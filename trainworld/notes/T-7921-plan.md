# T-7921 plan: line alerts show only once the game is sure

**Call made mid-build, 12-26 16:06 (orchestrator, answering t7921's question 1):** The queue is moving, only slowly: the two openpair checks are a real test and give back 6 cores when they end, and four other jobs wait before you. Please don't free anyone's cores, and don't sit waiting. Write the code and the unit tests now (test:ts and the typecheck need no game), then do the baseline on master and the same steps on your tree in one go when cores come, with TW_CORES_WANT=2. The plan's stop rule stays: if master doesn't flash, report that instead of calling the task done. If there are still no cores when everything else is finished, report 'Code written' and name the two game runs as what is left; I'll have them run. Question: "T-7921 pre-edit master game setup cannot acquire cores after 60s and twice at 170s. Ledger shows all 14 claimed and the same two openpair checks and two Rust jobs across retries. I recommend freeing the ledger if stuck and retrying the baseline. Can you check whether the queue is moving or advise if I should stop?"

**Call made mid-build, 12-26 16:08 (orchestrator, answering t7921's question 2):** Please don't restore and reapply your edits: losing them isn't worth it. I'll take the master run. Write the probe as one file in your scratch folder that takes the page address, the same steps for both versions, and put the exact command in your report; I run it on master's build. You run it on your own version at 6105 when cores come (a claim of 3 is fine); if none come by the time the rest is done, report 'Code written' with both runs left and I'll do both. You don't need to wait for master's result to finish the code. Question: "play.mjs fixes the claim at start (3 here), and I can only use the hosted game on 6105. To do the master run if cores free up, I propose temporarily restoring my app files with agent-tree restore to run the probe on my unchanged HEAD and reapplying my edits, then checking the fixed version. Is that ok or do you want to handle the two runs?"

**Call made mid-build, 12-26 16:22 (orchestrator, to t7921):** Neon's review passes with no findings. Master does flash (artifacts/trainworld/scratch/t7921/master.log: a two-stop line goes broken with 'No route between these stops', then planned, then running), so the cause stands. What is left is your own version: (1) the probe's second half timed out after 30 s on master at line 50, waiting for a third stop with an alert. Read why (did the click add a stop on the other line's station at all, or did the alert come under another selector?) and mend the probe. (2) Run the probe on your build at 6105: the alert must not show at two stops, and a line that is truly broken must show its reason and keep it through the other line's edit. (3) The big-save check from your notes, once the first network is on the map. Start each game run in the background with its output in a log and wait on the log with checks/wait.mjs: TW_CORES_WANT=2 got cores after about 6 minutes for me, so a wait of up to 15 minutes is normal and not a failure. If the hosted game hangs in launching again, stop it and start it once more before you report. Then the closing steps, and report with Fate: done if all three hold.

Written 2026-12-26 by reading master at e1b5932e0. Nothing was run, so the cause is read from the code, not reproduced. One landing, app only, no Rust.

Her words: "when assigning a new line it flashes "no route" at the top before it has really tried calculating a route and then often it goes away once it considers crossovers / finds a route. so stuff moves around before then. would be nice if we only showed these sorts of alerts once we are sure", and "yeah, while still calculating trips probably. no worries can come later."

**One difference from her guess**: the flash isn't tied to trip calculation. The route and its crossovers are decided inside the click. What comes later is the line's trains (its timetable work), and the page takes "no trains worked out yet" for "no route".

## 1. Cause

1. **"Not worked out yet" is read as "broken".**
   - A stop click is answered before its train work (`commit_local` leaves it owed). The page gets the line's rows at once, then again after the train work (`rowsSoon`, `followSteps`).
   - In the first rows a new line has `broken` false (the track has a route) and `ok` false (no service yet).
   - `toWorld` in `clockSnapshot.ts` calls that status "broken": its last branch is everything not ok with two or more stops.
   - `issue` is empty, because the sim sees nothing wrong, so `faultText` falls to its default: "No route between these stops". When the train work ends, the alert goes.
   - Same for a copied line and a broken line just mended. The Lines tab says "Broken" and the Issues count goes up by one for the same moment.
2. **A line that really is broken first shows the wrong reason.**
   - The reason comes from the `routeFaults` question, which the worker keeps until the train work is done (`clockFollowUpOrder.ts`, `query` is "wait").
   - Until then the panel has no fault and shows the same default text, then swaps it for "Trains can't turn back near X" and the like.

## 2. The rule

**A line is broken only when the track says so (`broken`), and the alert's reason shows only once the game has answered for that line.**

- The "this is final" fact exists already: `Network::line_broken`, set by `check_line` as each edit is applied (`net/derive.rs`), crossovers included. Every row carries it. Only the status formula ignores it.
- Status gets one more value, `"owed"` (the sim's word): two or more stops, not broken, not ok. Everything that reads status then follows, with no timer and no second flag.
- **Nothing true is hidden.** A broken line is "broken" in the first rows, so the Lines tab and Issues list say it at once. Only the reason box waits for its answer.
- **Nothing vanishes over unrelated work.** The fact is per line. An alert already up keeps its last answer while a new one is asked.
- **Why nothing simpler works**: a delay would hide true alerts and still flash on a big save. Dropping the last branch to "planned" would flash the Construct button on a line over built track.
- Track rules: 0 rows added, 0 removed. Goals: none touched.

## 3. Every alert of this kind

| Alert | Can show on an unfinished answer? | After |
|---|---|---|
| Line panel, broken line box | yes, causes 1 and 2 | fixed |
| Lines tab "Broken", group row "Broken" | yes, cause 1 | fixed |
| Issues list row and count | yes, cause 1; its hover, cause 2 | fixed |
| Map and diagram hover "not running" | yes, cause 1 | fixed |
| Crowding panel closing itself on a "broken" line | yes, cause 1 | fixed |
| Fault and detour marks on the map, detour rows in the panel | no: drawn only from an answer, asked after the train work | unchanged |
| "Held" alerts, reversal and capacity tags | no: from finished train work, the old figures until the new ones | unchanged |
| "Repeats track" alert | not falsely. It can blink off if an edit removes track the old trains used (its rows are empty until the train work) | unchanged, see 9 |
| Hover "unreachable" and "breaks line" | no: from a finished trial of the click | unchanged (T-7781 owns it) |
| Crossover offer, refusal messages | no: sent with the edit's answer | unchanged |

## 4. Changes

- **`game/types.ts` `LineStatus`**: add `"owed"`: has a route, its trains aren't worked out yet.
- **`workers/clockPatchLines.ts` `lineStatus` (new)**: the formula moves here from `toWorld`, so it can be tested alone. In order: running, inactive, ok is planned, broken is broken, under two stops is planned, else owed. **`workers/clockSnapshot.ts` `toWorld`** calls it.
- **`game/lineRunning.ts` `IdleWhy`, `idleWhy`**: a kind `"owed"`. The bullet stays dimmed until trains run, as for a one-stop line, so it changes once.
- **`game/routeFaults.ts`**
  - `Answer.lines` also holds `null` for a line that was broken when asked and came back with no fault. A line that wasn't broken when asked gets no entry, so an old "no fault" can't pass for an answer after it breaks.
  - `brokenLineText` takes the entry and returns nothing while there is none. `null` gives today's text from `issue`.
  - `visibleFault` treats `null` as no mark.
  - `startRouteFaults` drops the whole answer today when the worker sends no rows (`d.length ? next : empty`). It must keep `next` whenever it has an entry or a refusal: a broken line with no fault comes back as no rows, and its alert would never show.
- **`ui/inspector/LineInspector.tsx` `RailLineInspector`**
  - The box shows only with a text.
  - While owed: the subtitle without a distance (`brokenSub`, an existing string), no Construct button, and Round trip, Top speed, the profile and the auto schedule controls stay out, as they'd read zero. Trains and Fare stay, so they no longer leave and return.
- **`ui/LinesTab.tsx` `GroupFigures`**: its fallback calls anything else "broken". Say it only if a line is; otherwise blank, as `statusText` gives for owed.
- **`ui/TroubleList.tsx` `itemsOf`**: the row stays; its hover is empty until the reason is in. `faults` there takes `null` entries, and a missing text joins to an empty hover.
- **`game/bridge.ts` `listLines`, `getTimetable`**: give `null` for owed ("no figures yet"), so outside tools see no new word. Its exported types (`ListLinesOpts`, the line and timetable rows) leave `"owed"` out too.

## 5. Readers

`lineStats[..].status` compared with "broken" or "planned" (`app/src/`, by grep; one owner, `lineStatus`). Those comparing with "running" need nothing: owed isn't running, as "broken" wasn't.

- diagram/view.ts:383, :457, :524 (owed is drawn, right: it has a route), :639, :641 (falls through to the name and riders)
- game/lineRunning.ts:59, :60; game/routeFaults.ts:168
- main.ts:301 (owed no longer counts as broken track), :558 (bus only)
- map/stopMarkers.ts:1212 (an owed line has a route to lose, right); map/trackHover.ts:98, :100
- ui/inspector/CrowdingPanel.tsx:889, :953 (stays open while owed, right)
- ui/inspector/LineInspector.tsx:628, :910, :939, :951, :952, :970-973
- ui/LinesTab.tsx:53, :123, :417; ui/TroubleList.tsx:72
- game/bridge.ts:477, :491, :660; types at :79, :100, :210
- map/busLayer.ts:521 (bus only: owed reads as "broken" did, no change)

`routeFaults`: LineInspector.tsx:911, TroubleList.tsx:157. `answer`: routeFaults.ts only (`visibleFault`, `routeFaults`, the ask).
`brokenLineText`: LineInspector.tsx:912, TroubleList.tsx:74. `faultText`: also map/routeMarks.ts:66, always with a fault.
`idleWhy`: LineInspector.tsx:909, BusInspector.tsx:547, lineRunning.ts:107.

## Deletes

- The "anything else is broken" branch in `toWorld`, and the default "No route between these stops" for a line not yet asked about. The string stays, for a real answer.

## 6. What the player will see

Picking the second stop of a new line no longer flashes "No route between these stops": the panel keeps its shape, then the round trip and the rest of the figures come in once. The Lines tab and the Issues count don't flicker either. If the line truly has no route, the Lines tab says "Broken" at once and the panel's box appears once, already with its real reason. On a big save that box can come a few seconds later than now, since it waits for the reason. No string is added or changed.

**Not asked for**: nothing.

## 7. Edit time and derived state

- No new scan, question or work per edit: one comparison per line row, where the formula is now.
- Derived state: none. Status is worked out from the row, as today.

## Production files

- trainworld/app/src/game/types.ts#LineStatus
- trainworld/app/src/workers/clockPatchLines.ts#lineStatus (new)
- trainworld/app/src/workers/clockPatchLines.test.ts#*
- trainworld/app/src/workers/clockSnapshot.ts#toWorld
- trainworld/app/src/game/lineRunning.ts#IdleWhy#idleWhy
- trainworld/app/src/game/routeFaults.ts#Answer#routeFaults#visibleFault#brokenLineText#startRouteFaults
- trainworld/app/src/game/routeFaults.test.ts#*
- trainworld/app/src/ui/inspector/LineInspector.tsx#RailLineInspector
- trainworld/app/src/ui/LinesTab.tsx#GroupFigures
- trainworld/app/src/ui/TroubleList.tsx#itemsOf
- trainworld/app/src/game/bridge.ts#* (`listLines`, `getTimetable` and three types)
- trainworld/docs/ui-panels.md
- trainworld/changelog/next.json

(`docs/ui-panels.md`, "Trouble list": a line is listed as broken only when its track is, and its reason comes once known.)

## 8. Tests and done

- `clockPatchLines.test.ts`: a table of `lineStatus`. Must show: two stops, not ok, not broken is owed; broken is broken whatever ok says; one stop is planned.
- `routeFaults.test.ts`: no entry gives no text; `null` gives the text from `issue`; an answer with no rows for a broken line keeps its `null` entry (move the step that reads an answer into a small function if the test needs it). The existing `faultText` results don't change.
- `npm run check --prefix trainworld/app`, then `npm run test:ts --prefix trainworld/app src/workers/clockPatchLines.test.ts` and the same for `src/game/routeFaults.test.ts` (`checks/app-tests.mjs` takes no filter and runs them all).
- **One game run** (`checks/play.mjs`) that records every status and alert text the page shows, not only the last:
  - a new line over two joined stations on built track: never "broken", no alert, Issues count unchanged throughout. Run the same steps on master first: it should show the flash. **If master doesn't flash, stop and report**, because the cause above is then wrong or incomplete.
  - then a third stop on track joined to nothing: "broken" in the first rows, and the box's first text is its last.
  - then a stop edit on another line: the broken line's box stays up throughout.
- Changelog, one item: "a new line no longer flashes \"No route between these stops\" before its trains are worked out".

## 9. Unsure

- **Not reproduced.** The code path is clear, but the master half of the game run is the proof.
- **A settled line that is neither ok nor broken.** By reading, `check_line` and the service build agree, so owed always ends. If one existed it would show no alert where it now says "No route". The game run should also load the big save in `checks/player-saves.json` and list any line still owed once its first network is on the map, without waiting for trips (`wait.final()` takes minutes there): none expected; any found goes in the report before landing.
- **The "repeats track" alert** can blink off during the train work after some edits. Left alone: rare, and keeping it up needs the old rows kept somewhere.

## 10. Order, size, builder

- **Waits for nothing.** No shared function with T-7922 (`map/cellLegs.ts`, `map/stationTool.ts`), T-7727 landing 2 (`issues.ts`, `clockEdits.ts`, `lineTool.ts`) or T-7781 (`stopMarkers.ts`, `lineToolAhead.ts`, `clockQueries.ts`, `clockClient.ts`). T-7595 edits `TrainLength` in `LineInspector.tsx`, another function. The changelog file is shared by all.
- T-7727 landing 2 lets an unreachable waypoint go in and break the line. That uses the same status and box, so it gets this rule either way round.
- **About 45 min.** Launch to landing: T-5631 (panel questions, 60 lines added) 23 min, T-6165 (one wait per layer, 54 lines) 28 min, T-6517 (these same alerts, 251 lines) 130 min. This is nearer the first two, with more files and a two-sided game run.
- Builder: Claude Sonnet. App only, files known, easy to check.

VERDICT: simplest
