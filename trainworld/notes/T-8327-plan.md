# The small trips bar fills evenly and keeps one text

**Call made mid-build, 12-29 14:20 (orchestrator, to t8327):** Yes: give both replays independent clock ticks; that is test setup, and the expected drops stay as they are. Then finish: typecheck, the listed tests, gates, docs, changelog. No game run: our checker looks at it on player-big.save. Report with the final strings and 'Fate: done' or what is left.

**Call made mid-build, 12-29 14:26 (orchestrator, to t8327):** Neon's review (C:/Users/anita/projects/maps/artifacts/trainworld/review/t8327-T-8327-final-20261229142033205429-neon.md) has three points. 1 (clock ticks in both replays) you are doing. 2: in demandProgress.ts keep the run alive by the stored fact that its final has not finished (s.refinedAt === undefined && !s.refused) instead of comparing versions, so a new calculation that waits for city data starts a fresh bar and its time left doesn't grow. 3: settleIdle() and fail() must leave tripsWait empty, else the bar can stay after opening another game. Check each against the code, fix the real ones, one test each for 2 and 3, and say in the report which were real.

**Call made mid-build, 12-29 15:23 (orchestrator, to t8327):** Our look on player-big.save: one fault, the rest passes. Two line edits were made during the first calculation, 20 min before its end. At its end the bar stood at 99% with 'A few seconds left, 2 days behind', then fell to 4% and 0% and said 'About 16 min left', and the follow-on calculation those edits needed took 22 s (2 min, 1 min, 20 s, 10 s; the bar went away at 75%). Two causes, find both in the code first: (1) an edit made during a running calculation adds its follow-on to the wait from the moment of the edit, so the end of the first is not the end of the bar; Anita wants one steady bar until the newest edit is counted. (2) the follow-on's estimate was the first calculation's 16 min, not that of a recalculation with everything already loaded, which the game has figures for (or should learn from the last one). Mend them in the one place that works out the wait, not with a special case at the hand-over. The bar may fall only when an edit is made. Extend the existing test with this sequence: a first calculation, two edits in it, its end, the follow-on. Tests, typecheck, gates; no game run, our checker looks again. Report in at most 10 lines, Fate: done.

**Call made mid-build, 12-29 15:27 (orchestrator, answering t8327's question 1):** Yes, change it: Anita's choice of 12-29 (one steady bar) replaces that part of T-4359. One wait for as long as calculation goes on, same-network follow-ons included, until it is really idle; the same-network test now expects the bar to go on. Three limits. (1) It never falls without an edit: a follow-on nobody could foresee takes its share out of what is left of the bar, it doesn't restart it. (2) The time left for a follow-on comes from the last recalculation or the edit timings, never from the first load's 16 minutes. (3) T-4359's own fault stays fixed: no loading card held up by an edit's calculation, and no bar standing full for minutes. Add the DECISIONS line's new wording to your report, I put it in. There is no log of the worker's state; what our checker wrote down is in artifacts/trainworld/scratch/t8327/look, and the figures were 99% -> 4% -> 0%, 'about 16 min left', then done in 22 s. Question: "T-8327: early edits can restart the initial load immediately (first 40%), consuming the queue. The load then covers those edits but a pack or detail change can force a same-network recalculation with no intervening idle tick. Current approved T-4359 rule and demandKept test start a fresh bar for that case. A truly queued edit with a distinct service already forces the half cap, so cannot by itself account for 99%. I would keep one wait for any continuous calculation, including same-network follow-ons, until demand actually goes idle, updating the same-network test to expect continuity. I would"

**Call made mid-build, 12-29 15:42 (orchestrator, to t8327):** Neon's second review: three faults, trainworld/notes/T-8327-review-2.md (main checkout: C:/Users/anita/projects/maps/trainworld/notes/). Check each against the code first. The common cause is one flag, loading, standing for two questions; ask each its own. (1) A calculation for a reached city (barrier) has a measured time left: use it; the edit guess is only for calculations an edit started, so gate on run.barrier. (2) A same-network follow-on is known the moment a pack opens or changes detail during the running calculation, not first at its end: reckon it in from then, as an edit's, so the bar slows early instead of standing at 99% for minutes. Only when it turns up in the last seconds, with the bar already full, may the bar step back once, to what is really left: a full bar for minutes is worse. (3) queued means a calculation really waits behind the running one. An early edit that restarts the load has nothing behind it, so no phantom share, and a second such edit moves the bar back again. A test for each of the three. Tests, typecheck, gates, at most 8 lines, Fate: done.

**Call made mid-build, 12-29 16:41 (orchestrator, to t8327):** Second look in the game: everything passes but one case. PASS: the first calculation with two edits, and one idle edit left alone. FAIL: one idle edit, then a pan to other cities while trips calculate: the bar reaches 97%, vanishes for 2 s and starts again at 0% with "4 min left". Cause, from code: a pack opened by the pan during the solve makes it stale, so demandClientPublish.ts (T-4055, "if (stale) this.h.waiting = ...") solves again after it, and the bar learns of that second solve only when the first ends. Master does the second solve too; that double work is a task of its own, T-8350 (don't change it here). Mend the bar by its own rule, one steady bar until the trips are final: the moment a solve is known to be stale, or anything else is known to follow it, the work that follows counts as part of the same bar, its time in the time left, and nothing disappears between two solves of one run. The bar may slow down or stand; it never falls or vanishes. Look for the other ways a solve gets followed by another (a zone reopened, a country's pack arriving, a second edit, the weekend part) and say for each that the rule holds. A test with a pack opened at 50% and at 95%. Rebase first (agent-tree.mjs rebase), then typecheck, tests, gates. No game run of yours: our look repeats the pan. Claim with --min 2. Fate line as before.

**Call made mid-build, 12-29 16:48 (orchestrator, answering t8327's question 1):** Yes: remove the 99% exception and change those two expected results (list old and new in the report); a drop is allowed only at the player's own edit. When a pack arrives late, the bar stands where it is until the work catches up, and the time left goes up at once to the honest figure, so nobody reads a nearly full bar as nearly done. T-8350 will remove most of these second solves later. Question: "The latest never falls rule conflicts with two approved test expectations for a pack first seen at 99%, and earlier edits allowed drops. Should I remove the 99% exception and change those tests, keeping only explicit player edit drops, or preserve both prior exceptions? I recommend removing the 99% exception and keeping edit drops to match the pan request."

**Call made mid-build, 12-29 16:59 (orchestrator, to t8327):** Correction to the cause I gave you: the second solve in the pan case was not T-4055's stale one. By the look's log it is stamped 2.4 s after the edit's final, and calculating had gone off in between. Level checks are held while an edit settles (T-2180); once the final shows, the check opens a coarse city at full detail and that one city is solved (135 s after 271 s). Nothing is stale before the final, so a mend that waits for a stale solve leaves the bar vanishing and restarting. The rule stays, one bar until the trips are final, with the end defined right: the run ends only when the level check held for the edit has run and levels.releveling is empty, and a city that check opens belongs to the same run (the bar stands, the time left goes up to the honest figure). See trainworld/notes/T-8350-plan.md, cause and point on T-8327. A stale solve (T-4055) follows the same rule. Test this order: final, 2 s, level check opens a city, its solve, end.

**Call made mid-build, 12-29 17:08 (orchestrator, answering t8327's question 2):** Yes, demandLodState.ts is yours for that getter: nobody works on it, T-8350 is built after you. Read only, one name that says what it means (a level check or releveling is still coming), and the bar's end reads that one getter, no second copy of the condition. When the timer runs out without opening a city, the bar must end at once: make sure something the bar watches changes then. Question: "T-8350-plan calls demandLodState.ts its own, but only DemandLod can see the private lodTimer. I recommend adding a read-only getter there for editsSettling or a scheduled level check or releveling, with no timing changes, rather than copying the timer elsewhere. Is that file available to me for this getter?"

**Calls after the check (12-29, T-8327-check.md); where the text below differs, these hold.**
- `demandWork` and every other signal left without a reader goes; `editHeld` stays for the recorder (demandTrace.ts), its test unchanged. `statusTag.recomputingHere` is rewritten in place to "Calculating trips…"; the other five strings go.
- An edit's wait counts as moving in demandProgress.ts (162, 169), so the bar ticks while only an edit runs.
- The test's comment cites ui-panels.md "Status and busy tags". Commands: `npm run typecheck --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app src/game/tripsWait.test.ts`, the same for `src/workers/demandKept.test.ts`, `node --experimental-strip-types trainworld/checks/load-bar-model.mjs`. The game look is ours, on player-big.save.
- **Anita, 12-29: "yes one steady bar. 1 day behind can move into hover sure. i think we can drop "after your change..." as well. doesntreally matter that much. just say calculating trips."** So there is one text while trips are calculated, for whatever reason: "Calculating trips…". `statusTag.calculatingAfterChange` goes with the other strings, and with it everything that only served to tell a player's change from the game's own (the mark on each `uncovered` entry, `editStamp` read for the text). The model keeps what the fill and the time left need: a new change adds work and may drop the bar once. The tag stays until every change and every city is in. Wherever the text below or its last table says "after your change", read "Calculating trips…".
- Starts once T-8323 is on master (loading.ts, loadBarCore.ts).

Design, 12-29. Build after T-8323 has landed. Waits for Anita's answers in part 6.

Anita, 12-29: "often the bar looks like 95% full but it says like 6 min left. which is just a bit sad. also it often flips between 'calculating trips here' 'calculating trips after your change' 'calculating trips in 356 cities' and it doesnt always really feel connected to actual player input".

Her earlier calls, all kept unless part 6 says otherwise: 11-25 (T-4264) a bar passes half only on a time left we can measure; 12-11 (T-6202) time left is worked out fresh and may go up; 11-06 (T-2622) the 4x cap never depends on the camera; 11-04 (T-2409) "maybe 'calculation 1 day behind' instead of trips"; 10-30 (T-1851, from her text review) the tag goes when the city in view is done.

## 1. What it does today, counted from her play

Source: the newest session in `play2-2026-12-29.json`. Its tag log runs from 8.5 s to 978.8 s of 982 s (634 entries), so it covers nearly all of it. The page was hidden for 1 s only. The loading card went at 118.8 s; the counts start there (863 s). The log keeps the fill in whole tens (90 means 90-99) and does not keep the hover, so "6 min left" itself is not in it.

**Text.** It changed 147 times, about once every 6 s.
- 100 changes came within 3 s of another city coming into view, 35 were terrain starting or ending, 2 map tiles, 10 the calculation's own steps. None came at an edit.
- In 91 cases it went A, B, back to A; 70 of those within 5 s.
- "Loading data…" and "Loading data" came up 53 times, never for 3 s. "Downloading terrain…" 18 times, 16 of them under 3 s. These cause most of the flipping.
- The calculating texts swapped among themselves 14 times: 8 with the map, 6 as cities finished. "Here" never showed in this session; it did in the three before it.
- "After your change" probably showed before she had changed anything: from 194.7 s, while the first edit logged is an undo at 255 s that changed nothing. At 171.5 s the game sent its own follow-up work after opening the save, and the tag counts any new network as the player's change.

**Fill.** Fill is time gone over time gone plus time left, and never goes back. Two things break it:
- *Edits queue.* The first calculation ran 171.6-625.5 s. Edits from 350 s on waited behind it, and one second calculation for all of them began at 623 s and was still running at 982 s. The fill treated both as one wait but did not count the second one, so it was in the nineties from 577 s to the end: over 400 s, with at least 359 s of work still to come at 623 s. This is her "95% and 6 min left".
- *The first guess was far too short.* At 241 s the bar was at half, as if about 70 s were left; the first calculation alone had 384 s left. At 286 s it was at 60% with 25% of that calculation's time gone.

Edits use a different estimate from the card's (each worker's unit times), and T-7916 did not touch it. The bar on screen also stepped back 31 times, because "Loading data" and terrain put their own bars in the same place.

## 2. The model

**One wait: from when trips start being calculated until every change is in.** One piece of code owns its fill, time left and whose change it is. The tag only draws it. Where the map is looking plays no part.

- **Time left** = what is left of the running calculation, plus one more as long as this one if a change waits behind it, plus city data still to load for it.
- A load's part is the card's own rule (`wholeLeft`), shared. An edit's part is its workers' own times. Until those are measured, use the longer of the workers' guess and the card's rule for the cities being calculated (worked out once per calculation).
- **Fill** = time gone over time gone plus time left, as now. It never goes back, except once when a change adds work: then it is placed again from the new time left. It still stops at half while the time is a guess.

| What happens | What the bar does |
|---|---|
| An edit, nothing running | A new bar from empty |
| An edit while trips are calculated | The time left goes up and the fill drops once, together |
| Three quick edits | They share one calculation: one drop, at the first. An edit that restarts the calculation places the bar again |
| The map moves to another city | Nothing |
| The city in view is done, 356 others are not | Nothing: same text, same bar, until all are done |
| The game just opened | The card says it. Once the card goes or is closed, the tag shows the whole wait, which is longer than the card's |
| Paused | The same, since calculating goes on. With "Recalculate trips while paused" off, "Trips recalculate when you unpause" and no bar, as now |
| Every change is in, but the same trips are calculated again | A new bar from empty, as now (T-4359) |

## 3. The text

| Old | New |
|---|---|
| Calculating trips here… | Calculating trips… |
| Calculating trips in 356 cities… | Calculating trips… |
| Calculating trips in New York… (after a click) | Calculating trips… |
| Calculating trips after your change… | unchanged, only after a change by the player |
| Calculation 1 day behind | the same words, as a line in the hover (part 6) |

**When it may change:** it starts as "Calculating trips…" and becomes "Calculating trips after your change…" at the player's first change that needs new trips. It stays so until all changes are in.

**Hover:** the time left in the card's words: "About 6 min left", "About 40 s left", "A few seconds left" (old: "Less than a minute left"; "Time left not known yet" goes). Then, as now: "Time capped at 4x while calculating trips", "Internet connection seems slow", "Calculating trips again after freeing memory".

**Other cities** need no count: the time left covers them, and each unfinished city has its own bar on the map.

**Other waits during a calculation:** "Loading data" stays off the tag, since the city's own bar on the map says it. "Loading map…" too. "Downloading terrain…" takes the tag only once it has gone on 10 s past the 1.5 s it waits today (the existing slow limit), because construction waits for it. Failures always take it.

## 4. Options

- **A (pick): the tag stays until everything is done.** Nothing about the map changes it. Cost: after opening a big save it stays some minutes after the city in view is finished.
- **B: with no change by the player, it goes when the city in view is done** (today's rule). Shorter, but it comes and goes as the map moves, which is the complaint.

Her play, before and after. "After" uses the real length of the first calculation and assumes the second takes as long, so the later figures are an illustration:

```
time       194 s   241   286   349 | 351 (edit)  490   577   625   800   955
before      20%    50%   60%   60% | 60%         80%   90%   90%   90%   90%   147 text changes
after        5%    15%   25%   39% | 20%         35%   45%   50%   69%   86%   about 2 text changes
time left   7 min  6     6     5   | 12 min      10    8     8     5     2
```

A change at 955.7 s would drop it once more.

## 5. The change

1. New `game/tripsWait.ts`: the signal (fill, time left, the player's change or not) and the pure step that makes it. `demandProgress.ts` feeds it each tick, also while only an edit is calculated; it writes the signal at most four times a second. It replaces `solveLeft`.
2. `loadBarCore.ts` `tickWait`: "work was added" places the bar again at the next known time left. This is the only way back.
3. `demandClient.ts`: each uncovered network notes whether the player made a change since the last one sent (`editStamp` in `editCap.ts` moved). The game's own follow-ups then don't count as hers. The 4x cap keeps its own rule.
4. A waiting change counts from the queue itself, also behind the first calculation after opening. `editHeld` is not set there today, which is why her queued edits were not counted. One expected to go at the quick local result still adds nothing.
5. `StatusTag.tsx` reads the signal. **Deleted there:** `tagSolve`, `solveWait`, `tickSolve`, `shownLeft`, `afterChangeLeft`, `solveShare`, `recomputing`, `waitText`'s calculating cases, `wholeSolveUnseen`, `editUnsettled`, and their three effects. Also deleted: `solveLeft`, `solveRestarted`, and the strings `calculatingCities`, `calculatingPlace`, `recomputingCities`, `leftMinutes`, `leftUnderMinute`, `leftUnknown`.
6. Docs: "Status and busy tags" and "Time left and bars" in ui-panels.md, the tag's lines in demand-runtime.md. One changelog line. Translations go through the usual batch.

**Check, no game run:** a unit test feeds her play's recorded times (sent 171.6, changes 350.1, 361.5, 410.3, 481.1, 497.8, 955.7, first final 625.5, second sent 623.3, and the 104 city changes) through the new step. It expects: the fill falls only at 350.1 and 955.7; the text changes once among the calculating texts; the fill always equals its share of gone and left, or is held by the half limit or the never-back rule; moving the map changes nothing.

**One game look:** her big save. Pan between cities, make an edit, make another behind it. Log fill, time left and text each second against the real end, with both first guesses.

**What could go wrong:**
- The card's rule was fitted on loads, not edits, and the recording has no worker times, so the longer-of-two guess is untested. The look decides it. If neither guess is close, say so and don't tune on one save.
- A change waiting behind a load may take less than "as long again". The time left is then too long and the bar finishes early.
- When a guess is short, the fill still waits at half while the time left goes up. That is her 11-25 rule.

## 6. For Anita

1. Old -> new: "Calculating trips here…" and "Calculating trips in 356 cities…" both become "Calculating trips…". OK?
2. After opening a save, may the tag stay until all cities are done, instead of going when the city in view is done? My pick: yes, otherwise it comes and goes as you move the map.
3. "Calculation 1 day behind" was your wording for the tag. May it move into the hover, so the tag keeps one text? My pick: yes.

If 2 is no, build option B. If 3 is no, it stays on the tag once a day has passed, whatever city is in view.

## 7. Every phrase that stays, and when it shows

The first that fits wins.

| Phrase | When |
|---|---|
| Demand could not load | Trips can't be calculated at all |
| Toronto could not load | The city in view failed to load |
| Terrain could not load | A terrain download failed; click to try again |
| Trips recalculate when you unpause | Changes made while paused, with "Recalculate trips while paused" off |
| Downloading terrain… | Slow terrain; with no trips being calculated, after 1.5 s |
| Calculating trips after your change… | Trips are being calculated and a change of the player's is not in yet |
| Calculating trips… | Trips are being calculated for any other reason |
| Loading data | City data is loading and no trips are being calculated |
| Loading map… | Map tiles missing for 3 s, no trips being calculated |
| Loading data… | The city in view waits for its figures or bubbles, no trips being calculated |
| Loading Boston… | A clicked city's data is loading, no trips being calculated |

While the loading card is up, the tag leaves the load's own news to it, as now.

## Production files

- `trainworld/app/src/game/tripsWait.ts`
- `trainworld/app/src/game/tripsWait.test.ts`
- `trainworld/app/src/game/loadBarCore.ts`
- `trainworld/app/src/game/loading.ts`
- `trainworld/app/src/game/demand.ts`
- `trainworld/app/src/ui/StatusTag.tsx`
- `trainworld/app/src/workers/demandProgress.ts`
- `trainworld/app/src/workers/demandLoadModel.ts`
- `trainworld/app/src/workers/demandClient.ts`
- `trainworld/app/src/workers/demandClientPublish.ts`
- `trainworld/app/src/workers/demandClientSolve.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-panels.md`
- `trainworld/docs/demand-runtime.md`
- `trainworld/changelog/next.json`

VERDICT: build option A after T-8323: one wait that counts queued changes, one owner for fill and time left, and a text that only the player's own change can alter.
