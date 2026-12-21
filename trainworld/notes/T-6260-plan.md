# T-6260 plan: a load starts calculating trips when the track shows, not when the lines do

**Call made mid-build, 12-21 06:22 (orchestrator, to t6260):** Review PASS (Neon, artifacts/trainworld/review/t6260-neon-review.md): nothing to fix. Finish the task: the player-path and kept-trip checks of the plan (one New York load without kept trips and one with them, plus one empty new game and one save with stations but no lines: the clock starts and the loading card goes in each), held saves, the full closing steps, your notes and a changelog item only if the plan says a player notices. Rebase onto master first (T-7202 just landed in sim/, so build your tree's WASM after it). No benchmark: name the exact perf_bench command and the stop rule from the plan in your report, and a builder will run it.

**Call made mid-build, 12-21 06:32 (orchestrator, answering t6260's question 1):** Yes: one extra New York load as setup, saved and reopened the way t328's cache check does it. Then the kept check, no timings. If the reopened slot shows no kept trips, stop and report what the page held, don't try a third way. Question: "T-6260: empty, stations-only, real NYC fresh load ordering, score and added train all passed. Probe then timed out clicking Saved games to prepare the kept-slot fixture, before kept assertions, and the throwaway profile closed. May I do one extra NYC fresh load only as setup for the kept check, using the existing t328 cache check flush approach to save and reopen the slot? I recommend yes to finish the kept check, no performance measurements. Alternative is to stop short of that check."

**Call made mid-build, 12-21 06:37 (orchestrator, to t6260):** You were right to stop. Your log says the early lookup itself missed (ahead=true, miss none): netAhead found no kept result under the save's key, so nothing could be showing at the paint. That is either the setup or something this change broke, and one comparison settles it: run the same setup and reopen on master (a throwaway app on master's files, for example a checkout of master's six changed app files served from your scratch, or your tree with the change put aside and put back) and on your tree. Two loads each, no timings. Record on both: loadKey at the final's write (key, svcKey, snapshot present), whether the write carried 'ahead' (demandClientCache.ts, the lk?.snapshot && lk.svcKey === keyOf(s.svc) line), netSaved's exit point on the flush, the slot's stored ahead key against the key netAhead asks for on the reopen, and aheadLog. If master shows the kept trips early and your tree doesn't, find which moved message caused it (the snapshot now arrives before the state, so check what sets loadKey's snapshot and what order netAhead, snapshot and saved netAhead reach the page) and fix it at its owner. If master misses too, find a setup where master hits (MODE=prepare then MODE=reload twice of checks/t328-cache-check.mjs keeps the profile, and the second reload is the likely one), and run your kept check there. Then your check as planned: packs of the other workers wait for the whole state while kept trips show. Write what you find in notes/T-6260.md, rerun typecheck and gates, and report.

**Call made mid-build, 12-21 06:49 (orchestrator, answering t6260's question 1):** Yes, check the records you have, no new loads. The assertion was about your tree, so asking master only for 'kept trips shown before the snapshot' is right: say in the notes that it was your scratch probe and no standing test. Keep every other assertion. Both builds missing on the first reopen means it isn't this change; write down in notes/T-6260.md why (netSaved leaves while bars.job is set, so the save keeps the old key) and in your report say in one line when a player would meet it. Then rebase onto master, finish the closing steps and report. Question: "T-6260 comparison: both missed on first reopen, netSaved exited bars.job and wrote original key. Both second reopens hit aheadLog same and shown, both workers waited for state, lines before clock and card gone. Tree showed kept BEFORE paint as planned. Master showed kept AFTER paint but BEFORE state and snapshot. My scratch probe incorrectly asserted before paint on master too, so it stopped in verify(master) before verify(tree). May I check the saved records offline requiring shown ahead before snapshot on master, keeping strict before paint on tree, all other assertions intact? I recommend t"

**From the plan check (orchestrator 3, 12-21; notes/T-6260-check.md):** keep `onTrackShown` listeners persistent, not one-shot: `DemandClient` registers once, in its constructor. Starts after T-6596 and T-7310 land.

Written 12-21 against master e45622dee, read only (nothing built, run or timed). App paths are under `trainworld/app/src/`.
Figures are **measured** (from `artifacts/trainworld/perfbench/runs/`) or marked **guess**.

## Answer first
- **The lead is true, with one gap that decides the design.** In perf_bench the data is open long before the lines show, and the solve waits for them. In a player's own load it isn't open:
  the packs of every worker but the first, and all market packs, are held until the first whole state (T-4583, `stateHold`). Sending the network early and nothing else would win nothing for players. Both waits have to end at the track.
- perf_bench can't see this: it imports a save into a running page, and its packs go out before the hold is armed again (notes/T-4583.md says the player's path was never run).
- **Gain: about 5 s, 4-7% of New York's trip wait, about 4% of Tokyo's.** The saves tasks T-7265 and T-7305 already cut keep the same 5 s, so its share grows.
- **It only shows on loads with no kept trips:** a save file, a shared save, a new browser. A player's own slot shows its kept trips at once, and there this plan starts nothing earlier (below).
- **The cost:** lines may show a little later on a big save. Track and stations don't. This is the trade of DECISIONS.md 12-17 (from her "can draw track first, doesn't matter that much to me"), and the hold she agreed to on 11-28 was for "the map shows up sooner". No new question; tell her.
- Goals: Performance 2 gets truer, none less true. Track rules: 0 rows added, 0 removed.

## 1. The claim against the code
- `clockMain.ts#restart` runs `sendState()`, then builds and sends the snapshot. A first build has no pieces (`rowsCanGo()` is false), so it is one task, and `postTrackAhead` goes out in its middle, after the station step.
- The page dispatches when the network is in and `allOpen(need)` (`demandClientSolve.ts#flush`).

Measured, seconds from opening the file, 3 workers picked unless it says Auto:

| Run | Track | Data open | Lines | Solve sent | Trips | Earliest it could go | Gain |
|---|---|---|---|---|---|---|---|
| t7252-costs-nyc 1, 2 | 9.2, 9.8 | 7.5, 7.8 | 14.5, 15.2 | 14.4, 15.1 | 86.9, 90.0 | 9.2, 9.8 | 5.2, 5.3 (6%) |
| t7252-costs-nocosts 1, 2 | 7.2, 7.0 | 9.1, 14.6 | 13.7, 13.5 | 13.5, 14.6 | 89.7, 89.4 | 9.1, 14.6 | 4.4, 0 |
| t7265-auto 1, 2 (day 489) | 8.8, 9.3 | 6.0, 6.2 | 13.7, 14.2 | 13.9, 14.4 | 97.7, 94.7 | 8.8, 9.3 | 5.1 (5%) |
| t7265-three 1, 2 (day 489) | 9.5, 11.2 | 7.9, 9.1 | 14.3, 16.3 | 14.5, 16.4 | 75.1, 78.8 | 9.5, 11.2 | 5.0, 5.3 (7%) |
| v0.5.0.5 Tokyo (T-6596-plan.md) | 13.4 | 8.4 | 18.0 | 17.9 | 137, now 114 | 13.4 | 4.5 (4%) |

"Gain" is the most it can be: it takes off nothing for the snapshot's own build (0.05-0.12 s, notes/T-1029.md) or for shared cores.
In a player's load the packs open after the state today, so the solve goes later than the table says; moving that opening to the track saves the same track-to-lines gap (from the code, never timed).

## 2. Model
**Invariant: a network carries the number of the world state it was read from, and demand uses that number, never the page's current world.**
- The first state's number is fixed before the track is posted (`buildStateSteps` sets `version`), so the early snapshot can name a state the page doesn't have yet.
- What follows from it: a load's card and clock wait until the page has the state its network names. Without that, a small game's quick solve or a kept result would start the clock on a page with no world.
- **Why nothing simpler works:** moving the send alone makes `networkWorld` -1 (or the last game's number). Then the load's final counts for no world, and the score stays a dash (`points.ts#scoreSettled` needs `networkWorld` >= 0).
  Correcting the number when the state lands is a repair of something the worker already knows. Putting the snapshot inside `trackAhead` loses it whenever the page ignores that message (a page that already has stations).

## 3. What happens in the window (track shown, lines not yet)
- **The player edits:** they can't. The page has no world, so the tools do nothing, and the clock worker is inside one task. Anything sent waits in its queue until after the load's state, then goes as an edit during a load does today: its own snapshot, with its own later number, replaces the load's solve.
  The older solve's final names the older world, so no line settles on it.
- **The load is replaced:** from the menu or a panel the page reloads. A second save sent to the same worker waits in the queue; its "loaded" arms the hold again, and nothing is sent until its own network is in (`flush` returns while `gameLoadArmed()`). As today.
- **The model is rebuilt after a panic:** `restart` runs again and names a newer state. The page still has the old world, whose number is lower, so the card waits for the new one. State numbers never go down within a worker.
- **The load fails after the snapshot went:** `openFailed` takes the page to the start menu, which ends the solve with the page.
- **The network waits on the page** (border table, zone outlines, paused): it is submitted again with its own number. Today it takes the world of that later moment.
- **Kept trips are on screen:** the packs stay held until the whole state, as T-5453 decided. The card goes when the lines are in, so starting the workers would only delay it.

## 4. Sharing cores
- **Track and stations: no later.** Everything new starts after the track has been painted. Before that, the only change is one number on the snapshot.
- **Lines: later by up to 1-2 s on 4 cores (guess).** The clock worker still has about 5 s of single-thread work. T-4230 saw the first state take up to twice as long with packs opening beside it, on 2-3 busy cores. Auto gives 1, 2 or 3 workers for under 6, 6-11 and 12+ threads, so a normal machine has a thread left for the clock worker.
- **Trips:** the solve loses a little to the line work on a full machine, so expect 3.5-5 s net (guess).
- **Memory:** the solve's working memory now overlaps the line building. Read the tab's peak.

## 5. Changes
1. **workers/protocolDemand.ts `NetworkSnapshot`:** new required `world`: the number of the newest world state it was read from.
2. **workers/clockDemand.ts `buildSnapshot`:** fills it from `version` (already imported).
3. **workers/clockMain.ts:** `restart` marks a load snapshot as owed before `sendState()`. A small `sendLoadSnapshot` sends it once and clears the mark. It is called right after `postTrackAhead` in `stateSteps`' hook, and again at the end of `restart` for loads that post no track. The snapshot must stay after `buildStateSteps`, which pins fares, holidays and names. `clock.worker.ts`'s "start" snapshot stays as it is.
4. **workers/clockClient.ts `arrive`:** after a `trackAhead` is taken, later messages wait for the next paint, then go in order. That is the third copy of the "hold messages, paint, go on" block, so fold the three into one private method. New `onTrackShown(f)`, called at that paint, before the waiting messages (`submitNetwork` clears `cache.early`, which its listener reads), and only when the page drew the track.
5. **workers/demandClient.ts:**
   - `submitNetwork`: `networkWorld`, `finalWorld` and `netWorld` take `snap.world`. The `world.peek()` read goes.
   - `hold` gains `world`, set from the snapshot that takes it. One private `worldIn()` says whether the page's world has reached it (always true with no hold). `checkHold` and `settleIdle` return while it hasn't, and `checkHold` is asked again when the world changes, in a microtask so the lines are handed to the map first.
   - Constructor: `onTrackShown` runs `openRest` unless a kept result is shown (`cache.early?.shown`). `onFirstState` and the 20 s timer stay for the rest.
6. **workers/demandClientPacks.ts:** the comment on `stateHold` only.
7. **docs/architecture.md** (the `trackAhead` sentence): the load's network follows the track, and the other workers' packs open then unless kept trips are shown. **docs/code-map.md:** no change.

## 6. Readers (grep, 12-21)
- `networkWorld` / `finalWorld` (owner: `DemandClient`): editNote.ts:226; lineFigures.ts:122, :128; points.ts:111, :114; demandClient.ts:372, :652, :654, :658; demandClientPublish.ts:292; checks/t2682-editnote.mjs:34, :63; checks/t2773-pending-dip.mjs:119. All compare numbers; none needs a change.
- `netWorld` (same owner): demandClient.ts:657, :671; demandClientPublish.ts:81, :292, :695; demandAside.ts:325.
- `buildSnapshot`: clockMain.ts:835; clockDemand.ts:980; clock.worker.ts:407.
- `NetworkSnapshot`: clockClient.ts:149, :187, :189; demandCache.ts:82; demandClient.ts:610, :614, :713, :719, :812; demandClientCache.ts:95, :424; demandClientCores.ts:442, :457; protocolState.ts:885. The kept result stores one (`CacheAhead`): its `world` is from another session and is never read, since only `submitNetwork` reads the field.
- `submitNetwork`: main.ts:994; demandClient.ts:326, :331, :624, :735 (all resubmit a stored snapshot); demandTrace.ts:133.
- `hold`: set at demandClient.ts:378, :512, :575, :635; its `version` at :467, :664, demandClientSolve.ts:240, demandProgress.ts:203. Every other reader asks only whether there is one.
- `checkHold`: demandAside.ts:954; demandClient.ts:667, :709; demandClientCache.ts:249; demandClientPacks.ts:1151; demandClientPublish.ts:337, :428, :716; demandClientSolve.ts:504, :587, :658, :684. `settleIdle`: demandClient.ts:509; demandClientSolve.ts:92.
- `trackAhead`: clockMain.ts:919; clockClient.ts:1053, :1163; main.ts `onTrackAhead`. `onFirstState` / `stateHold`: demandClient.ts:267-281; demandClientPacks.ts:110, :114, :878, :1104.

## Deletes
- The page's guess of which world a network is of (`world.peek()` in `submitNetwork`), and two of the three copies of the paint-wait block in `arrive`. No switch and no old path kept. Saves are untouched.

## What the player will see
Opening a save file or a shared save on a big network finishes calculating trips about 5 s sooner. Track and stations show when they do now; lines may show a second or so later. Bubbles and city borders can appear before the lines on a small network. No player text.
One changelog item, area loading, only if the bench shows the gain: "Trips are calculated sooner when a big save loads".

## Not asked for
Nothing.

## Edit time and derived state
Edits: one number more per snapshot, no scan, no cache skipped. Derived state: none. The world number is stored once, by the worker that made it.

## Tests and checks
1. **Same network early or late** (Node, adapt `artifacts/trainworld/scratch/t6800/laps.mjs` in the worker's scratch; New York and Tokyo): the snapshot built at the track equals one built after the state in every field but `version`, its `world` is the state's number, exactly one goes out per load, and the state's digest is master's.
2. **The player's path** (one game run, `openGame({ save })`, the real New York save, which opens it through the Saved games panel): the other workers' packs open after the track and the solve is sent before the lines; the clock is never running while the world has no lines; after the final, `networkWorld` and `finalWorld` equal the state's number and the score shows. Then add a train to a line: its "calculating" label clears at that edit's own final.
3. **Kept trips** (same run, the slot loaded again): packs wait for the whole state, and the card goes only once the lines are in.
- **Done command:** `npm run check --prefix trainworld/app`, then `node trainworld/checks/gates.mjs --change feature`.
- **For the orchestrator at landing:** `node trainworld/checks/load-invariants.mjs run --saves nyc,tokyo` (the player's path; one whole solve, none thrown away), and one `perf_bench compare` of master and tree on `nyc` and `boblovespi-nyc-day489`, `--runs 2`, under the 4-core hold.
  **Stop rule, against master in that session:** track is later beyond the runs' spread, or the lines come later by more than the solve is sent sooner, or the tab's peak is higher beyond the spread. Judge the gain on "solve sent" minus "track": 5 s is about the spread of the trips figure itself.

## Production files
- `trainworld/app/src/workers/protocolDemand.ts#NetworkSnapshot`
- `trainworld/app/src/workers/clockDemand.ts#buildSnapshot`
- `trainworld/app/src/workers/clockMain.ts#restart#stateSteps#sendLoadSnapshot`
- `trainworld/app/src/workers/clockClient.ts#arrive#onTrackShown`
- `trainworld/app/src/workers/demandClient.ts#constructor#submitNetwork#checkHold#settleIdle#worldIn`
- `trainworld/app/src/workers/demandClientPacks.ts#DemandClientPacks` (comment), `trainworld/docs/architecture.md`

**Overlaps:** t6596 edits `clockMain.ts#lineLists`, `#buildStateSteps` and another sentence of architecture.md: no shared function, land it first. t7265 (`demandPlan.ts`): none. t7310 edits `buildSnapshot`, imports in `clockMain.ts`, a comment in `protocolDemand.ts` and architecture.md: small merge, start after it lands. t7080 edits `demandClientSolve.ts`, which this doesn't touch.

**Estimate:** 60-75 min to build (T-6800 took 57 launch to landing, T-6750 98 with two questions), then about 40 for the landing bench. **Builder:** Astra.

## What else stands between master and the goal (not planned)
**First, there is no current number.** The goal is 84 s (20% over 70). New York's 0.4 save last read 87 and 90 s on 12-20 with 3 workers picked, on a busy machine and before T-7305, which took 17% off Tokyo (137 to 114 s). The 122.6 s in the task's Context came from a badly made test save (notes/T-7252.md), and that fault is fixed.
With T-7305, T-7265 and this plan it is probably met, which the paired session in the handoff would settle. T-7265's go-ahead timing is done (97.7 and 94.7 s against 75.1 and 78.8); what it waits for is its landing comparison.

Further leads, by size:
1. **A 0.4 save on Auto still gives New York to one worker: about a third of the wait, once per save.** One worker against three on the same network: 129.7 and 136.7 s against 89.7 and 89.4 (t7252-costs-resaved, -nocosts, 3 picked). T-7265 leaves it, because it is Anita's own choice for memory (a-2026-12-06-10, option b). I wouldn't reopen it, but the goal should be judged on a 0.5 save or with 3 workers picked.
2. **The solving workers wait for each other: at most 16% of the wait.** Day 489 with 3 workers: 146 s of work in a 60.6 s solve, so 2.4 of 3 busy; shared perfectly it would take 49 s. Not new: v0.4.7.2 had 2.0-2.1 busy (v0472-nyc-1, -2), and the split isn't the cause (T-6260-diagnosis.md, 12-14). Nobody has recorded what they wait on; one trace would say.
3. **The solve does more work than a week ago: about 5 s, 6% (weak evidence).** The three workers' CPU on the same save and the same 4 zones and 9 markets: 130-131 s on 12-16, 140-146 on 12-18 and 12-19, 154-156 on 12-20, while its city data grew from 40.5 to 51.9 MB. The 12-20 machine was busier (about 90% against 67%), which raises CPU too. A paired run of old and new data on one build would separate them.

VERDICT: simplest. The worker writes down one number it already has, two waits move to an event that already exists, and the page stops guessing.
