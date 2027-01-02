# T-8784 plan: a train's sideways place is kept only for the samples it was worked out from

**Call made mid-build, 01-02 01:21 (orchestrator, to bandkeep):** Opus passed your work with nothing to fix. One thing is open: you call the T-6974 stopClick error of 't4153-net.mjs 2 12' on rateast.save pre-existing, but there is no result from master. Run master's own check, unchanged, from the maps root with the same save and seeds (node trainworld/checks/t4153-net.mjs 2 12 <the same save argument>), and compare. If master gives the same error: say so with both lines. If master passes, the stand-in worker that now places lines brings it out: say which value differs, by how much, on which line and run, and from the code whether a player would see it (a train drawn off its track when a stop is removed?) or whether only the check's stand-in differs from the real worker. Don't repair it, change no files except a few lines in notes/T-8784.md. At most 10 lines.

Written 2027-01-01 against master. Cause of the T-1029 message: read in the code and replayed. Cause of the T-4149 message: not found.
T-4460: its own cause, read only. No goal is made less true, nothing differs from the ask except that T-4149 stays open (see "Left open").

Words used here. A line's **samples** are places along its run, one per 250 units (`render.samples`). Its **stroke** is the drawn
coloured line. `sampleBand` is how far sideways the stroke is from a sample, and `sampleCurve` which bit of the stroke the sample is beside.
Trains of bundled lines are moved onto their stroke by these two. The strokes themselves never read them.

## What was seen

`artifacts/trainworld/scratch/stray-lines/final/run.log`, 60 bursts of end-stop clicks: T-1029 27 times (24 naming `sampleBand, sampleCurve`,
3 `sampleBand` alone), T-4149 5 times, T-4460 5 times. (The task says once each.) T-1029 never named a stroke field (`lines.*`, `track.*`).

## Cause of T-1029

1. `buildLines` (`runSamples`) keeps a run's `LineSamples` while its strokes, count, step, path and piece lengths are the same. It never
   looks at where the samples are, though `makeSamples` works `band` and `curve` out from those places. Missing since T-6076 (81799a195, 12-10).
2. T-8348 (4c763db53, 12-29) made it easy to meet. While a stop click's services are owed, the first state carries the posted network's samples
   (`buildStateSteps`, `trainsKept`) beside the line's new strokes. So `band` and `curve` are made from the old samples.
3. After the settle, `forget` drops the lines that moved and the second state has new samples. The strokes are still those of the first state,
   so every test in step 1 holds and the old `band` and `curve` are kept.
4. They stay wrong until that line's strokes are made again (an edit to its track, stops or bundle) or the game is reloaded.

Both commits are in 0.6. Replayed with 0.6's own worker code in Node (`scratch/stray-lines/t8784/replay.mjs`, ttcm's save, 12 bursts, 73 clicks):
T-1029 came at burst 12, after the settle, with exactly these two fields. With the repair below put in, the same clicks gave no message.
In the replay 4 samples on 2 runs were off, by under 1 mm. The size in the long run was not measured.

## Simplest model

**Invariant: a run's kept `band` and `curve` belong to the very sample places they were worked out from.**

- `LineSamples` carries a 53-bit hash (`xyHash`) of those places for a run with a `band` (0 when `band` is empty), worked out when the samples are made (instead of copying the coordinates, which would take 12–14 MB on the biggest saves), and both keep branches of `runSamples` compare it with the hash of now.
- Nothing simpler works. Never keeping them makes every bundled line's samples again on each build. Dropping them by the worker's list of moved
  lines (`pathsMoved`) adds a second list to keep true across files, and that list isn't emptied by a state that kept its trains.
- Not chosen: giving the first state new samples. It would undo T-8348 (trains vanished during a stop edit).
- Track rules: 0 rows added, 0 removed.

## What changes

1. `app/src/map/networkLines.ts`
   - `LineSamples`: new field `xyHash`, a 53-bit hash of the sample places its `band` and `curve` were made from (0 where `band` is empty).
   - `makeSamples`: stores `xyHash` on `LineSamples`.
   - `buildLines` (`runSamples`): the keep test and the "same lengths, other path array" branch both also need `sm.xyHash` to equal the hash of `r.samples` for that run (skipped when `fault === "samples"`).
     Otherwise the samples are made again by the code already there, which names the line for the renderer only if its values differ.
2. `app/src/workers/clockMain.ts#checkSamples`: its message also says the largest distance in metres and whether services are owed (`owes`).
   Diagnostics only. Without it the next T-4149 message can't be told apart from a harmless one.
3. `checks/t4153-net.mjs`: give lines their places, which its header says it lacks. A stand-in `Worker` calls the WASM's `line_places`
   and answers as `linePlaces.worker.ts` does; after a state, the pass is taken with `takePlaces` and another state is built. `replay.mjs` has a
   working version to copy. Remove the header's sentence that places are missing.

## Readers

`LineSamples` (owner: `buildLines`, one object per run, never edited after it is made):
- app/src/map/networkLines.ts:507 type, :527 `sampleValuesDiffer`, :572 `makeSamples`, :648 `putEntries`, :699 and :722 cache and result, :1034-1048 keep test
- app/src/map/network.ts:92 `NetCache.samples`, :250 kept for the next build
- app/src/map/networkMarks.ts:436, :564 reads `path` and `lens` only

`sampleBand` and `sampleCurve` (owner: `buildLines`; values change only where they were wrong):
- app/src/map/network.ts:269, :342-343; app/src/workers/clockPost.ts:208 (post)
- app/src/map/rendererTrains.ts:70-71, :151, :197 (train tables)
- app/src/map/networkEval.ts:274, :324-325 (a train's place for clicks and following)
- checks/t4153-net.mjs:292-294

`checkSamples`: app/src/workers/clockMain.ts:289, called at :684 only. Checks that look for its message match "T-4149 check", so the start of the text stays.

`sampleValuesDiffer` must not compare the new field: the renderer needs to hear of changed values, not of moved samples.

## Deletes

- The sentence in `checks/t4153-net.mjs`'s header that Node has no line places. No old path is left beside the new one.

## What the player will see

Most likely nothing. Today, after a stop edit, trains on lines drawn side by side can be a little off their coloured line, sideways, until that line
is edited again or the game is reloaded. In the replay that was under 1 mm. It would be more where an edit moves a line's samples along a curve
or a place where the bundle changes; how much is not measured. Lines are drawn right throughout.

This is not a second source of the straight lines players report. Both values go only into the train tables and a train's own place.
Nothing that draws a line reads them, and T-1029 named no stroke field in any of the 27 messages.

## Not asked for

Nothing.

## Edit time

One 53-bit hash of the sample coordinates per bundled run per network build (zero allocations, 8 bytes per run in `LineSamples` instead of 12–14 MB of coordinate copies). No scan over the world. Only runs whose samples moved are made again, which they should have been.

## Derived state

The new field is made with `band` and `curve` in one object and never updated, so there is nothing to keep in step.

## Left open

- **T-4149: cause not found.** The check runs only in `tablesForRuns`, which a state with owed train work skips since T-8348, so the older explanation
  (notes/T-4281.md, notes/T-6807-diagnosis.md: the model is asked too early) doesn't cover it as it stands. The replay never gave it. What fits but is not
  shown: an edit that owes services without touching running trains (`owes` true, `owes_trains` false) landing between a state's pieces. In the log it
  doesn't repeat from one network to the next, so it seems to pass by itself. Item 2 above is for finding it. Keep a task open for it.
- **T-4460: its own cause, by reading only.** `TrainGuard.setNetwork` reads a line's single-track stretches again when its path entries change or the edit
  names the line. The stretches' ends come from `pathFrom` and `pathLen`, which it doesn't compare. It would leave a stretch's ends off by the change in length.
  It is the same kind of fault (something kept without one of its inputs) in another thread and file, so a task of its own.

## Production files

- trainworld/app/src/map/networkLines.ts#LineSamples#makeSamples#buildLines
- trainworld/app/src/workers/clockMain.ts#checkSamples
- trainworld/checks/t4153-net.mjs#state#settle

## Tests and done command

1. **Fails today:** `t4153-net.mjs` with places (change 3), before change 1 is made. Expected: "T-1029 check: ... sampleBand, sampleCurve" on a state after a settle.
   Save: `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/stray-lines/saves/rateast.save` (a player's save: don't commit it or copy it elsewhere).
   The replay needed 12 bursts of 2 to 9 clicks on the end stops of lines with more than 8 stops, some of them with a second burst before the settle,
   and the random seed 3. The check's own edits may not meet it. If 2 runs don't show it, run `replay.mjs` as the failing test and say so in the report.
2. **Passes after:** the same command, same seed, no message from any check. T-4149 is the exception: report it with its new numbers, it isn't this plan's failure.
3. **Self-test:** `--self-test=samples` leaves the places out of the keep test through `setFault`, as the check's other self-tests do, and must fail.
   It goes in the same file, next to `tables`.
4. Existing result on master for `nyc`: not run here; the worker runs it once before changing anything.

Done: `node trainworld/checks/t4153-net.mjs 2 12 nyc` and the same with the save above, from the maps root, both through the cores ledger, plus
`npx tsc --noEmit` in `trainworld/app`. No Rust changes.

Budget row: Edit speed. So also `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then once with `--saves big` before the report; no timed run.
This plan adds the `t4153-net.mjs` runs above to that row, since the check itself changes and is the failing test. They take the place of the row's game run,
as there is nothing to see in the game. The worker times the check before and after places are added and reports the minutes added.
`edit-work.mjs` may count more samples made again after stop edits: those are the runs that were wrong before. No changelog line: nothing a player would notice.

## Estimate

About 70 minutes: some 15 lines in the app (T-8752, the last fix of this kind, was 9), 30 to 40 in the check, and 30 minutes of check runs
(the replay took 4 minutes a side). Builder: Gemini Neon, or a Sonnet tw-builder; the worker allowlist refuses Gemini `npx tsc`, so the landing does it then.

VERDICT: simplest
