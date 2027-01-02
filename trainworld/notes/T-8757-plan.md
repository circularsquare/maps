# T-8757: the early patch and the full state name different ways back after a stop edit

**Call made mid-build, 01-01 23:05 (orchestrator, to linetail):** Rust runs are free again, if your task needs one (agent_cargo.py, through the cores ledger).

**Call made mid-build, 01-01 23:37 (orchestrator, to linetail):** Opus reviewed your work: one finding (artifacts/trainworld/review/linetail-T-8757-final-20270101233532427426-opus.md, read it). Defer the way back only when the patch has ok true (if (owed && patch.ok) deferBack = patch.back), otherwise compare at once as before; add the case owed, ok false, back [] against a row with no runRows: no diffs, no deferBack; keep the test that an ok true patch is deferred. This changes the plan's line, approved: write it in the plan. Then typecheck, the two test files and gates. No game run. Report in at most 5 lines.

Planned 2027-01-01 from reading only. Nothing run, no code changed. **[read]** in code, **[log]** in saved console lines, **[likely]** not proven.

**Short answer: the patch is right, and the colored line is drawn on the new path at once. The check compares two different things. The fix is in the check.**

## What was seen [log]

15 lines in all, on ttcm's save in 0.6's code (`artifacts/trainworld/scratch/stray-lines/repl1.log`, `replfix.log`); always `line N's paths`, never an edge or a node.

| Edits before it | Lines named |
|---|---|
| single-direction stops, stop lists, last stops on and off, end turns, loops, undo on lines 37 and 38 | 37 ten times, 38 three times, both once |
| last stops on and off, 4-11 at once on random lines | 49, 51 and 53 in one message |

The message doesn't say which field differs: path, way back, broken, ok or running.

## What differs [read]

A stop edit is answered before its train work is done ("services owed", T-6460). Then `clockFollowUp.ts` posts a network state while they are
still owed, and a second one when the work is done. In the first:

| | Where it comes from while owed |
|---|---|
| patch: path, way back | `line_path`, `line_back_path`: the network, **after** the edit |
| state: path | `line_path`: the same |
| state: way back | `backPathOf(runRows)`, from `line_run_rows`, which reads the **old** service as long as its track is still there (`svc_geom`) |
| ok, running | both from the same old service |

So a line whose way back isn't simply its path reversed, and whose way back an edit changes, must give this message on the first state.
The old service in `runRows` is meant: the trains still run the old way until the work is done, and their places are read from those rows.

T-8622 (f5e078563, in 0.6) closed the cousin: old service on track the edit took away, so no run rows at all. T-5155 was another cause:
two readers that disagreed on settled lines. dfb04ba51 made both read the network's way back.

**[likely]** All 15 are this. The log can't prove it, as it doesn't name the field.
**The one log line that would:** `line 37's way back: patch 12 pieces, state 9, services owed`. Landing it is part of this plan.

## What a player sees

- **The colored line: nothing wrong.** Its strokes come from `line_polylines_by`, which follows the network's path and way back (`line_spines`), not `runRows`.
- **Trains** go on along the old way back until the train work ends, as decided in T-6460.
- For that moment, what asks "which lines use this track" (`clockSnapshot.ts#lineEdgesOf`) can still name the old way back. Not seen or reported.

## Model

**Invariant: a patch's way back is compared with a state whose services are done, never with the trains' old one.**

Nothing simpler works: dropping the way back from the check would hide T-5155's kind. Putting the new way back into `runRows` while owed would pair
it with the old trains' samples. A second stored way back on every line row is what T-4814 took out.

## Changes

1. **`protocolState.ts#ClockState`**: new optional `servicesOwed`, dev builds only.
2. **`clockMain.ts#buildStateSteps`**: sets it when the model still owes services (`owes`) as the rows are read.
3. **`clockPatchLines.ts`**, new pure function `linePatchDiffers`: the fields in which a patched line differs from a state's row, by name, with the way
   back's piece counts. Given "owed" and `ok` true, it leaves the way back out and hands it back to be compared later; when `ok` is false, it compares the way back at once.
4. **`clockClient.ts#checkPatched`**: uses it in place of its own comparison. A way back handed back is kept with the state's edit number (`upTo`).
   The message names the field: `line 37's way back: patch 12 pieces, state 9`. At each state, for what is kept:
   - same edit number, services still owed (rows alone, then the network, say): kept on;
   - same edit number, nothing owed: compared, then emptied;
   - a newer edit number: emptied without comparing, before that state's own are added.
   **This runs at every state, outside the test that every edit has its patch** (`before.length`) **and before its early return.** The first owed state
   empties the waiting patches, so at the settled one that test is never true and the comparison would never run.
5. **`clockClient.ts`, where the worker says `ready`**: what is kept is emptied, so another game's edit numbers can't match it.

**Stop rule:** write the sim test below first. If the way back in the row does not differ from the network's while owed, this diagnosis is wrong: stop and report.

## Readers (grep, 01-01)

- `checkPatched`: clockClient.ts:880 (its owner), called at clockClient.ts:1080, in dev builds only. No test and no script calls it.
- The message `T-4214 check`: clockClient.ts:923; `checks/t4214-waiting-clicks.mjs:36` prints any console line with `T-4214` in it. Keep that prefix.
- `backPathOf`: network.ts:282, networkLines.ts:1008, networkMarks.ts:552, clockSnapshot.ts:67, 112 and 551, clockWordStations.ts:21, stateRows.ts:424 and 433,
  clockPatchLines.ts:91, clockClient.ts:919. Only the last changes.
- `PatchLine`: unchanged.

## Deletes

The line comparison inside `checkPatched` goes; `linePatchDiffers` replaces it. Nothing else.

## What the player will see

Nothing. Dev check only. No changelog item.

## Not asked for

None.

**Edit time:** nothing in a published build; in dev, the same comparison as now. **Derived state:** one small map in the dev check, emptied as in changes 4 and 5.
**Track rules:** 0 rows added, 0 removed. **Goals:** none made less true.

## Tests

- `stateRows.test.ts`, with the real track model, beside T-8622's block: a line with a way back of its own, its last stop taken off, not settled. The row's way
  back is the old one and `line_back_path` the new; once settled they are equal. The fixture is that block's, with the line's old track left standing.
- `clockPatchLines.test.ts`: `linePatchDiffers` names a changed path, and a changed way back when nothing is owed; when owed it hands the way back over
  and names nothing; a wrong way back is still named against the settled row (T-5155's kind).

## Done

- **First, before any edit to the code:** `node trainworld/checks/t4214-waiting-clicks.mjs <own Vite>` on the unchanged tree. That is master's result: put it in the report
- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/workers/clockPatchLines.test.ts`, and the same for `src/workers/stateRows.test.ts`
- `node trainworld/checks/t4214-waiting-clicks.mjs <own Vite>`: the same result as before, and no `T-4214 check` line
- `node trainworld/checks/gates.mjs --change fix`
- The game run, once, on ttcm's save (12 bursts of 4 stop edits; written for this, not run yet):
  1. `node trainworld/checks/play.mjs start C:/Users/anita/projects/maps/artifacts/trainworld/scratch/stray-lines/saves/rateast.save --port <own port> --cores 2 --banner-task T-8759`
  2. `node trainworld/checks/play.mjs do --file C:/Users/anita/projects/maps/artifacts/trainworld/scratch/stray-lines/t8757-bursts.js --timeout 170`
  3. `node trainworld/checks/play.mjs stop --port <own port>`

  Step 2 must accept most edits (`acks.ok`) and list no `T-4214 check` under `pageErrors`. One that still comes names its field: a new finding, not a reason to loosen the check.
  The task is T-8759: this save opens with a red I8 banner (track piece 938, 3 m), `play.mjs` wants the open task for it, and a search of TASKS.md finds none.

**Docs heading the new tests cite:** `docs/architecture.md`, "Edits that owe services". Its text stays true, so no doc changes.

**About 40 minutes**, a guess: no similar task was timed. One run, Gemini Neon or Sonnet.

## Production files

- trainworld/app/src/workers/clockClient.ts#checkPatched#receiveMessage
- trainworld/app/src/workers/clockPatchLines.ts#linePatchDiffers (new function)
- trainworld/app/src/workers/clockMain.ts#buildStateSteps
- trainworld/app/src/workers/protocolState.ts#ClockState
- trainworld/app/src/workers/clockPatchLines.test.ts
- trainworld/app/src/workers/stateRows.test.ts

VERDICT: simplest

## Seen later (2027-01-01, the last game run of the straight lines repair)
60 bursts on ttcm's save, `?patch=check`, log `artifacts/trainworld/scratch/stray-lines/final/run.log`. Besides T-4214: T-4460 (also on plain 0.6 in 12
bursts), and once each T-1029 (`sampleBand`, `sampleCurve`) and T-4149, which 12 bursts didn't give again on either code. All are made in the worker.
The builder reads what each compares and says whether this plan's rule mends it too. If one has another cause, it is reported with a
title, context and goal, not repaired here. Also: I8 names pieces 1283 and 1069 joined 3 m apart (node 1307) after the first edits (T-8759).
