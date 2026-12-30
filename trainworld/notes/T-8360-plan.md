# T-8360 plan: one function decides when an edit is answered

Read from master on 12-29 (21eafb615); nothing was run. Source: notes/code-health-2026-12-29-game.md, findings 3 and 4.
**Finding 3 is worth doing, small. Finding 4 is dropped** (below). **The rule afterwards:** `answerAt` in clockFollowUpOrder.ts says when an accepted edit is answered, and `handleEdit` does it.

## Claims checked
- Seven flags in `handleEdit` (`early`, `stops`, `panelRows`, `shareRows`, `renamed`, `patched`, `answered`) decide it and no test reads them: right.
- "T-8229 and T-7783 had to go through them": wrong. T-8229 added a field to the answer, T-7783 didn't touch the file. Three
  landings in December did change them: a41a90b98, a79f1ecb6, 7a17175e5. That is the case for a test.
- **Finding 4, saveFile.ts in two files: dropped.** It moves code and adds about 5 lines; the line gate's own message says not to
  just cut a file up, and T-8037 was declined for that. 135 lines of room are left. The task's goal needs its second half cut.

## Steps
1. clockFollowUpOrder.ts: `answerAt({ op, early, rows, click, service, named, trips, charge, patched, rowsCanGo })`, where `patched` is the
   patch's edges plus nodes, undefined without one. It reads `TRAITS[op]`; the first that fits:
   `early` and no `trips`: `"early"`. `service`: `"state"`. `rows`: `"stopRows"`, or `"state"` if rows can't go. `lineStops`: `"stateRows"`.
   `named` or `rowsFirst`: `"rows"`, or `"state"` if rows can't go. `patched` is defined, `click` or `patchFirst`, and it is free or `patched > 0`: `"patch"`. Else `"state"`.
2. `handleEdit`, from `const early` to `let answered`: `const at = answerAt(..)`, then `early`: `answer(true)`; `stopRows`: `rowsSoon()`; `rows`, or
   `setPeriods` when neither of those two: `sendRows()`; `rows` and `patch`: `answer()`. `answered` is true for `early`, `rows`, `patch`; `shares` for a paid `early`;
   `Waiting.shareRows` is `at === "stateRows"`; `later`'s `net` and `name` read `at === "rows" && named`; its `early` and wait read `at === "early"`.
3. Deleted: the flags, and `rowsFirst` in clockWordLines.ts (its only reader). Their comments move to the type, one line per answer.
4. `noNet`, `skipPatch`, `stopsFirst`, `rest`, `fail` and every return above them stay as they are, word for word.

## Every order, and its test
"New" is a row in checks/t5495-clock-msg-table.mjs (Node, already in smoke). "None" means no test today and no line of it changes here.

| Order | Answered | Test |
|---|---|---|
| Track tool's segment; the same when trips change | at once, `early`; after its state | new |
| Stop click; before any network is posted | with the rows the queued clicks share; after its state | new; t3734-stops-out |
| Rename, line type and the other `rowsFirst` edits; no network yet | after its rows, sent at once; after its state | new; t4170 cases 2 and 5 |
| Stop edit from a panel (`lineStops`) | with the rows its own state builds | new |
| Map click with a patch, free, or paid with rails in it; paid with none, or no patch | at once; after its state | new; t4214-waiting-clicks |
| Platform side, blueprint level (`patchFirst`), no click | at once with a patch, else after its state | new |
| Train count, `setPeriods` (its rows go first) | after its state | new; t4170 case 6 |
| Undo, redo; of a stop click with trains owed | after its state; with the line's path, before the trains | new (`"state"`); t4170 case 4 and the waypoint case |
| Refused, nothing changed / refused, but the drawing changed | at once / as an accepted free one | t4170 case 3 / new (charge 0) |
| Undo sent while the edit it meant was refused | refused, nothing taken back | t4170, "a stop click, a refused edit, undo" |
| Edit sent before the last one's state; past the hold limit | goes ahead, the last one's owed answer with a rows state; after that state | t5495 sections 5, 3b, 4; t4170 case 2 |
| Save or leave with clicks out | the save waits for the clicks and the state | t3734-stops-out 1, 2; t5495 (`flush`) |
| Stopped question (stale ghost, a price called off) | not by `handleEdit`: before it or in clockQueries.ts | t5495 section 2 (its class); stopSign.test.ts once T-8334 lands |
| Panic in an edit | refused, undone | t1007-panic A2 |
| Setting (fares, loan, link, building) | at once, after any waiting state | t5495 section 5 (never goes ahead); the answer: none |
| No-op; another game's edit; clip, ground or run end missing; folded clicks that split; state fails after the answer | as today | none |

## Proof
- Before deleting: a temporary block in t5495 holds the old five conditions and compares them with `answerAt` for every op and every
  value of the flags (charge 0 or 1, patch none, empty or 1; no patch with `service`, `named` or `rows`, as `skipPatch` has it). All equal, then remove it.
- Kept: the new rows, and that no op is both `nameOnly` and `service` or `lineStops`, which `noNet` counts on.
- `npm run check --prefix trainworld/app`, t5495, one t4170 run. No timing: the same calls in the same order.

Lines, my estimate: clock.worker.ts -17, clockWordLines.ts -5, clockFollowUpOrder.ts +22. Tests +40. If production ends above zero, shorten the comments.
Docs: architecture.md's line on the message table gains "and when an edit is answered". Player: notices nothing, no strings, no changelog line. About 45 minutes. Astra.
**Waits for nothing.** clockMain.ts isn't touched. T-7911's landings 3 to 5 change clockMain.ts at most, T-8334 neither file. T-4248's landing 5 changes four lines of
`handleEdit` above this block (`skipPatch` among them), so either order merges; T-8352 edits `bookCharge` and `saves.due` beside it: not at the same time.

## After the check (this wins over the steps)

- `t4170-one-path.mjs` has no recorded result on master: run it in the tree, and on master only if a case fails.
- The new `t5495` test's comment names `docs/architecture.md` "Order of answers". The `TRAITS` import in `clockWordLines.ts` goes, nothing uses it then.

## Production files
- `trainworld/app/src/workers/clock.worker.ts`
- `trainworld/app/src/workers/clockFollowUpOrder.ts`
- `trainworld/app/src/workers/clockWordLines.ts`
