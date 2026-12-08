# T-5442 plan: Remove track's first frame

Rule: an applied map edit's first frame comes from its word (`workers/clockWord.ts`); a map click's removal is answered as
soon as the click map holds it (`click`, `clock.worker.ts` `patched`). The piece word compares the touched edges' rows with
the rows known before the edit: an edge gone is hidden, an edge still there is redrawn with what changed (built, track
count, level). One comparison serves every op that changes edge rows; removal is not a separate branch.

Why Remove track was slow: `deleteTracks` was not in `READS`, so its word was empty and the map changed only with the
next network (~1 s on NYC); and neither removal `go()` in `game/blueprintPick.ts` asked for the early `click` answer
(the single-piece removal in `game/remove.ts` already does).

Callers / readers / siblings checked:
- `READS` / `pieceWord` (`workers/clockWordPieces.ts`), its test `clockWordPieces.test.ts`; `wordAfter` merges arrays
  (`clockWord.ts`), `wordShow` (`game/pending.ts`) skips empty ones; `withLook` (`map/lineAhead.ts`) draws `tracks`
  for built and blueprint edges alike.
- Removal ops: `removePieces` (`removePieces` go), `deleteTracks` (`removeTracks` go), `removeEdge` (`remove.ts`, word
  from `clockWordStations.ts`, unchanged). `pieceAhead.ts` `removePieces` case (pre-answer show) unchanged.
- `edit(..., "click")` users: `remove.ts`, `Blueprint.tsx`, inspectors, station tools: same trait reused.
- `blueprintOff` keeps its own branch (its look is the op's `off`, read for blueprint pieces only).

Edits:
1. `clockWordPieces.ts`: `deleteTracks` joins `READS`; the `removePieces` branch and the `READS` branch become one walk
   over `touched ?? known` giving `hideEdges` and `edges`; `removePieces` adds its `hideStations`.
2. `blueprintPick.ts`: both removal `go()`s pass `"click"` to `edit`.
3. Test: a `deleteTracks` 2 -> 1 track and a whole-edge removal case.

Revised after the Fable review (`notes/T-5442.md` "Redo per Fable review"): in place only, no stand-ins; a `tracks`
look only across one track and more; a split piece left as drawn; the word's `hideEdges` always said.

Measure: the orchestrator's NYC `edit_bench --only deleteTracks --steps` run.
