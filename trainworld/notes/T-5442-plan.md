# T-5442 plan: Remove track shows up at the apply, not at the network (2026-12-08)

Planned from master `354c7722c`, read only. Supersedes the "left" line in TASKS.md (a timed edit_bench): that
measurement has already been taken many times since R1 landed (`512ca4db9`, 12-06 16:10), so the task is no longer
waiting on it. What the numbers show is a real gap R1 could not close.

## Where it stands (edit-ledger.jsonl, NYC, quiet pass, medians)

| Wait | 12-06 before R1 | 12-08, 6 master runs |
|---|---|---|
| Remove track, built: first frame | 979 ms | 850-1288 ms (latest 1011) |
| Remove track, blueprint: first frame | 285 ms | 154-255 ms |
| Remove track, built: confirm dialog opens | 188 ms | 87-258 ms |
| Construct blueprints: first frame | 13 ms | 15-27 ms |
| Construct blueprints: built | 543 ms | 149-470 ms |

Same runs, other deletes: delete a line shows in 13 ms, a stop removed in 33 ms. Construct is done (the extra quote
is gone and its first frame comes from the worker's word in ~15 ms). Remove track is the part left.

No live baseline exists (edit_bench had no deleteTracks or constructAll case before 12-06), so "regression vs live"
can't be stated as a percent; the comparison that matters is Remove track against the other deletes.

## Why built Remove track still waits ~1 s

R1 made the Rust commit answered (`delete_station_track` -> `run_answered`, oneway.rs:126-137), but nothing on the
page draws the edit before the full network: `deleteTracks` has
- no word part: `clockWordPieces.ts` `READS` (line 14) and the `removePieces` branch (line 63) leave it out, so
  `wordAfter` sends an empty word;
- no click guess (`pieceAhead.ts` handles `removePieces` at line 123, not `deleteTracks`);
- no `"click"` flag: `removeTracks` `go()` (blueprintPick.ts:711) calls `edit(op)`, so the answer waits for the
  full state too (`removeThing` passes `"click"`, remove.ts:223; `removePieces` doesn't either, blueprintPick.ts:656).

So the first frame is the network after the services catch up, the same as before R1.

## Simplest model and its invariant

A removal's first frame comes from what the apply touched, read once in the worker's word, for every removal op.
Invariant: **for any accepted edit that removes track (`removePieces`, `deleteTracks`), the word hides every touched
edge that is gone and restyles every touched edge whose track count, built flag or level changed; nothing waits for
the network to show it.**

The change folds the `removePieces` branch and the `READS` branch of `pieceWord` into one touched diff (gone ->
`hideEdges`, changed -> `edges` looks, plus `op.stations` hidden when the op has them) and puts `deleteTracks` in
the one set. One branch fewer, not one more. Split pieces need nothing new: the old edge is gone and hidden, and
`openUnder` (map/aheadShow.ts) draws its kept parts from the click map once the `applied` patch is in, as
`removePieces` with parts already does. `pendingWord` (pending.ts:357-375) makes an entry for a word with no guess,
so no page guess is needed. No TS guesser is added, which keeps it in line with T-5475 (previews as dry runs, guessers
deleted).

Second half, same rule for the answer: both delete-tool removals pass `"click"` (`edit(op, false, false, "click")`)
as `removeThing` does, so the answer comes at the patch (clock.worker.ts:764: charge 0, patch present) and the
delete tool's next hover isn't held behind the services.

Not storing anything new: the word already diffs `knownEdges` against the touched rows; this only stops limiting it
to a list of ops.

## Owner

`app/src/workers/clockWordPieces.ts` `pieceWord` owns what a track edit shows before its network. The `"click"`
answer is owned by `game/world.ts` `edit()`; the two removal `go()`s in `game/blueprintPick.ts` are its callers.

## Readers of what changes (search)

`pieceWord` / `READS`:
- app/src/workers/clockWord.ts:23  `kind(pieces, "pieceWord")` (only production caller, via `wordAfter`)
- app/src/workers/clockWordPieces.test.ts:127, 131  removePieces word cases
- app/src/workers/clock.worker.ts:716  `const word = wordAfter(a, op, applied, posted, before, charge);`
- app/src/game/pending.ts:357  `pendingWord` -> `wordShow` (consumer of `hideEdges` / `edges` / `hideStations`)

`removeTracks` / `removePieces` (the `go()` whose `edit` call gains `"click"`):
- app/src/map/toolDelete.ts:538  `return removeTracks(list, built, rm.now, false, rm.parts, goneM, rm.at).then(after);`
- app/src/map/toolDelete.ts:541  `if (rm.kind === "pieces") return removePieces(rm.edges, [], built, rm.now, rm.parts, goneM).then(after);`
- app/src/game/blueprintPick.ts:632  `if (tracks) return removeTracks(tracks, !!p.built, now, true, p.parts);` (the pick's Remove)
- app/src/game/blueprintPick.ts:633  `return removePieces(p.edges, p.stations, !!p.built, now, p.parts);`
- tools/edit_bench.mjs:756-808  deleteTracks cases (timing only, unchanged)

None of the callers reads `world` right after the await (they say the notice, repick from ids, and `after` reads the
click map), which is what `"click"` requires (world.ts:196-198).

## Production files

- app/src/workers/clockWordPieces.ts (fold the two branches, add `deleteTracks`)
- app/src/game/blueprintPick.ts (`"click"` in both `go()`s)
- app/src/workers/clockWordPieces.test.ts (one `deleteTracks` case: a 2-track piece going to 1 gives a `tracks: 1`
  look; a split piece gives its old id hidden). Worth it: the op list is how this was missed.

No Rust, no WASM rebuild, no save format.

## Check (testing budget row: Edit speed)

Typecheck; the clockWordPieces unit test; one game run on a small new city: remove one track of a built double track
under a running line, see it go at the confirm, undo, then the same on blueprint track; one NYC `edit_bench`
(orchestrator, under `bench_hold.ps1`), `--only deleteTracks --steps` so the `ms` split is recorded.
Done when: Remove track (built) first frame drops from ~1.0 s to within about 2x of the stop-click and station
first frames (under ~250 ms); the "built" frame may stay ~1 s and that is fine.

## Player text

None in game. Changelog item (area: building): "Removing one track of a double track shows up faster."

## Estimate

About 40 minutes of one agent (Edit speed agents: median 41 min, n=33, `agent_tokens.py stats`), one landing.

## What the landing leaves guessed or patched

- If a removal changes a line the page can't patch while services are owed (`movedPaths` returns `NEED_SETTLE`:
  a line newly broken, a partly built line, one with return-run stops or a planned path, clockPatchLines.ts:47, 55),
  `mapPatch` settles synchronously before `applied` goes, and the word waits with it. The `--steps` run shows whether
  the bench case hits this (`ms.patch` large). If it does, the follow-up is to send the word before the patch's settle,
  not to add a guesser.
- The confirm dialog still waits 90-260 ms for `removal_report`'s trial. R3 (skip the question for bare blueprint) was
  dropped in the design and stays dropped.
- Construct blueprints' built frame (150-470 ms) is synchronous services by design (money refusal, undo pointer);
  further cuts belong to T-4451.
- T-5475 will turn previews into dry runs and may move draw-ahead onto their output; this word part is worker-side
  and stays valid under that.

## Beside the open track trees

Yes. It touches only app/ files above; t5671 (perdir.rs, world/load.rs, net/paths.rs, net/validate.rs,
world/impact.rs, wasm/mend.rs, wasm/saves.rs) and t5800 (capacity.rs, throat.rs, params.rs) are all sim/ Rust. No
WASM interface change, so no rebuild queue.

## After landing

Close T-5442 (Construct part done 12-05, R1 12-06, this is the last piece), with the edit_bench numbers in the outcome.
