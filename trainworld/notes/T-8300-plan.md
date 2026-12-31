# T-8300 plan: undo's instant preview shows the track as it was

12-31, from reading master (493263e84). Nothing was run for this plan. App only, no Rust, no player text, no track rule rows (0 added, 0 removed), one landing.

## Is it still on master

Yes, but narrower than notes/T-7874.md says.

- **The cause is unchanged.** `undoAhead` (map/lineAhead.ts) picks its strokes out of the network before the edit. By then `netIn` has written the edit's new segments into the same arrays (`planStrokes`' `write`, strokePost.ts). It finds the right ids, since the finished hashes are older than the write, but draws what is in the arrays now.
- **Track whose shape changed or that was removed** comes back with the worker's word, before the network: the word's patch has the restored pieces' points, and `draw` in map/aheadShow.ts lays them (T-6781, on master since 12-17). T-7874 (12-25) says a removed piece stayed away until the network. By reading, that is not so. Step 0 settles it.
- **Lines and looks wait for the network**: a stop added, moved or removed, a line deleted, a track type changed. The word for an undo has no lines and no looks (`pieceWord`, `lineWord`), and `draw` skips a piece whose points are the same. So the line stays as the edit left it until the network is in.
- **How long**: "undo after stop click, built" is 183-298 ms on the NYC save (notes/T-6807-bench.md, notes/T-7139-bench.md) and 731 ms in one single run (notes/T-6774-bench.md). No figure for the big save was found. The same tables' "shows" (23-37 ms) only means something was drawn ahead, not that it was right.

A player sees Undo react late, never a lasting wrong map. P4 is right. The gain beside it: the pass over every segment after each edit goes.

## The model

**Invariant: while an edit can be undone at the click, the page holds the strokes that edit's networks replaced, copied before they were written over, and an undo draws exactly those.**

- The network already says what it replaces: `NetPatch.track` and `NetPatch.lines` are runs of (start, count, old start or -1). Old segments in no kept run are the ones replaced. New runs name the pieces and lines to hide.
- So nothing is compared. The hashes, the idle pass and the write counter all go.
- One line is one piece of the line strokes, one edge one piece of the track strokes (`lineParts`, `trackParts`), so an id is wholly kept or wholly replaced.

Why nothing simpler works:
- **Drop the click preview and wait for the word**: deletes more, but an undone new piece would then go at the word instead of the click, and lines would still wait for the network.
- **Turn the edit's own patch round** (rows and points): gives track, but not lines with their bands.
- **The guard T-7874 tried**: turns the preview off for most edits.

## Steps

0. **On master, before any code** (one game run, typical save): remove an unused piece, undo; add a stop to a running line, undo. For each, what is drawn ahead at the click, at the word and at the network, with the ms between. If lines are already right before the network, stop and report.
1. **lineAhead.ts, new `keepReplaced`**: given what is held so far, the network drawn now and the next one, adds the ids the patch replaces or brings, and a copy (`pick`) of the old strokes of each id not held yet. First copy wins, so a later network of the same edit (its trips) can't replace the strokes from before it.
2. **pending.ts `pendingTaken`**: while `last` is there, every network goes through `keepReplaced`. It runs before `renderer.setNetwork`, so before the write (main.ts `client.onState`). If the network has no patch, or its `patch.base` is not the drawn network's `serial`, `last` goes: that undo is drawn from its word, as a redo is.
3. **lineAhead.ts `undoAhead`**: takes the held ids and copies in place of the hashes. Stations and line colours stay compared at the click, as now: their arrays are not shared. Unchanged lines on a hidden piece are picked from the network drawn now (`n.lines`), so the renderer and its shaders stay as they are and T-7874's fifth step isn't needed.
4. **The word must not undo the preview.** Today a patch empties the guess's `track` and shows its hidden pieces again (`pendingWord`, `compose`). For an undone track type that would flash the new type between the word and the network. `Show` gets one field, `before` (true only from `undoGuess`): such an entry keeps its strokes and its hidden pieces when its patch comes. `draw` already skips a patch piece that is hidden.
5. **A newer edit ends that.** When another edit is sent while an undo's entry is out (`pendingSent`), the entry loses `before` and its copied strokes, and is drawn from its patch as today. Otherwise a piece deleted right after the undo would still be drawn from the copy.
6. Delete what is listed below, and rewrite the first sentence of docs/architecture.md "Drawing ahead" and its undo clause.

## Readers (grep on master)

| Thing | Read or written at | Owner after |
|---|---|---|
| `undoAhead` | map/aheadShow.ts:10, 49-50; map/lineAhead.test.ts:6, 63-78 | lineAhead.ts |
| `warmUndo` | map/aheadShow.ts:10, 52; map/lineAhead.test.ts:6, 62-74 | deleted |
| `sigCache`, `signatures`, `advance`, `changedKeys` | map/lineAhead.ts:347-410 only (workers/clockBays.ts:54 has its own `signatures`, not this one) | deleted |
| `strokeWrites` | map/strokePost.ts:210, 261; map/lineAhead.ts:9, 377, 378 | deleted |
| `setUndoSource` | game/pending.ts:387; map/aheadShow.ts:7, 49 | pending.ts, without the warm part |
| `last` | game/pending.ts:380, 395, 416-417, 428, 441, 492, 515, 543, 554 | pending.ts |
| `undoMiss` | game/pending.ts:418-422, 554; checks/t4170-one-path.mjs:59, 62 | pending.ts, same meaning |
| `NetPatch.track`, `.lines` | map/network.ts:307-308 (made), map/networkEval.ts `strokeRuns` | the worker; the page only reads |
| `Show.track`, `.lineStrokes`, `.hideEdges`, `.hideLines` | game/pending.ts `compose`, `moveShow`, `mergeShow`, `hasDrawn`; map/aheadShow.ts:30; map/renderer.ts:1084-1085; map/overlay.ts:285 | pending.ts |

## Deletes

- `warmUndo`, `sigCache`, `signatures`, `advance`, `changedKeys`, the `Pass` type and the `?patch=check` hash comparison (lineAhead.ts), with the `strokeWrites` and `checkPatches` imports
- `warmLater`, `undoWarm`, the `Warm` type and the `undo.warm` timer (pending.ts)
- `strokeWrites` (strokePost.ts)
- the last block of lineAhead.test.ts (idle slices), replaced by the tests below

## What the player will see

Undo a stop, a deleted line or a track type change and the map is back as it was at the click, not a moment later. Everything else looks the same.

## Not asked for

Nothing.

## Edit time

| When | Today | After |
|---|---|---|
| Idle, after each edit's network | every segment of the new network hashed, track and lines (about 685,000 on Anita's save, notes/T-8363-plan.md) | nothing |
| As a network is taken | nothing | the runs walked, and only the replaced segments copied |
| At the undo's click | two passes over all old segments, and what is left of the hashing | one pass over the line segments, only if track changed |

- **Bound from the code**: an id is copied once while its edit is the newest, so an edit can never copy more segments than one hashing pass reads today. Usually it is one line's strokes or a few pieces.
- That copy moves from idle time into the step that takes the network. This is the one place work is added, so it is the one to count.
- **How the builder counts it**: put `timed("undo.keep")` round `keepReplaced` and log segments copied beside the network's total, in the done run on both saves, for one stop added, one piece drawn, one piece deleted. `twSteps()` must show no `undo.warm`. Report the counts; the log line goes before landing. Log beside it how many segments the same patch writes (`NetPatch.ranges`). For the stop and the new piece, a copy larger than that write means ids are held that the edit didn't touch: stop and report which.
- No WASM call changes, so `edit-work.mjs` can't move. Leave it out.

## Derived state

`last` holds the replaced ids and copies. Filled in `pendingTaken` only. Dropped with `last`: the next edit, the undo itself, a refusal, `pendingClear` (new game, lost model), a network that isn't a patch on the drawn one. A move of the draw anchor still makes the undo a miss, as now.

## Production files

- `trainworld/app/src/map/lineAhead.ts#keepReplaced#undoAhead#warmUndo#signatures#advance#changedKeys#sigCache` (`keepReplaced` is new)
- `trainworld/app/src/map/lineAhead.test.ts#*`
- `trainworld/app/src/map/aheadShow.ts#setUndoSource`
- `trainworld/app/src/map/strokePost.ts#strokeWrites#planStrokes`
- `trainworld/app/src/game/pending.ts#Show#last#setUndoSource#warmLater#undoGuess#noteEdit#pendingTaken#pendingWord#pendingSent#compose`
- `trainworld/docs/architecture.md`

## Tests and done

lineAhead.test.ts, citing architecture.md "Drawing ahead". Use the file's own `strokes` helper, and `mergeStrokes` so the write really happens:
- a piece removed from the middle: after the write, the undo draws the old piece's segments
- a line that grew, with another line after it: the undo draws the shorter line, and the line after it is untouched
- two networks in a row for one edit: the copy is from before the first
- an unchanged line on a changed piece is still drawn

Commands: `npm run test:ts --prefix trainworld/app src/map/lineAhead.test.ts`, `npm run check --prefix trainworld/app`.

One game run on the typical save, then the counts on the big one: add a stop, change a track type, delete a line, remove a piece from the middle, undoing each. At the click the lines and pieces drawn must be the ones from before the edit, `undoMiss` empty, and nothing may change back between the word and the network. A second edit sent right after an undo leaves no doubled strokes.

Changelog: one raw item, "Undo shows the old line and track right away".

## Estimate and builder

90 minutes. Sonnet, app builder. Neon is not needed: no track rules or Rust. Move it up to Opus if step 4 or 5 needs more than the one field.

No tree in work has these files changed (checked 12-31; `t4248` shows pending.ts, but that landed on 12-30).

VERDICT: simplest

## From the check (12-31, notes/T-8300-check.md, PASS WITH FIXES): both bugs are taken, the check wins where they differ
1. The copy is made in two halves: the replaced old strokes and ids from `was` before the write, the new runs' ids from `s.net` right after `renderer.setNetwork`. The tests use `planStrokes` with the deferred `write()`, not `mergeStrokes`.
2. When a newer edit clears `before`, every field the undo copied is cleared too (`track`, `lineStrokes`, `hideLines`, `rawStations`, and `hideEdges`/`hideStations` while the patch isn't laid).
Builder: Opus. Changelog area: track.
