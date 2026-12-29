# T-8363 (T-8333 package H): work on all track after an edit comes in short steps

12-29, from reading master (f9a3e75a5) and Anita's recording (play2-2026-12-29.json). No new run. "H" is new: the scan's table left these two out (row `lineAhead.ts` was put under T-8312, whose landing doesn't touch it).

## What exists

After an edit's network is in, the page does two passes over every drawn segment (about 685,000 on her save), each in one go:

| Where | What for | In her recording (982 s, 164 edits) |
|---|---|---|
| `warmUndo` (map/lineAhead.ts:387), asked by `warmLater` (game/pending.ts:386) | a number per piece and line of the network before and after the edit, so an undo is drawn at its click | 97 runs, 3.9 s, 40 ms each, 54 at most |
| the first step of `workLod` (map/rendererStrokes.ts:791) | speeds of all segments, then the first 8 ms slice of the simplified strokes | 38 timers, 1.1 s, 23 ms each, 80 at most |

Both are counted only where the frame was slow, so these are lower bounds. The rest of `workLod` and `workTrackFull` is already in slices of about 9 ms.
`warmLater` waits for an idle moment, but once it begins it can't be stopped, so a pointer move or a click then waits for it.

## Rule

Work on the whole network that no one waits for stops after a few ms and goes on in the next idle moment.

## What is kept, and what drops it

Kept today: the finished numbers of a stroke set (`sigCache`, by the `Strokes` object). New: the unfinished ones of a set, with the place reached. Never read by an undo until finished.

| Must drop it | How it is seen |
|---|---|
| An edit, undo, redo, load, new game, side flip, a move of the draw anchor | a new network has new `Strokes` objects, and the unfinished work is held by the object (a WeakMap) |
| A newer edit while it works | `last !== l`, asked before each slice, as now before each half. What was done stays: that network is the next undo's "before" |
| The network drawn changed under it | `netNow() !== n`, asked before each slice |
| Hidden levels, theme | they don't change `Strokes`, and the numbers don't hold them, as now |

`workLod` keeps nothing new: `lodOf.get(s) !== st` already ends it at each step.

## Steps

1. **lineAhead.ts.** `signatures(s, keys, until)`: goes on from the unfinished place, looks at the clock every 4,096 segments, and gives null when time is up. The key's number is written to the map before it stops and read back when it goes on, which the loop already does for a key that comes again. Without `until` it finishes: `undoAhead` calls it so. An undo clicked early does only what is left, so never more than today.
2. `warmUndo(n, until)` answers whether it is done (track, then lines).
3. **pending.ts `warmLater`.** One job over the two networks, before then now, each slice 4 ms in its own idle call, with the two tests above before each. aheadShow.ts passes `until` on.
4. **rendererStrokes.ts `workLod`.** The speeds (`shownSpeed`) and the empty array get a step of their own. The 8 ms then count from the start of the slice that works on significance.
5. `timed("undo.warm")` round each slice and `timed("strokes.speeds")`, so `twSteps()` can count them.

**Not chosen:** working the numbers out only for the pieces an edit changed, from the patch's `runs`. It saves the clock nothing anyone waits for, and adds a second way to the same answer, which could drift.

## How it is shown to hold

Under `?patch=check`, `undoAhead` works both networks' numbers out again from nothing and compares them with the kept ones (console error with the key), as `checkStrokes` does for the strokes.

## What could break, as a player would see it

- **An undo shows the wrong track for a moment** at its click, until the worker's answer: only if unfinished numbers were read. The null and the check cover it.
- **An undo right after an edit is slower than one a second later.** That is so today, too.
- Zoomed out, the full strokes are drawn for one more frame after an edit before the simplified ones take over. The picture is the same (`workLod`'s own note).

## Tests

map/lineAhead.test.ts: a set of 20,000 segments in which keys come again later; `until` already past, called until done: one chunk a call, and the same map as in one go. Finishing halfway by `undoAhead` gives the same show as from nothing. A changed piece, line and station are still found.

## Done when

One game run on the big save, place six pieces and undo one: `twSteps()` shows no whole pass (`undo.warm` counted in many slices, their number about segments / 4,096 or fewer), the undo is drawn at its click (`undoMiss` empty), no console errors with `?patch=check`.

Docs: architecture.md "Drawing ahead", one sentence: the undo's comparison is made in idle slices after the network is in. Commands: `node trainworld/checks/ts-test.mjs <tree>/trainworld/app/src/map/lineAhead.test.ts`, `npm run check --prefix trainworld/app`. No Rust. Sonnet, 1-2 h.

## Production files

- `trainworld/app/src/map/lineAhead.ts`
- `trainworld/app/src/map/lineAhead.test.ts`
- `trainworld/app/src/map/aheadShow.ts`
- `trainworld/app/src/map/rendererStrokes.ts`
- `trainworld/app/src/game/pending.ts`
