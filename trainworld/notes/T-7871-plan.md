# T-7871: clicking or pointing at track always finds it

**What a player sees:** after some edits, a click or hover on a piece of built track finds nothing; box select still works.
Live has it (the line dates from 89d8992ab, 10-26). Found 12-25 by T-7860's builder, reproduced 2 of 2 in a new sandbox game.

## Cause (read in code, matches what was seen)

`CellLevels.carried` (`app/src/map/cellIndex.ts`) moves the pick grid of one zoom level from the older network to the newer. When no
query came at that level between two edits, it first catches the older grid up from the older network's segment array. That array has
been rewritten in place with the newer network by then (`map/strokePost.ts`; 111 to 337 numbers changed), so segments land in cells
where they aren't, and a query at their real place finds nothing. A redraw doesn't rebuild the grid. A mouse over the map carries only
the zoom level in use, so another zoom level, or edits made with buttons or keys, meet it.

## The fix (one landing, page only, about 30 min)

A level that wasn't carried on time is built anew from the current network at its next query: drop the catch-up loop (`old.from = null`).
Nothing then reads an older network's array after it was handed on. If the loop turns out to be the only reader of a field or a
parameter, that goes too.
- Look for the same fault next door: does any other index or cache in `app/src/map` read an array of an older network after
  `strokePost.ts` may have rewritten it? List them; fix here only what the same change covers, report the rest.
- Not chosen: keeping a copy of the array per edit (memory on huge networks).

## Checks

- Before the fix, the failing steps in the game: a track piece, then edits with no pointer over the map at that zoom, then a click on it.
  After the fix the same steps select it, at zoom 14, 15 and 17. One screenshot.
- Cost on the big save (`checks/player-saves.json`): the time of the first pointer query at a level after two edits in a row, before and
  after. Building one level anew over 50 ms: stop and report the figure.
- Typecheck. No standing check. Changelog, one item (fix): "fixed built track that couldn't be clicked after some edits".
- Rule rows: none. Stops and waypoints: not touched. Goals: none further away.

## Production files

- trainworld/app/src/map/cellIndex.ts#CellLevels, trainworld/changelog/next.json
