# Brief: one-track-select (T-5553)

You are `one-track-select`, an Opus worker on T-5553, in tree `.tw-trees/one-track-select` (run everything from it).
Read trainworld/CLAUDE.md, grep TASKS.md for T-5553, and read the T-5542 landing (`git show 40f15a91c`), which built the
All/One track toggle, Ctrl-click and Shift-click span. Track rules: `docs/track-rules.md` (a single track is the unit).

## Her words (12-06, on 8800)

"for the single vs multiple track selector i also requested that if we set it to single track, that by default when we
just click normally to select track it picks single track rather than bundle. like it should persist even outside of
the select tool. also the shift click to select track in between doesn't work super well. i'd like it to work outside
of the select tool, and work past splits. if thats hard can do it later but yeah. hopefully we can do it in a kinda
self contained way. if i ctrl click, it seems to actually like select one track, but the selection ghost on the map
looks like i selected all 4. thats probably part of why im confused. we should make these unified generally"

## What to do

Read before you run: state the invariant first. Likely: one function decides what a click picks (mode All/One, Ctrl
flips it, Shift extends a range), every tool and plain selecting go through it, and the map highlight draws from the
selection itself, never from its own bundle lookup. Where T-5542 added per-tool branches (blueprintPick.ts,
blueprintBox.ts, trackPick.ts, toolDelete.ts, main.ts), fold them into that one path rather than adding another.

1. One-track mode applies to every plain click that selects track, inside and outside the Select tool, and persists.
2. The highlight shows exactly the selected track(s): Ctrl-click on a 4-track bundle shows one.
3. Shift-click range works outside the Select tool and continues past splits (piece boundaries). If crossing splits
   needs sim changes or turns out large, land 1-2 and leave this part (`--left` context: what's needed), saying why.

Stay out of sim/ and of T-5544's files (`app/src/game/oneTrack.ts`); if you'd need them, stop and report.

## Checks (budget: App logic)

Typecheck + 1 game run on your own Vite (`node trainworld/checks/play.mjs`) on a small new game with a 4-track
bundle: One mode plain click picks one track with the matching highlight; Ctrl-click in All mode picks one with one
highlighted; Shift range outside Select. Save one screenshot to `artifacts/trainworld/review/t5553-select.png` and
judge it yourself. List player strings old -> new; changelog item per trainworld/CLAUDE.md (area track). Report
10-30 lines leading with the invariant.
