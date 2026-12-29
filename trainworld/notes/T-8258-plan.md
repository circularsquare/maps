# T-8258: line names stay readable in the list while trips calculate

Orchestrator, 12-29. Picture: `artifacts/trainworld/scratch/look8800-1229c/1_berlin.png` (Berlin, 122 lines, the lines tab for the two minutes trips calculate): "calculating trips…" takes the room of the riders column and more, and the name column is left with one character.

**Rule.** What a figure's cell shows while it calculates never changes the width of a column. The name column is as wide while trips calculate as after.

**Do.** Find in `app/src/ui/LinesTab.tsx` and its CSS how the waiting text is laid out, and let it take only the room of the columns that are empty while it waits (riders and money). If it doesn't fit there, show it as the other lists and cells do when they are too narrow: grep how they do it (`…`, or the shorter phrase in docs/text-style.md) and reuse that; no new text. The station list and the bus and ferry rows, if they share the row: the same rule from the same place.

**Done when:** typecheck, gates, and one picture of the list while trips calculate and one after, at the panel's normal width, with names of 2 and of 15 characters: the same column edges in both. Changelog: one item, fix.

## Production files
- `trainworld/app/src/ui/LinesTab.tsx`
