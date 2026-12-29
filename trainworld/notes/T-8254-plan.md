# T-8254: six small things players reported

**Call made mid-build, 12-29 08:18 (orchestrator, answering t8254's question 1):** The computer is full, so the page may just load slowly. Use play.mjs on your provided Vite with a new sandbox game in a small city instead of nyc (wait for the pack, not for trips); none of the three pictures needs trips. If that fails once more, finish everything else, put the pictures in the report as not done, and I resume you, which starts the game fresh. Question: "The provided game on port 6157 shows nyc failed in play.mjs status. The first play.mjs reload failed immediately with page.waitForFunction Timeout 300000ms exceeded. Can you restart that game for the three screenshots? I would use the restarted game, or a headless check on the provided Vite if you prefer."

**Call made mid-build, 12-29 08:21 (orchestrator, to t8254):** Your game starts fresh with this resume. Use a new sandbox game in a small city (Phnom Penh opened in under a minute this morning), not nyc. Three pictures: a wrapped diamond badge with a long word beside a wide one-line diamond, the drawing tag with the dotted direction going down and right and then up and left, the Saves panel with the pencil on a save that isn't being played. If the page doesn't open within its first try, look at what it waits for (play.mjs status, console, cores) and say so instead of trying again. A Neon review runs beside you; if it finds something I send it.

**Call made mid-build, 12-29 08:24 (orchestrator, to t8254):** Neon's review: one fix. A bus line with manual stops shows StopToday (BusInspector.tsx:591) under StopsHead (287-292), which has no boardings header, so those counts lost their explanation. Put the same BoardingsHeader above that list too; the rule is that every column of boardings has its header once. Check there is no other list with StopToday without one. Everything else passes.

Orchestrator, 12-29, from Neon's reading (artifacts/trainworld/review/small-player-bugs-1229.md, items 2 to 6 and 8). Check each cause in the code first; where it is another one, say so.

1. **A symbol whose text wraps keeps its shape.** `ui/widgets.tsx` (`Chip`) and `game/bullet.ts` (`bulletChip`) drop the diamond when the text is wider than `BULLET_WRAP_W`, and `.chip.wrap` in `ui/style.css` breaks words anywhere. Rule: a wrapped symbol has the outline of its shape, and a word is split only if it alone doesn't fit. A diamond gets the outline of the wide diamond, taller. Every shape, not only the diamond.
2. **The tag beside the pointer never lies on the dotted direction.** `map/toolMarks.ts` puts it at a fixed place below right, `map/curveCircle.ts` draws the 120 px dotted line. Rule: below right, except when the dotted line runs through that quarter; then above right. It changes sides only once the direction is clearly past the edge of the quarter, so it doesn't flicker. Other tools only if they draw a dotted direction too.
3. **A number's hover doesn't repeat its column.** The boardings hover on every row (`StopToday` in `ui/inspector/LineInspector.tsx`, also `BusInspector.tsx` and `StationInspector.tsx`) goes; the column's header carries "in past 24h" once, with an existing string. No new text if one exists.
4. **No trip length bar shows less than zero trips.** `game/tripLengths.ts` holds `drive` at zero but not walking and not traveling: one rule for all bins, after the parts are added up. If a bin is ever more than a few trips below zero, that is another fault: say so.
5. **A line says it is calculating when its vehicle size changes.** `game/lineFigures.ts`'s signature leaves out the bus size, the ferry's boat and BRT, so an articulated bus shows the old riders over the new room. Read the stored size and mode.
6. **Every browser save has the pencil.** `ui/SavesPanel.tsx` shows it only on the game being played, though double click renames any. Not the start menu.

**Text:** none new; list anything that moves or goes, old and new.
**Done when:** typecheck, the app tests touched, gates, and one picture each for 1, 2 and 6. One changelog item each for 1, 2, 5 and 6, none for 3 and 4.

## Production files
- `trainworld/app/src/ui/widgets.tsx`
- `trainworld/app/src/game/bullet.ts`
- `trainworld/app/src/ui/style.css`
- `trainworld/app/src/map/toolMarks.ts`
- `trainworld/app/src/map/screenPlace.ts`
- `trainworld/app/src/ui/inspector/LineInspector.tsx`
- `trainworld/app/src/ui/inspector/BusInspector.tsx`
- `trainworld/app/src/ui/inspector/StationInspector.tsx`
- `trainworld/app/src/game/tripLengths.ts`
- `trainworld/app/src/game/lineFigures.ts`
- `trainworld/app/src/ui/SavesPanel.tsx`
