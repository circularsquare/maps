# T-8478: the Modes window fits and has fewer headers

**Call made mid-build, 12-30 15:50 (orchestrator, to t8478):** Opus's quick look found one small thing: C:\Users\anita\projects\maps\artifacts\trainworld\review\t8478-T-8478-final-20261230154844464618-opus.md. Check it in the code, then fix it: in ui/ModesSheet.tsx, second header row with inlineGroups, the unit cell becomes <th scope="col" class=...>{c.sub}</th> with the same classes, so a screen reader still reads the unit with each figure; it must look the same on screen (check that no th rule in style.css changes weight, alignment or padding). Correct the line about <td> in notes/T-8478.md, and in docs/ui-building.md if it says so. The tree is rebased onto 7e4d02a28: don't rebase. Then npm run check, gates and vite-config. No game run unless a th rule does change its look. No other changes. Report with Fate: done.

Anita's words, 12-30, with two pictures of 8800 (saved in `artifacts/trainworld/scratch/t8478/`):
"in this panel the panel width maxes out slightly too narrowly / the contents are slightly too big so the scroll bar cuts off the rightmost
column. also i think we can abbreviate trains per hour to "tph" and tooltip "Trains per hour" for a narrower column there. also we could get rid
of the "speed and capacity" header. also we can get rid of the "Against the other modes" red green thingy its a bit self apparent. also i guess
how does this look for color blind people? maybe slightly different colormap. we can also get rid of the "cost" header and put "track per km" /
"station" on the same line as like "Running cost" etc. to save a line and get rid of "Track" header"

## The change
1. **No table titles.** The three `h3` go. Each table keeps its name for screen readers (`aria-label`, as now), and a gap separates the tables.
2. **No key.** "Against the other modes", worst and best go from the head, with their CSS. The globe with "Scales with country's income" stays.
3. **tph.** The Trains per hour column's title becomes "tph" with the hover "Trains per hour"; "each way" stays under it. Keep the figure's name for
   screen readers.
4. **Cost table, two header lines.** "Track per km" and "Station" stand on the same line as "Running cost", spanning their level chips; the chips move
   to the second line, where the other columns have their unit. The speed table's "Average speed, stops this far apart" keeps its line, as its
   columns have a title and a unit each. Do this with one rule in `Figures` (a grouped column with a level has no title of its own), not a branch per table.
5. **It fits.** At a window 1080 px wide (hers) and wider, every column of all three tables shows whole, scroll bar included, with no sideways scrolling.
   Widen the panel's limit as needed (1080 px now), and take the rest from cell padding and the narrower tph column. Text stays 12 px. The vertical scroll bar
   must take its own room and never lie over the last column. Narrower windows and phones scroll sideways with the names held, as now.
6. **Colors.** Worst is orange, best is teal, in place of red and green: they differ in blue as well as in lightness order, so red-green color blind
   players can tell them apart. Two named colors in `palette.ts` or the theme's CSS variables, for both themes, used only here; `--good` and `--bad` stay as they are
   elsewhere. Start from teal #1b9e9e and orange #d55e00 at the mix used today. Check both ends and the middle under deuteranopia and protanopia
   (a simulation matrix in scratch) and with the text still readable (contrast 4.5 or better) in both themes; adjust until they pass and report the values.
7. **Ticking a box never adds a scroll bar.** Hers, 12-30: "once i check or uncheck something, it adds a horizontal scroll bar" (`checked.png`: a bar under the
   speed table, which also takes a line of height). Find why the table's width or its frame changes on a tick (the bar's own room, the box's locked look, a
   rerender) and take the cause away: point 5's fit must hold before and after a tick. Don't hide the bar with CSS where columns really are cut off.

## Tests and done
Typecheck, gates, Vite config. Pictures from one game run: the window at 1080 x 700 at the top and scrolled to the cost table, light and dark, before and after ticking a box, and one phone width.
A strings list, old -> new. Unused message keys go in every language (`l10n.mjs`). `docs/ui-building.md` "The Modes window": the shading's colors and the headers.
No changelog item unless the Modes window is already in a released version.

## Production files
- `trainworld/app/src/ui/ModesSheet.tsx`
- `trainworld/app/src/game/modeFigures.ts`
- `trainworld/app/src/ui/style.css`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/docs/ui-building.md`

VERDICT: simplest
