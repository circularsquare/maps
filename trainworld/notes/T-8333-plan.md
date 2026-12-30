# T-8333 plan, package G: the Stations tab sorts only when its order changes

**Call made mid-build, 12-30 05:00 (orchestrator, answering t8333g's question 1):** Yes, go on. Omit the language key if the order doesn't depend on it: read what text the name order compares. If that text is stored station names, which stay as they are when the game's language changes, no key and no word about language in the comment. If any of it is text shown in the game's language, keep the key for that reason. Don't change the collation. Correct the plan's sentence in your notes either way. Question: "T-8333 G plan says name order follows language. game/placeLineOrder.ts natural is a single Intl.Collator(undefined) using browser locale, independent of game language. Keep the planned language key as conservative invalidation without changing collation (my pick to match plan), or omit that key? Can I continue package G with this clarification?"

Row 24 of notes/T-8333-scans.md, checked against master dfc5c6a24 by reading. T-8333 stays open after it for package F (sim files,
after T-8203 and T-8370); package D is T-8349.
**What a player sees now.** On a big save with the Stations tab open and the clock running, the page does the whole list's work up to
four times a second. `useToday` (game/today.ts, `ASK_MS` 250) replaces `today` whenever any line's fares or train count moved, and
`StationsTab` reads it. Each redraw then makes a row for every station (3,304 on player-big), sorts every row's lines, and sorts all
rows, adding up both rows' riders inside each comparison. Only the rows scrolled to are drawn, a small part of them.

**Rule.** The list is built when the network, scope, find text or "Show stations separately" changes, and put in order when a value it is
ordered by changes. Lines are sorted only for rows that are drawn. The Lines tab already works this way (`useMemo` in ui/LinesTab.tsx).

**Change, all in ui/StationsTab.tsx.**
1. `stationRows` leaves each row's lines in the order found and drops its `sortLines` argument. The `st.slice(0, limit)` part sorts the
   drawn rows' lines with `lineOrder.sortLines`, so riders and group order still follow `today`.
2. The rows in a `useMemo` on `sc.stations`, `sc.stationDist`, `w.save.stations`, `w.save.lines`, `lineIdx`, `complexes.value` and
   `apart.value`. Read every signal before the memo, never only inside it: a signal read in a skipped memo stops waking the tab
   (T-7423). `complexes` may patch its object in place, so `w.save.stations` has to be a key too.
3. The filtered rows in a second `useMemo` on the rows, the find text and the selection.
4. Sorted by Riders: one number per row, worked out once a redraw (map lookups only). If every number equals the last redraw's, and the
   rows, direction and hand order are the same, the last order stands. Name, Near and a hand order don't read the numbers. Ties go
   by name, as today; the language is a key too, since the name order follows it.
5. Sort a copy: `rows.sort` would reorder the memo's own array. `dropRow` still sorts everything itself, once per drop.

**Stays the same.** Order, ties, hand order, the selected station's row, groups, the figures in each row and how often they refresh.
**Proof.** Typecheck and one game run on player-big: Stations tab, everywhere, clock running for a minute. Count list builds and sorts
with two fields added to the dev-only `listStats` (game/listScope.ts). By reading, master does one of each per redraw; after this, none
while no boardings change. Compare the first 80 names and bullets with master's at the same paused moment for Name, Riders and Near.
Then add a line and rename a station: both show up at once. No benchmark. Budget row: App logic.
**Docs, strings, changelog.** No rule or string changes. Changelog, performance: "the Stations tab uses less CPU on big saves".
**Not in this plan (package E, looked at today).** Row 19: `drawBand` asks `edgesNear` on the flat map now, done. Row 18: a few
subtractions per trip cell once per pointer spot, small. Row 17: the station grid has 0.01 degree cells, so at zoom 10 it would visit
about as many cells as there are stations; the cost is stroking the rings in view, and no recording shows it.

## After the check (this wins over the steps)
- Every hook stands before the tab's early return (`if (!w || !sc) return null`), or Preact's hook order breaks.
- The saved order also depends on the sort key (Name, Near, Riders) and its direction, not only on the rows.
- Only package G now. The task stays open for package F.

## Production files
- `trainworld/app/src/ui/StationsTab.tsx`
- `trainworld/app/src/game/listScope.ts`
