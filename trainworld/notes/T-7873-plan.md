# T-7873 plan: a city's last bubble colors stay until the new ones come

**Call made mid-build, 12-25 22:09 (orchestrator, to t7873):** The landing review says FIX 1, 2, 3. Read C:/Users/anita/projects/maps/artifacts/trainworld/review/t7873-T-7873-final-20261225215903603811-neon.md in full first; check each finding in the code before changing anything. 1: when another game opens on the same city in the same page, numberedAt changes while demandView still holds the OLD game's final view, so both effects in commuterView.ts (focus and nearby) call want() right after the store is cleared, and draw() draws and stores the old game's colors under the new game. No color may be drawn or stored from a view that belongs to an earlier game (demandViews.ts already marks its days stale on numberedAt: use or follow that, not a second mechanism). 2: LastBubbles.get() hands out the stored modes object, so the Total sums (bothSums, 16 more bytes a cell) can stay attached to it; hand out a copy of the object, not of its arrays. 3: with Colour by purpose, attachPurp() mixes the kept old totals with purposes from the current solve; old colors and their hover must come from one calculation only, so when the versions or days differ, attach nothing until the new ones are in. Also the comment on 'built' in commuterView.ts still describes the old keptBuilt stand-in. Give findings 1 and 3 a test in the existing bubble tests if they can be reached without the game; if finding 1 can't, show it with one game run: open another game on the same city in the same page while a drawing is under way. Then bubble tests, typecheck and gates. No rebase, no Rust. Report what each finding turned out to be, and Fate: done.

**Call made mid-build, 12-25 22:22 (orchestrator, to t7873):** All three fixes read well. One gap is left, and the orchestrator wants it closed before this lands. LastBubbles keeps only the legs by mode. With Colour by purpose on, a city seen before is therefore drawn again from the store with no purp (attachPurp returns false while the current result differs), so painted() gives it the OLD COLORS BY MODE on a map colored by purpose. Anita's rule in DECISIONS.md 2026-12-25 (T-7873) is that a city or purpose already seen keeps its last colors until the new ones come. So with Colour by purpose it must show its last purpose colors, with the hover from the same old calculation. Keep, with the entry, the purpose figures already worked out for it (the per cell work, rest and errands arrays behind purp, for the end they were made for), and build purp from those when the entry is drawn again. Never ask the current solve for them, and never mix versions or days. If no purpose colors were ever worked out for that city and end, it is gray or keeps what is on screen, not mode colors, until the new ones are in; say what you chose. Memory: count these bytes in the store's limit, so the whole store stays at or under 32 MB. Turning Colour by purpose off must still show the kept mode colors. Add a case to cityBubbles.test.ts: seen by purpose, new calculation under way, drawn again gives the old purpose colors, then the new ones replace them. Update the docs lines you wrote. Then bubble tests, typecheck and gates. No rebase, no Rust. Fate: done.

**After the check (12-25, notes/T-7873-check.md, PASS WITH FIXES); these win over the text below:**
- Another game opened on the same city: when `numberedAt` changes, also clear `shown`, `built` and `zones`, and let `draw()` and `put()` check the `numberedAt` they started with, so a drawing under way can't bring the old game's colors back.
- `first()` doesn't start while `full()` is already drawing the exact hit (`have`), so the same colors aren't drawn twice.
- `first()` reads `host.last(purpose)` again on each try, so a dropped entry (other cell count) falls through to `firstModes`.
- `commuterStats.kept` goes, or counts `LastBubbles`.
- Docs: a row in memory-breakdown.md "Major in-memory caches"; ui-panels.md needs nothing. Test: `npm run test:ts --prefix trainworld/app src/game/cityBubbles.test.ts`. Budget row "Loading, memory".
- One cap for every device (32 MB, reached only after some 100 cities): no smaller one for small devices.

Anita, 12-25: last colors (red, blue, green), even old ones, are slightly better than gray; gray is better than nothing.
So: **where the game has drawn a city's colors before, they show until the new ones come. Gray only where there never were any.**

By reading and git history. Nothing was run in the game, and her picture alone doesn't say which case Essen was.

**At the top**
- One landing, TypeScript on the page. No Rust, no WASM, no strings.
- Gray bubbles have never been published. They came with 0ed1c9348 (12-23 17:40, T-7552). d40794341 only changed "Train share" to
  "Transit share" in the hover. 0.5.1.1's own branch (d85d89fc7) has neither, though its merge into master makes git say it does.
- T-7561, T-7759 and T-7765 have no part in this. T-7552's second landing (b4283ff75) has.

## What the same moment showed before

0.5 (v0.5.0.2) and 0.5.1.1 are the same in all of this. "Nothing" is an empty map with the tag "Loading data…".

| While trips are calculating | 0.5 and 0.5.1.1 | 8800 now | Last colors now |
|---|---|---|---|
| After an edit, a city on screen | last colors | last colors | on screen |
| Pan to a city that wasn't on screen when the last calculation ended, nor visited since | nothing until the end, often minutes | gray after 1 s, last calculation's colors after 6 to 29 s (measured, T-7552) | never drawn, or let go |
| Back to one of the last 6 cities that were in the middle of the view | last colors | last colors | kept |
| **Back to a city that was on screen when the last calculation ended, or looked at since, and isn't one of those 6** (often a neighbor beside the view) | **last colors, about a second** | **gray first** | **let go** |
| **Back to one of the 6 after the kind of day changed** | nothing, or colors if it was looked at that day since the last calculation | **gray first** | kept, not used |
| **Back to a city left over a minute ago whose cells were given back** | last colors once the cells are in | the same; **gray if the first try for the cells fails**, as the kept colors aren't tried again | kept, not used |
| Change of day, city on screen | old day's colors | the same | on screen |
| Purpose filter picked, that purpose not seen since the last calculation | nothing; colors for work alone | gray first | never drawn |
| **Purpose filter picked, seen earlier** | as above | **gray first**, unless the calculation on screen is still the same | **let go** |
| A line just reached the city, seen before | red and green with no train share | **gray**, unless one of the 6 | **let go**, unless one of the 6 |
| After opening a save, kept result: the city it was saved on | its colors | its colors | in the save |
| After opening a save, other cities | nothing until the end | gray until the end | never drawn |
| Workers restarted for memory; tab coming back | on screen: last colors. Elsewhere as above | the same, with gray for nothing | as above |

So mostly gray took the place of nothing. In the bold rows the old colors existed and are lost. Panning around a dense area such as
the Ruhr hits the first of them often: up to three neighbors are drawn beside the city in view, and none of them is kept.

## Cause

Two stores, both partial:

1. **`keptBuilt`** (`map/commuterView.ts`, T-2756) keeps a city only when it was the one in view, the last 6, and one purpose each.
   `dropZone` lets a neighbor's bubbles go. `want` uses a kept one only on the same kind of day, and tries it once.
2. **The page's sums of the last calculation.** Live kept them through the next one for every city on screen or visited
   (`keepShownSums`, T-4265). b4283ff75 clears them when the next one starts (`pushed.clear()` in `demandClientSolve.ts`), because the
   workers can now answer from their last final. That answer waits for the worker's next break, and the gray drawing comes after 1 s.

The memory saved by step 2 wasn't its aim (it was to have one path), and T-3493's saving stays as it is.

## The fix

One store of last colors, for every city drawn, asked before gray is.

1. **`game/cityBubbles.ts`, new `LastBubbles`:** by city and purpose, the newest full, final answer drawn: its result (`dv`), `modes` and `src`.
   - Oldest let go past `LAST_CELLS` = 1,000,000 cells in all.
   - Store `{ ...modes }`, a new object over the same arrays, so the Total sums cached beside the original (`bothSums`) aren't held too.
   - `forget()` empties it.
2. **`CityBubbles.first`:** with nothing drawn, it asks the host for `last(purpose)` first and draws it at once, without the 1 s wait. If that
   can't be drawn yet (the cells aren't in), it tries again with the pauses it has now. Only with no last one does it go on to
   `firstModes`. The full answer is asked for at the same time as today and replaces it.
3. **`map/commuterView.ts`:**
   - `keptBuilt`, `KEPT_ZONES` and their branches in the focus change go. Both `show`s in `slotOf` put a full, final drawing in the store.
   - `want`: if the store has the very result on screen (version, day and `src`), that is the full answer, as T-2756 has it.
     The stand-in for the other end (Homes, Destinations, Total) stays, for a city that is drawn.
   - A last one from another kind of day is used too, as a city on screen keeps its colors through a change of day.
   - Its cells must match the city's (`homeRail.length` against the cells): a phone can open a city again with other cells. If not, it is let go.
   - `forget()` when another game is loaded: watch `numberedAt`, as `demandViews.ts` does. Today `keptBuilt` is never emptied, so
     by the code a city of the last game could lend its colors to the next.
   - An inactive city shows none, as now.

A purpose never borrows another's colors: the sizes would be wrong too.

**Hover over old colors:** no new text. It shows the last calculation's trips and bar, as a city on screen does after an edit today, and the
status tag says trips are being calculated. "Transit share still calculating" stays for gray ones.

**Not chosen:** keeping the page's sums again, as live did. Trips with other places would still wait for a busy worker, it depends on what
was on screen when the calculation ended, and it holds more than the drawing needs.

## Memory

32 bytes a cell. From the 4,947 cities' packs:

| | Cells | Kept colors |
|---|---|---|
| Tokyo, the biggest | 61,770 | 2.0 MB |
| New York | 54,225 | 1.7 MB |
| Middle city | 4,338 | 0.14 MB |
| 9 in 10 are below | 9,549 | 0.31 MB |

- **The big save (103 cities open):** estimated, not measured. All 103 looked at in one sitting is about 31 MB if each is at the 9 in 10 size, and
  the cap is 32 MB. 20 to 30 cities looked at is under 10 MB.
- **What goes:** the 6 kept today also hold their finished bubbles for all three ends, by the types up to about 240 bytes a cell. With the store
  they are built again on a return, in the city's own bubble worker. So for few cities memory goes down.
- Workers hold nothing more. I'd keep the colors: 32 MB at most is worth it, and T-7552's decision says memory is no reason to make bubbles wait.

## What stays gray

- A city never drawn since the game was opened, a purpose never seen, other cities after opening a save.
- One small step back from live stays: a city that was on screen at the last calculation's end with bubbles off, or seen only
  far out, has no last colors, so turning bubbles on or zooming in during a calculation starts gray. Work alone, picked for the first
  time during one, does too. The colors come at the worker's next break.

## Check

- `cityBubbles.test.ts`: with last colors, every state of the test draws them and `firstModes` is never asked, also when the cells come
  late; a purpose with none still gets the gray drawing; a full answer replaces them; past the cap the oldest goes. No expected result changes.
- Typecheck, then one game run on the typical save, bubbles on, calculated once. Look at a city and a neighbor, start a whole calculation with
  a new line, pan away past both and back: colors at once, no gray. Pan to a city never seen: gray, then colors. Pick another day while away,
  come back: colors. Read `modes.noShare` of what is shown, not a picture alone.
- One `perf_bench` run for page memory, as the task keeps more: bytes only.
- No changelog item: gray was never published, and next.json already has "demand bubbles show up within seconds while trips are being calculated".
- For the orchestrator, a line in DECISIONS.md: last colors before gray (Anita, 12-25), beside the T-7552 one of 12-23.

About 45 minutes to build and check.

## Production files
- trainworld/app/src/game/cityBubbles.ts#LastBubbles
- trainworld/app/src/game/cityBubbles.ts#CityBubbles.first
- trainworld/app/src/game/cityBubbles.ts#BubbleHost
- trainworld/app/src/game/cityBubbles.test.ts
- trainworld/app/src/map/commuterView.ts#startCommuterView
- trainworld/docs/demand-runtime.md
- trainworld/docs/ui-demand-views.md
- trainworld/docs/ui-panels.md
