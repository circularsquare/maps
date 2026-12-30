# T-8202: a line on Exact stops has the normal stop list, with its numbers

**Call made mid-build, 12-30 03:38 (orchestrator, to t8202):** The track lead added four points to your plan after you started. They are in the main folder C:/Users/anita/projects/maps/trainworld/notes/T-8202-plan.md, under 'After the check', 'Added 12-30 by the track lead'; your tree has the older plan, so read them there. In short: (1) a call belongs to a row when row.occ holds its place, never by row.i or the row's index, or a turned line's way back shows its calls as if they had no row; (2) in the related lines view a call without a row needs its half dot from CSS on --spine, that view draws dots only for li[data-r] rows and hides the list's own; (3) waypointRows gives before: false on an exact line, also where the way goes up the list; (4) stopPicks and the related view's button to add a side line's stop stay off on an exact line, as today. Test 1 and 3 in exactRows.test.ts.

**Call made mid-build, 12-30 03:50 (orchestrator, answering t8202's question 1):** Line 42's pictures are good, keep them, and the folded stem in the unit tests as you say. One more is worth it, since the turned list is where point 1 (row.occ) would show: any normal line whose list is folded (turnedLine gives rows) can be switched to exact stops with its own button. Take such a line in the save you have open or next load, a line with a loop at its end and the same stops on the stem both ways, picture its list before and after Use exact stops, and once more in Edit stops with a second number marked. If no line in Helsinki or Sao Paulo folds after five minutes of looking, leave it and say so in the report. Question: "R2 save has no loops. I captured before and after on Helsinki day 113 Line 42, exact with an end loop via Ojaveere. Its stem goes via Kőőmne only outbound so turnedLine leaves it as a circle in normal and exact views. I propose using those pictures and covering the folded stem in unit tests. Is that sufficient or do you know a specific held save and line for a folded stem? The pre-edit game is no longer loaded."

**Call made mid-build, 12-30 04:05 (orchestrator, to t8202):** Opus reviewed T-8202 (main folder, trainworld/notes/T-8202-review.md): the model is the simplest one that works, FIX 2 for you. (1) LineInspector.tsx:770-786: a row for a call that is not in l.stops offers the two boarding only halves, which the sim refuses: canSplit false there, so the dot shows its one way hover. (2) exactRows.ts:159-166: waypoints and unlisted calls on the closing hop of an end loop land at the wrong end of the bend, and with the loop on top the hop from the stem likewise. The normal list has the right rule in turnedLine.ts (finalizeTurned): one shared helper for which row owns the hop from a to b, no second rule. Extend the end loop test with a waypoint and an unlisted call on the closing hop, both orientations. Optional, if it gets shorter: LineInspector.tsx:811 reads rows[k].gaps. Its fault 3 (a station twice in one way after two platforms in a row) stays as it is: one line in the note. Changelog item: 'added times, transfers and loops to the stop list of lines on exact stops'. New pictures only for what changed. Typecheck, exactRows and turnedLine tests, i18n, gates.

**Call made mid-build, 12-30 04:06 (orchestrator, to t8202):** The track lead looked at your pictures: they match what Anita asked for. Three changes with your two mends. (1) A quieter mark for the chosen number: normal text color and semibold, the other number stays grey, no fill and no border, the same on every row: button.visit-n[aria-pressed=true] keeps color: var(--text), gets font-weight: 600, loses background and box-shadow. If names shift when another number is chosen, give the number a wider min-width. (2) new-loop.png has the heading 'boardings today' and no numbers below, master-loop.png has them. Shoot it again once the day's figures are in; if they stay empty then, it is a fault of the new list: find it. (3) Shoot new-edit.png again after (1). Same file names in scratch/t8202.

Track lead, 2026-12-30. Replaces the T-8202 part of `T-8200-plan.md`. App only, no Rust. From reading master (c428247a8) and 21 held saves (140 exact lines, many of them the same Helsinki game on other days); nothing was run in the game.

**What she and players asked.** Players on Discord find the Exact list ugly (hers, 12-28: they "asked for 'use exact stops' mode to look better"). Today it is a plain numbered strip: each station once per direction, no line and dots, no times, no other lines' bullets, no loop drawn.
Hers for editing: "every click in exact mode changes literally just one stop" (12-26) and "always allow manually removing any stop" (12-02).

## The rule

**Every line has one list, `l.stops`, drawn by one row (`stopRow`). Exact stops adds the numbers to it, and its edits act on one number.**

The sim already merges both ways into `l.stops`, for exact lines too (`LineData::sync_stops`), and `line_visits` already says which row each call belongs to (`Visit.place`). So nothing has to be matched or folded in the app: the numbers of a row are the calls whose `place` is that row's.

## What the player sees

- The same list as without Exact stops: the line with its dots, half dots for one way, times, bullets, boardings, loops drawn as loops, the two switches for related lines and junctions.
- Before each name its numbers, in running order: "2 · 6". They are the numbers on the map's circles, which don't change. A dashed number still means the game chose the platform.
- **Editing:** each number is a button and one of them is marked, the lowest to begin with. The row's three buttons (waypoint after, stop after, remove) act on the marked number. A row with one number looks and works as today, and its number is no button.
- The header and the Edit stops banner count stations, as on every other line, not calls.

## Change

1. **`exactRows` stays** the one source of the numbers (`stopMarkers.ts` and `lineTool.ts` read it). Beside it one pure function, `exactPlaces(rows, visits, vias, flip)`: for each row of the list its calls (number, `Visit`), and for each gap between two rows what stands there.
2. **A call without a row.** `place` can be -1 or past the end of `l.stops`: a station only the way back stops at, on a line whose ways differ (`runs.rs` `listed` leaves it out on purpose). Real lines have it: R2 and R3 in Sao Paulo day 925 (one station each), Lines 14, 36 and 49 in Helsinki day 113.
   It gets its own row between the rows of the calls before and after it in its run. It is drawn like a stop (half dot, number, name, bullets, boardings from its slot when `place` is not -1), without a time. `l.stops` stays as it is: the service matches against it.
   Every call has exactly one row. That is the function's first test.
3. **What stands between two rows is one ordered list**, waypoints and calls without a row alike, in the order the train meets them, turned round for a run that goes up the list. It is drawn through the `after` slot that `PlainStops`, the turned list and `RelatedStops` have already (`afterStop`), so all three show it with no code of their own.
   - Which gap: the upper of the two rows the hop joins. The hop that closes a circle goes under the last row.
   - A waypoint's `gap` counts the run's own stops on an exact line and rows of the list on others (`vias.rs` `via_gap`). Put that difference in the one place that builds the gaps; `waypointRows` then takes the ready list for both kinds.
   - No rows at all (Line 14: one call, on the way back only): the calls are listed under each other.
4. **`stopRow` for an exact line**, by one value (`calls`, null on other lines), not a string of `exact` checks:
   - numbers before the name; the row's buttons take the marked number's `PlaceRef` through `dropPlace` and `controls`, as `ExactStops` does today;
   - hidden: the dot's click, the Open loop button, the "+ N stations passed" row and the closing row of a loop while editing. Each of them changes both ways or more than one stop;
   - while editing, boardings and bullets are hidden to make room, as boardings are today.
   - "After" a number or a waypoint means after it in running order, so on a way that goes up the list the new one appears above. The hint line stays under the row that was clicked.
5. **The marked number** is kept by its place on the line (`Visit.n`, looked up with `placeNow` after an edit), never by its number: numbers shift with every edit. Where it is gone, the lowest is marked.
6. `ExactStops` (the component) and the `exact ? <ExactStops>` branch go. `ExactToggle`, `useRowAdd` and the row buttons stay; `BusInspector` uses three of them.
7. `displayedStopCount` counts the rows, for every line in the same way.
8. **Docs:** `ui-building.md` "Exact stops" (the paragraph from "its list is a plain numbered list" and the one on editing), `ui-inspectors.md` "An exact line lists its stops numbered". The wiki if it describes the list.

**One new string:** the hover of a number while editing a row with two, `Change stop {n}`. Everything else is reused (`Remove stop {name}`, `Add a stop after {name}`, `Add a waypoint after {name}`, the two platform hovers).

## Not in it

- A station the two ways pass in a different order, or twice in one way: its row shows its numbers as they come ("5 · 2"). One of 140 exact lines I looked at has it.
- `CrowdingPanel` and `GroupInspector` list the shared part of a one-way loop twice. `T-8200-plan.md` left that for this task; nobody has asked for it, so it stays out.

## Tests

`exactRows.test.ts`, pure, on `exactPlaces`: every call has one row, for each of: the same stops both ways; a one-way stop on the way out; one only the way back makes, listed; the same, not listed (Sao Paulo's R2: places 11, 10, 33, 9 on the way back); several of those in a row; an end loop one way
and both ways; a circle one way and both ways; a station twice in one way; one call; none. Each flipped too. A waypoint on each way in the gap where it lies, before and after an unlisted call.

Then the typecheck and one game run on Sao Paulo day 925, line R2: Exact on, compared with the same line's list after switching it off. Remove one of two numbers, undo, add a stop after a number of the way back.

**Pictures for Anita before it lands**, each beside master's: R2's list (the part with the station of one way), the same while editing with a second number marked, an exact line with a loop at its end. Changelog: one item.

## Who and what it waits for

App logic, no design left open: Sonnet or Gemini, with an Opus review. It edits the same list as T-8371 and T-8403; one at a time.

## After the check (this wins over the steps)
From T-8202-check.md (simplest, pass with fixes). Everything in it is taken:
- **Stop count:** `displayedStopCount` counts the rows drawn, those without a place in `l.stops` too, so Helsinki's Line 14 says 1 and not 0. The expectation in exactRows.test.ts goes from 6 to 3: approved, it counts stations now.
- **Related lines view:** its `after` slot is asked for exact lines also when nothing is edited and there are no waypoints, and its last row calls it on a circle that isn't turned.
- **`useRailRows`** gets the number of calls on an exact line, not of rows, so a second call at a station that is listed already clears the open add row.
- **CSS and checks:** the list of an exact line keeps the class `exact`; `addExactStop` in checks/lib/actions.mjs waits for the number of calls, not of rows.
- **Added 12-30 by the track lead, from a second check (`T-8202-check-2.md`):**
  - A call belongs to a row when `row.occ` holds its `place`, never by `row.i` or the row's index: a turned line passes its stem twice, and the way back's calls there would otherwise look like calls without a row.
  - The related lines view draws its dots beside the list, for `li[data-r]` rows only, and its CSS hides the list's own. A call without a row gets its half dot there from CSS on `--spine`; it is no row of that layout.
  - `waypointRows` gives `before: false` on an exact line, also where the way goes up the list: "after" is in running order.
  - The platform chip (`stopPicks`) and the related view's button to add a side line's stop stay off on an exact line, as today.
- **Commands:** `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/game/exactRows.test.ts`; `node trainworld/checks/i18n.mjs`; `node trainworld/checks/gates.mjs`; one play.mjs run on artifacts/trainworld/held-saves/saves/trainsworld-sao-paulo-day-925.save. The new tests cite docs/ui-building.md "Exact stops". BusInspector.tsx keeps its four imports.
- en.json, context.json and docs/ui-building.md are changed in other trees too: add the one string and change the two paragraphs, nothing else there.
- It stops at "Code written" with the pictures, each beside master's: Anita sees them before it lands. T-8371 and T-8403's line list part come after it.

## Production files

`app/src/game/exactRows.ts`, `app/src/ui/inspector/ExactStops.tsx`, `app/src/ui/inspector/LineInspector.tsx`, `app/src/ui/style-inspector.css` (`.visit-n`), `app/src/ui/inspector/RelatedStops.tsx`, `app/src/game/exactRows.test.ts`, `app/src/i18n/messages/en.json#tools`, `app/src/i18n/context.json#tools`, `checks/lib/reads.mjs`, `checks/lib/actions.mjs#addExactStop`, `docs/ui-building.md#Exact stops`, `docs/ui-inspectors.md`

VERDICT: simplest (the second list goes; the sim's merged list is already there)
edit time: same
derived state: none
visible: as asked; an exact line's stop count is of stations
goals: none less true
