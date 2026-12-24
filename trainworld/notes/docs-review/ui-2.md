# Docs review, share `ui-2`

Files: `docs/ui-inspectors.md`, `ui-map.md`, `ui-diagram.md`, `ui-demand-views.md`, `demand-views.md`. Line numbers are as of 2026-12-24.

## Summary

- **Size**: 4,235 lines, about 430 KB (inspectors 1,477, map 1,382, diagram 759, demand views 499, demand-views 118).
- **Could go without losing a rule**: about 780 lines, 18%. Made by giving each long section a size after rewriting (the table at the end), so it is a judgement and not a count. About 320 of those lines describe code that players never run or that is deleted; the rest is repeats, history and code-level detail.
- **General state**: names and numbers are mostly right. Of 592 quoted strings, 443 match the game's English text by the script's test; most of the other 149 are examples, Anita's words or parsing noise. The roughly 95 constants a script could compare agree with the code. The trouble is whole sections left behind when a mechanism was replaced.
- **Finds**: 34. Wrong now 13, contradicts 5, said more than once 5, shouldn't be there 3, hard to use 5, design 3.

## 1. Wrong now, worst first

1. **ui-map.md 277-411 "Lines sharing track": the old line drawing is written as the main one.** Players get the new drawing: `placesOn` (`map/linePlace.ts` 5) is on unless the address has `?places=0`. With it on, `map/networkLines.ts` 1125 and 1142 skip `lineBands`, and `map/demandLayers.ts` 258-286 skip `trafficBands`. So lines 293-381 (order by turning, corridors held for 2 km, `fitGroups`, packing on and off, 70 m and 32-track limits, S-curves of 250-800 m, `sweepKnots`) apply only with `?places=0`. The new rules are scattered through 385-411 as "with `placesOn`" asides. The code that sets order and spacing, `sim/src/track/places/` (`bundle.rs`, `order.rs`, `slots.rs`, `table.rs`, called from `workers/linePlaces.ts`), is not named anywhere in the file.
   An agent asked to fix two lines crossing or sitting too far apart would edit `lineBands.ts` or `ribbonSlots.ts`, and nothing would change on screen.
   Fix: rewrite the section around `places/` (layouts at zooms 15, 14 and 13, order decided at 15, when bundles open, Traffic's second set), and keep one line saying what `?places=0` is until T-7302 deletes it.
2. **ui-diagram.md 405-555 "The layout": several stages it describes never run.** The one caller, `diagram/sheetLines.ts` 189, always passes earlier places, `sheet`, and `dialled(0)`. So in `diagram/layout.ts`: stage A is skipped (warm start), the blocks' stage is skipped (1951: `skip` is undefined when `o.sheet` is set), B always takes the warm rounds, and the dial's effect on lengths, lonely hops and sparse regions is nil. `DISTORT = 0.5`, `LAYOUT` and `LAYOUT_R2` serve no caller. The live dial is `dial: 0.5` in `diagram/sheet.ts`.
   An agent asked to give sparse regions more room would change `DISTORT` or A's rounds and see no difference.
   Fix: keep only what the sheet uses (B's snapping, routing order, bundles, finding blocks for city names) and fold it into "The rubber sheet" as one list of stages in the order they run.
3. **ui-diagram.md 201-228 "Zone borders" and 272-299 (the drawing half of "Water") describe replaced code.** The region grid grown and shrunk by 50 pitches, the vote of the four nearest stations on sea, and the straits rule are not in the code: `borders.ts` exports only shared helpers, and there is no vote in `sheetLines.ts` or `waterReal.ts`. Line 567 says the sheet runs "in place of ... the Zone borders above and the Water above", but a reader who greps "Zone borders" gets the old rules, and `borders.ts`'s own top comment sends them there.
   Fix: delete both, keep how a station's zone is found (40 km) and how water is read from the ground, and move 715-735's rules under the heading "Zone borders and coast".
4. **ui-map.md 161-251: the functions it names are gone.** `trackPoints`, `offsetAlong`, `lineLeads`, `leadLane`, `passingTracks`, `passLead` and `lanePoints` are nowhere in `app/src`, `sim/src` or `pipeline` (also `u_pass_in` at 705 and `plainCw` at 267-269), and `passingState` wasn't found in the file named for it. Rails and line paths come from the sim (`rail_polylines`, `line_polylines` in `sim/src/track/wasm/polylines.rs`). Single-lead links are still drawn (`leadStrokes`). I did not establish what draws passing tracks now, so the 6 m, 100 m and 10.5 px figures at 208-218 are unconfirmed.
   Fix: point at `polylines.rs`; whoever edits must check the passing track rules first.
5. **ui-map.md 624: a selected bus line "draws its 300 m corridor".** It draws 500 m (`CORRIDOR_M`, `map/busLayer.ts` 67, used at 993; its comment ties it to the sim's `BUS_REACH_M`). An agent comparing map and demand would think they disagree. Fix: name the constant, or 500 m.
6. **ui-inspectors.md 1311, 1381, 1412, 1428, 1434, 1437, 1464 and 1248 quote "train" where the game says "transit"**: "Transit by period", "{share} of transit users ...", "No transit route at this time of day", "Nobody takes transit when it takes longer than walking". An agent copying the doc would put the old word back into player text. Fix: reword the quotes; the message file is the owner.
7. **ui-demand-views.md 207: "2-color (the old Train share) (default since T-833)".** The default is 3-color: `game/ui.ts` 206 is `"mode"`, which `ui/SettingsTab.tsx` 46 labels 3-color.
8. **ui-demand-views.md 236: walking is "yellow under Train share"** in the hover's bar. It is green in both (`SHARE_MODE_COLOURS.walk`, `game/palette.ts` 114).
9. **ui-demand-views.md 69-74: "four buttons (Line, Traffic, Level, Speed)" and the hover "Show track elevation colors".** There are six (Profit and Direction too), and the hover is "Show track level colors". ui-map.md 420 has the six.
10. **ui-inspectors.md 736: a line with no trains in a group diagram "is drawn at 40%".** It is 0.7 (`ui/style.css` 619, 635), as 929-933 says.
11. **ui-map.md 449: the hover adds "Track at capacity at high demand".** The code uses only the wording by time of day (`map/trackHover.ts` 120), as 1194 says. The old message, `trackHover.atCapacity`, is used nowhere and can be deleted.
12. **ui-demand-views.md 409-421 describes an "Inter-city trips" section that no panel has** ("were it shown, would list"). I found no such section in the panel code. Fix: delete the hypothetical.
13. **Names placed in the wrong file**: `wholePeople` is in `game/ridden.ts` (ui-inspectors 1364); `F_HSR` and `MIN_SEG_M` in `map/networkTypes.ts` (ui-map 255, 294); `fullScale` in `map/rendererDraw.ts` (434); `lineTrainSpeeds` in `map/networkLines.ts` (463). `busiestDay` (ui-demand-views 105) doesn't exist, and `NEUTRAL` (ui-map 1107) is only mentioned in a comment. Fix: keep the function name and drop the file where a grep finds it.

## 2. Contradicts

14. **Deleting a line.** ui-inspectors 117: "one with stops asks 'Delete <name>? Track and stations stay.'" 356: "Delete line (at once ... only a constructed bus route ... is asked about, T-2919)". The code follows 356 (`LineInspector.tsx` 650, `BusInspector.tsx` 478-481). The wrong one sits under "The past 24 hours", where nobody editing deletion would see it to correct it. Delete it.
15. **What a new game shows.** ui-demand-views 58: "starting a new game turns Destinations on". 476: "on Homes in a new game with the tutorial, else on Destinations". The code follows 476 (`newGameEnd`, `ui/locate.ts` 68). Put the full rule at 58 and drop it from 476.
16. **Colour scheme names.** ui-demand-views 35-38 and 65 use Mode mix and Train share; 207 onward uses 3-color and 2-color, the names on screen. Line 35 also calls Mode mix the default, against 207 (find 7). Use the screen names throughout.
17. **ui-diagram.md 6-8** says "the old layout's code is deleted (T-2590, T-3446)". The A and block-placing code is still in `layout.ts` and `blocks.ts`, unused.
18. **One display with three names.** ui-map calls it Level (454), Elevation (411) and Height (`height` in code). ui-demand-views adds "height ... colours". Use Level, with one note that the code says `height`.

## 3. Said more than once (which copy stays)

19. **Line colours**: ui-inspectors 303-309 and ui-map 543-559. Keep ui-map's; link from the line editor.
20. **Edits still being calculated**: ui-inspectors 154-182 and ui-map "Edit note" 1072-1144. The estimating and settled rules belong to one section, and opening day has the same split (150-153, 1066-1071). Keep the edit note's, moved out of "Station names and capacity tags"; the Lines tab keeps only what its cells show.
21. **Crowding levels and colours**: ui-inspectors 183-196 and 394-421, and ui-map 435-452. Keep the definition in "Schedule and trains"; the map keeps only how it is drawn.
22. **Traffic widths**: ui-map's Traffic display and "Lines sharing track", and ui-demand-views 101-123. Move "Line width by riders" into ui-map's Track display; it is about lines, not bubbles.
23. **Smaller pairs**: city inspector (ui-inspectors "The city view" stays, ui-demand-views 491-499 goes); complex names (ui-inspectors 1065-1087 stays, ui-map 746-755 shrinks to a link); line shapes and the bus badge (ui-inspectors 934-948 stays, ui-map 641-644 goes); demand selector and track display (each file keeps its own control, ui-demand-views 68-79 loses the track row's details).

Station buildings (ui-inspectors 1144-1198 for the tool and panel, ui-map 757-792 for the drawing) and the trip explorer (ui-inspectors for the panel, demand-views for the sim) are sensible splits and can stay.

## 4. Shouldn't be there

24. **Measurements and before/after stories**: ui-map 1132-1137 (one line's trip counts), 242-243; ui-diagram 419-422 (figures at a dial setting not in use), 462-464, 620-626, 642-648; ui-demand-views 129-132, 199-204. The quoted reasons at ui-diagram 108, 127, 159 and 741 decide design; check that DECISIONS.md or the task note has them before cutting.
25. **Resets of old stored settings**: ui-map 280-282 and 421-422, ui-demand-views 207-212. The code holds these (`game/ui.ts` 275-301).
26. **Tables the code says better**: sound variants and gains (ui-map 1031-1046) and face odds (970-983). Keep the rule (what a sound or face means, from which zoom) and name `map/stationSound.ts` and `map/stationLife.ts`.

## 5. Hard to use

27. **ui-inspectors.md 361-461 "Schedule and trains"**: about 100 lines in one bullet, covering typed counts, automatic counts, crowding dots, platform limits and alerts. Split into those five.
28. **ui-inspectors.md 485-571 "Stops"**: about 85 lines run together. Split into the list, editing, branches and loops, and hovers.
29. **ui-inspectors.md 1254-1329 and 1384-1466**: two blocks of 75-80 lines inside a 278-line trip explorer. Give the trip explorer its own file and headings for between zones, whole trips, effective time and no trip found. The bullet at 1477 (platform stepper) belongs to the station inspector.
30. **ui-demand-views.md 474**: the far-out dots, their start tier colours and their hovers are on one very long line. ui-map 25 (satellite) is the same. Break into bullets.
31. **Finding the files**: `docs/code-map.md` links ui-diagram.md only (411), none of the other four. SPEC.md 21 lists the interface docs without the diagram. `docs/interface.md` 13 still calls the diagram "the rough view". ui-map 883 points to "Close in, trains keep right"; it is now "Close in, trains keep to their side". Add a link line at the head of code-map's map, inspector and demand parts.

## 6. The design itself

32. **Two line drawings in the code.** About 3,000 lines (`lineBands.ts`, `ribbonSlots.ts`, `trafficBands.ts`, `bandRuns.ts`) run only with `?places=0`. T-7302 already covers the deletion and waits on 0.5.1. Two notes for it: `corridors.ts` must stay in part, since `diagram/graph.ts` and `workers/clockPost.ts` import it; and the doc edit in find 1 belongs in its scope.
33. **Dead diagram stages.** Stage A, placing blocks (`placeBlocks`, `blockHops`, `crowded`, `heldPairs`), B's cold rounds, `DISTORT`, `LAYOUT` and `LAYOUT_R2` can't be reached from the app. Worth a task: one landing, no change on screen, and the doc's stages then match the code. Finding blocks stays, for city names.
34. **When a line counts as crowded or full is explained by exceptions** (typed counts, the tutorial, tracks at capacity, the peak hour) in three places (find 21). One small table of level, colour and where it shows would replace them. A doc table first; I did not look at whether the code should be simpler.

## Should ui-demand-views.md and demand-views.md be one?

No. `demand-views.md` is what the demand model answers (loads by purpose, transfers, `DemandApi.trip`, trip lengths), for someone changing `sim/src/demand`. `ui-demand-views.md` is the bubbles and buttons on the map. They barely overlap. The names are the problem: rename `demand-views.md` to `demand-queries.md` and fix the links (`docs/demand.md` 16, ui-inspectors 1115 and 1203, the top of `game/trip.ts`).

## Cut plan

Each row is one sitting. Sizes are lines; "after" is an estimate.

| # | Edit | Before | After |
|---|---|---|---|
| 1 | ui-map "Lines sharing track" rewritten around `sim/src/track/places/` | 140 | 45 |
| 2 | ui-map tracks at their own offset, crossovers, passing tracks, close in (161-251): sim owns the paths | 91 | 45 |
| 3 | ui-diagram "The layout" + "Zone borders" + "Water" + "The rubber sheet" into one list of stages, with find 33's deletion | 432 | 253 |
| 4 | Small wrong lines: finds 5-18 and the links in 31. No section moves | n/a | n/a |
| 5 | ui-inspectors trip explorer to its own file, `ui-trip-explorer.md` | 278 | 235 |
| 6 | ui-inspectors "Schedule and trains", "Stops", "The past 24 hours" split and trimmed | 223 | 165 |
| 7 | ui-inspectors Lines tab, stations, group view, city view, station buildings: drop repeats | 537 | 442 |
| 8 | ui-map "Life at stations", "Station names and capacity tags" (edit note gets its own heading), Track display | 330 | 240 |
| 9 | ui-map stations, trains, hover tags: light trim | 349 | 295 |
| 10 | ui-demand-views: colours by screen name, no hypotheticals, line width moved to ui-map | 499 | 405 |
| 11 | demand-views renamed, "Checks" and bit-identity sentences (38-39, 46-48, 83-89) out | 118 | 95 |

Rows add up to about 780 lines saved. Do 1-4 first: they fix what is wrong. 5-11 are tidying and can wait.

## What I checked, and what I took on trust

- **Checked in code**: every find in part 1 except where it says otherwise, 14, 15 and 17, whether every backticked name exists, about 95 constants, and quoted strings against `i18n/messages/en.json` by script.
- **By reading only**: parts 3 to 5, and the "after" sizes.
- **Taken on trust**: the behaviour described in sections with no find (trains, picking, globe, realms, ferries, station buildings, the timetable chart), the rubber sheet's rules beyond its call into the layout, and all geometry in finds 1 to 4 beyond which code runs. No game was opened, so nothing was judged by eye.
