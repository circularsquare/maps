# T-8482 plan: Travel time to here follows the mouse

**Call made mid-build, 12-30 15:55 (orchestrator, to t8482):** Three small additions from Anita, just now, playing with the tool on 8800: (1) 'this travel time pin looks quite off theme': draw the pin in the game's own style, as the track tool marks its pinned point, in both themes. (2) 'when zoomed in, the buildings show over the colored land': the base map's buildings are hidden while this tool is on. (3) 'increase the opacity of the coloring. maybe like halve the distance to opaque': halve what is missing to fully opaque. Her other wishes (answers in rounds from near to far, a longer color scale, hexagons at the edge) get their own plan after your landing: don't build them, but don't build anything that stands in their way. Name the three in your report, with the old and new opacity.

**Call made mid-build, 12-30 16:01 (orchestrator, to t8482):** Change to point (2) of my last message, the base map's buildings: hide them always, not only while this tool is on. Anita: 'would hiding the buildings in general help with performance at all? if so i'd like to maybe juts drop drawing them entirely.' It does (trainworld/notes/basemap-buildings-2026-12-30.md in the main folder: 72% of the corners of all base map fills and lines at zoom 14, and nothing in the game reads them). So: in app/src/map/basemap.ts add 'building' to HIDDEN and take its line out of paintFor, and build no switch for the tool. Mend the mentions in docs/ui-map.md, docs/ui-panels.md and the settingsTab.basemap translator note. Add these files to your report's list, and one changelog item in plain words. One picture zoomed in on a dense city, in both themes, shows it.

**Call made mid-build, 12-30 16:59 (orchestrator, to t8482):** Opus's review of landing 1: C:\Users\anita\projects\maps\artifacts\trainworld\review\t8482-T-8482-final-20261230165529759160-opus.md (FIX 1 to 5). Check each in the code first, then mend all five. 1, 2 and 3 look like one rule: what is asked is always the current target (pin, else hover, else the shown picture's own point), taken when the question is built, and a question is skipped only when the shown picture is complete, for that same area and view, with the status cleared. Prefer that one rule to three patches. 4: no hover is kept for touch input, as trackReach.ts does, and travelTag never puts one pin's time on another place. 5: store tools.hoverMouse before the early return in main.ts, and reset the cursor when the tool opens. Extend the travel tests with the cases the review names (back into the same area while an unloaded city was asked; zoom after a skip; an edit with the mouse on the side panel; a tap). The tree is rebased onto 48e9ac02c and its gates pass: don't rebase. Then typecheck, the travel tests, gates, vite-config, and one short game run on a small save, not the big one: touch emulation at 390 px (tap to pin, a second tap elsewhere shows the right time, drag and pinch set no pin, the five button row and the legend fit), and with a mouse an edit made from the side panel with no pin, whose picture refreshes. Screenshots of the phone view. Claim cores with --min 2. No other changes and no new player text; if you need any, ask. This landing leaves the task open for its next landings, so end with Fate: left: the first click landing and T-8482-plan-L2.md.

**Call made mid-build, 12-30 17:27 (orchestrator, to t8482):** Opus's look at your mends: four of the five are right, and the rule brings one new fault. C:/Users/anita/projects/maps/artifacts/trainworld/review/t8482-T-8482-final-20261230172432957884-opus.md (FIX 1). Check it in the code, then mend it: a picture is complete for a view and a demandAskTurn together, so a city whose pack opens later is asked for. Read both when the question is built, store both on the picture, skip only when both still match (travelState.ts travelQuestion, travelTime.ts). No list of missing cities, no second rule. Add the test it names: a complete pinned picture, then demandAskTurn goes up, and travelQuestion returns the pin; it must fail without the mend. The tree is rebased onto today's master with your work committed as WIP: don't rebase. Then typecheck, app tests and gates; no new game run needed unless you change more than this. No player text changes. End the report with Fate: left: the first click landing and T-8482-plan-L2.md.

**Call made mid-build, 12-30 18:17 (orchestrator, to t8482b):** Opus's review of the first click landing: C:/Users/anita/projects/maps/artifacts/trainworld/review/t8482b-T-8482-final-20261230181022298889-opus.md (FIX 1, 2, 3). Check each in the code first, then mend it. 1 and 3 have one cause: the network is guessed from a world number. Store it once: sentNetwork holds the game (gameStamp), the network's identity (the service or its key, as submitNetwork already works it out) and the version. Compare that identity for the picture's reset and for "behind", so a fare edit asks again and says Updating; travelVersion ignores a record from another game; the branch for an unchanged service writes the new game into the record, so a reload of the same network still has a version. This replaces the plan's version and world number and keeps its rule: an old network, and an old game's, never answers for a new one. 2: when a failed helper copy's back-off ends, fetch it again if the city is still in auxWanted(); one timer per city, cleared with the game. No solve may change: its inputs, order and start stay as they are. Tests: a new network with an unchanged world number (a fare edit) asks again and doesn't mix old station times with the new version; a record from another game gives no version; a failed copy is asked for again after its back-off. Each must fail without its mend. The tree is rebased onto today's master with your work committed as WIP: don't rebase. Then typecheck, the travel and demand client tests, Vite config, gates, and one short game run: a pin on a settled game, then a fare edit. No player text. Correct the two demand docs where they describe the old way, update notes/T-8482.md, and end with Fate: left: T-8482-plan-L2.md.

**Call made mid-build, 12-30 18:57 (orchestrator, answering t8482c's question 1):** Yes, close the card (its own close button, as a player would) and go on in the same hosted save: the pin at Cairo, zoom 13 light and dark at the southeast edge, zoom 9 light. Travel times answer while trips calculate since the first click landing, so don't wait for final trips. Take the longest-language check of the bar in the same run. Question: "The Cairo play.mjs setup stopped twice before a pin because the loading card covered the center. I checked .loading-root but the card uses an id. CLAUDE permits one setup repeat. May I dismiss the card and continue the screenshots in this same hosted save, or report left? I recommend continuing since the game is loaded and no map check ran yet."

**Call made mid-build, 12-30 18:58 (orchestrator, answering t8482c's question 2):** Yes: the plan's rule is that every pixel belongs to the nearest place, so the search bound must never decide an edge. Let each place search as far as the largest cell radius it can meet; if mixed sizes in view make that slow, use the largest radius among the cells near it (the same bucket grid), not the whole view. Say in the report what ownership and paint take on this save at zoom 13 and zoom 9. Add the case (small empty place beside a large cell) to travelPicture.test.ts, failing first. Then the same edge again, light and dark, and zoom 9. Question: "Cairo zoom 13 shows no arcs and all labels fit, but a few edges have square steps where a small empty place stops competing at its search box against a large cell. To keep nearest ownership I would let empty places search to the largest cell radius in view (still 0.75 of that width), then check the same edge again. May I make that adjustment and reload for the same view or keep the literal search bound? Screenshots scratch/t8482c/light.png and dark.png."

**Call made mid-build, 12-30 19:01 (orchestrator, answering t8482c's question 3):** Yes, one more reload with the local bound: same three pictures and timings. The computer is fully loaded now, so compare the two bounds with each other, not with the old 25 to 31 ms. If the local one isn't clearly lighter or any edge steps again, keep the widest search and finish; the plan's kept ownership already makes a hover paint only. Close with the pictures as light, dark and zoom 9 in artifacts/trainworld/review/ named t8482-hexagons-light.png, -dark.png, -wide.png. Question: "Widest search fixed the square edges, ownership and paint measured 69.9 and 5 ms at zoom 13 edge, 54.2 and 5.4 ms at zoom 9. I would use the largest local competitor per your direction since 70 ms blocks a few frames on camera changes. May I reload once more for the same screenshots and timings to verify the local bound, or finish with the widest search?"

**Call made mid-build, 12-30 19:02 (orchestrator, answering t8482c's question 4):** Yes: name them that way in artifacts/trainworld/scratch/t8482c, I copy them to review after your report. Question: "The writable roots and worker rules only allow screenshots in scratch/t8482c, and review is read-only. Will you copy t8482-hexagons-light.png, t8482-hexagons-dark.png, t8482-hexagons-wide.png from there into review after the report? I will name the selected set that way in scratch."

**Call made mid-build, 12-30 19:09 (orchestrator, to t8482c):** Opus's review: C:\Users\anita\projects\maps\artifacts\trainworld\review\t8482c-T-8482-final-20261230190628150824-opus.md (FIX 1, 2). Check both in the code first, then mend both; the plan changes by my yes. (1) A hover must only paint: keep every city's cell centers for the view and build ownership from all of them once per view, level and set of loaded cities; a city that hasn't answered this question yet is painted clear, never left out of the ownership. (2) A place's spacing comes from the cell's own stored size, and only its direction from neighbors at about 0.75 to 1.35 of that width, so two cells cut from one parent at a zone's edge aren't taken for neighbors and no inhabited land is left clear. A test for each, failing first. Look at the uneven large cells at the top right of t8482-hexagons-light.png again: say whether they were this. Then typecheck, the travel tests, gates, and one game run on the same save: the same three pictures (names t8482-hexagons2-light, -dark, -wide.png in artifacts/trainworld/scratch/t8482c), and at zoom 9 with several cities in view, count how often ownership is built over ten hovers without moving the map (it should be none after the first picture is complete). The tree is rebased: don't rebase. The cores are full: no Rust runs.

**Call made mid-build, 12-30 19:13 (orchestrator, answering t8482c's question 1):** Keep the old times for the same destination, as the test and docs have it; clear only for a new destination or another game. After a service change the times from before it stay up with 'Updating travel times', as the first click landing built it: don't change that either. My 'unanswered is clear' was only about a city with no times for this destination. Geometry for every loaded city, always. No expectation changes. Question: "travelState.test and docs keep old times for a waiting city at the same point and resolution on redraw. Your new rule says clear when unanswered for this question. I would keep that same-destination behavior, clearing only for a new destination (and service change), while keeping geometry for every loaded city. Or should I remove old time reuse and update the two expectations for retained cells?"

**Call made mid-build, 12-30 19:20 (orchestrator, to t8482c):** One look before it lands. In the new light picture, near screen (768-840, 480-560), a purple cell between two gaps is drawn as an hourglass about half a hexagon wide, and the gap right of it was colored in the first version (side by side: C:\Users\anita\projects\maps\artifacts\trainworld\scratch\orchestrator\hexcmp.png, first version left, new right). A cell between two empty places should be a whole hexagon, so either the stored width is smaller than the real distance between cell centers there, or several cells put the same empty place at different spots and all of them count. Don't judge by eye: take Cairo's real cells in that view and compare with H3's true outlines (the venv has h3 for Python; a script in your scratch), for the first version's rule and the new one: the share of true cell area left clear, and of colored area outside true cells, at zoom 13 and for the groups at zoom 9. Say whether the right-hand gap has a cell in the data. Then mend the rule so that both shares are no worse than the plan's 'Edge rule, checked' (0.3% colored outside, about 1% left clear at zoom 13), while two cells of one parent still don't count as neighbors. Ideas, yours to weigh: spacing measured from true neighbors at 0.75 to 1.35 widths and the stored width only where there are none; one spot per empty place, averaged over the cells that propose it. Keep both tests, add this case, the same light picture again as t8482-hexagons3-light.png, gates, report with the figures of all versions. Cores are tight: one game run at most.

**Call made mid-build, 12-30 19:25 (orchestrator, answering t8482c's question 1):** Good measuring: the stored centers are weighted by people, so no rule on them can give true edges. Go with your second way: true H3 outlines from the stored ids by a small local projection, no new dependency (h3-js would be a download for every player for this one tool). Keep it in one file of its own with its constants, a comment saying where they come from and H3's license (Apache 2.0) named. Then painting gets simpler, so take the old parts out: a pixel belongs to the outline it lies in, each cell or group (its H3 parent at that level) fills its own outline, and emptyPlaces, neighbor directions and spacing are deleted, not kept beside it. Where two cells share one outline (a parent split between zones), the nearer weighted center wins. Check it in scratch against the Python library on all cells of a few packs far apart (Cairo, one high in the north, one near a face edge or pentagon): largest error in meters in the report; an outline off by more than 2% of a cell width is a fault. Unit test: a handful of ids with corners from the Python library, one split parent. Limit: about 200 lines for the projection. If crossing icosahedron faces makes it clearly larger, stop and tell me the size first. Aim: near 0 on both shares, zoom 13 and zoom 9. Then the light and wide pictures as t8482-hexagons3-*. Question: "Actual Cairo packed H3 outlines at pixel centers, left clear / colored outside: first 8.48/2.78%, second 12.68/2.52%, measured spacing with 0.75 minimum 8.64/2.82%. Zoom 9 19.56/2.76%, 24.48/2.28%, 18.87/2.44%. Right gap really has cell 893e628ccc3ffff, weighted center 16 px off. Averaging proposals cannot recover lost indices. I recommend true H3 outlines from the stored IDs, nearest weighted center for overlaps and split parents. Can you make h3-js available via the shared app node_modules and handle package.json and lockfile? Otherwise I can derive a local H3 projection from the Python libr"

**Call made mid-build, 12-30 19:32 (orchestrator, answering t8482c's question 2):** Approved: those assertions tested the helper that goes. List them in the report, old and new. Question: "Test adjustments for approved true outlines: delete the two emptyPlaces count assertions with the helper, replace synthetic small empty place trimming a large cell beyond its search box (pixel 65,75) with checking the large outline stays filled there and stops at its true edge. Keep no-hole, cross-city, split parent, late city assertions and add Cairo plus H3 corners. Is this approved?"

Written 12-30 against master 97bbc40b5. Code read, nothing built or run. One landing, app only: no Rust, no WASM build.

**Where this differs from her words**: the track tool she means (the eyedropper in the track toolbar) colors by distance, not time. Its behavior is what gets copied: the picture follows the hover, a click pins the spot, and with a pin the hover gives a figure and moves a marker on the color bar.
- So a click still does something: it holds the spot still. Without a pin the time under the mouse is always about 0, so a figure only makes sense with one.
- "Follows the mouse" means as fast as answers come. On a big save zoomed out the picture may trail the mouse. Nobody has timed it (see Cost).

**Why it did nothing** (notes/diag-asia-bubbles-2026-12-30.md): most likely she clicked in a deactivated city. `placeTravelPin` drops a click there, on water, and outside any shown city, and the key keeps its text.

## Model and invariant
One destination, `pinned ?? hover`, as in `trackReach.ts`. **The picture always belongs to the spot its marker stands on, and the legend always has a line for why the spot under the mouse has none.** Nothing simpler works: a hover that only moves today's pin would clear the picture on every move (`clear` runs on each new target), and its answer would be dropped by the next move (`turn !== wanted`).
No track rule rows added or removed. No goal is made less true. Nothing saved.

## What the player will see
- The clock button is right of the pencil in the row with the find button. The row it had to itself is gone.
- With it on, moving the mouse colors the map with travel times to that spot. A small dot marks the spot the colors are for. It moves when the new colors arrive, never before.
- The legend is the track tool's box at the bottom left: title, cross, color bar with the minutes under it.
- A click pins the spot (today's pin replaces the dot). Hovering then says "38 min to the pin", and a marker on the bar shows the same time. Another click moves the pin. Esc, the cross or the button closes it.

## Steps
1. **Destination** (`travelState.ts`, `travelTime.ts`, `main.ts`). `travelTarget` becomes a computed of two signals, `travelPinned` and `travelHover`. `placeTravelPin` becomes `travelPointer(map, place, click)`, shaped like `reachPointer`, called by main's map click and at the top of `hoverMap` (after its button and touch checks), which then returns: with the tool on, a hover no longer looks for trains and track.
   - Hover over a spot without an answer, or leaving the map: the last picture and its dot stay, as the track tool does off track.
   - Click on a spot without an answer: the pin and picture go, and the legend gives the reason. Hovering works again from there.
2. **One question at a time** (`startTravelTime`). Keep the `run` loop, change what it drops:
   - A question that has started finishes and is drawn, even if the mouse has moved since. Then the newest spot is asked, and the ones between never are. Without this, a moving mouse would never get a picture.
   - Dropped at once only when the network version changes, the tool closes, or the view moves (the same spot is asked again for the new view).
   - A new destination no longer clears the picture. Closing and a blocked click do.
3. **No question inside one area** (`picture`). The drawing already finds the nearest area for each pixel: keep that area's number per pixel beside its minutes. If the spot last asked about and the mouse are in the same area of the picture shown, ask nothing. Zoomed in, that is exact (one 325 m cell). Zoomed out, an area is at least 4 screen pixels, so the colors can be for a place a few pixels away.
4. **Cities not loaded** (hovering abroad when zoomed out). `travel()` downloads the pack of the city asked about. A hover asks for one only after resting `REST_MS` (250 ms, exported from `hoverRest.ts`). A question waiting on a download gives way when the mouse goes to another city: its late answer is ignored. A click asks at once, as now.
5. **Worker store** (`demandWorkerTravel.ts`). `cache` is dropped by a message to every worker before each new pin. Instead the entry remembers the pin's city, cell and version, and is replaced when they differ. The cells, centers and grouping, which don't depend on the pin, stay for the next hover. `clearTravel` is sent only on closing or a new network.
6. **Legend** (`ToolNotes.tsx`, new `MapScale.tsx`). `ReachScale` becomes `MapScale`, taking a gradient, marks with places in percent, and an optional marker place. Both tools use it. Labels at 0% and 100% align to the bar's ends, the rest are centered. `Notice` draws the travel box with the same `heading` and cross; the cross closes the tool. `travelState.ts` gains the place of a time on the bar, and the gradient and marks use it too.
7. **Legend text**: one computed, `travelNote`, first match wins:

| State | Legend heading |
|---|---|
| spot in a deactivated city (`inactiveAt`) | Osaka is deactivated (with hover text) |
| water, no city, a realm not shown, or `noCell` | Nothing modeled here |
| `demandHeld` (recalculating while paused is off) | Trips recalculate when you unpause |
| `travelVersion` undefined, no picture yet | Calculating trips |
| first picture asked for | Calculating travel times |
| old picture on screen after a network edit | Updating travel times, at once |
| old picture while the next hover's is worked out | Updating travel times, once it has taken `REST_MS` |
| picture up to date, or no spot yet | Travel time to here |

   The heading changes in place, as the track tool's does, so the box keeps its height. The 250 ms stop the text flickering on quick answers; the dot tells the truth meanwhile.
8. **Button** (`MapTopLeft`, `TravelButton`). In `.map-find`: Search, pencil, clock, north, save dot. If drawings are hidden in Settings the clock is right of the find button. While the search field is open the clock hides with the pencil, at every width. The legend's cross still closes the tool then.
9. **Linking**: `watchTravel` also closes the tool when joining stations starts, since both would want the click.

## The deactivated city, shared with the trip bubbles' task
- **Which city a spot is in**: `inactiveAt(lng, lat)` in `app/src/game/inactiveCities.ts`. It exists; use it unchanged.
- **What it says**: new `app/src/ui/deactivatedCity.ts`, one function `deactivatedCity(id)` returning the text and its hover, with the city's name through `tPlace`. It isn't in `inactiveCities.ts` because the workers import that file and would then load the text files.
- The bubbles' task calls `deactivatedCity(id)` from `StatusTag.tsx` and adds no strings.

## Touch, narrow windows, phones, two legends
- **Touch**: no hover. A tap pins, the next tap moves the pin. The figure at another spot can't be read by touch, as with the track tool. Until the first pin the legend has one line, "Tap map to pin a point", like the track tool's.
- **Narrow windows and phones**: one button more in the find row (at most five) and one row fewer in the group. The 390 px screenshot checks the fit. On a phone the legend spans the map's width at the bottom like every tool note (`style-screens.css` already does it).
- **Both tools**: never at once. The track tool's needs the Track tool, this one needs Select, and `watchTravel` closes it on any other tool. Toasts stack above the box as they do now. A refusal message goes in the same box under the bar.
- **Themes**: the box uses the panels' colors. The marker is black, white in dark mode, from the track tool's style.

## Cost
Known: drawing takes 25 to 31 ms on the page thread (T-8382, 1276 x 956 px). Route search is about 0.2 to 1.6 ms on the typical save and 2.5 to 20 ms on the big one (estimate, notes/T-3418-design-2.md). The table of walks is 7 to 13 ms native for New York, a guessed double in the browser, made once per city in view and twice for the spot's own. Building the route graph for each spot: never timed.
- Per edit: nothing added. No question goes out while the tool is off or trips are calculating.
- The builder's one game run notes the time from question to picture for 10 hovers at zoom 11 and at zoom 6. That goes in the report, with no pass mark.
- **Follow-up only if hovers trail badly**: keep the route graph and walk tables per network instead of per spot (Rust, `travel_time.rs`), about 90 min. File it if zoom 11 on the big save usually takes longer than `REST_MS`, so the "Updating" text shows on most moves.

**Derived state**: the worker entry (step 5), keyed by what it was made from. The area numbers belong to the picture and go with it.

## Readers (grep)
- `travelOpen`: main.ts:575, 729, 766, 776, 967; basemap.ts:526; demandViews.ts:152, 160; edgeEdit.ts:91; intercityView.ts:504, 610; nodeDrag.ts:131; DemandSelector.tsx:73. All unchanged except main.ts:766 and DemandSelector.
- `travelTarget`, `travelStatus`, `travelPending`, `travelPin`, `travelParts`: owner travelState.ts; travelTime.ts, DemandSelector.tsx, travelState.test.ts. `placeTravelPin`: main.ts:114, 766.
- `REACH_GRADIENT`, `reachPercent`, `REACH_END_M`: owner reachColour.ts; ToolNotes.tsx `ReachScale`.
- `clearTravel`: demandQueries.ts:475 (page), demandWorkerQuery.ts:156 (worker), travelTime.ts, travelPacks.test.ts:38, 47. `#tool-notes` is read by checks/lib/reads.mjs:58, 194, 223 and actions.mjs:417, 661: the id and its `p` rows stay.

## Strings (en.json and context.json; the travel texts exist in English only)
| Key | Where | Old -> new |
|---|---|---|
| `travel.pick` | legend | "Click a spot on the map" -> deleted |
| `travel.tapHint` | legend, touch only, until a pin | new: "Tap map to pin a point" |
| `cities.deactivatedHere` | legend, later the status tag | new: "{city} is deactivated" |
| `cities.deactivatedHereTip` | its hover | new: "Activate it in the Cities panel to see its trips" |
| `demandSelector.nothing`, `demandSelector.calculating`, `statusTag.heldPaused` | legend | reused as they are: "Nothing modeled here", "Calculating trips", "Trips recalculate when you unpause" |
| `travel.title`, `.calculating`, `.updating`, `.time`, `.none`, `toolNotes.stopTip` | button, legend, hover, cross | keep |
No changelog line if this goes out in the same update as T-3418, which it changes before anyone has played it.

## Not asked for (out of the build until she says yes)
- With a mouse, a line "Click map to pin a point" in the legend, as the track tool has? The plan leaves it out.
- On a phone, start with the pin at the middle of the screen, so the map colors as soon as the button is pressed?

## Deletes
`TravelButton`'s key markup, `.travel-row`, `.travel-key`, `.travel-ramp`, `.travel-marks`, `travel.pick`, `ReachScale` (now `MapScale`; `.reach-scale` is renamed), and the clear sent before each new destination.

## Tests and done
- `travelState.test.ts`: no expected value changes (its setup writes `travelTarget`, now `travelPinned`). Add: a pin wins over a hover; a blocked spot names its reason and leaves the picture on hover; `travelNote` follows the table's order. `travelQueries.test.ts` and `travelPacks.test.ts` pass unchanged. Add to the first: a second pin without a clear between gets its own times. Results on master weren't run here; if one is red, run it on master first.
- `npm run check --prefix trainworld/app`, then `npm run test:ts --prefix trainworld/app <file>` for `src/map/travelState.test.ts`, `src/workers/travelQueries.test.ts` and `src/workers/travelPacks.test.ts`.
- One game run on `artifacts/trainworld/perfbench/saves/player-big.save`, mouse at Cairo (31.2357, 30.0444): `node trainworld/checks/play.mjs start <save> --port <your Vite>`, then `do --file <probe.js>`. Screenshots: hovering in light, pinned with a second hover in dark, over water, and at 390 px wide. That save may have no deactivated city: the test covers that state.
- Done when moving the mouse with no click recolors the map, and every row of the legend table is reached by the test or a screenshot.
- Docs: `docs/ui-demand-views.md` "Travel time to here", SPEC.md's sentence on the clock, `docs/code-map.md` for the two new files.
Budget row: App logic (typecheck + 1 game run showing the change; no benchmarks)
Estimate: 90 min, Astra. T-8382, a smaller change to the same files, took 2 h 35 min from launch to landing against a plan of 60.

## Production files
Landing 1 (45d6ee250) and the first click landing (c1c85adf6) are on master. Now: landing 2, whose plan is `T-8482-plan-L2.md`; everything else in this file is done.
- `trainworld/app/src/map/travelPicture.ts` (new)
- `trainworld/app/src/map/travelPicture.test.ts` (new)
- `trainworld/app/src/map/travelTime.ts#picture#startTravelTime`
- `trainworld/app/src/map/travelState.ts#travelMarks#travelPosition#travelPercent#travelGradient#travelColour#travelTag#watchTravel`
- `trainworld/app/src/map/travelState.test.ts`
- `trainworld/app/src/ui/ToolNotes.tsx#TimeBar`
- `trainworld/docs/ui-demand-views.md`
- `trainworld/docs/code-map.md`
VERDICT: simplest

## Settled by the orchestrator (12-30)
- With a mouse the legend says "Click map to pin a point", the track tool's own words: Anita named that tool as the model.
- On a phone the map starts without a pin.
- **After the check (T-8482-check.md): build its section 6 as written, with these choices.**
  - Leaving a city whose pack is still downloading updates `packs.travelCity` and frees the next question; only one `travel_cells` runs at a time.
  - The pin and its marker move when the pinned spot's picture arrives, and "Updating travel times" shows at once on a click. The same area skip is for hover only.
  - While the tool is on: no "to the pin" text without a pin, no lower finders over water, no resting hover list, and leaving the map clears the note and the bar's marker.
  - `demandWorkerQuery.ts` passes `msg.version` on. One text key for the pin hint, with mouse and touch forms.

