# T-3418 — Travel time to here

**Call made mid-build, 12-29 12:13 (orchestrator, to t3418):** Opus reviewed landing 1: FIX 1 to 5, in C:/Users/anita/projects/maps/trainworld/notes/T-3418-review-L1.md (read it whole). Passenger figures are unchanged by its reading, and the direction is right. Take its simpler model, which removes 1, 2 and 3 together: the station query doesn't use the market's installed state. It takes the cluster's current network (c.net, there with or without a market) and the pin city's fares including the transfer fare, builds its own Service and midday graph, searches and drops everything; reuse Service::build, FareInputs and station_minutes. Cross-city walk flags come from a source that works without a market: the places' own land parts if the code has them at hand, else leave cells in another city without a direct walk and say so in the report. 4: every mismatched count, missing network or unopened origin zone answers empty, never a panic. 5: a cell without a commute subzone uses its own station walks. 6: tests for a transfer fare, a mismatched station count, no market, a pin in another city, and two populations that merge stations differently. Correct notes/T-3418-plan.md where the model changes, so landing 2 calls the right thing. Then the sim's full checks of your row (agent_cargo.py check, the filtered tests, gates; the full suite runs at the landing).

**Call made mid-build, 12-29 12:14 (orchestrator, to t3418):** Neon found the same panics as point 4 of Opus's review. Two useful details from it: the walk flags can compare places[gid_place[gid]].road with places[gid_place[pin]].road under islands() when a zone isn't open, which needs no market and settles your cross-city question; and return early, before any graph is built, when no destination entry has a finite walk. Test travel_walkable and travel_cells with pin = None too.

**Call made mid-build, 12-29 13:30 (orchestrator, to t3418):** Second review done: every earlier finding is settled and one fix is left, trainworld/notes/T-3418-review-L1b.md in the main checkout (C:/Users/anita/projects/maps). In travel_pin keep the smaller walk per station, and add the two tests named there. Nothing else. Then agent_cargo.py check, the filtered travel_time tests and gates, and report with 'Fate: landing 1 ready, landing 2 left'. The full Rust suite is the landing's.

**Call made mid-build, 12-29 14:55 (orchestrator, answering t3418b's question 1):** The first: group the loaded cells once per city, take the fastest child per group once per picked spot and network, keep those for panning, and drop them on a new spot, a new network or when the view closes (one owner, one place that drops them). No sampling: the picture must be true. Work the groups out only for cities in or near the view, as they come into it, in the workers. Report raw and grouped counts; an upper bound for subzones is fine, no new WASM export and no extra timing. Checks: typecheck, the unit tests you touch, then the app suite once at the end. Pictures: Anita's save (C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8267/play.save), one zoomed in and one zoomed out, light, plus one in dark; the big save once, for the counts only. Question: "Call 2 bounds cells but travel_cells accepts only raw cell indices. Exact minima require visiting every child even at coarse zoom. Also no WASM export for per-cell subzone or fallback flags, and brief says no added measuring. I propose indexing loaded H3 groups on holders, reducing all children once per destination, caching minima for pan, bounding displayed cells and reporting raw and grouped counts with subzone upper bounds. Or sample one child per group and lose the fastest. Which wins? Please confirm big save plus Anita save screenshots and TS suite within budget."

**Call made mid-build, 12-29 14:59 (orchestrator, answering t3418b's question 2):** Yes: the standalone travel_walkable with the places' road ids from marketRow, one flag per city spread to its cells. No guessed ids, no loop over all zones. Within the picked city itself leave the flags empty, as the plan says. If that leaves IntercityApi.travel_walkable without a caller, delete it with its test, and say so in the report. In your note, one line on what a player could see: a walk shown between two cities whose roads join, though the market treats them as apart. Question: "Cell packs expose local cell_zone ids only. The IntercityApi has zone_near, a full scan of all zones per point, no cell to global gid lookup. Place road ids live in marketRow not REGISTRY. I propose using standalone travel_walkable with marketRow roads wherever gids unavailable (all local cells), avoiding a guessed gid or whole-market loop. Is that acceptable or another source for gids?"

**Call made mid-build, 12-29 15:37 (orchestrator, to t3418b):** The removal in Rust is fine and small, no review of its own. What is left is the feature itself, and nothing of it is written yet: the map of travel times (plan notes/T-3418-plan.md, landing 2: the pin, the question to the workers, the colours over the cells, the legend, hiding the demand bubbles while it is open, closing it again). It is app code only. So: write it all first, without waiting for cores (typecheck and the app tests of one file need none or one); no Rust run, no WASM until the code is complete. Work through the plan's steps in order and commit to its choices; ask only when the plan and the code contradict each other. When it is complete: typecheck, the tests, gates, then one game run with the pictures the plan names. If the cores don't come within 10 minutes, report 'Code written' with exact steps for our checker instead of waiting. Changelog item and new strings with it.

**Call made mid-build, 12-29 16:26 (orchestrator, to t3418b):** Your game page (port 6149) has held 3 cores for 43 minutes while seven jobs wait. If you aren't taking a picture or a count with it this minute, close it (play.mjs close, or your own process) and open it again when the next look is ready, with --min 2. Then go on. In your next report line say what is left.

**Call made mid-build, 12-29 16:36 (orchestrator, to t3418b):** Opus reviewed it: two points, both to be mended, trainworld/notes/T-3418-review-L2.md in the main checkout. (1) No answer isn't the same as nothing there: an open city that can't answer now keeps its last picture and the pin, the key says Updating travel times (Calculating travel times for a first picture), and it is asked again on the next available or demandAskTurn; the pin goes only when the worker says there is no cell there, which needs an answer of its own. The same for a zone being reopened and for a pin question that fails after an edit. (2) An edit made while paused with Recalculate trips while paused off: read demandHeld as points.ts, achievements.ts and lineFigures.ts do, so old times say they are being updated. State one rule for both: what is on the map is either for the network as it is now, or marked as being updated. A test for each. Then what was left: the full Rust run (it may run now, the review is done), the WASM, and the one look you couldn't take, the picture after a changed train count (your own steps), plus one with a click during the quiet refresh. Neon's review is still out; its points come by message if it finds any. The computer is full: claim with --min 2 and close the game page when you aren't using it. Fate line as before.

**Call made mid-build, 12-29 16:37 (orchestrator, to t3418b):** Neon's review adds two points (artifacts/trainworld/review/t3418b-T-3418-code-written-20261229163207061904-neon.md, main checkout; its second is Opus's pin question that fails, already on your list). Check each against the code: (a) a new game without lines, or one whose lines were all deleted, stays on Calculating travel times, since settledDemand stays null: walking times alone must show. (b) basemap.ts: travelOpen is read only inside setHillshade, which can return early before the style is up, so the water layer may stop following the mode; read it unconditionally in main.ts's effect and use it in restyle too. A test for (a). Same rule as before: what is on the map is for the network as it is now, or marked as being updated.

**Call made mid-build, 12-29 17:01 (orchestrator, to t3418b):** The mends are checked (trainworld/notes/T-3418-review-L2b.md in the main checkout): paused edits, the pin and the water are right; what is left is that the map can say Calculating or Updating for good. One rule: a question that gets no answer either has something under way that will bring one, and is asked again when that ends, however it ends, or it is answered now with what there is. Cases it must hold for: (1) every line deleted, and an open city the settled solve doesn't hold (prefetched): walking times, as for a bare city. (2) A pin in a shown city whose pack isn't open: get it opened, or if it is broken say No route to the pin or don't take the pin there, never wait for good; say which you chose. (3) A refused quiet refresh, a failed or paused releveling: the question goes through the same tracking as the other questions (tracked, staleDone, demandAskTurn), so it is asked again. One city without an answer must not hold back the others in view. Tests for the three, each failing first. Don't wait for cores: the full Rust run and the WASM are the landing's now, and our look in the game is briefed. Typecheck, app tests, gates, then report with Fate: done if nothing of yours is left.

**Call made mid-build, 12-29 17:30 (orchestrator, to t3418b):** Your three fixes hold; the review of this round found three smaller faults that came with them (trainworld/notes/T-3418-review-L2c.md in the main checkout). (1) allowWalk: walking times only for a city the settled solve holds no transit for (version -1, or never in it). A city WITH transit whose solve is only held back, e.g. releveled while paused with Recalculate while paused off, must keep its picture under Updating travel times, never turn into walking times. So the condition reads what the settled solve holds, not whether something is pending. (2) Kept cells of a busy city: store their resolution with them, reuse them only at the same resolution, else that city stays empty under Updating until it answers; kept cells never count against the limit that lowers the resolution. (3) Packs opened for a pin: at most one is held for the pin. When the pin moves on, a fetch still under way for the old city must not open it, and its pack goes unless something else keeps it (keepSet); closing the map sweeps too, also in a game without track. The pin's own city stays held through a network edit: only the pin going clears travelCity. One test per point, failing first. If a point can be had by deleting a condition instead of adding one, do that and say so. Typecheck, app tests, gates, report with Fate.

**Call made mid-build, 12-29 21:00 (orchestrator, to t3418b):** The look agent tried the map in the game. It passes, with two things to fix: 1. After deleting a line (paused, recalculation off) all colors went away and came back only when the trips had finished, about 13 minutes after unpausing. The plan says the old picture stays under "Updating travel times" until the new one is in. Find why deleting a line differs from a headway edit, which keeps it; the same for deleting a stop, a station and undo. 2. After a headway edit the key took 9 to 18 s to say "Updating travel times", and until then the old times looked current. Say it as soon as the edit is accepted, from the network version the page already knows, without a new poll. Leave as they are: a new spot clicked while paused with recalculation off waits for the unpause (the chip on top says so); picking Destinations doesn't close the map; the straight walk across the harbor. One test for each fix, typecheck, app tests, gates. The game look afterwards is the look agent's.

**Call made mid-build, 12-29 21:48 (orchestrator, to t3418b):** Review: trainworld/notes/T-3418-review-5.md in the main copy (Neon). Your two fixes are right. One thing is left, its point 1.1: when the trip workers fail, or the player chose "Play without demand" after a failed start, the map stays on "Updating" or "Calculating travel times" for ever, and the button is still offered. Treat that state like ?trips=off, with one shared test for "no trips in this game": the button is hidden and an open travel time map closes. Extend the existing test for tripsOff if there is one. Its point 1.2 (the clock worker dies) is not to be mended: the game itself has stopped then and says so. Then the travel tests, gates. Typecheck needs the WASM, which the landing builds: leave it under Left.

Anita, 12-29. “we can do to the spot, doesn't matter that much to me. just have one of them ig.”

This settles the direction and scope of `trainworld/TASKS.md:237–239`. Build the first view in `artifacts/trainworld/review/travel-time-map-design.md:9–29,43–51,72`. Drop the nearest stop view, all tiers and the driving switch.

VERDICT: simplest

## Calls of 12-29 (orchestrator, after the check; they win over the text below)

1. **Two parts, two workers' jobs.** The pin's holder computes the station times (one number per station of the cluster). Each visible city's holder, the helper worker for a city without stations included, turns those times into its own cells. The page joins the pieces. A pin in a city without stations asks that city's holder for the walk entries first; with none, only the walk shows.
2. **Cells are bounded.** Cells are drawn at the demand map's existing grouping for the zoom, coarser when zoomed out, never finer than one cell per 4 screen pixels, so the work follows the screen and not the number of cities. Step 1 of landing 2 counts visible subzones and cells on the big save at three zooms; over 300,000 cells in one picture, go one grouping coarser.
3. **After an edit** the request goes out when the final trip figures are in, as every other demand query does. Until then the old picture stays with "Updating travel times".
4. **Landing 1 is built first**, sim only. Landing 2 also needs `workers/demandClient.ts` and a clock icon in `map/icons.tsx`, in the style of the icons there.

**Rule.** Click a spot to see how long it takes to get there from anywhere on the map. Exceptions: none. Without the direction in the name, a one-way line can give the player the wrong idea about a journey.

**Model.** One pin in world coordinates, one minimum real travel time per origin station, one picture of the visible map. Nothing saved. No new route finder, stop classification, all-pairs table or work while closed.

## Landing 1 — Work out the times (about 350 lines)

- Use midday service, 10:00–16:00. Build a temporary Service on the current cluster with the pin city's fares, including its transfer fare. Share FareInputs::free_flow with local and regional solves. Drop the graph and service after computing station times. Never read the installed market network. It may be absent or still on the previous edit.
- Use the existing demand subzone's real walk minutes at both ends. Where a cell has no commute subzone, use its own trip-explorer walks only if its stored cheapest station walk is finite.
- Find the pin's cell once using `trainworld/sim/src/demand/trip.rs:562–575`. Never call `cell_subzones` for every origin. Its station loop at `:585–614` would repeat across the map.
- For each distinct destination station in those walks, run `DestSearch::run_for(dst, false)` once. Share the real-minute calculation and initial walk adjustment in `trainworld/sim/src/demand/kernel/search.rs:840–849,906–909,1375–1386`. Discard each strategy after reading it.
- At each origin station keep the least real minutes plus the final walk. At each origin subzone take the least of its access walk plus those times. Follow `trainworld/sim/src/demand/trip.rs:107–119` for valid station pairs. Fare and perceived change penalties can affect route choice but never add minutes to the display.
- Include walking all the way wherever already offered, even without a station. Share the cell distance, land-part and walking rules in `trainworld/sim/src/demand/trip.rs:664–674,910–911` and `trainworld/sim/src/demand/kernel.rs:258,301,585–586`. No car legs.
- Use the whole connected cluster containing the destination, with the existing station mappings. A city's own graph can miss distant journeys (`trainworld/app/src/workers/demandWorkerPlan.ts:118–140`, `trainworld/app/src/workers/demandClusters.ts:219–230,256–272`). Other clusters can still have a direct walk.
- A single search seeded with several destinations is **on the edge**. It changes how alternative departures combine to save at most seven searches. Leave it out.

**Done when.** Rust tests, including a comparison with the existing real-minute column, a directed journey, a direct walk and an unreachable origin. Extend the demand documentation under `trainworld/docs/ui-demand-views.md:55` with the rule the tests cite. Existing passenger figures stay unchanged.

## Landing 2 — Ask for and draw the picture (about 500 lines)

- One versioned request split between the pin's holder and visible cities' holders, including the helper for bare cities. No new worker or passenger solve.
- Call `DemandApi.travel_pin(x, y)` once in the destination pack frame. Empty means no cell. The first three values are cell index and centre x,y. The rest are local snapshot station and walk-minute pairs. With no finite walks, skip the station query.
- Remap those pairs through the pin view's and cluster's `stLocal` using the common whole-network index. On the pin's DemandApi call `travel_stations(entries, xy, m.lineN, m.stops, m.times, m.tph, m.cars, netIn(m, busPoints), m.hopKm, prices)` with `m = c.net` for the current version. Transform stations and bus points into the pin city's frame as in `setUpPops`. The result is one f32 per cluster snapshot station. A stale installed market must never supply the network.
- Build `prices = new TravelFares()` from `popFares(m, pinCity)`. Set weight, base, per_km, transfer, per_stop (0 when absent), limit (Float32Array), mul, base_mul, base_at, stop_at (empty when absent), curve and the flattened zone fields st, off, usd, dist, pass_off and pass. Snake case corresponds to the app's camel case. The query consumes both prices and NetIn.
- Map times back to each city's local snapshot order via the same whole-network indices. Call `DemandApi.travel_cells(cells, times, pin, x, y, walkable)` on its holder with visible cell indices. Empty times request walks alone. In the destination city give the pin cell index and empty flags. Else pass undefined for pin, its cell centre transformed into this city's frame for x,y, and one walk flag per cell. Results follow cells in order. Infinity means unreachable. Empty for a nonempty request means invalid inputs, never colour it as unreachable.
- Across cities use `IntercityApi.travel_walkable(originGids, pinGid)` with global zone ids when available. Closed zones use their places' road ids. Without a market use the standalone `travel_walkable(roads, pinRoad)` with registry place road ids (Float64Array and number). Expand flags to cell order on the holder. No local land-part index crosses packs.
- Keep at most one outstanding request and the latest wanted pin. Ignore superseded replies, including after closing. A pan or zoom reuses the station answer. Calculate only the newly needed picture from already loaded demand areas.
- **Edit while open.** Keep the pin and old picture. Show “Updating travel times” when the demand network changes. Replace the picture and its hover values together when the newest network answers. Use `trainworld/app/src/game/demand.ts:389–398` for network progress. No request on previews, individual solver rounds or unrelated redraws.
- **Drawing.** Reuse the demand map's existing cell grouping and zoom levels (`trainworld/app/src/workers/commutersProtocol.ts:7–9,55–73`, `trainworld/app/src/map/bubbles.ts:27–74`). Reduce by minimum instead of summing trips. No demand weighting, smoothing or folding small groups into neighbours.
- Reuse the visible raster placement and redraw machinery in `trainworld/app/src/map/terrainTint.ts:35–67,156`. Share the relevant drawing code. Keep water, roads, names, stations and lines above the colour. Hide demand bubbles and their picks while open, restoring the previous settings on close (`trainworld/app/src/map/demandViews.ts:143–161`).
- One continuous key from pale yellow through green and blue to deep purple, darker beyond 120 minutes. Fixed marks at 15, 30, 45, 60, 90 and 120. Grey for unreachable land, clear for water and missing data. Keep the fastest part of each larger area visible.
- **Controls.** One clock button below station ridership, with trips enabled (`trainworld/app/src/ui/DemandSelector.tsx:31–45`). Click it to enter or leave. A click or tap places or moves the pin before ordinary map picking (`trainworld/app/src/main.ts:714–722`). Drag pans. Escape closes. Moving the pointer never moves the pin or asks for routes.
- **Hover.** Read exactly the value that coloured the area through `trainworld/app/src/map/demandHover.ts:24–29,88–111`. No hover on missing data or water. Moving the pin clears the previous destination's picture until the new one arrives.

## Player text

| Where | Exact English |
|---|---|
| Clock hover and key title | Travel time to here |
| Before placing a pin | Click a spot on the map |
| First calculation | Calculating travel times |
| After an edit | Updating travel times |
| Reachable area | {time} to the pin |
| Unreachable area | No route to the pin |
| Key marks | 15 min, 30 min, 45 min, 60 min, 90 min, 120 min |
| Changelog, schematic | click a spot on the map to see how long it takes to get there |

Use the game's minute formatter for `{time}`, e.g. “38 min to the pin”. Fragments take no period. English keys and context together, then the text pass and translations (`trainworld/docs/text-style.md:23–37,43,139`, `trainworld/docs/changelog-style.md:9–12`).

## Cost and checks

- **Big save.** `trainworld/checks/player-saves.json:8–12` has 103 cities and 336 saved lines. I counted 5,855 station coordinate pairs in `artifacts/trainworld/scratch/t7842/big-net.json:1`.
- Six ordinary plus two bus entries before mapping to snapshot stations. Search once per distinct cluster demand destination after merging. A different merge can split an entry. Keep one f32 per snapshot station (23,420 bytes for 5,855). One service and graph preparation per fresh answer. No route searches per origin, hover or zoom.
- Count visible cells and subzones on the big save first, including cells with no commute weight that require their own walks. Count graph builds, searches and peak temporary bytes. No timing.
- **Done when.** Typecheck, gates and the existing TypeScript suite with the mode temporarily enabled in test setup, restoring the shipped default off. One app game run on the big save covering a one-way circle, distant station, water, zoom, rapid pin changes, edit during calculation and closing. Master has no such mode. If it doesn't reproduce in 2 runs, stop and report the shape you need.
- I verified both worker allowlists for `t3418` accept `agent_cargo.py test`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs` and `node trainworld/checks/ts-test.mjs`. Follow `trainworld/CLAUDE.md:114–128` for the budgets and `trainworld/tools/brief.py:466–468` for reporting.

## Files of landing 1 (on master, bb33e51ae)

- `trainworld/sim/src/demand/mod.rs`
- `trainworld/sim/src/demand/api/{fares,pass,setup,solve}.rs`
- `trainworld/sim/src/demand/intercity.rs` and `intercity/{logsum,market}.rs`
- `trainworld/sim/src/demand/travel_time.rs` (new)
- `trainworld/sim/src/demand/kernel/search.rs`
- `trainworld/sim/src/demand/intercity/exports.rs`
- `trainworld/sim/src/demand/trip.rs`

edit time ok for routing. Visible-area work still needs its count.
derived state: only the open view's answer, replaced on pin or network change and released on close.
visible: as asked. limits: ok. goals: none further away (`trainworld/GOALS.md:3–58`). No numbered goal on this task.
The caller must use the city holders across a split solve. Count visible work before building the layer.

CHECK: PASS WITH FIXES

## Production files

- `trainworld/app/src/workers/demandProtocol.ts`
- `trainworld/app/src/workers/demandQueries.ts`
- `trainworld/app/src/workers/demandWorkerQuery.ts`
- `trainworld/app/src/map/travelTime.ts` (new)
- `trainworld/app/src/map/terrainTint.ts`
- `trainworld/app/src/map/demandViews.ts`
- `trainworld/app/src/ui/DemandSelector.tsx`
- `trainworld/app/src/main.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/app/src/workers/demandClient.ts`
- `trainworld/app/src/map/icons.tsx`
