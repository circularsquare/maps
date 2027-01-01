# T-8614 plan: an attraction is a spot of its own

**Anita, 12-31 21:42:** "i feel lik we should try to do both tbh. noon tomorrow is still far away. if we cant make it its oh well but i think would be nice if we coudl do both." So landing 2 is for the January 1 cut too, built right after landing 1 by the same builder; each still lands on its own, so landing 1 never waits for landing 2.

**Rule.** Visitors go to the attraction itself, where its mark is, and a stop beside it gets them. Exceptions: none for land attractions. An
attraction too far from every home and job (2 km today, 3 km after landing 2) still draws nobody: keep, its visitors have no zone to come from.

**What changes for a player**
- Zoomed in, each attraction has its own bubble on its mark. Clicking it opens the usual bubble panel for the attraction alone. Today its visits sit in
  the bubble of the nearest homes or jobs, 145 m away for half the visits and over 300 m for 10% of them (typical save).
- A stop at the gate gets the visitors. A stop near the old spot but far from the gate loses some.
- The hover's "% by transit" is the attraction's own. Today two attractions in one cell share it, and 142 attractions show none (wrong distance measure).
- An attraction nobody can visit no longer says "About 5,800 visits". Its hover keeps the name and the Wikipedia line.
- Landing 2: Alcatraz, Elephanta and Jade Dragon Snow Mountain get visitors. An island nobody can walk or drive to is reached only by the player's ferry,
  cable car or train. Without one its visitors count as "Not traveling".

Her words (12-31): "could we make them distinct? this will also help for like when we add POI placement."
Goal Demand 3 ("Beaches and other attractions count as places people travel to") gets truer; none further away.
**Done when:** (1) every attraction within reach has one cell at its own position and all its visits end there; (2) in a Rust test a stop beside an
attraction 1.5 km from the nearest home gets riders from it, and the same stop got none of them from the old spot; (3) landing 2: in a test an island attraction has no
walking or driving trips, riders with a ferry, and the same number of visits with and without one. Real visitor shares are not a target.

## Evidence
Read = code on master 12-31. Counted = scripts in `artifacts/trainworld/scratch/t8614/` over the 12-31 freeze (4,950 packs). Estimate and guess are marked. No game, Rust test or benchmark was run.

| Counted | Typical save | Big save | World |
|---|---|---|---|
| Zones open | 6 | 103 | 4,950 |
| Cells today | 198,975 | 355,445 | 25.9M |
| Added cells | about 1,280 (0.6%) | about 1,540 (0.4%) | 49,382 within 5 km (0.2%) |
| Most in one zone | Tokyo 430 on 61,770 | Cairo 199 on 20,391 | Monaco 38 on 225 (17%) |

- One rule for all, no distance threshold: the cost is under 1% of cells. A threshold would leave two models.
- Visits by distance to today's cell, world: under 200 m 79%, 200-500 m 16%, 500 m-2 km 4%, farther 0.5%.
- 2-3 km from a cell: 144 attractions, 153k visits a day (Elephanta 2,275 m, Alcatraz 2,246 m, Jade Dragon 2,320 m). Past 3 km: about 100 more, mostly wrecks and lakes.
- No land link to any cell: 119 attractions within 3 km, 165k visits a day, many of them wrecks or lakes; the largest is the Statue of Liberty (515 m, 12.2k a day).
- Counted in full by two zones today: 2,664 attractions, 2.5M of 51.5M visits a day (typical save 3 attractions, big save 197 attractions and 174k visits). At 3 km it would be 4,291 and 4.2M.

## The model
When a pack opens, the sim appends one cell per attraction to `City`, right after `pack::parse`: its own x and y, no homes, no jobs. Everything after that
sees a cell. No pack data changes. A separate list of sites was looked at and is more work: every reader of a destination would need a second case.
It works at run time, so a placed attraction (T-8096) can use the same path; that needs cells added to an open zone, which this does not do.

| Reader (read) | What the added cell needs |
|---|---|
| `pack::cell_weights`, `beside_with` arrays, `walk_part` count (`routes.rs:377`) | zero for added cells; the pack's own count is still checked |
| `zones_from_pack` land area (`ncell`) | not counted: it would change density, street speed and parking |
| Gravity square, region, land part | the nearest real cell's |
| `subzones.rs:418` skips cells with no commuters | **must change**: else a stop beside it gets nobody. An attraction cell gets a subzone of its own |
| `build_access` station land part = nearest cell | real cells only, so an attraction can't change which shore a station is on |
| `nearest_cell_within` (`trip.rs:566`, travel time, trip explorer) | real cells only |
| `attraction_sites` | gone: the added cells are the sites. `beside_with`'s extra argument goes too |
| `zone_xy`, `zoneSquares` (evenly shared empty squares), `travelArea` hexes | leave added cells out |
| `cell_h3` | the nearest real cell's id. Own bubble at the finest level (zoom 13.6 and up); merges with its surroundings when zoomed out, as every place does |
| Kept bubbles (`demandCache.ts keptModes`) | reuse only with the same demand key, since cell counts change. `CACHE_FORMAT` stays, so older results still stand in while trips calculate |
| Saves | no per-cell data stored, no save level |
| Commutes, M38's staff rule, M181 tourism, M23 | unchanged (M38 already measures from the attraction's own position) |

All workers must append the same cells in the same order: cell numbers come from the aux worker, modes from the solving ones. Every worker already waits for the
attractions list at `init`. So the cells are added in `DemandApi`'s opening, never in `EverydayApi` (the aux worker has none).

**Derived state:** none to refresh. Added cells are fixed while a zone is open. The cell of each attraction goes to the page with the zone's cells, which replaces `placeIn` and `REACH_M`
in `attractionMarks.ts`, a second copy of the sim's rule in Mercator meters.

**Edit time.** At most one more subzone per attraction within 3 km of a stop: 406 on the typical save, at most about 1,540 on the big one. Attraction pairs can't pass the samples already drawn
(up to 2 per origin cell). Nothing new runs per edit. Step 1 of landing 1 counts it: `edit-work.mjs` against master, typical then big. More work than master beyond those bounds: stop and report.

## Where there are no streets (landing 2)
- Today driving works to any cell on the same land part, and an attraction takes its cell's part. So people "drive" to the Statue of Liberty, and Alcatraz has no visits at all.
- M71-M73 already say what should happen between lands: no walking or driving, transit takes people up to a cost limit, the rest are "Not traveling". An attraction on land with no real cell becomes
  a land part of its own. Found from the pack's 50 m walking raster at opening: search out from the attraction over land; if it closes without meeting a real cell, it is an island.
- A station takes that part only when it stands on the attraction's own land. All other stations keep the nearest real cell's.
- Jade Dragon Snow Mountain is on connected land: people drive there, a little farther than today's rule allows, and a cable car competes as usual.
- Reach goes 2 km to 3 km. That needs one zone per attraction first, or 1.7M more visits a day are counted twice. The page gives each attraction to the zone whose boundary holds it, else the nearest, after those boundaries have loaded, and sends each
  zone its list. That also ends the scan of all 50,378 attractions in every worker for every zone. Guess: the boundaries are in by then in most openings; the builder measures the wait.
- Not settled: 26 of the 105 packs with such an attraction have one land part today and would start using the several-parts code. Count their extra memory in landing 2.

## Riders
- **Estimate, typical save**: attraction visits by transit 118.4k to 117.4k a day (-0.9%), with about a fifth of them changing station. Largest station gains 1.7k a day, largest loss about 1.1k. Method: nearest station only, the game's walk cost, an assumed 50% transit share at the door. The
  landing's figure diff gives the real numbers.
- **Worst kind of network**: a small line whose main stop serves one big attraction. Against a stop at the door, 300 m keeps 72% of the riders, 500 m 55%, 1 km 25% (same estimate), so such a line can gain or lose that much.
- This is a correction, so the 1% aim for speedups doesn't apply; the landing reports lines that move over 5%. No tuning to win riders back.
- Landing 2 lowers visits where two open zones both counted an attraction (big save: 174k a day, 7% of its attraction visits).
- M36: landing 1 unchanged, landing 2 "over 3 km". M37 gains "at the attraction's own spot". M38 unchanged.

## Texts
No new strings in either landing. `attractionMarks.visits`, `attractionMarks.byTrain`, `commuterView.shareComing` and `attractionMarks.openWikipedia` stay word for word; the visits and share lines are left out when no zone holds the attraction.
The bubble's hover, panel, purposes, Not traveling and the Attractions filter work through cells as they are. Attractions are not in search today; that stays (unasked).
Changelog, landing 1: "attractions have their own bubbles, and stops next to them get their visitors" (area demand). Landing 2: "attractions on islands get visitors by ferry or cable car".

## Landings
0. **Hover only** (the smallest piece; app, no sim). Leave out visits where no zone's cell is within reach, and measure ground meters. Typecheck and 1 screenshot. Skip it if landing 1 makes the cut: landing 1 replaces this code.
1. **Own spot** at today's 2 km, today's zones and land parts. Gives the bubble, the gate, the shares and the hover. Two neighboring open zones still each draw one, now on the same point (typical save 3, big save 197); landing 2 ends that.
2. **Islands, 3 km, one zone each.** After the cut.

**Can it make the January 1 cut?** Guesses, from the size of the change; no past task was timed. Landing 1: 4-6 hours to build with its tests, then 2-3 hours to land (full Rust tests and long checks 60-90 min, figure diffs on both saves, the queue). Possible if a builder starts tonight and hands over by noon.
Past noon, land 0 alone and keep 1 for the next update. Landing 2: 6-8 hours plus landing, not for this cut.

## What could go wrong
- Workers disagree on cell numbers: wrong modes on wrong bubbles with no error. Test: a zone opened with and without the everyday layer gives the same cells.
- An added cell leaks into density or the nearest-cell lookups: every trip's figures move. Test: commutes are equal to the bit with and without added cells.
- Old kept bubbles drawn on new cell numbers after the update: the cache key above.
- A bubble on an attraction takes its color partly from neighbors within 1,250 m (`smooth`). Existing behavior; an island will look a little like the shore.

## Tests and checks
| Test | Change |
|---|---|
| `everyday/tests.rs attractions_keep_their_visits_and_stay_optional` | site expected at cell 2 becomes the added cell 3 at (9100, 50); same visits; (30000, 0) still placed nowhere |
| the `beside_with(... [2100,100, ...])` test near line 998, `attraction_staff_leave_the_social_weight` | opened the new way; expected staff weights unchanged |
| extended in the first of these | a stop beside the attraction gets its riders; commutes equal to the bit; same cells on both openings |
| `lod_tests.rs`, `api/tram_tests.rs`, `travel_time/tests.rs` | call sites only |
| landing 2: `api/islands_tests.rs t2256_far_end_parts` extended | island attraction: no walk or drive, riders with a ferry, station parts on the mainland unchanged |

Landing 1, in the tree: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; typecheck; `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big`; 1 game run with a screenshot of the Statue of Liberty at zoom 14 and its panel;
The worker list refuses `perf_bench`, so the orchestrator runs 1, judged on bytes and memory. The landing runs the figure diff on both saves. No existing standing game check is in the builder's list. Master results for the Rust tests: take them from the last landing.

Docs: `demand-rules.md` M36, M37; `demand-runtime.md` "each goes to its nearest cell" and the attraction hover line; `ui-demand-views.md` "Attractions"; landing 2 also `wiki/who-travels.md` "Attractions" (islands).

## From the check (Neon, PASS WITH FIXES, `T-8614-check.md` point 6): all part of landing 1
- `tripView.ts` `farEnd`'s `cellAt` stops at the real cells too.
- `selectionSquares` leaves added cells out as `zoneSquares` does; `zoneSquares.sq.length` stays the city's cell count, with share 0 for added cells.
- `gravity.rs` `build_zones` builds from the real cells only, then gives each added cell its nearest real cell's zone without counting it in `ncell`.
- The attractions list is settled once per page: the first answer, an empty one after a failed fetch included, is what every later worker gets until a reload.
- `openBare` passes the attractions as `openCity` does. `walk_part` is the nearest real cell's, not zero.

## Production files
- `trainworld/sim/src/demand/pack.rs`
- `trainworld/sim/src/demand/routes.rs`
- `trainworld/sim/src/demand/trip.rs`
- `trainworld/sim/src/demand/everyday.rs`
- `trainworld/sim/src/demand/kernel/gravity.rs`
- `trainworld/sim/src/demand/kernel/subzones.rs`
- `trainworld/sim/src/demand/kernel/access.rs`
- `trainworld/sim/src/demand/api/setup.rs`
- `trainworld/sim/src/demand/api/flows.rs`
- `trainworld/sim/src/bin/calib.rs`
- `trainworld/sim/src/bin/demand_mem.rs`
- `trainworld/sim/src/bin/frontier.rs`
- `trainworld/sim/src/bin/trip_bands.rs`
- `trainworld/app/src/workers/demandWorkerPacks.ts`
- `trainworld/app/src/workers/demandWorkerQuery.ts`
- `trainworld/app/src/workers/demandWorkerTravel.ts`
- `trainworld/app/src/workers/demandProtocol.ts`
- `trainworld/app/src/workers/demandCache.ts`
- `trainworld/app/src/game/demand.ts`
- `trainworld/app/src/map/attractionMarks.ts`
- `trainworld/app/src/map/tripView.ts`
- `trainworld/sim/src/demand/kernel.rs`

## After the Opus review of landing 1 (orchestrator, 12-31 22:55)
Review: artifacts/trainworld/review/t8614-T-8614-code-written-20261231222703690195-opus.md, finding 1, accepted; it replaces line 51 for trips opened from bubbles:
- A trip opened from bubbles passes the cell ids it already has (`TripPlaces.near/far`, `own`, `to`, `a.best`/`b.best`) to `trip`. Nothing looks the cell up again by position. Free map clicks, station ends and travel time keep the real-cell lookup.
- Tests: a home bubble and an attraction over 600 m from a pack cell give a trip with the purpose's count, both ways round; the same for one within 600 m, with the attraction's own walk.
- One-off count, not a check: subzones before and after on the typical and the big save, and how many stations change land part from the `access.rs` search.

## Landing 2 after its review (January 1, settled by the orchestrator)
- **Islets near an inhabited island that is off the main land (finding 3):** every attraction is searched. The nearest cell's part is kept only when that cell is within `NEAR_CELL_M` (600 m: the Statue of Liberty). Farther out the islet has a part of its own. This holds whatever part the near cell has, the main land too (Moinat ghat, 84 m; Vadhvana Wetlands, 111 m).
- **Bridges (finding 7):** nothing to build. World data checked the raster the sim reads: Goat Island and Belle Isle stand on their own zone's land (Buffalo, Detroit), and look cut off only from the packs across the border. One owning zone per sight, by whose boundary holds it, keeps their drivers. Jinji Lake's point is in the lake; world data moves it after 0.6 (T-8642).
- Findings 1, 2, 4, 5 and 6 are built as the review writes them. An attraction whose land can't be checked draws nobody, as on master.
