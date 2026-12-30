# T-8382: the travel time map shows more detail near stations

**Call made mid-build, 12-30 00:12 (orchestrator, to t8382):** Approved: compare with a tolerance, (difference - expected).abs() < 0.01 minutes; it is rounding after subtracting eight minutes, the figure itself stays 13. Two walks that are equal would still fail it, so it proves the same. Say so in the report as a changed comparison. Then the rest: the remaining travel_time tests, WASM, typecheck, gates, and the Cairo pictures in light and dark, near and zoomed out. Wait up to 40 minutes for cores (claim --min 2, the computer is full tonight); if they don't come, leave the exact commands under Left.

Worth doing: yes. It is small and makes the map both finer and more correct.
**The rule afterwards:** every small area shows its own walk plus the time from its station, drawn as finely as four screen pixels allow.
Code read in tree t3418b (T-3418 landing 2, not on master yet); nothing was built or run.

## What sets the grain today
1. **The drawing, when zoomed out.** `travelTime.ts` `ask` starts from the demand bubbles' level (`bubbleLevel`), which is about one step coarser than its own floor of 4 px. In Anita's picture (zoom about 11) the areas are 860 m wide, about 30 px, and each takes the fastest of about seven small ones. The small ones (325 m) would be 11 px.
2. **The walk, when zoomed in.** `travel_cells` works out one time per subzone: the cells of one 2 km square with the same nearest station and the same 15-minute walk band share one average walk. So a place beside the station and one 1 km away can get the same time.
3. **The pack's cells:** 325 m across where people live densely, larger (up to 700 m from centre) in thin outskirts. This stays.

Correction to the question: T-8368 changes walks between stations of different zones. The walk from home to a station is already in ground metres and isn't touched, so the two tasks don't depend on each other.

## Steps
1. `travel_time.rs`: `travel_cells` and `travel_pin` take each cell's walks from `build_access(&self.city, &Self::period_net(svc, 0), &self.base)`, the table the subzones themselves are made from, made once per call. `travel_pin` keeps the shortest walk per station, as a shared bus and rail stop can be listed twice. That is the riders' own rule with nothing copied: 6 km/h over 1.3 times the distance, 3 km, the six nearest stations, at most three tram-only stops, same land part, around water, bus routes within 500 m. The trip panel already uses the home cell's own walk (T-720), so the two agree better than now.
2. `travelTime.ts` `ask`: start at `BUBBLE_RES[0]` and let the loop that is there coarsen to 4 px and the cell limit.
3. Deleted: `travel_walks`, the `via` map, the imports they leave unused; in `travelTime.ts` the `bubbleLevel`, `computed` and `display` imports, `detail` and its read. The bubble detail setting then no longer changes this map (its hover only speaks of bubbles).
Lines: travel_time.rs 189 -> about 178, travelTime.ts 190 -> about 187.
Mock pictures with made-up stations, the game's walking rule, cell sizes and key (today, then what is built, "A"; the third panel is not built):
`C:\Users\anita\projects\maps\artifacts\trainworld\review\t8382\city.png` (zoom about 11), `...\t8382\near.png` (zoom about 12.5).
Distance from the exact time at each pixel in those mocks, mean / 95%, minutes: zoomed out 5.3 / 13.1 today, 1.2 / 2.1 after; zoomed in 1.6 / 4.3 today, 1.0 / 2.1 after.
## Not built
- **The walk worked out per pixel.** It would need every station's walk around water for every pixel, for about a minute of precision on average.
- **Coarser areas far from stations.** It saves next to nothing: drawing costs by the pixel, each city's times are worked out once per pin, and the pack is already coarser where few people live. It would only look different.

## What it costs on the big save
No timing of this map exists. Counts are from notes/T-3418.md (Cairo, 83 cities in the widest view); drawing was timed in Node with a copy of the loop, 1276 x 956 px.
| | now | after |
|---|---|---|
| A click, once per city in view | one time per subzone | plus one walk table: 7 to 13 ms native for New York; my guess is twice that in the browser |
| Areas drawn, zoom 10 | 3,463 | 12,484 |
| Areas drawn, zoom 6 / 13 | 6,177 / 492 | the same |
| Painting after a pan (page thread) | 25 to 31 ms | 25 to 31 ms |
The click's work is in the city workers; the pin's own city makes the table twice (pin, then cells). Walks around water are kept per station by the worker that built the network; if that store was emptied, 0.6 to 1.2 ms a station comes on top once. A pan works out no times.
## The cases
- **Around the pin:** the whole walk, per cell, up to 10 km; unchanged. **No station within 3 km:** the whole walk if in reach, else grey, "No route"; unchanged.
- **Buses:** their stops are in the same table. **Driving:** never in this map; unchanged.
- **Water and places with no cell:** clear; unchanged.

## Must stay the same, and proof
- `travel_stations`, walks alone, cities without stations, pausing and held edits: the tests in `travel_time/tests.rs`, `travelQueries.test.ts`, `travelState.test.ts` pass with no expected value changed. If one does change, the builder says which and why.
- New Rust test `travel_time_cells_of_one_subzone_keep_their_own_walks`: two cells of one subzone, 0 and 1,000 m from the station, differ by `walk_min(1000)`. It fails on today's code.
- Commands, all allowed by `worker_allowlist.py` for this tree:
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test travel_time`, then `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
  - `npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app src/workers/travelQueries.test.ts` and `npm run test:ts --prefix trainworld/app src/map/travelState.test.ts`
  - one game run on the big save, pin at Cairo (31.2357, 30.0444): `node trainworld/checks/play.mjs start artifacts/trainworld/perfbench/saves/player-big.save --port <your Vite>`, then `node trainworld/checks/play.mjs do --file <probe.js>`: screenshots at zoom 11 and 13.
- Done when colors fall off around each station at both zooms. No timed run in the tree; if the orchestrator wants one, time a click and a pan at zoom 10.
- Docs: `docs/ui-demand-views.md` "Travel time to here" (own walks instead of the subzone's, the finest areas of 4 px or more). No strings change. A player notices, but no changelog line if it goes out in the same update as T-3418; otherwise: "the travel time map has more detail around stations".
- Waits for: T-3418 landing 2 on master. Astra, about 60 min.

## Anita's choice, 12-29 (this wins over the steps)
"i like A": smaller hexagons, each with its own walk. No blended colors, and T-3418's "no smoothing" stays.

## After the check (this wins over the steps)
The check (notes/T-8382-check.md) passed with fixes, all taken and already in the text above. The game run is at Cairo: the big save is the Arab one, New York is in another save. `computed` and `display` also go unused in `travelTime.ts`; the call is `Self::period_net`; both `test:ts` runs are listed.

## Production files
- `trainworld/sim/src/demand/travel_time.rs#travel_cells`
- `trainworld/sim/src/demand/travel_time.rs#travel_pin`
- `trainworld/app/src/map/travelTime.ts#startTravelTime`
