No missed readers found across the sim, worker, app, checks, or pipeline.

Checked every reference to `w_attr`, `g.city.jobs`, `access_work`, `selected_weights`, `trip_weights`, `commute_weights`, `zone_legs`, `selection_flows`, `station_flows`, `market_trip*`, `zoneSquares`, `selectionSquares`, `regionalPart`, `hol_sq`, `ZoneRaw`/`ZoneIn`, `site_park`, and `zone_streets`. Every reader of the arriving share (or of `access_work` / `w_attr`) is accounted for in [T-7840-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7840-plan.md#L55-L70) and [T-7840-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7840-plan.md#L76-L87), including `setup.rs`, `selection.rs`, `market_trip.rs`, `pass.rs`, `exports.rs`, `mem.rs`, `build.rs` (middles, parking, streets), `t2216.rs`, and the app's 600 m square split ([demandQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandQueries.ts#L668-L708), [demandWorkerQuery.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerQuery.ts#L41-L105)).

*(One theoretical edge not worth changing: [market_trip.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/market_trip.rs#L227-L236) returns `NOT_MATCHED` when `w` is empty even if `wc`/`we` are non-empty, which can only happen if `x == 1.0`.)*

MISSED: none
