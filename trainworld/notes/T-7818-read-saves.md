No old-save or loading misses found for landings 1 or 2 of [T-7818-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7818-plan.md).

- Save/load and format round-tripping are untouched: `save/` only reads and writes `stored_spread`/`LSS1` ([late.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/late.rs#L55-L105)) and `LPN1` ([late.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/late.rs#L429-L473)), and none of the functions changed by the plan are called from [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs) (`home_saved` `:101`, `merge_old_stations` `:202`, `init_legacy_spreads` `:308`, `store_missing_ends` `:312`).
- `has_other_cost_op` is only called from `trial_light` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L290)), never on load.
- Old joint stations stay in `check_station` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1076-L1125)), explicitly untouched (plan lines 56, 71–73).
- Saves with blueprints: Construct calls `clear_crossovers` with the station's unchanged `platform` ([links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L341-L344)), so the shift stays 0; landing 2 covers built crossovers under blueprint stations (`over_crossovers`, [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1218), plan line 105).

MISSED: none
