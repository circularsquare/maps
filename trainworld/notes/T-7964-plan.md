# T-7964: drawn bridges stop adding corners

Track lead, 12-26. Was landing 2 of `T-7959-plan.md`, checked there (PASS). After T-7959: a piece stores its ramps, so nothing needs a corner to hold one.

## What changes (Opus, about 2 h)

1. **`bridge.rs` `lay` hands over ramps** (start, end, level after) where it handed over corners. `build`, `slice`, `one_ramp`, `settle` and `ramp_in_place` go, about 240 of the file's 642 lines. What picks the place stays: `ends_up`, `water`, `bridge`, `bridge_in`, `ramp_over`, `shifts`, `fine_spans`, `held`, `water_held`.
2. The corner searches in `wasm/rebuild.rs` `ramp_in_at` and `wasm/flyover.rs` `ramp_levels` go the same way. They keep their rules: a ramp clear of platforms, and of the end's own station by 2 m.
3. **The app stops sending a level per corner.** `edge_pis`, `set_edge_pis` and `preview_edge` lose that column. `pisArr` is shared with drawing, which keeps its level, so reshaping gets a type and a function of its own.

## What the player sees

New bridges look as today, except that some on curves start nearer the water: a ramp no longer steps along 25 m at a time until there is room for its corners. Old bridges don't change. No text, no rule changes.

## Tests and done

- `agent_cargo.py test --full`. Tests that count a new bridge's corners will change: list each, old and new. Any other changed result: stop and report.
- **Pictures of ten new bridges, before and after** (straight and curved, rail and high speed, a river, a coast, two flyovers), to the track lead before it lands.
- `edit-work.mjs` on both saves: no step over 5% more, and `flyover` and drawing over water should be less.
- Typecheck, and one game run: draw over water, move a corner on ramped track, the ramp stays.

Changelog: none, unless the pictures show a difference a player would notice.

## Production files

- `trainworld/sim/src/track/bridge.rs#lay#build#slice#one_ramp#settle#ramp_in_place`
- `trainworld/sim/src/track/wasm/bridges.rs`, `trainworld/sim/src/track/wasm/rebuild.rs#ramp_in_at`, `trainworld/sim/src/track/wasm/flyover.rs#ramp_levels#build_flyover`
- `trainworld/sim/src/track/wasm/edits.rs#edge_pis#set_edge_pis#preview_edge`, `trainworld/sim/src/track/wasm/move_plan.rs#set_edge_pis_plan#preview_edge_plan#add_point_move_plan`
- `trainworld/app/src/map/edgeEdit.ts`, `trainworld/app/src/workers/clockEdits.ts#pisArr`, `trainworld/app/src/workers/clock.worker.ts`, `trainworld/app/src/workers/protocolEdits.ts#PiInput`
- `trainworld/docs/track-and-service.md`
