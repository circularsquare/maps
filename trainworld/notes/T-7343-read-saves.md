Checked [T-7343-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7343-plan.md) against `master` and `.tw-trees/t7316`. No old-save, load-repair, round-trip, or blueprint miss found.

- The refactor changes no save block, migration, field layout, or stored value on `Network` or `Service`; the 26 kept fields stay where they are and are only copied/swapped/compared via `LineTables` inside `RunSnap`.
- `RunSnap` is never persisted and is cleared/absent on load: `TrackWorld::opened` sets `owed: None` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L24)) and `rebuild_service` resets `self.owed = None` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L234)).
- The only `load.rs` path touching `LineRates` is `reslot` calling `put_rates`/`put_phases` when `self.restore_to` is `Some` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L600-L606)), where the plan only adds exhaustive destructuring with no behavior change.
- The rules moved to `LineSchedule` match both `Network` ([net/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/service.rs#L83-L510)) and `RunSnap` ([world.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/world.rs#L312-L375), [world.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/world.rs#L625-L633)), and `Network`'s methods remain as forwards, so save/load callers see identical results.
- `line_daily` comparison (already noted by the plan) uses `DailySchedule`'s derived `PartialEq, Eq` ([daily.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/daily.rs#L19-L23)), and `read_lex1` normalizes loaded schedules ([mid.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/mid.rs#L1294)).

Note: I read `.tw-trees/t7316` files directly rather than running `git -C .tw-trees/t7316 diff master`.

MISSED: none
