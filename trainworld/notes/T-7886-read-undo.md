No undo/redo miss found.

The plan only moves `!line_runs_once(d)` from `each_detour` ([detour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/detour.rs#L188)) to `line_detours` ([detour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/detour.rs#L130-L154)).

- `line_detours` is the only player-facing caller of `each_detour` (via `clockQueries.ts:47`) and keeps the guard, so its output after edits, undo, redo, or Construct is unchanged.
- `has_detour` ([detour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/detour.rs#L209-L214)) is read-only and called only by `relay_detours` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L237-L249)).
- `relay_detours` is called only inside `TrackApi::load` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L374)), after `TrackWorld::opened` resets `undo` and `redo` to empty ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L279), [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L69-L76)).
- Inside `relay_detours`, `mend_one`, `mend_on_track`, `try_turns`, `sketch`/`unsketch`, `unlay_to`, and `settle_net_of` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L270-L376), [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L353-L364), [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L846-L863), [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L560-L670), [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L379-L396)) never touch `undo`/`redo`, and `saves.rs:386-399` converts `auto_turnbacks` into `placed_turnbacks` and clears `crossover_offer` before load finishes.

MISSED: none
