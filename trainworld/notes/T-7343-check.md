1.
VERDICT: simplest
The plan's argument against moving the 26 fields into a sub-struct inside `Network` holds up against the code. Moving them would not stop a new `line_*` field from being added directly to `Network` beside the sub-struct (you would still need an exhaustive destructure of `Network`), while touching ~71 files for zero player-visible change, and AoS ("one row per line") would break SoA whole-vec swaps (`line_tph` / `line_tph_rest`, etc.) in weekend settle/placing. Exhaustive destructuring with no `..` and `#[deny(unused_variables)]` on `Network::line_tables`, `Network::swap_line_tables`, `LineTables::line_moved`, `Service`'s 19 fields ([service.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/service.rs#L790-L842)), and `LineRates` in `put_rates`/`put_phases` ([history.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/world/history.rs#L1222-L1263)) directly meets the task's Goal in 5 Rust files + 1 doc file. Deduplicating the 10 schedule rules into a borrowed `LineSchedule` view removes ~75 lines of hand-synced copies in `RunSnap` ([world.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/world.rs#L312-L375)).

2. edit time ok
Layout of `Network` ([net.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/net.rs#L1130-L1490)) and per-edit copies/swaps are unchanged from T-7316; no whole-world scan is added and no cache or gate is skipped. The one hot-path risk (`#[inline]` forwarding through `LineSchedule` for the 10 rules) is explicitly checked by `edit_bench` on NYC against master in the same session, with an explicit fallback to revert only the `LineSchedule` half if slower.

3. derived state: none
`LineTables` replaces `RunSnap`'s 24 flat fields + `SlotTables` ([world.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/world.rs#L237-L268)) and is dropped with the owed run just as `RunSnap` is today.

4. visible: as asked
Pure internal refactor; no UI, figure, wait, save format, or player text changes.

4b. limits: ok
No fixed speed or memory stop rule (benchmarks compare with master in the same session). No penalty, rule, or test limit is removed. 0 track rule rows added or rewritten.

5. gaps: none
- **Readers:** Verified all `RunSnap`, `snap.*`, `fleet_key`, `rest_auto`, `SlotTables`, and `before_edit` sites against `.tw-trees/t7316`: `RunSnap::capture` ([history.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/world/history.rs#L694), [L773](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/world/history.rs#L773), [L1526](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/world/history.rs#L1526)), `snap.rest_solved` ([L894](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/world/history.rs#L894), [L933](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/world/history.rs#L933), [L1018](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/world/history.rs#L1018), [L1102](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/world/history.rs#L1102)), `snap.fleet_key`/`rest_auto` ([L1622](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/world/history.rs#L1622), [L1626](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/world/history.rs#L1626)), `snap.trains_of`/`line_tph` ([L1921-L1922](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/world/history.rs#L1921-L1922)), `SlotTables` ([net.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/net.rs#L1710), [net/service.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/net/service.rs#L7-L35)), and `architecture.md` ([architecture.md](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/docs/architecture.md#L230-L244)). The plan also notes to re-grep once T-7316 lands.
- **Minor implementation note (not a gap):** `Network::slots_pinned` is `#[cfg(test)]` ([net.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7316/trainworld/sim/src/track/net.rs#L1382-L1383)), so the exhaustive destructure in `Network::line_tables` needs `#[cfg(test)] slots_pinned: _,` for non-test (`wasm`/`check`) builds to compile.
- **Done command / pricing / mode switch:** Done commands (`agent_cargo.py check` refusal demo, `test --full`, `wasm`, `gates.mjs --change refactor`, `edit_bench`) are complete; no edit pricing path or off-by-default mode is added.

6.
goal P1 still untrue: T-7343 is a compile-time safety and deduplication refactor on top of T-7316 and does not remove remaining whole-save work after edits; held by T-7316, T-7313, T-7311, T-7236, T-7227..T-7229, T-7231, T-6558 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L128-L213)).
goals: none further away

CHECK: PASS
