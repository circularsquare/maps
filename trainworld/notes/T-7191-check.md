VERDICT: simplest
Folding the edge upkeep split into one `edge_shares` helper in [money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L354-L369) and [kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L1185-L1194), reusing `Network::bus_busways` ([paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L152-L158)) via `LineK.edges` and `Kept::bus_at` (mirroring `stop_at`), and removing the bus filter in [stretchMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/stretchMoney.ts#L220-L236) is the simplest model; putting buses into `lines_on_edge` would leak into 18+ rail-only capacity, passing, spacing, and reroute readers.

2. edit time ok
Ordinary rail edits do no extra work: `busway_key()` ([store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L246-L260)) is computed lazily at most once per refresh and only when a noted bus line has `K_BUSWAY` marks. Busway edits already mark all bus lines ([edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L387-L388), [bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L459-L463)), and `line_units` reuses one cached `Network::busways()` grid. `stretchMoneyOf` runs only while Profit view is on.

3. derived state: `LineK.edges` (for bus lines) and `Kept::bus_at` in [kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L106-L118), derived from `Network::bus_busways` and kept in sync by `lines_all`/`lines_noted` + `units_key` (`busway_key`); verified against a whole rebuild by `TrackApi::kept_check` ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L230-L290)).

4. visible: as asked
Matches Anita's 12-19 yes (`a-2026-12-19-61`, [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L835-L837)); the two implicit Profit-view choices (spreading busway upkeep over the bus line's stretches by km, and drawing bus-paid busways as plain track with no hover money rows) are flagged up front in the plan, and the **+** hover reuses `buildTab.busTip`.

4b. limits: ok
Stop rule has no fixed speed or memory number; no penalties, rules, or test limits are removed; 0 track rule rows added or rewritten.

5. gaps: two small fixes before building
- **`Kept::lines_noted` on bus-line deletion:** deleting a bus line clears `line_bus[i] = None` ([edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L592)), so `n.is_bus(l)` ([store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L676-L678)) is already `false` when `lines_noted` ([kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L1019-L1088)) runs. `lines_noted` must remove `l` from `self.bus_at` for dropped edges from `was.edges` regardless of current `n.is_bus(l)` (inserting only when `now` is a bus), and the Rust test should include deleting a bus line on a busway and asserting `kept_check` is empty.
- **`buildTab.busTip` parameter:** [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L323) defines `"Draw a bus line ({key})"`, so [TrackInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrackInspector.tsx#L97) must pass `{ key: BUS_KEY.toUpperCase() }` (as [BuildTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/BuildTab.tsx#L73) does).
- Readers verified: `busway_key` also has an untouched reader at [store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L865) (`brt_key`); all other readers, done command, fixtures (`t6427` and `t2992`), and edit pricing match.

6. goals: none further away
T-7191 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L835), introduces no new refusals/rollbacks or track/line-drawing changes, and keeps edit time proportional to what an edit touches (P1).

CHECK: PASS WITH FIXES
