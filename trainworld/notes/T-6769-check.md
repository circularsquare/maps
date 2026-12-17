VERDICT: simplest
Removing the second owner of platform room (`beside` 10 m offset and `carry_platform_strip` for `Laying::Segment`) and letting the station's spread solver store the extra push once on the station's `spread` is the simplest model that keeps placed rails put (R3) while matching both build orders.

2. edit time ok
Only edits that add tracks on a piece with a faced station run one local `compute_station_spread` per such station under `Room::Squeeze` (skipping `spread_clear` and `spread_all`, [spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1175-L1190)); no whole-world scan or skipped cache.

3. derived state: none
The extra push is stored once in the station's `spread` via `Op::Spread` and reversed directly by undo/redo.

4. visible: as asked
Matches [T-6769.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6769.md#L6-L14): an added track beside a side platform bends clear only alongside the platform and rejoins normal spacing past it, nothing is refused for it, and side platforms facing another track draw full width. `oneBox` is intentionally left unchanged and flagged under "Not asked for".

4b. limits: ok
The stop rule is a 5 cm geometric match between the two build orders (no fixed speed or memory number). The only deleted test (`t6554_panel_short_piece_keeps_ten_m_spacing`, [spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L6602-L6619)) pinned the deleted `carry_platform_strip` rule, and its case moves to the new joint test.

5. gaps: three readers break when `stored ++ new` puts a second `Push` on the same `(piece, key)` (contradicting the plan's claim at [T-6769-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6769-plan.md#L75-L76)), plus cluster-owner lookup in `apply_spread_updates`:
- **Pricing (`pushes_price`, [spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1898-L1924)):** loops `for p in pushes` and adds `fraction` to `total` for every `Push` without merging per `(p.piece, p.key)`. When the neighbour already had a spread push (e.g. 4- or 6-track side-platform stations), `pushes_for_tracks` copies it onto the new track and `stored ++ new` adds a second push on that same `(piece, key)`, double-counting that track's shifted length in both preview (`trial`) and charge (`run`). Fix `pushes_price` to take the union/max span per `(piece, key)`.
- **Later station edits (`spread_delta`, [lanes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/lanes.rs#L199-L204)):** uses `before.pushes.iter().find(...)` instead of summing overlapping pushes on `(piece, key)`. On a later station lengthen (including `t6554_platform_edit_after_add_or_middle_delete` at [spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L6413-L6434)) or `refresh_stored_spread_s`, `spread_delta` sees only the first push, fails the deficit check, and falls back to re-solving the whole station (moving placed rails). Fix `spread_delta` to sum matching pushes on `(piece, key)`.
- **Shift lookup (`station_track_shift`, [spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1026-L1030)):** uses `pushes.iter().find(|p| p.piece == piece && p.key == key)` instead of summing `p.d`, missing the second push when [parting.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/parting.rs#L105) queries it. Fix it to sum matching pushes.
- **Stored owner in `apply_spread_updates` ([T-6769-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6769-plan.md#L53)):** if `sn` already belongs to a stored spread cluster whose owner (`stored_spread_group(sn).0`) differs from `cluster[0]`, writing `Op::Spread { node: leader, pushes: stored ++ new }` to `leader` without clearing/reading the existing owner would split or duplicate the cluster's spread. Read/update via `stored_spread_group(sn).0` (or `cluster_spread_ops`).
- Readers of `beside`, `needs_platform_strip`, `carry_platform_strip`, `Laying::*`, `edge_ops_strip`, `widen`, `spanForRun`, `platformSpans`, `anchorSpans`, `stationSpans`, and `PlatformSpan.open` match master; done command, fixture, and no-off-by-default-mode check are ok.

6. Goals ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)): T-6769's head line ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L817)) carries no goal tag.
goals: none further away (once `spread_delta` is fixed in item 5 so later station edits keep placed rails put under T1).

CHECK: PASS WITH FIXES
