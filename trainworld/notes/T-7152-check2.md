1.
VERDICT: simplest
Single owner in [edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L445-L467) (`set_line_with_service`, before `sync_stops` so `share_ends` in [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1081-L1108) mirrors arriving ends to departing ends) avoids duplicating platform-guessing across six+ writers and drops the old plan A's blank-stop rendering workarounds.

2. edit time ok
`set_line_with_service` only walks the edited exact rail line's runs and only computes `facing_stand` for still-blank stops (zero on routed lines, since `settle_auto` runs first). Load adds a per-stop check on exact lines in [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L256-L315).

3. derived state: none
The automatic `(side, place)` is stored once on `RunStop` with `Pin::Auto` at the store and updated by the existing `settle_auto` / `share_ends` path.

4. visible: as asked
Matches Anita's `a-2026-12-19-36` approval ("an exact stop should alwaays have a platform", automatic/dashed until first route) and her 12-19 Warsaw rule (no filled circle without a number, via `platOn` in [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L476-L479)).

4b. limits: ok
No fixed speed/memory stop rules; no penalty, rule, or test limit removed. Rewritten R71 is 21 words (≤ 30).

5. gaps: three fixes needed before build
- **`facing_stand` would leave every non-`by_track` (by-axis) station blank:** the plan gates competing sides on `side_places` being non-empty, but [platgoal.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/platgoal.rs#L42-L56) returns empty `Vec` whenever `!self.by_track(n)`. For `!by_track(s)` two-sided stations (`can_one_stop(s)`, [perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L203-L207)), sides `0` and `1` must compete with `place: None`.
- **`world/load.rs` skips unrouted and broken exact lines before the `set_line` check:** in [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L285-L299), `if !self.net.invariant_line(l) { continue; }` runs before line 292, and [invariants.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L159-L165) makes `invariant_line` false whenever `line_broken[i]` or `line_path(l).is_empty()`. Unrouted/broken exact lines in old saves (the ones that actually hold blank stops) must be sent through `set_line` before that `continue` (for any `line_ok && !is_bus && !is_ferry && line_exact[i]` with a blank stop).
- **Wrong path & minor notes:** `platgoal.rs` is at [platgoal.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/platgoal.rs), not `net/platgoal.rs`. Also, before T-7162 lands, `add_exact_stop_after` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L494), [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1129-L1135)) only commits unrouted on a 1-stop line (`one_station`), so the `plats_tests.rs` test on `double_line()` needs a 0→1 stop "+ after" (or `set_line_exact(true)` for a 2-stop unrouted line). (Minor prose note: undo uses `put_line_with_service` in [ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L742-L746), which is safe because saved `old` states already passed `set_line_with_service` or load.)
- Readers, done command (`held-saves.mjs` included), no default-off setting, no edit pricing step: otherwise complete.

6. goals: none further away
T-7152 carries no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L974-L977). No new refusals (T4/T9), no new rules or exceptions in `track-rules.md` (T8), and player-picked platforms stay untouched (T6).

CHECK: PASS WITH FIXES
