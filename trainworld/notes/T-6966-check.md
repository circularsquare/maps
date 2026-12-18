VERDICT: simplest
One Rust owner (`dry_click` + `put_tail` calling `line_polylines_by` with fresh `service::build_line`) feeds `click_path`, `via_path`, and `platform_reach_at(..., path)`; one TS decoder (`pathTail` + `drawnRows`) and one painter (`hoverPath` via `strokesFromDrawn`) draw it, matching [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L431-L458) and [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1092) without a second track-selection derivation.

2. edit time ok
Per successful hover read, one `build_line` ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L454)) and `line_polylines_by` for that single line run inside the dry run already paid for; no whole-world scan or loop over lines. Off platform circles already ran a dry `platform_stop` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1111-L1118)), and on circles add one dry removal on existing track; other buttons at the station keep `path = false`.

3. derived state: none
The hover answer stays in `read` ([lineToolAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineToolAhead.ts#L13-L27)), invalidated on `(gameStamp, editsSentCount, line, target)`.

4. visible: as asked
Track-by-track ghost (including turn legs, terminal alt platforms, and crossovers the click lays), platform-circle ghost in exact mode (on and off), and Shift-over-circle waypoint ghost match T-6966 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L360-L362), with no new controls or text.

4b. limits: ok
The stop rule compares `clickPath` read time against the click's own answer time on the same station in the same run; no fixed ms/MB threshold, penalty, rule, or test limit is removed.

5. gaps: three implementation details in the plan need fixing before launch:
- **`pointerRead` single-slot overwrite in `StopMarkers.hover`:** `OneRead.ask` ([oneRead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/oneRead.ts#L13-L16)) holds only one waiting `next` request. If `hover` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L1274)) calls `hoverPlatform` and then synchronously calls `askPlatReach(id, true)` while `pointerRead` is busy (e.g. sweeping from another station or circle), `askPlatReach` overwrites `pointerRead.next` and silently drops the hovered circle's ghost read. Fix: trigger `askPlatReach(id, true)` from `hoverPlatform`'s `landed` callback, calling it directly in `hover` only when `hoverPlatform` was skipped or already cached in `readFor`.
- **`d.length === 6` check in shared `platReach` handler:** `askPlatReach` currently guards `if (d.length === 6)` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L561)). When moved into a shared method used by `hoverPlatform`'s `landed`, a `path: true` answer has `d.length > 6`, so the check must become `d.length >= 6` (otherwise `platReach` and the hover tag never update).
- **Null `viaTrack` and `on || place == ANY_PLACE` reach parity:** in `StopMarkers.hover` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L1250-L1254)), `this.viaTrack(px, py)` can be `null` (as `lineClick` checks at [lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L74-L76)), so only call `hoverVia` when non-null; in `reach_row` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L944-L950)), when `path` is true and `on || place == ANY_PLACE`, still keep `reach = PlatReach::Ok` while running `dry_click` for the tail so the six reach numbers stay identical to `path = false`.
- Verified by `git grep`: all 14 rows of the plan's Readers table match master; `scenes::four_track()` ([scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L265)) and `artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save` exist; done commands match `CLAUDE.md`; no new off-by-default setting and no post-edit pricing step.

6. goals: none further away
T-6966 has no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L360). Hovering is read-only and adds no refusal, rollback, or edit-time regression against any goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L44).

CHECK: PASS WITH FIXES
