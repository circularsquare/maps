VERDICT: simplest
Stop hover already computes and returns `drawn_edges` via `click_path` ([lineToolAhead.ts:19-39](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineToolAhead.ts#L19-L39), [lines.rs:371-410](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L371-L410)); drawing `read.edges` adds no worker work. Waypoints have no dry run today ([vias.rs:15-17](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L15-L17)), so adding `via_path` sharing `dry_path` with `click_path` and sharing `pieceStrokes` with `drawXoPreview` ([xoDrop.ts:77-90](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/xoDrop.ts#L77-L90)) is the smallest model that satisfies R36.

2. edit time ok
Stops add zero worker work (`clickPath` is already sent on hover) and one linear stroke build per landed answer. Waypoints add one dry `add_line_via` per new `(edge, slot)` hovered with Shift, serialized through `pointerRead` ([oneRead.ts:8-63](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/oneRead.ts#L8-L63)) so at most one is in the worker and one waits. No whole-world scan in a loop, no skipped cache, no whole-save work.

3. derived state: none
Nothing is stored in the worker. On the page, `hoverPath`'s last-drawn `(key, network)` is a render-dedup cache gated by `readFor` (`game`, `editsSentCount()`, `line`, target) and repainted on `onState`'s `put` ([main.ts:443](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L443)).

4. visible: as asked
Matches Anita's 12-17 words in [TASKS.md:360-362](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L360-L362): a ghost band over the line's would-be path when hovering a stop marker or holding Shift over a track, with no new text or controls.

4b. limits: ok
No fixed speed/memory stop rule and no penalty, rule, or test limit removed (0 track rules added or removed).

5. gaps: 4 fixes needed (readers table verified complete against master):
- **Done command / fixture** ([T-6910-plan.md:167](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6910-plan.md#L167)): names `T-007-real-nyc.save`, which is unavailable while US packs are offline; switch the `play.mjs` run to a fresh Berlin game.
- **`mouseleave` early-return guard** ([tools.ts:203-212](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L203-L212)): when hovering a stop or waypoint in the line tool, `this.hover`, `this.hoverBeside`, `this.delHover`, and `hasXoHover()` are all falsy and `tool.peek() === "line"`, so line 204 returns early before reaching line 210 (`clearXoHover`). Update the guard (e.g. check `hasHoverPath()`) or call `hoverPath(null)` before the early return.
- **Waypoint click clear** ([lineTool.ts:74, :101](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L74)): Shift+clicking track calls `tk.addVia(via)` directly without entering `StopMarkers.activate`, so `addVia` (or `lineClick`) also needs `hoverPath(null)` to clear the band at the click as described in [T-6910-plan.md:109](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6910-plan.md#L109).
- **Shift key press/release without pointer move** ([tools.ts:178-183](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L178-L183)): `tools.ts` has no `keydown`/`keyup`/`blur` listener for Shift in the line tool (only Ctrl in the delete tool), so pressing Shift over a station or releasing Shift over a track will leave the band unchanged until the pointer moves; either add a Shift listener for `tool.peek() === "line"` or note that Shift updates on pointer move.
- Readers table: every listed reader for `click_path`, `drawn_edges`, `read`/`readFor`/`hoverStop`/`hoverTier`, `pointerRead`, `setPreview`/`clearPreview`, `STOP_READS`, and `viaTrack` matches master. No setting starts off, no edit pricing path changes, and no existing callers or tests break.

6. goals: none further away
T-6910 carries no `{goal:...}` head tag in [TASKS.md:360](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L360). No refusal, rollback, track/station rule change, or performance regression is introduced, so no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) moves further away.

CHECK: PASS WITH FIXES
