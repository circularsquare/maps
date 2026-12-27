VERDICT: simplest

1. **Simpler model & rule:** Reusing the existing `TrackWorld::stop_memo.pick` via one shared helper in [stop_places.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7778/trainworld/sim/src/track/wasm/stop_places.rs#L257-L292) instead of duplicating `StopPlaces::new` + `quickest` in [platforms.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7778/trainworld/sim/src/track/wasm/platforms.rs#L1792-L1806) is the simplest model: one owner, no new cache, no new invalidation points.
   rule: Pointing at or clicking a station's platforms reuses the station's quickest place on the line until an edit changes the network; exceptions: none.

2. **edit time ok**
   Strictly removes repeated `StopPlaces::quickest` searches across platform hovers/clicks (e.g. 286 G on big save 28/573, 48 G on Boston 52/9506, 47 G on Boston 60/5515). When a platform is hovered before its station and no place works, the shared helper also runs `nearest_runs` once (`Err(fallback)`), which is straight-line distance over slots, not routing.

3. **derived state: none**
   Reuses existing `stop_memo.pick` ([world.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7778/trainworld/sim/src/track/world.rs#L450-L454)), already cleared on every edit, undo/redo, `set_line_exact`, station merge/move, building/link change, and load ([kept.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7778/trainworld/sim/src/track/wasm/kept.rs#L525-L526), [edits.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7778/trainworld/sim/src/track/wasm/edits.rs#L79-L97), [load.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7778/trainworld/sim/src/track/world/load.rs#L138)). Staleness checks:
   - Another line / auto-crossovers toggle: keyed by `(id, station, turnbacks)`.
   - Another platform direction or occurrence: the kept pick is for `RunStop::auto(station)` (independent of `(side, place)`), and `plan_click` step 3 only runs when `!d.exact && !on_line` ([platforms.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7778/trainworld/sim/src/track/wasm/platforms.rs#L1770-L1773)).
   - Exact stops switch: `set_line_exact` ([lines.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7778/trainworld/sim/src/track/wasm/lines.rs#L137-L173)) commits through `commit_unrouted`/`run` -> `note_model_change`; `end_at_turns` is a no-op when `!d.exact` ([ring.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7778/trainworld/sim/src/track/ring.rs#L389-L391)).
   - Tram/bus stations: bus/ferry return early in both; tram on a train line returns `PlatReach::Tram` before step 3 ([platforms.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7778/trainworld/sim/src/track/wasm/platforms.rs#L1644-L1653)).
   - Hover while a click's edit is still owed: `commit_local` already called `done_with` -> `note_model_change`, clearing any pre-edit memo; subsequent `settle_owed_step` updates service/rates, not track geometry or `line_runs`.
   - `cut_off`: `RunStop::auto(station)` is a superset of `RunStop::pinned(...)` ([cut_off.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7778/trainworld/sim/src/track/net/cut_off.rs#L134-L137)), so the station's `cut_off` in `places.choose` never falsely cuts off a reachable pinned platform.
   - Retried station click: guarded by `pick.retried` (plan section 3.1).

4. **visible: as asked**
   No visible behaviour changes; same answers, faster platform hovers/clicks.

5. **limits: ok**
   No fixed speed/memory stop rule (compares against master with `tree.mjs` and `edit-work.mjs` 5% relative guard); no penalty, rule, or test limit removed; no track-rule rows added or rewritten.

6. **gaps: four small fixes needed before launch**
   - **`StopPick` routed line (`price.on_track` is not always `Choice.2`):** In [platforms.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7778/trainworld/sim/src/track/wasm/platforms.rs#L1070-L1074) and [line 1130](file:///C:/Users/anita/projects/maps/.tw-trees/t7778/trainworld/sim/src/track/wasm/platforms.rs#L1130), `own.on_track` is `routed.is_some() && !cost.past`. When an existing-track route wins with `cost.past == true` and no crossover is laid, `Choice.2` (`ld`) is `Some(routed)` while `price.on_track` is `false`. Keep a `bool` flag (e.g. `has_routed`, reading `route.result` when true) or `routed: Option<LineData>` on `StopPick` instead of keying off `price.on_track`.
   - **Unnamed track test cap:** Section 5 adds tests in [stop_edit_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7778/trainworld/sim/src/track/wasm/stop_edit_tests.rs#L621-L750) ("beside the tests that read `stop_memo`") without naming an existing test to extend (e.g. `t6972_accepted_click_after_hover_replays_its_op` or `t6972_refused_click_after_hover_skips_search`) or a rule row with <5 tests. Extending an existing `stop_memo` test avoids raising the unnamed track test count.
   - **Worker commands for `tree.mjs` & WASM:** Section 5 omits `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` before `tree.mjs` and `edit-work.mjs`. Also [tree.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/shorelead/t7973/tree.mjs#L41) defaults `WHAT` to `'point'` (no station hover first); setting `WHAT=hover,point node ...` is refused for Claude workers because `_CLAUDE_WRAPPERS` in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L862) does not allow `VAR=value` prefixes before `node`, and master's WASM path must be passed as an absolute path (not `..`, refused by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L690)). Either pass `hover` via a CLI flag / small scratch copy or note that default `tree.mjs` still proves platform 2 reuses platform 1's pick.
   - **Diagnosis prints (section 4):** Leaves nothing in the code ("prints only, taken out again", "Don't fix anything from it"); note in section 5 that the final WASM build, `agent_cargo.py test --full`, `tree.mjs`, and `edit-work.mjs` run after the diagnostic prints are removed.

## Goals

- No goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L185).
- goals: none further away

CHECK: PASS WITH FIXES
