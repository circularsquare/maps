1.
VERDICT: simplest
Replaces two platform loops in `station_platforms` with one, drops `line_plats` from `station_platforms` and its four callers, removes `own_arrow` and both Exact gates from `TurnEnd::under`, and puts circle-side selection in one method (`TurnEnd::circle`, `.tw-trees/t8498/trainworld/sim/src/track/wasm/platforms.rs:133-212`, `:408-415`, `:1820-1918`). No old-save fallback or second model.
rule: A last stop shows the circles of its lit platform's track direction (or a plain dot if there is only one), and pressing another one moves the stop there while trains keep turning; exceptions:
- Terminal: shows turn back signs on the arriving side for every platform regardless of track direction, and clicks add or remove platforms from the list (keep: R93).
- Exact stops: shows every platform on both sides, and pressing another platform at a picked end adds a stop rather than moving (keep: R67).
- Two-way platform beside a turned-round last stop (Exact off): omitted from the turned side's circles (keep: its circle sits on the arriving side, and pressing it on the other side would route trains past the station via `click_visit`, which can stop the line).

2. edit time ok
No route search is added. `station_platforms` drops one `TurnEnd::under` per platform and adds at most one `TurnEnd::at` per side of a normal line's last stop; `plan_click` and `reach_row` call `TurnEnd::at` at most once more; `end_as_clicked` (`.tw-trees/t8498/trainworld/sim/src/track/wasm/stop_places.rs:709-714`) only checks `net.line_runs(id)` ends.

3. derived state: none
Nothing derived is stored. `TurnEnd::circle` delegates to `circle_side` (or `self.side` at a Terminal), which `under`, `line_turn_signs`, and `station_platforms` all call. `station_platforms` stops reading the `line_plats` cache and reads `plat_pin` directly.

4. visible: as asked
Matches T-8548's goal ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L373-L375)): only the broken case (Exact off, no Terminal, 2+ one-way platforms in the lit direction, turned-round end) changes from a dot to its circles.
controls: none new

5. limits: ok
No fixed speed or memory numbers; no penalty, rule, or test limit removed; no refusal loosened or skipped; no track rule rows added or rewritten (R48, R67, R93 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L110-L135) are unchanged).

6. gaps: none
- **Readers:** `TurnEnd`, `circle_side`, and `station_platforms` are private to [platforms.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8498/trainworld/sim/src/track/wasm/platforms.rs#L86-L212) (4 callers of `station_platforms` at `:388`, `:430`, `:450`, `:1203`); `end_as_clicked` is private to [stop_places.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8498/trainworld/sim/src/track/wasm/stop_places.rs#L709-L714) (1 caller at `:811`); `shown_side` is unchanged; `line_plats` readers outside `platforms.rs` are untouched.
- **Commands & budget:** `agent_cargo.py test --full`, `agent_cargo.py wasm`, `checks/play.mjs`, and `tools/changelog.py add` are all allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L42-L90) and fit the "App logic" / "Trip figures, sim" budget rows in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119-L121).
- **Tests & scenes:** No new `#[test]` (R67 already has 5 tests); new helper is called from `t4773_a_click_on_another_platform_moves_the_line_s_end_to_it` ([plats_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8498/trainworld/sim/src/track/wasm/plats_tests.rs#L1000-L1004)), uses `scenes::straight(4, ..)` ([test-scenes.md](file:///C:/Users/anita/projects/maps/trainworld/docs/test-scenes.md#L39)), and includes the 2-run stop rule ([T-8548-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8548-plan.md#L84)). All cited existing test names exist.
- **Worker watch-out (not a plan gap):** for item 5's "no platform yet lights none on a normal line", `matches_plat` ([runs.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8498/trainworld/sim/src/track/runs.rs#L637-L638)) matches *all* platforms when `s.place.is_none()` and `first_place` is `None` (`first_place.map_or(true, ...)`), so gate on `s.place.is_some()` rather than passing `first_place = None`.

### Hardest questions
- **Can any player press the other circle today with Exact off?** No — the plan is right. In [stopMarkers.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8498/trainworld/app/src/map/stopMarkers.ts#L505-L515), `buttonsFor` with `exact === false` and no turn signs (`turns === false`) collects `sides` from lit rows (`platOn`) and returns `at` only when `at.length > sides.size`. In [platforms.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8498/trainworld/sim/src/track/wasm/platforms.rs#L1898-L1905), a normal line's last stop skips any side not in `line_plats` (`stop.side`), and for a turned-round end (`stop.side != shown_side`), the arriving side's rows are all unlit (`on` uses `shown_side`) while the lit side is skipped — so `sides` is empty and `buttonsFor` returns `null` (a dot). At 2-track stations `places.len() == 1 < 2`, so `at.length <= sides.size` always (a dot).
- **Does the one rule take away any press that works today (Terminals and loops included)?** No player press is lost:
  - **Terminals (`EndClick::Adds`, Exact on or off):** `TurnEnd::circle` returns `self.side` (arriving side), identical to T-8498 in `under`, `line_turn_signs`, and `station_platforms`.
  - **Circle loops (`exact_closed && !balloon`):** `TurnEnd::at` returns `None` ([platforms.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8498/trainworld/sim/src/track/wasm/platforms.rs#L160)); in `station_platforms`, keeping any side with a lit platform matches `line_plats` for both two-way and one-way circle loops.
  - **Balloon loops (`balloon`):** stem end behaves like an open line's end; loop stops are not `run.last()`.
  - **Exact on:** `EndClick::Moves` (auto end) uses the same `circle_side` as T-8498; `EndClick::AddsStop` (picked end) returning `Some(end)` from `under` on `1 - from` is a no-op at every caller (`clicked` returns `None`, `lights` has `stop.lit == 0`, `takes_one_off` is `false`, `reach_row` falls through to `move_target`).
  - **Normal (Exact off) ordinary ends:** both one-way and two-way platforms on the arriving side have `circle_side == from`, so all working presses stay. Only two synthetic sim-test calls (`t6543_only_turning_ends_with_extra_room` and `a_moved_end_is_passed_each_way`, both at 2-track stations where the map draws a dot) press an undrawn `(arriving_side, opposite_track_place)` pair and are updated to the listed row.

## Goals
No goal tag in T-8548's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L373)).
goals: none further away

CHECK: PASS
