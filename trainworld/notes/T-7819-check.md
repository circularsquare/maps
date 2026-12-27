1. VERDICT: simplest
   - [shift.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations/shift.rs#L161-L323) `platform_shift` is already the single owner of platform resize shift, called by `reached_crossovers` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1460)) and `resize_op` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1610)). Trying `xos_go = false` first inside `platform_shift` (re-gathering with `walk_over = false` only when a blueprint station's walk passed a built crossover) and sharing the passing-loop test (`on_loop && !at_end`) with `resize_op` adds no second model, no new file, and no repair step.
   - rule: With automatic crossovers on, making a platform longer takes a free side before it moves a crossover; exceptions: passing loops grow both ways as today — **keep** (without it, `platform_shift` slides away from a planned crossover on a loop while `extend_loop_op` grows both ways into it, causing a new refusal).

2. edit time ok
   - `platform_shift` runs only on `set_station_props` and `platform_cost`, with no whole-world scan. The extra `walk_over = false` gather runs at most once per call and only when a blueprint station's initial walk passed a built crossover (`passed_xos` non-empty in [net/stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1320)). When the free side fits, `clear_crossovers` and `relay_broken` are skipped, so edit work is the same or less.

3. derived state: none
   - The shift is computed on demand in `platform_shift`; nothing is stored or cached on `Network` or `TrackWorld`.

4. visible: as asked
   - No UI changes, no new strings, no new hover. E32's rewording was approved by Anita on 12-25 (`a-2026-12-25-6`, [asks-log.jsonl](file:///C:/Users/anita/projects/maps/trainworld/notes/asks-log.jsonl#L3156-L3157)).

5. limits: ok
   - No fixed speed or memory stop rules; no penalty, rule, or test limit removed or loosened.
   - E32's new wording is 23 words (limit 30) and matches `a-2026-12-25-6` ([asks-log.jsonl](file:///C:/Users/anita/projects/maps/trainworld/notes/asks-log.jsonl#L3156)) verbatim.

6. gaps: none
   - **Readers & pricing (R36):** `platform_shift` keeps its signature (callers: [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1460), [L1610](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1610), [reach_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/reach_tests.rs#L1466), [L1679](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/reach_tests.rs#L1679)). Every platform-lengthening path goes through `lengthen_op` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1550)): one station's `+` button has no hover ([StationInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/StationInspector.tsx#L500-L504)); Expand all and picking/typing longer trains both use `LongerPlatforms` ([LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L431-L452), [L484-L540](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L484-L540)), quoting via `platform_cost` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1881-L1900)) and applying via `set_station_props` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1234-L1256)). `construct_batch` calls `clear_crossovers` with `platform == old` ([links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L342-L345)), where `platform_shift` returns `None` immediately.
   - **No new refusals:** `way_out` walks `Through::PastCrossover` ([way.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/way.rs#L410)), so keeping a crossover does not block an island's spread curve, while checking unclamped wanted room (`(new_half - want_avail[0]).max(hard_lo) <= (want_avail[1] - new_half).min(hard_hi)`) before taking `xos_go = false` prevents an island from sliding into a branch's spread clearance. Passing loops skip step 2 via the shared `on_loop && !at_end` helper.
   - **Test setups & test count:** No new `#[test]` is added (cases extend `t7818_a_longer_platform_takes_the_side_with_room` on E31; E32's 5 tests stay). Spot-checked the paper math (`middle + L/2 + 1` to `middle + L - a`) on `t7329_scene_at`, `t7319_lengthen_over_waited_crossover`, `t7339_lengthened_terminal_builds_its_leg_again_beside_a_drawn_one`, `over_a_crossover`, and `t7760_longer_platform_moves_a_crossover_across_singles` — all check out. (Minor note: in `t7329_blueprint_lengthen_leaves_built_crossover_until_construct` `with_waited`, if the waiting crossover's east end sits west of 279 m, that branch will also need the west side blocked; easy to see on the first run.)
   - **Commands & budget:** `agent_cargo.py test --full`, `agent_cargo.py wasm`, app typecheck, `edit-work.mjs`, `play.mjs`, and `gates.mjs --change feature` all exist and are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L280-L310) (matching the sim / edit-work budget in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119-L120)).

## Goals

- T-7819 has no `{goal:...}` head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L657-L659)).
- goals: none further away (no new refusal for Track 4/9; 0 rules added or removed for Track 8, E32 reworded with `a-2026-12-25-6`).

CHECK: PASS
