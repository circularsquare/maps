VERDICT: simplest
Removing `|| d.balloon()` from `line_runs_once` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L45-L47)) and `runs_once` ([paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L269-L273)) reuses stored `one_way`, `runs[1]`/`line_back`, and `route_cycle_in`'s existing `LapMode::Balloon` + `mirror_of` path ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1116-L1140)). A transient load flag like `balloons_old` ([derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L321-L331)) handles 0.5 saves and pasted clips ([copy.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/copy.rs#L154-L162)) in one place.

2. edit time ok
Two-way end loops search lap 1 on edits touching them, same as circles and v0.4. No whole-world scan inside a loop, no skipped cache, and the 0.5-save pass runs once at load/paste.

3. derived state: none
`one_way` and `runs[1]`/`line_back` are already stored; the load-level flag is consumed once in `derive` (`std::mem::take`), not kept in sync after edits.

4. visible: as asked
Matches Anita's 12-14 words (end loops both ways, barbell test, 0.4 saves restored, 0.5 saves stay One way). New end loops starting One way and London/Fukuoka/Osaka city starts returning to two-way are already noted in the plan.

4b. limits: ok
No fixed speed/memory stop rule. Dropping E9's balloon-only-one-way rule and replacing `t5667_both_ways_balloon_stores_no_lap1_and_runs_once` ([balloon_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/balloon_tests.rs#L506-L526)) is the stated goal.

5. gaps: 5 concrete items to fix in the plan before launch:
- **Two-way balloon stop edits in `wasm/platforms.rs`:** `plan_click`'s balloon stem extension ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1180-L1185)) only extends `kb[0]` and leaves `kb[1]` stale when `!d.runs[1].is_empty()`. Also `move_target` branch (b) ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L206-L209)) and `end_twin`/`pin_with_twin` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L407-L445)) only twin within one lap `runs[r]`, leaving the other lap's end unmoved on a both-ways exact balloon.
- **Two existing tests will break (unlisted):** [save/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/tests.rs#L2323-L2339) (`t5667_balloon_load_clears_lap1_and_runs1`) and [world/impact_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact_tests.rs#L934-L943) (second half of `t5668_ring_with_partner_return_loaded_with_none`) both save a both-ways balloon at `LEVEL` and assert load drops lap 1 / sets `one_way`. Update both for the new level rule.
- **Missed i18n files for deleted key:** `lineInspector.oneWayTrack` also lives in [context.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/context.json#L1399) and all 16 `app/src/i18n/sources/*.json` files (not just `messages/*.json`).
- **Missed Production files for the new load flag & level:** adding a `balloons_old`-style flag on `Network` touches [net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1456) and [net/store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L213); `LEGACY_04_LEVEL` only exists in TS ([cloud.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/cloud.ts#L38)) and must be added to `save.rs`.
- **Minor check in `terminalBays.ts`:** besides `nextOf` ([terminalBays.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/terminalBays.ts#L388)), verify `prevEnd = pair[1 - run]` ([terminalBays.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/terminalBays.ts#L407)) for loops.
- Verified ok: all `line_one_way_by_track` / `oneWayByTrack` readers match the Deletes list; `RoundTrip` ([LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L220-L228)) and [schedule.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L629) already halve `rt` and subtract 1 balloon turnaround per lap; `set_line_one_way` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L946)) already prices via `commit_line`; done command and fixtures are sound.

CHECK: PASS WITH FIXES
