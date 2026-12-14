VERDICT: simplest
Reuses [platform_walk_from](file:///C:/Users/anita/projects/maps/.tw-trees/t6362/trainworld/sim/src/track/net/stations.rs#L1222-L1228), [anchors_covering](file:///C:/Users/anita/projects/maps/.tw-trees/t6362/trainworld/sim/src/track/net/stations.rs#L1351-L1367), and the existing `ports == 1` stand-back branch in [build_run](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L248-L256), with no new stored state and no app changes (`endClear` in [terminalBays.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/terminalBays.ts#L208) is already 0 at a through end, so [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1505-L1507) draws trains directly at `stop_s`).

2. edit time ok
`anchors_covering(&der.moved)` is a bounded 400 m walk (`NEAR_REACH_M` in [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1706)) already run per edit in [validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L156) and [impact.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L133); `built_past` adds at most two platform walks per rebuilt running line.

3. derived state: none
`end_short` is computed on demand in `build_line` into `Served` and written into `Run::stop_s` when the line's service is built; nothing is stored on `Network` or in saves.

4. visible: as asked
Matches Anita's 12-14 ask and [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L822-L825): trains stop with their front at the end of built track, no running line stops, and no prices, refusals, or player strings change.

4b. limits: ok
Stop rule is any failing existing test (no fixed speed or memory number); no penalty, rule, or test limit is removed.

5. gaps: two small edge cases to tighten during build
- **Readers, fixture, pricing, done command**: all readers of `stop_s`, `cars_fit`, `line_constructed`, `built_ports`, `lines_touched`, `anchors_covering`, and `platform_walk_from` match the codebase; `R89` is the next free row in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L194); the fixture matches T-6362's [blueprint_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t6362/trainworld/sim/src/track/wasm/tests/blueprint_tests.rs#L6-L15); no edit pricing/charging step is added; the done command matches `CLAUDE.md`.
- **Fix 1 — `end_short` needs the node-equality guard with `turns_back`**: both [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L497) and [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1795) treat a terminus as carrying on only when `path_nodes(last).1 == path_nodes(other_first).0 && !turns_back(last, other_first)`. Checking `turns_back` alone would falsely return `0` when run 0 ends at one anchor of a station complex and run 1 starts at another.
- **Fix 2 — `lines_touched_with` and station complexes**: in [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1478-L1504), `net.line_stops(l)` holds the complex lead (`rs.serves`), while `anchors_covering(&der.moved)` returns the platform anchor node (`rs.node`, see [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L432)). Match `anchors_covering` against the line's run end nodes (e.g. `svc.lines[l].runs[r].nodes.first()/last()` or `line_runs(l)`'s first/last `rs.node`, or `lines_on_edge` of each covered anchor's home piece) so a line ending at a non-lead anchor of a complex is rebuilt too.

CHECK: PASS WITH FIXES
