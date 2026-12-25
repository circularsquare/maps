VERDICT: simplest

1. Simplest model:
   No simpler model exists: hover (`preview_station_pick`) and click (`station_on_edge`) currently resolve tracks once in [across.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/across.rs#L309-L347), then recompute the station's place separately in [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L543-L565) (`planned_mid`) and [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L743-L817) (`station_ops_with`), and build rows twice (`station_pick_with` vs `station_pick_wedge`). Unifying `EdgePlan`, merging the two row builders, and storing the resolved `Place` in the plan once removes ~150 lines without leaving a parallel path; the unrelated island-pair dedup is already tracked as [T-7808](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L627-L630), and the legacy test-only no-pointer path (`add_station`) is named as a separate future task.
   rule: Hovering with the station tool previews the exact tracks, platform positions, and joined station that clicking at that spot will build; exceptions: none (R36's E25 covers line stops, not station placement).

2. edit time ok
   No whole-world scans, skipped caches, or whole-save work; `fast_check` and `fast_spread` stay intact in [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L160-L163). `facing_island_partner` drops from up to three calls per hover to one, and a Y-wedge hover adds only the same local `pick_shifts` call every other hover already does.

3. derived state: none
   The resolved station plan lives only for the duration of one hover or click call and is not cached or stored on `Network` or `TrackApi`.

4. visible: as asked
   No new UI, strings, or unasked features. The only player-visible effects are fixing the three hover-vs-click/box mismatches (loose-end crossover on an unpicked track, Y-island level beside a station, and left-side Y two-track row order), which directly fulfil R36 and T-7802's goal.

5. limits: ok
   No fixed speed/memory stop rules, no removed penalties or test limits, and no loosened refusals. Zero track-rule rows added, removed, or reworded (only R36's Code column in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L160) gains `wasm/across.rs` `resolve_edge_pick`).

6. gaps: none
   - Readers and callers verified against master: every line number in Section 3 matches (`resolve_edge_pick`, `planned_mid`, `anchor_joined`, `beside_level`, `bare_end_at`, `end_slide`, `facing_island_partner`, `pick_plan`, `place_planned`, `station_ops`/`station_ops_with`, `preview_way_for`, `station_pick_with`, `station_pick_wedge`, `part_to_planned`/`parts_to_planned`/`slots_of`, `station_pick`, `preview_station_pick`). `station_pick` has no callers in `app/`, `checks/`, or `tools/` (only 11 test calls and comments/docs in [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L900) and [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L171)). Minor implementation note: when moving `station_on_edge`'s `move_plan.touches_edge` loop ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L535)) into `place_planned`, keep `touches_edge(edge)` in `preview_station_pick` (mirroring `station_at` at [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L504)) so a pending move on a short stub piece that hops via `carry_platforms` is still refused on hover.
   - Commands verified against [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L274-L310): `agent_cargo.py test`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `node trainworld/checks/play.mjs`, and `node trainworld/checks/gates.mjs --change refactor` are all allowed and fit the testing budget in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L114-L120).
   - Tests: 0 new track tests added (R36 already lists 5); 4 existing tests are extended, and the 2-run stop instruction is present in [T-7802-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7802-plan.md#L142). No standing game checks are run.

## Goals

[T-7802](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L615-L618) has no `{goal:...}` head tag.

goals: none further away
Checked against all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md): no new refusal or rollback (Track 4, Track 9 unchanged), no track-rule count increase (Track 8 unchanged), and no save/line/performance regressions.

CHECK: PASS
