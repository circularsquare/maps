VERDICT: simplest
Replaces three copies of the 5.1 m slide arithmetic (`split_room` in [draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L1515-L1550), `back_on_piece` in [draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L1568-L1587), `inward_split_s` in [route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L240-L256)) and two duplicate 5 m checks (`snap_split` in [manual_crossover.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/manual_crossover.rs#L182-L185), `drawn_tail_merge` in [route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L748-L750)) with one `Network::cut_spot` in [paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L561), keeping `cut_at` ([draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L89-L115)) as the single guard. Deletes the old helpers in the same landing, with no fallback model or save migration.

2. edit time ok
`cut_spot` inspects only the clicked piece and its stored `blueprint_nodes()`, doing at most one extra piece fit (plus 1–2 on slide/curve-boundary snap) per stroke end; no whole-world scan, skipped cache, or whole-save work.

3. derived state: none
`cut_spot` reads the piece's existing geometry and stored `blueprint_nodes()` on demand and stores nothing.

4. visible: A drawn crossover clicked under 5 m from a built junction now slides clear instead of being refused.
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L699-L702) asks for branches and merges near a planned junction (and short pieces) to act like built junctions; [T-7411-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7411-plan.md#L7) flags that sliding crossovers near a *built* junction goes beyond her words. That part waits for her yes; the rest of the plan builds.

5. limits: ok
Stop rule ([T-7411-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7411-plan.md#L126)) compares against master in the same run with no fixed speed or memory numbers. Loosening `SplitPoint` is accounted for (`cut_vertices` in [paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L603-L606) still needs >= 5 m, which `cut_spot` maintains) and covered by new rows in `branch_off_a_station` ([edit_table_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edit_table_tests.rs#L265)). 0 track rule rows added, removed, or reworded in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md).

6. gaps: `branch_end`'s `Ok(Loc::Node(m))` arm at [draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L1496-L1505) reads `net.node_ports[m].ends()` with `0.0` / `edge_len` instead of `ports_at(m)` and `port_s(m, c)`.
- Fix needed: once `locate_or_stop` ([stroke.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stroke.rs#L561-L605)) can return `Loc::Node(m)` for a planned junction, `node_ports[m]` omits `m`'s host piece, so `hit_on_edge` at [draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L1500) will miss another station's platform on the host piece at `m`. Use `ports_at(m)` and `port_s(m, c)` there too.
- Everything else verified: reader table in [T-7411-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7411-plan.md#L65-L85) matches master greps; no existing test names `SplitPoint`; `t7400_crossover_and_branch_at_one_node_connect` ([crossover_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossover_tests.rs#L845)) and Case C ([spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L1792)) exist; all Done commands (`agent_cargo.py test`, `gates.mjs --change fix`, `changelog.py add` with area `track` and `--fix`/`--note`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L271-L306) and match the "Trip figures, sim" budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L188)); no new `#[test]` is added (rows go into R91's `branch_off_a_station`); 2-run stop instruction is present ([T-7411-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7411-plan.md#L112)); preview and commit both price through `route_op_placed` ([draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L280), [draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L714)).

## Goals

goal T4 still untrue: branching from a station whose platform splits over a fork is still refused, and `SplitPoint` still fires for two ends of one stroke under 5 m apart or a crossover on a stretch too short to slide; held by T-7418 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L711)) and T-6660.

goals: none further away
No new refusal or rollback is introduced, and Track 5 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L16)) still holds (starts on the clicked track, slid at most ~5 m along it as at built junctions).

CHECK: PASS WITH FIXES
