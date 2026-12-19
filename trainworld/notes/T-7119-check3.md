1.
VERDICT: simplest
- `BEND_TIE_S = 1e-8` s stays inside `Found::cost` via `Pass::next`'s existing extra-cost field ([cycle.rs:792-793](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L792-L793), [cycle.rs:941](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L941)), just like `AUTO_MOVE_TIE_S` and `STAND_IN_TIE_S` ([cycle.rs:408-410](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L408-L410)). No `bends` counter on `Label`/`best`, no `Pass::search` changes, and no subtraction from `Found::cost`.
- `moves_from_bent` reads `TrackEnd::pos` on demand from `node_compiled` ([compile.rs:717-721](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L717-L721), [compile.rs:1180-1192](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L1180-L1192)).

2. edit time ok
- `moves_from_bent` runs inside `parts.moves.get_or_insert_with(...)` in `Pass::next` ([cycle.rs:792](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L792)), cached per arriving `PathEntry` in `Successors` ([cycle.rs:508-509](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L508-L509)) for one search, reading one already-compiled `node_compiled(node)`. No whole-world scan or per-edit save work.

3. derived state: none
- The branch-side flag is computed on demand from `TrackEnd::pos` in `node_compiled` ([compile.rs:721](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L721)) and cached only inside `Successors` for one search; nothing new is stored on `Network`, `NodeTracks`, `LineData`, or saves.

4. visible: as asked
- Matches T-7119 in [TASKS.md:647-649](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L647-L649) (landing 1 of 3; landings 2 and 3 are tracked as T-7185 and T-7186): express trains keep the straight through track in both directions at passing stations so the local waits on the passing track; existing lines keep their routes until next edited; no new control, text, or setting.

4b. limits: ok
- No fixed speed or memory number in stop rules ([T-7119-plan.md:153-164](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7119-plan.md#L153-L164)); no penalty, rule, or test limit removed (`rows added 0, removed 0`; stop rule forbids widening `1e-6` tolerances); R21 in [track-rules.md:103](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L103) is 19 words (<= 30) and unchanged in wording.

5. gaps: none
- Bounded search callers (`via_slot`, `with_cands`, `route_with` at [cycle.rs:254](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L254), `:268`, and lap 1 `rem` at [cycle.rs:1213](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1213)) now see `Found::cost` equal to the exact objective `Pass::search` minimizes.
- Checked `cost_s` readers against `1e-8` s per bent move: `assert_price` ([cycle.rs:428-433](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L428-L433)) allows `slot_ties` (>= 1.56 s), `quicker` / `runs.rs:660` / `wasm/turns.rs:572` / `wasm/order_table_tests.rs:99` use 1 ms windows, `wasm/platforms.rs:928` compares against candidate-crossover cycles (carrying `XO_TIE_S`), and `1e-6` `cost_s` vs `cycle_cost` tests hold up to 99 bent moves.
- Readers table, done command (`agent_cargo.py test t7119 -- --nocapture`, `--full`, `gates.mjs --change fix`), budget row ("Trip figures, sim"), and fixture helpers (`straight_on` in [scenes.rs:506](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L506), `api_rich_side` in [util.rs:80](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/util.rs#L80), `construct_all()`) match the codebase.

6. goals: none further away
- T-7119 carries no goal tag in [TASKS.md:647](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L647). None of the goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) are made less true: no new refusal or rollback (T4, T9), no new rule or exception (T8), pinned/chosen stops remain fixed (T6), and routing work stays cached per arriving entry (P1–P3).

CHECK: PASS
