1. simpler exists: keep `BEND_TIE_S` in `Found::cost` (like every other tie in `net/cycle.rs`) at `1e-8` s instead of tracking a bend count on `Label`/`best` and subtracting it from `Found::cost`.
- Subtracting `bends * BEND_TIE_S` from `Found::cost` makes `Pass::search` minimize `cost + bends * BEND_TIE_S` while returning `cost`, which breaks bounded search (`ub` vs `Found::cost` mismatch in `via_slot`, `with_cands`, and `route_cycle_under`; see item 5).
- At `BEND_TIE_S = 1e-8` s, the tie is ~10,000x above `f64` rounding on 3-part `piece_time` splits ([paths.rs:375-388](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L375-L388)), 100x below the `1e-6` `cost_s == cycle_cost` test tolerance (up to 99 bent moves stay within `1e-6`), and 100,000x below `QUICKER_TIE_S = 0.001` ([cycle.rs:397](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L397)). It drops the `bends` counter on `Label` and `best`, the `bent` flag in `Pass::next`/`Pass::search`, and the subtraction in `Found::cost`, while keeping `Found::cost` equal to the objective `Pass::search` minimizes.
VERDICT: FAIL - redo simpler: drop the bend count and subtraction, keep `BEND_TIE_S = 1e-8` s in `Found::cost` like `AUTO_MOVE_TIE_S` and `STAND_IN_TIE_S`.

2. edit time ok
- `moves_from_bent` runs inside `parts.moves.get_or_insert_with(...)` in `Pass::next` ([cycle.rs:792](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L792)), cached per arriving `PathEntry` in `Successors` for one search, reading one already-compiled `node_compiled(node)`. No whole-world scan or per-edit save work.

3. derived state: none
- The bent flag is read on demand from `TrackEnd::pos` in `node_compiled` ([compile.rs:717-721](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L717-L721)) and cached only inside `Successors` for one search; nothing new is stored on `Network`, `NodeTracks`, `LineData`, or saves.

4. visible: as asked
- Matches T-7119 in [TASKS.md:650-652](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L650-L652): express trains keep the straight through track in both directions at passing stations so the local waits on the passing track; existing lines keep their routes until next edited; no new control, text, or setting.

4b. limits: ok
- No fixed speed or memory number in stop rules ([T-7119-plan.md:148-159](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7119-plan.md#L148-L159)); no penalty, rule, or test limit removed (`rows added 0, removed 0`); R21 in [track-rules.md:103](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L103) is unchanged (19 words, <= 30) and only gains the new test in its Check column.

5. gaps: subtracting `bends * BEND_TIE_S` from `Found::cost` breaks bounded search (`via_slot` `Bound::Check`, `with_cands`, and `route_cycle_under`)
- The plan checks only `route_with`'s `ub` ([cycle.rs:254](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L254), `:268`, which has `slot_ties >= 3.1` s slack), missing three zero-slack `ub` callers where `Found::cost` (without bends) is fed back as `ub` to `Pass::search` (which prunes on `f >= ub` with bends included, [cycle.rs:873](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L873), `:991`):
  - `via_slot` ([vias.rs:277](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L277)) passes `ub = b.1 - 0.001` to `route_cycle_under` ([vias.rs:214](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L214), `:217`) and asserts `Bound::On == Bound::Off` ([vias.rs:309-318](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L309-L318)). Any candidate with `cost_s < ub <= cost_s + bends * BEND_TIE_S` is returned by `Bound::Off` and pruned by `Bound::On` (and pruning on `f - bends * BEND_TIE_S >= ub` instead still fails `Bound::Check` whenever a straighter cycle with `cost_s >= ub` beats it on `f`).
  - `with_cands` ([propose.rs:288-289](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/propose.rs#L288-L289)) passes `limit = f.cost` directly back into `self.search(..., limit)` with zero slack, so pass 2 can prune a strictly cheaper cycle whose `f` with bends is `>= limit`.
  - Two-way loop lap 1 ([cycle.rs:1213](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1213)) passes `rem = ub - l0.cycle.cost_s` into `route_lap`, breaking `route_cycle_under`'s contract ([cycle.rs:1110](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1110)).
- The fixture fix (`construct_all()` after `set_station_upgrade`), readers table, done command, and budget row all match the codebase.

6. goals: none further away
- T-7119 carries no goal tag in [TASKS.md:650](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L650). None of the goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) are made less true: no new track/station refusal (T4, T9), no new rule or exception (T8), pinned/chosen stops remain fixed (T6), and routing work stays cached per arriving entry (P1–P3).

CHECK: FAIL
