1. VERDICT: simplest
   - One source of truth (`FARE_LIMIT` in [fareCurve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/fareCurve.ts)), sent once via `set_fare_limit`, gated per graph in `put_fares` ([fares.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/fares.rs#L93)), and applied via one `FareCurve::held` function at the exact sites the curve extra already lives (`DestSearch::run_by`, `board_cut`, `fare_col`, `trip.rs` `routes`).

2. edit time ok
   - `limit_on` is one linear pass over route nodes, stations, and curve knots per graph in `put_fares` ([fares.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/fares.rs#L93-L115)). On ordinary games without fare zones, `limit` stays `None` with zero extra per-destination work; when on, it reuses the same `trip_km`/`trip_km_on`/`trip_base_mul` passes a bent curve already runs, plus one `board_cut` spread. `SkimKey` ([search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/search.rs#L3692-L3703)) already compares `FareCurve`.

3. derived state: none
   - `FareCurve::limit` is computed per graph in `put_fares` from the fares and multiples and keyed by `SkimKey`, same as the curve itself.

4. visible: as asked
   - Matches Anita's 12-14 settlement ([T-6525-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6525-plan.md#L14-L17)): $500 + $5/km whole-trip cap (transfer fares outside), proportional base/per-km scaling, no line on the fare graph, and the note shown only when fares shown can pass the limit.

4b. limits: ok
   - No fixed speed or memory number (ordinary-game invariance is checked by the landing NYC/Asia figure diff). The only removed guard is `own.some((m) => m !== 1)` in [moneyRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/moneyRules.ts#L246-L253) (previously kept `baseX` out of the pool when all line multiples were 1; safe because `extra === 0` and multiplying by `1` in the same order is bit-identical). 0 track rules added or rewritten.

5. gaps:
   - **`board_cut` NaN on a 0x line** (plan item 5, [search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/search.rs#L1146-L1161)): passing `cut * km / kmw` with `km` to `board_extra_in` computes `0.0 / 0.0 = NaN` when a 0x line makes `kmw[src] == 0` while `km[src] > 0`, and `board_extra_in`'s `if x != 0.0` ([search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/search.rs#L1158)) is `true` for `NaN`, poisoning `rn_fare_x`. Fix: pass `&kmw` directly as `board_extra_in`'s `km` slice when weighed (else `&km`) with `extra = per_km_cut`; `board_extra_in` already guards `!(km[src] > 0.0)` and divides by `km[src]`.
   - **`passesLimit` scales base by kind multiple on `LineFare`** (plan items 9 & 12, [fareCurve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/fareCurve.ts#L96), [LineMoney.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineMoney.tsx#L28-L80)): kind multiples (`hsr`, `bus`, `brt`, `ferry`) scale only the per-km part above the base, not the base. Passing `max(own, own * kind)` falsely shows the limit note on e.g. a $101 base 5x HSR line at 0 km. Fix: `passesLimit(nodes, baseMul, restMul = baseMul)` with `baseMul = own`, `restMul = own * kindMul`. Also the Files list names `LineMoney.tsx#LineMoney` (:82, the bar chart) instead of `LineFare` (:28, the fare rows).
   - **Minor omissions**: [readers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/readers.rs#L296) constructs a `DemandApi` struct literal and will need the new `fare_limit` field; `fare_col` ([setup.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/setup.rs#L73)) takes `&self`, not `p: &Params` (use `self.base.fare_min` or `g.fare_curve.base`, and skip `i == dst`); and `moneyRules.test.ts` is in Tests but missing from the Done command.
   - All other readers in the plan's Readers table match `git grep`. No mode starts off in the app; `agent_cargo.py test --full` and the four listed checks cover the existing suite.

6. goals: none further away
   - `T-6532` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L761-L764)) has no goal id in its head tag; [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) has no fare goal, and Performance goals are unaffected since ordinary games take the `limit: None` path.

CHECK: PASS WITH FIXES
