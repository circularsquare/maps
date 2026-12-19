1.
VERDICT: simplest
- [T-7103-design.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7103-design.md#L7-L19): a ~45-line unweighted reachability pass (`Pass::can_close`) over `Pass`'s own `next`/`stops`/`past_vias`/`cands`/`into_cands` in [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L743-L907) and [propose.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/propose.rs#L103-L281), called only from `price_slots` in [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L874-L973).
- Order-free, per-hop, and cached-network checks all fail on Seoul's order/pin constraint; reordering or bounding changes picks ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L304)). T-6017's `cycle.rs` deletes are already in master ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L647)).

2. edit time risk: `can_close` runs before the first slot of every open-line `price_slots` call (including already-fast routable clicks) with no heuristic and with proposer candidates enabled.
- In [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L896-L910), gating on `best.is_none() && initial.is_none()` means every open-line stop click runs `can_close` on its first candidate slot, even when existing-track A* would close in a few hundred states without touching `propose.rs`.
- Because `can_close` drops costs/heuristic and enables `cands`/`into_cands` (`corridor_run`, `xo_room`, `far_cand`, `turn_room` in [propose.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/propose.rs#L114-L281)), an unguided traversal on a large connected network (NYC, Asia) can explore many states and run crossover geometry checks on fast routable slots.
- The stop rule in [T-7103-design.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7103-design.md#L60) only compares pass cost against the capped searches it replaces, not added cost on fast routable clicks (e.g. `L15 Yongsan` or NYC `edit_bench`). Fix: specify traversal order (e.g. DFS/layer-first or existing-track moves before proposer candidates) and add a fast-click / NYC `edit_bench` check.

3. derived state: none
- `Pass::can_close` is computed on the fly in `price_slots` from `Network` and `CycleRuns`; no cached fields on `Network`, `LineData`, or `RunStop`.

4. visible: as asked
- Picks, routes, and refusals are unchanged from master (projection over [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L819-L967), with `can_lend` verified in [validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L89-L91)); no new UI or player text.

4b. limits: ok
- Stop rules ([T-7103-design.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7103-design.md#L58-L61)) compare against master in the same run (25% of replaced searches, exact answer/tier/path match) with no fixed speed/memory numbers.
- No penalty, rule, or test limit removed. Track rules: 0 rows rewritten; only E34's `Check` cell in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L108) is updated (rule text stays 17 words).

5. gaps: `Bound::Check` gate bug in `price_slots`, missing Done command section, and unspecified unit-test fixture.
- **`Bound::Check` never fires inside `price_slots`:** [T-7103-design.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7103-design.md#L37-L38) says "under `Bound::Check` a skipped slot still runs master's two searches, asserting both None", but `choose_runs_in` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L843-L846)) calls `price_slots(..., true, ...)` inside `with_bound(Bound::On, ...)`, so `bound_mode()` is `Bound::On`, not `Bound::Check`. The assertion must check `bounded && check_price` (not `bound_mode() == Bound::Check`).
- **Done command:** no explicit done-command list; missing exact commands for the master probe, `agent_cargo.py test --full`, the Asia sweep, `gates.mjs --change fix`, `edit_bench` on NYC (required for "Edit speed" in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L184)), and removing temporary `t7103_seoul_slot_probe` before reporting.
- **Fixture:** `t7103_unroutable_slot_is_not_searched` in [stop_edit_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_edit_tests.rs) has no fixture shape or assertion method (e.g. `take_search_counts()`) named.
- **Readers/deletes/modes/pricing:** nothing deleted; `simple_split` callers ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L728), [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1544)) are unaffected by extracting `split_base`; no off-by-default mode; no post-edit pricing step.

6. goal P1 still untrue: Seoul stop clicks still take several seconds (4–6 s) and other big-save edit/pan waits remain; held by T-6934 (and T-6558, T-6560, T-6565, T-6566, T-6567, T-6938, T-6946, T-6948, T-6953, T-6959, T-6963 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L212-L290)).
goals: none further away
- Track, line, and demand behavior are identical to master; P1/P2 are not regressed provided the fast-click overhead risk in #2 is checked before landing.

CHECK: PASS WITH FIXES
