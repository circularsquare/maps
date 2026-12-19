VERDICT: simplest
S1 gives end-moving candidates in [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L905-L910) the same admissible `Pass::rest` floor check interior candidates already get, and S2 shares one `HopBounds` per `price_slots` call via a scoped thread-local matching `with_bound` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1011-L1033)). Two production files, no stored routes, no repair step, and exact preservation of picks, ties and cap outcomes.

2. edit time ok
S1 adds at most 1–2 `cycle_floor` sums of cached `HopBounds::between` lookups per end-moving candidate, skipping unbounded searches and turnback proposals that cannot beat `min(best, initial) + 0.001` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L959-L965), [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L793-L795)). S2 removes repeated `HopBounds::new` / `hop_time` work across candidates ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1133)).

3. derived state: none
The scoped `HopBounds` lives only for one `price_slots` call over an immutable `&Network`, matched by pointer address and cleared on scope exit; nothing is stored across edits.

4. visible: as asked
Ordinary stop adds are faster with identical placement, route and refusal outcomes; no new UI or player text, only one edit-speed changelog item.

4b. limits: ok
The stop rule compares digests and results against master in the same run and reports settled states as a percent of master's ([T-7139-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7139-plan.md#L73-L74), [T-7139-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7139-plan.md#L120-L121)). Zero penalties, test limits, or track rule rows are added, rewritten or removed (D4 and E34 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L107-L108) stay unchanged).

5. gaps: two minor fixes needed before launch
- **`cycle_floor` omits the first hop:** [T-7139-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7139-plan.md#L43-L45) says `cycle_floor` returns the rest at the first stop layer "(the sum of hop floors plus the two terminus stands)", but `append_layers` skips stop 0 ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L355-L361)), so `aim[0].1` omits `stop[0] -> stop[1]` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L661-L674)). Still admissible, but weaker on slot 0; add `bounds.between(net, [first; 2], aim[0].0)? + aim[0].1` so all hops are included.
- **Done command bare `--`:** [T-7139-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7139-plan.md#L120) writes `agent_cargo.py test t7139_seoul_click_states -- --ignored --nocapture`; [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L14-L15) passes `--ignored --nocapture` directly without `--` (cf. [load_timing_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/load_timing_tests.rs#L50)).
- Readers table (`HopBounds`, `Pass::rest`, `price_slots`, `choose_runs_in`, `route_on_track`, `take_search_counts`), fixtures (`y_line` in [stop_edit_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_edit_tests.rs#L55), `double_line` in [scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L131), Seoul save and `endslots.mjs`), and `Bound::Check` coverage all match the codebase; no mode starts off and no post-edit pricing step is added.

6. goal P1 still untrue: non-skipped gaps still search the whole line, the four budget-decided Seoul clicks stay slow, and other edits remain outside this task; held by T-7103, T-6934 and the other open `{goal:P1}` tasks in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L209-L309).
goals: none further away
No new refusal, rollback or behaviour change is introduced; every pick and route matches master under `Bound::Check` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L843-L858)).

CHECK: PASS WITH FIXES
