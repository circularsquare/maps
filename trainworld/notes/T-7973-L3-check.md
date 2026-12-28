VERDICT: simplest

1. **Simpler model & rule:**
   `VERDICT: simplest` — A ~3-line check in [slot_price.rs](file:///C:/Users/anita/projects/maps/.tw-trees/stack9/trainworld/sim/src/track/wasm/slot_price.rs#L285-L289) covers `pinned` in `plan_click`, rings, one-way places, and every other `choose_slots` caller in one place, with no new types, caches, or second model.
   `rule: a place whose line equals the best place already priced is skipped instead of priced again; exceptions: none.`

2. **Edit time:**
   `edit time ok` — Strictly removes redundant `route_base` + `propose_cycle_under` calls (expected ~46.5 G saved on Boston 60 / 5515 1:0 and one route search on every end-of-line platform click) at the cost of one `LineData` equality check per slot.

3. **Derived state:**
   `derived state: none` — No new cached or stored state; compares `line` only against the loop-local `best` already held in `price_slots`.

4. **Visible extras:**
   `visible: as asked` — No player-visible changes; picks, prices, and strings are unchanged.

5. **Limits:**
   `limits: ok` — No fixed seconds/memory stop rule (`30 G` in [T-7973-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7973-plan.md#L55) is deterministic WASM instruction count compared against master in the same run), no penalty/rule/test limit removed, and no track rule rows added or changed.

6. **Gaps:**
   `gaps: two small check-section fixes needed (worker allowlist for scratch scripts, hover vs click in count.mjs) plus one defensive index guard; core correctness claims hold.`

   - **Second line equals first (`pinned`):** Verified in [platforms.rs](file:///C:/Users/anita/projects/maps/.tw-trees/stack9/trainworld/sim/src/track/wasm/platforms.rs#L1440-L1456), [platforms.rs](file:///C:/Users/anita/projects/maps/.tw-trees/stack9/trainworld/sim/src/track/wasm/platforms.rs#L604-L621), and [runs.rs](file:///C:/Users/anita/projects/maps/.tw-trees/stack9/trainworld/sim/src/track/runs.rs#L525-L544). When a platform click extends an open line at an end, `end_twin` pairs the two end copies for both `r = 0` and `r = 1`, `leave_copy` is `false`, `pin_with_twin` pins both copies identically, the `one_side` branch is skipped for both, and `with_runs` produces two equal `LineData` values.
   - **Skipping never changes place or price:** Verified in [slot_price.rs](file:///C:/Users/anita/projects/maps/.tw-trees/stack9/trainworld/sim/src/track/wasm/slot_price.rs#L273-L325) and [slot_price.rs](file:///C:/Users/anita/projects/maps/.tw-trees/stack9/trainworld/sim/src/track/wasm/slot_price.rs#L12-L45). When `best` holds `b` with `(slots.line)(b.0)? == line`, `to_beat` (`least`), `limit`, `xo_limit`, and `on_track_only` are at least as tight as when `b` was priced, so repricing `line` can never produce a better `(on_track, cost)`; at equal `(cost, routed)` and `LineData`, `beats_choice` ties until `i_new < i_old`. For all `floors: None` callers, equal `LineData` gives equal `floors[i]` and Rust's stable `sort_by` keeps `i > b.0`. **Defensive fix:** guard `i > b.0` (or set `b.0 = i` if `i < b.0` before `continue`) so even a `floors: Some(...)` caller ([stop_places.rs](file:///C:/Users/anita/projects/maps/.tw-trees/stack9/trainworld/sim/src/track/wasm/stop_places.rs#L156-L158)) can never diverge between `Bound::On` and `Bound::Off` in [choose_slots](file:///C:/Users/anita/projects/maps/.tw-trees/stack9/trainworld/sim/src/track/wasm/slot_price.rs#L179-L186). On retry, `left_out` matches `line.circuit.runs()` and skips both copies; `Hover::step` ([hover.rs](file:///C:/Users/anita/projects/maps/.tw-trees/stack9/trainworld/sim/src/track/hover.rs#L168-L202)) stays aligned because the skip is deterministic.
   - **No caller reads the skipped entry:** Checked all callers (`lines.rs:1207`, `order_table.rs:503,512`, `platforms.rs:891,1546`, `stop_places.rs:152,158,398,409`, `stop_edit_tests.rs:235,351`); every caller reads only the single winning `Choice` / index, `placed` is local to `price_slots`, and `(slots.line)(i)?` is still called before the skip.
   - **Fix 1 (allowlist & paths for scratch scripts):** [T-7973-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7973-plan.md#L47) names `scratch/t7751/count.mjs` and `scratch/t7970/clicks.mjs`, which live under `artifacts/trainworld/scratch/`. Per [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L335-L338), a worker may run `node` only on its *own* scratch folder, not another task's. Tell the worker to copy both scripts into its own scratch folder first via `venv/Scripts/python.exe trainworld/tools/worker_copy.py` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L137)) and run them from there (after building WASM with `agent_cargo.py wasm`).
   - **Fix 2 (stop rule mentions hover, `count.mjs` runs clicks):** [count.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7751/count.mjs#L25) calls `platform_stop` (clicks only), not hover, while [T-7973-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7973-plan.md#L55) says "1:0's hover or click saves under 30 G". Reword the stop rule to "1:0's click saves under 30 G" (or name a hover-counting script).
   - **Track tests & budget:** Extends existing [t7618_a_bound_drops_no_winner](file:///C:/Users/anita/projects/maps/.tw-trees/stack9/trainworld/sim/src/track/wasm/stop_edit_tests.rs#L154-L194) (0 new track tests); matches the Edit speed budget row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119).

## Goals

- No goal id in T-7973's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L126-L129)).
- `goals: none further away` — Identical answers and no new refusals or rule changes.

CHECK: PASS WITH FIXES
