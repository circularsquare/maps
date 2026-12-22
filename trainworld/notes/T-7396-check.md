1.
VERDICT: simplest
`enum Fit { Normal, Tight }` in [throat.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/throat.rs) with one `Network::busy_spans` / `Network::free_spans` in [xo_room.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7227/trainworld/sim/src/track/net/xo_room.rs) deletes every old copy, `_ex` wrapper, and `aggressive: bool` path in one landing. Nothing old stays beside it and saves hold no fit.

2. edit time ok
No new scan or per-edit work. Keeps the `Fit::Tight` `xo_room` early exit ([crossovers.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7227/trainworld/sim/src/track/wasm/crossovers.rs#L670)), runs the flat-crossing loop only for `Normal` + `auto` ([crossovers.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7227/trainworld/sim/src/track/wasm/crossovers.rs#L154-L163)), and keeps the proposer's cached `xo_room`/`turn_room` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L766-L769)).

3. derived state: none
`Fit` is a plain value passed as an argument and never stored on `Network`.

4. visible: as asked
Pure refactor: identical crossover placement, length, and price; no strings or changelog item. The unasked 1.5 m manual-crossover idea is properly deferred under "Not asked for".

5. limits: ok
Stop rules compare against existing test expectations and master's production line count (no fixed speed/memory numbers). No penalty, refusal, or test limit is loosened, and 0 track rule rows change.

6. gaps: one behavioural detail in `Network::busy_spans` and one minor constant-read note
   - **Fix 1 (`busy_spans` `auto = false` other-track platforms):** On `tw/t7227`, [crossovers.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7227/trainworld/sim/src/track/wasm/crossovers.rs#L120-L127) and [crossovers.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7227/trainworld/sim/src/track/wasm/crossovers.rs#L138-L144) apply the `1.0` m other-track platform clearance **only when `for_auto` is `true`**. With `for_auto = false` (`plan_manual_crossover` at [manual_crossover.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7227/trainworld/sim/src/track/wasm/manual_crossover.rs#L156), `crossover_span_ex` at [crossovers.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7227/trainworld/sim/src/track/wasm/crossovers.rs#L374), `find_piece_for_spec` at [crossovers.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7227/trainworld/sim/src/track/wasm/crossovers.rs#L1519)), other-track platforms return `None` so crossovers may span past them (T-5173). Plan §1 (lines 14, 18, 20) omits "other-track platforms" from what `auto` gates; `busy_spans` must gate `fit.plat_clear(false)` on `auto` (`if own { fit.plat_clear(true) } else if auto { fit.plat_clear(false) } else { None }`).
   - **Fix 2 (`spot_on_piece` extra anchors):** Plan §2 line 35 says `TIGHT_PLAT_CLEAR` is read only by `Fit` and `turn_run_out`, while [crossovers.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7227/trainworld/sim/src/track/wasm/crossovers.rs#L734-L741) currently reads `AGGRESSIVE_PLAT_CLEAR` inside `if aggressive`. Note explicitly that `spot_on_piece` should ask `fit` (e.g. `if fit.plat_clear(false).is_none()` using `fit.plat_clear(true)`).
   - **Verified ok:** all readers in §3 match `git grep` across `sim/src/track/` (and none in `app/`, `docs/`, `wiki/`, `checks/`, `tools/` name deleted/renamed functions); both commands (`agent_cargo.py test`, `gates.mjs --change refactor`) are allowed in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L277) / [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L300-L302) and fit the "Trip figures, sim" budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L188)); all 5 existing tests in §9 exist; `piece_limit` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L230-L233), [edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L385)) clamps non-zero limits to `EDGE_LIMIT_MIN = 40` km/h and every `TrackKind` has `v_cap_kmh >= 60.0` ([params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L453-L585)), confirming T-6977 cannot happen.

## Goals
- Task head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L769)) names no `{goal:...}` tag.
- goals: none further away (refactor with no behaviour change, no new refusal or rollback).

CHECK: PASS WITH FIXES
