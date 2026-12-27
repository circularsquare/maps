VERDICT: simplest

1. **Simpler model & player rule (brief Q6)**
   `Circuit { laps: [Vec<Entry>; 2], runs: Runs }` with unchanged `LRW1`/`LRW2` (no save-level bump, no second model beside it) is the simplest storage model for landing B. The carry rule itself can be simpler and bug-free by checking **own run forward** (with the closed-loop fake-span guard for both one-way and two-way) before **other run** (see Q1 below), instead of splitting adjacent and spaced forward matches across steps 1–3.
   rule: A line's waypoints sit directly in its stop lists and stay where placed across edits, moving only when a rebuild changes stops (to the same stops in order, or reversed if two-way, else beside the remaining flanking stop); exceptions: deleting a waypoint's track removes it (E5, keep — no station to show broken), setting a loop one way keeps only waypoints that fit run 0 (T-7956, keep — no return run exists), and reversing a one-way loop against a one-way waypoint stays refused until T-7781 adds panel wording (keep for B, drop in T-7781).

2. **Edit time**
   edit time ok
   `circuit.vias(r)` is O(entries) once per search, replacing `hop_vias` + `fwd_span` ([vias.rs:152-205](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L152-L205)); `edit-work.mjs` typical and big are gated at 2% against master in the same run ([T-8017-plan.md:76](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8017-plan.md#L76)).

3. **Derived state**
   derived state: `Circuit.runs` (stations-only `Runs` derived from `laps`, private to `track/circuit.rs`, refreshed in every `Circuit` write door). Storing it avoids per-read allocation and lets ~40+ station-only readers keep borrowing `&Runs` via `line_runs()`.

4. **Unasked visible changes**
   visible: as asked
   Reversing an open line keeps a two-way waypoint on its track (moving it to the other run), which is approved ([T-8017-plan.md:67](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8017-plan.md#L67)); the one-way loop reversal refusal stays until T-7781 adds wording ([T-8017-plan.md:68](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8017-plan.md#L68)).

5. **Limits, stop rules, refusals, track rule word counts**
   limits: ok
   All stop rules compare against master in the same run (`edit-work.mjs` 2%, lines in vs out). No refusal is removed or loosened (`MAX_HOP_VIAS` and the R52 refusal stay until T-7781). Only Code cells of R25, R52, E5, R48, R110 change in [track-rules.md:105-118](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L105-L118).

6. **Gaps**
   gaps:

   **Brief (1) — The 6-step carry rule vs `hop_vias` / `fwd_span` today:**
   - **Step 1 (adjacent `P, Q`, own run then other):** Differs from today in two unintended ways: (a) On a stop-twice line `[A, v, B, C, D, E, A, B]` where stop `X` is inserted between the first `A` and `B` (`[A, X, B, C, D, E, A, B]`), today `fwd_span` ([vias.rs:53-75](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L53-L75)) scores `(0, 2)` at `1` vs `(6, 7)` at `12` and keeps `v` in `(A, X, B)`; Step 1 checks adjacent before Step 3 and jumps `v` to index 6 `(A, B)`. (b) On an asymmetric/stop-twice line where run `r` gets `P X Q` while run `1-r` happens to have `(P, Q)` adjacent, today `set_via_runs` ([vias.rs:303](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L303)) keeps it on run `r` (`fwd_span` is `Some`); Step 1 jumps it to `1-r`.
   - **Step 2 (on a loop, adjacent `Q, P` and two-way):** Differs on a two-way loop (`[A, v, B, C, A]` / `[A, C, B, A]`) when a stop `X` is inserted on run 0 only (`[A, X, B, C, A]` / `[A, C, B, A]`): if Step 2 scans both runs (needed for `set_line_one_way` where run 1 is cleared), run 1 has `(B, A)` adjacent, so Step 2 moves `v` from run 0 to run 1 before Step 3 can place it in `(A, X, B)`.
   - **Step 3 (`P` then `Q` with stops between):** **Breaks section 4's refusal promise.** On a one-way loop `A v B C A` reversed to `A C B A` with a **one-way** waypoint `v` on `(A, B)` (or `(C, A)`), `v` skips Step 2 (not two-way) and **matches Step 3** because `A` is at both index 0 and 3 (`0 < 2`), silently placing `v` in `(A, C)` or `(C, B)` instead of reaching Step 4 to refuse! Today `fwd_span` ([vias.rs:63](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L63)) blocks the closed-loop fake span for **all** waypoints (one-way and two-way), so `set_via_runs` ([vias.rs:303-309](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L303-L309)) refuses it. Also on stop-twice lines, Step 3 should pick the nearest `(P, ..., Q)` span before comparing `via_hop_added_m`.
   - **Step 4 (only reversed: two-way in `Q..P` reversed order; one-way refuses):** For non-adjacent reversed `(Q, ..., P)` with 2+ two-way waypoints, Step 4 reverses their order whereas today [vias.rs:183, 193-199](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L183-L199) only reverses order for adjacent `(b, a)` (minor, acceptable).
   - **Step 5 (one of `P` or `Q` left):** Does not specify what "right after P" means when `P` is the last stop of a non-loop run (today [vias.rs:195](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L195) clamps to `n_hops - 1`, before `P`), nor whether Step 5 searches own run only.
   - **Step 6 (neither):** None — matches [vias.rs:197-199](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L197-L199) on own run (and keeps vias on runs with `< 2` stops per [T-8017-plan.md:33](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8017-plan.md#L33)).
   - **Fix:** Check **own run forward** (nearest `(P, ..., Q)` span, with `fwd_span`'s closed-loop fake-span guard applied to **both** one-way and two-way) before **other run**; only match `(Q, P)` across runs when own run is empty (`set_line_one_way`); state end-of-run clamping for Step 5.

   **Brief (2) — `migrate_runs` claim ("a row there is the hop, for run 1 too"):**
   - **False for `check_route_with` ([migrate_runs.rs:118-119](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/migrate_runs.rs#L118-L119)) on both run 0 and run 1.** `check_route_with` -> `check_run` -> `match_rows` -> `stood_rows` ([perdir.rs:324-325](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L324-L325)) calls `cycle_vias(&runs[r], rules.vias, r)` where `runs[r]` is `stands[r]` (the run's **own stops**, omitting any stop skipped on that run such as a one-way stop in `view.ones` or a `leg_stop`), **not** the line's row list. Passing raw `load_table` row indices shifts or out-of-bounds them (and if `stood_rows` returns `None`, `match_rows` at [perdir.rs:305-311](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L305-L311) falls back to `match_run_passable`, which skips waypoint checks altogether).
   - **True only for `partner_offer`** ([migrate_runs.rs:129, 181](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/migrate_runs.rs#L129)): `partner_back` ([perdir.rs:664](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L664)) only runs when `back_run` is `None`, and its `own` is `bwd_nodes` (same length as `stops`, matching `read_lrw::<1>`).
   - **Fix:** Map `load_table` row indices onto `runs[r]` (via `service_rows` / `own_hop`) for `migrate_runs.rs:118`'s `StopRules`.

   **Brief (3) — Loading before level 72, `convert_frame`, pasting, and bytes:**
   - **Pre-level-72 waypoint loss risk in `own_vias`:** At [world/load.rs:161-162](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L161-L162), `own_vias()` runs *before* `keep_backs()` ([world/load.rs:211](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L211)) and `autofill_in()` ([world/load.rs:237](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L237)). When a pre-level-72 line has `runs[1]` empty at line 162 (e.g., partner rejected at [migrate_runs.rs:120](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/migrate_runs.rs#L120)), `own_hop` ([vias.rs:232](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L232)) returns `None`. Today [vias.rs:277](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L277) keeps `*v` via `.unwrap_or(*v)` so `keep_backs`/`autofill_in` places it later. The plan ([T-8017-plan.md:59](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8017-plan.md#L59)) must specify that `own_vias` still pushes `Entry::Via(spot)` into `laps[r]` when `own_hop` returns `None` (so it isn't lost, though note `laps[1]` has no flanking `P, Q` stops yet so later `set_runs` falls back to Step 6 unless `own_vias` runs after or keeps `P, Q` until `runs[r]` is filled).
   - **`convert_frame`:** Decoding stages into `load_table.vias` (circuits empty), `convert_frame` rescales `load_table.vias`, and `write_lrw` writes from `load_table.vias` if present else from `circuit` — cannot write twice, and bytes match `vias_in_rows` today.
   - **Pasting ([wasm/copy.rs:194, 372-383](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/copy.rs#L372-L383)):** `src.own_vias()` populates `src`'s circuits and `ops_for` uses `filter_map` to remap stops and spots in place — no loss or duplication, and `LRW1`/`LRW2`/`LRS1` bytes after save are identical.

   **Brief (4) — Two-way line's waypoint stays one thing to the player:**
   - Verified: a waypoint belongs to one run (`laps[0]` or `laps[1]`, never duplicated across both). In `Ring` ([ring.rs:38-51, 67-97](file:///C:/Users/anita/projects/maps/.tw-trees/t7993/trainworld/sim/src/track/ring.rs#L38-L97)), only `Entry::Stop` ends are deduplicated/duplicated and `ends` must always index `Entry::Stop`, never `Entry::Via`. `TrackApi::line_vias` exposes each waypoint once with a single index `k`.

   **Brief (5) — 3 hours realistic? Exclusive files:**
   - **Timing:** 3 h is tight for ~37–38 Rust files + ~10 test files + `Ring` rewrite + carry rule + `LoadTable` + `held-saves.mjs` + `edit-work.mjs` (typical & big) + Boston run + 3 docs; **3–4 h** is more realistic, though the safe stop boundary at [T-8017-plan.md:82](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8017-plan.md#L82) protects against overrun.
   - **Missing from Production files (won't compile without them):**
     - [net/paths.rs:274](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L274) (`picks_built` takes `vias: &[Via]`)
     - [wasm/route_search.rs:116-124](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route_search.rs#L116-L124) (`turn_data` calls `set_runs`, which takes `net` in B)
     - [save.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save.rs) (if `rows_at`/`via_in_run`/`vias_to_passing_run` move to a new `save/` submodule; otherwise name `save/migrate_runs.rs`).
   - Needs exclusive ownership of all ~38 listed `sim/src/track/` files (blocks any concurrent line-edit, `ring.rs`, or `save/` work).

   **Other checklist items:**
   - All cited test names exist ([vias_tests.rs:177, 269, 603, 979, 1061, 1152](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias_tests.rs#L177)), and the plan adds cases to existing tests rather than new test functions.
   - All worker commands (`held-saves.mjs`, `edit-work.mjs`, `agent_cargo.py test --full`, gates, typecheck, Boston run) are allowed by [worker_allowlist.py:63-91](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L63-L91); note `held-saves.mjs` does not itself diff `LRW1`/`LRW2`/`LRS1` bytes (that comparison needs a scratch check), and master's `held-saves.mjs` result isn't quoted in the plan (worker is told to run master first).

## Goals

- T-8017 has no goal tag in [TASKS.md:609-610](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L609-L610).
- goals: none further away once the carry-rule fixes (Q1, protecting Track 6) and `migrate_runs`/`own_vias` fixes (Q2–Q3, protecting Saves 1) are written into the plan.

CHECK: PASS WITH FIXES
