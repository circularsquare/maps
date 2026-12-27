VERDICT: simplest

1. **Simpler model & player rule (brief Q5)**
   Splitting into **A** (one private-field door `Circuit { runs, vias }`), **B** (waypoints in `laps: [Vec<Entry>; 2]` with derived private `runs`), and **C** later (one circle), while keeping `LRW1`/`LRW2` unchanged (no `LRW3`, no save-level bump), is simpler and safer than the first plan. Inside B, keeping `laps` as two lists avoids `ring()`/`cut()` round-trip loss while still putting waypoints in the line's stop lists.
   rule: A line's waypoints stand directly in its stop lists, staying in place on edits (or carried between the same adjacent stops, or between them in order by least added distance, else after the last remaining stop before them); exceptions: deleting a waypoint's track removes it (E5, keep — no station to show broken), switching a loop to one way keeps only waypoints that fit lap 0 (T-7956, keep — no return lap exists), and reversing a one-way loop against a one-way waypoint stays refused until T-7781 adds panel wording (keep for B, drop in T-7781).

2. **Edit time**
   edit time ok
   A changes no algorithms (`edit-work.mjs` typical and big within 1% of master in the same run). B's `circuit.vias(r)` is O(entries) once per search, replacing `hop_vias` + `fwd_span` ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L152-L205)), with `edit-work.mjs` gated at 2% against master in the same run.

3. **Derived state**
   derived state: `Circuit.runs` in B (stations-only `Runs` derived from `laps`, private to `track/circuit.rs` and refreshed in every `Circuit` write door). Storing it avoids per-read allocation and lets ~40+ station-side readers keep borrowing `&Runs` via `line_runs()`.

4. **Unasked visible changes**
   visible: as asked
   A changes no visible result. B keeps a two-way waypoint on the same track (moving to the other run) when an open line is reversed (approved; preserves the route), and keeps the one-way loop refusal until T-7781 adds player-facing text for it.

5. **Limits, stop rules, refusals, track rule word counts**
   limits: ok
   All stop rules compare against master in the same run (`edit-work.mjs` 1% in A, 2% in B; lines in vs out in B). No refusal is removed or loosened (`MAX_HOP_VIAS` and the R52 refusal both stay until T-7781). Only Code cells of R25, R52, E5, R48, R110 change in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L105-L118).

6. **Gaps**
   gaps:

   **First check's four gaps — status:**
   - **Gap 1 (round-trip loss in `ring()` + `cut()`):** **Closed** for A and B (circle conversion moved to C).
   - **Gap 2 (`LRW1`/`LRW2` load staging & `LRW3` order):** **Partly closed** (`LRW3` dropped, `read_lrw` staged in `load_table`), **3 loading/paste defects left** (see brief Q1 below).
   - **Gap 3 (missing `save-levels/T-8011.level` & save-compat):** **Closed** (no new block, bytes unchanged).
   - **Gap 4 (writers outside doors, missing Production files, 4 h run):** **Partly closed** (split into A/B/C; all writers covered by `update_runs`/`update_line_circuit`), **missing files left** for both A and B (see brief Q4 below).

   **Brief Q1 — Loading (pre-level-72, clips in `copy.rs`, bytes unchanged):**
   - `migrate_runs()` at [migrate_runs.rs:211](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/migrate_runs.rs#L211) runs `std::mem::take(&mut self.load_table)` (the whole struct!) at [world/load.rs:161](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L161), one line **before** `self.net.own_vias()` at [world/load.rs:162](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L162). Fix: `migrate_runs` must take only `self.load_table.lines` (as [world/remap.rs:454](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/remap.rs#L454) takes only `.stations`), and lines [118](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/migrate_runs.rs#L118) & [129](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/migrate_runs.rs#L129) must specify how row-indexed `load_table` waypoints convert into `StopRules` once `hop_vias` is deleted.
   - `save::convert_frame` (called by [wasm/copy.rs:156](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/copy.rs#L156) and non-Mercator loads) decodes, rescales ([frame.rs:152](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/frame.rs#L152)), and re-encodes via `write_lrw` **without** calling `own_vias()`. If `write_lrw` ([mid.rs:613-627](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/mid.rs#L613-L627)) only reads `circuit`, `convert_frame` drops all waypoints. Fix: `write_lrw` must write from `load_table` when staged waypoints are still there (same pattern as [encode.rs:109, 265](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/encode.rs#L109)).
   - [wasm/copy.rs:372-383](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/copy.rs#L372-L383) (`paste`): plan line 53 says "A pasted line renames its stations through `update_runs`." Because every station ID changes from `src` to `net` (`ids.node`), `update_runs` sees disjoint station IDs and triggers the carry rule, which cannot match any P or Q and misplaces/drops every pasted waypoint. Fix: give `Circuit` a `remap_stops` / `filter_map` door that renames/filters stops and spots in place in `laps` without running the carry rule.

   **Brief Q2 — Where B's carry rule moves a waypoint that stays put today (besides section 3):**
   - **Add stop, move via, undo, delete track, split/join piece:** OK (direct `laps` edits, `Op::Line` verbatim, `retain_vias`, `spots_mut()`).
   - **Two-way loop set one-way ([wasm/lines.rs:881-894](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L881-L894), plan point 7):** Lap 1 runs opposite to lap 0, so a two-way waypoint on `(C, B)` of lap 1 has `(B, C)` — not `(C, B)` — on lap 0. Bullet 1 of the carry rule only matches `(P, Q)` in order, so it drops the waypoint and breaks existing test [vias_tests.rs:1324-1337](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias_tests.rs#L1324-L1337).
   - **Reversing a one-way loop (`[A, v, B, C, A]` -> `[A, C, B, A]`) with a two-way waypoint:** No other run exists. Today `fwd_span` ([vias.rs:63](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L63)) blocks the fake forward span `(A, ..., B)` caused by the repeated end `A`, and `hop_vias` ([vias.rs:181-188](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L181-L188)) flips `v` onto `(B, A)`. Under B's carry rule, `v` lands in `(A, C)` (wrong side of the loop). Fix for both loop cases: keep the closed-loop fake-span guard and add a two-way fallback matching adjacent `(Q, P)` (reversing order within the hop) when `(P, Q)` is not forward in either run.
   - **Removing the first stop `A` of a closed loop (`[A, v, B, C, A]` -> `[B, C, B]`):** Loops do not use `Ring`; `P = A` is at index 0 with no stop before it. Today [vias.rs:192, 200](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L192) wraps `v` to the closing hop `(C, B)` before `Q = B`. Fix: bullet 3 must wrap "nearest stop before P" on a closed loop (to `C`, putting `v` at the end of `(C, B)`).
   - **Complex-station stand-in switch (`keep_route_stand_ins`, `resplit`, platform click changing `s.node` while `s.serves` stays `A`):** If "same stations in the same order" compares `s.node` instead of `s.serves`, `A1 -> A2` triggers the carry rule, misses `A1`, and moves `v` backwards after the stop *before* `A` (today [vias.rs:192](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L192) anchors on `Q = B` and keeps `v` in `(A2, B)`). Fix: match by `s.serves` for "same stations in the same order".
   - **Balloon stem growth ([wasm/platforms.rs:1573-1579](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1573-L1579)):** Plan line 52 deletes lines 1577-1579 (note: line 1577, not 1560). If `grown` goes through `update_runs` (`[A, v, B, C, A]` -> `[S, B, C, A, S]`), `P = A` is still at index 3, so bullet 3 moves `v` from hop 0 `(S, B)` to the closing hop `(A, S)`. Fix: grow the stem directly on `laps` (replace `laps[r][0]` and push `Stop(new_stop)`).

   **Brief Q3 — Landing A (no result change, Sonnet 2 h, what the compiler will NOT catch):**
   - A is mechanical and realistic for Sonnet in ~2–2.5 h once the missing files are listed; Rust's compiler catches every direct field access.
   - **Two pitfalls the compiler will NOT catch:**
     1. `update_line_circuit(l, |net, c| ..)` takes `line_circuit[l]` out of `net`, so any call inside the closure that reads `net.line_runs(l)`, `net.line_vias(l)`, or `net.line_data(l)` for the same `l` silently sees **empty** runs/vias (notably [migrate_runs.rs:221-229](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/migrate_runs.rs#L221-L229) and [vias.rs:276-277](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L276-L277) — compute first, write via `update_line_circuit` after).
     2. Struct updates `LineData { runs, ..d.clone() }` ([net/opposed.rs:19](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/opposed.rs#L19), [ring.rs:209](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ring.rs#L209), [wasm/order_table.rs:501, 510](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L501), [wasm/platforms.rs:1084, 1596](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1084)) preserve `vias`; replacing them with a fresh `Circuit` from `runs` alone would silently drop `vias`.
     3. Drop the optional "`ring.rs` moves into `circuit.rs`" note in A (unnecessary churn to `track-rules.md` and `code-map.md`).

   **Brief Q4 — Missing Production files:**
   - **Missing from A (11 files, won't compile without them):** `track/mod.rs`, `bench.rs` (217), `net/cut_off.rs` (226, 243, 264), `net/opposed.rs` (19), `net/paths.rs` (333), `wasm/bus.rs` (42), `wasm/ferry.rs` (62), `wasm/detour.rs` (146, 180), `wasm/slot_price.rs` (29, 286, 319), `wasm/stations.rs` (75), `world/put_back.rs` (30, 33).
   - **Missing or unmarked `(B)` for B (13 files):** unmarked in list: `perdir.rs`, `runs.rs`, `world/impact.rs`, `wasm/order_table.rs`, `wasm/stop_places.rs`, `wasm/onetrack.rs`, `wasm/mend.rs`; unlisted: `wasm/detour.rs` (180), `wasm/draw.rs` (842), `wasm/gap.rs` (593, 603), `wasm/touched.rs` (116), `world/put_back.rs` (30-33), `docs/track-rules.md` (plan line 75).
   - **Other checks:** Commands (`agent_cargo.py test --full`, `checks/held-saves.mjs`, `checks/edit-work.mjs`) exist and are allowed by [worker_allowlist.py:63-91](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L63-L91); Boston game run has "stop after 2 runs"; if B adds a new track test (plan line 70), name a rule row with <5 tests (R52, E5, or R110) or extend an existing test.

## Goals

- T-8011 has no goal tag in [TASKS.md:687-689](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L687-L689).
- goals: none further away (once the Q1 loading/paste fixes and Q2 carry-rule fixes above are written into B's plan so Saves 1 and Track 6 stay intact).

CHECK: PASS WITH FIXES
