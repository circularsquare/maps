Plan check for [T-5916-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5916-plan.md) against [orchestrator-ref.md](file:///C:/Users/anita/projects/maps/trainworld/docs/orchestrator-ref.md#L24-L30) and [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md):

1. `VERDICT: simplest`
2. `edit time ok` (on the edge for clicks/hovers where shortlisted candidates close no cycle on existing track and now run `propose_cycle`; `propose_cycle` calls `route_cycle_in`, which increments `Scan::RouteCycle` at [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L768), so `edit_scans_real_nyc` deterministically guards it against master's counts at [scan_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/scan_tests.rs#L10-L11))
3. `derived state: none`
4. `visible: rare different click placements where a slot needs new crossovers (priced on proposed cycle instead of placeholder, including auto-off offers), and drop_line_via on a not-running line now routes it or refuses NoWayBack`
4b. `limits: ok` (stop rules compare deterministic scan counts with master's, no fixed speed/memory numbers; `route_runs`, pass 2 and pass order each name what they held up)
5. `gaps: two blockers and two minor nits to fix before launch (details below)`

### Findings for the planner

1. **Gap in Step 1.4 + Step 2.3 (`fits` conflated with "no cycle closed"):**
   In [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L449-L456), `route_on_track_in` filters `CycleInput::route` by `fits` (`!moved || runs_partway_reversals <= now`). Under Step 1.4, a cycle that *does* close on existing track but fails `fits` returns `Err(unrouted(net, base))` — indistinguishable from "no cycle closed". Under Step 2.3 (`commit_line_in` Add, with `turnbacks_enabled()`), `Err(un)` is sent to `run_line_turnbacks_kind` → `lay_line`. Inside [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L230-L238), `lay_input` sees `route_cycle(&runs)` succeed on that same reversing cycle, sets `cands.turns_only = true` (`MidRun::UntilClosed`), lays no lane-change crossover, and `write_cycle_runs(l, unrouted || ...)` forces `CycleInput::on_track` — **committing the extra-reversal cycle that `fits` rejected** instead of falling through to `plan_crossovers_for_edit_inner` (`MidRun::Lay`).
   - *Fix:* distinguish "no cycle closed" (send `unrouted` to `lay_line`) from "cycle closed on existing track but failed `fits`" (refuse on-track and fall through to the planner, just like `!on_track_ok`), while keeping `fits` active for `other_end_follows` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1085-L1090)).

2. **Done command `--deletes trainworld/notes/T-5916-plan.md` fails `parseDeletes`:**
   [deletes.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/deletes.mjs#L23) matches `^##\s+Deletes\s*$` at [T-5916-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5916-plan.md#L236) and stops at the next `^#{1,6}\s` on line 239 (the inner `## Deletes` inside the code fence), yielding an empty spec (`the ## Deletes block lists no symbols, files or net lines`). Either drop the inner `## Deletes` / fence in `T-5916-plan.md` or point the done command at `trainworld/notes/T-5916.md`.

3. **Minor — `simple_split` parity in Step 5.1 (`choose_runs`):**
   When `route_on_track_in` runs `simple_split` and returns `Err(un)`, `un.runs` is post-split while `ld.runs` is pre-split. Step 5.1 calls `proposal(net, id, &ld)` while Step 2.3 sends `un` to `lay_line`; passing `&un` on `Err(un)` keeps pricing and commit aligned.

4. **Minor — fixture paths in Step 6 / Section 9:**
   `tests/scenes.rs:413` and `tests/util.rs:35` are at [wasm/tests/scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L413) and [wasm/tests/util.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/util.rs#L35).

### Verified clean
- **Readers:** `git grep` across `trainworld/sim/src/` matches Section 3 for `route_runs`, `route_on_track_in`/`route_on_track`, `route_existing_in`/`route_existing`, `plan_removal_ops`, `choose_runs`, `beats_choice`, `lay_line`, `write_cycle_runs`, `ensure_terminal_scissors`, and `run_line_turnbacks*`.
- **Allowlist:** All four done commands in Section 9 are allowed for a Gemini worker in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L140-L188).
- **Track rules:** Consistent with [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md) (R20, R30, R35, R36, R46, D1, D2); `net/propose.rs` `propose_cycle` resolves at [propose.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/propose.rs#L249).
