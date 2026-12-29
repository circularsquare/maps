VERDICT: simplest

1. Storing `stop_s: Option<u32>` on `RunStop` ([runs.rs]) is the simplest model: stops are already per-run, survive platform moves/reroutes/swaps, drop on removal, and serialize in `LRS1` ([late.rs]) with absent bit 64 decoding as `None` (no old-save fallback or lookup table to repair).
   rule: In Exact, a train stands at each stop for at least the larger of its train type's normal dwell and the stop time you set, with passing waits added on top; exceptions: reversals keep turnaround time instead of stop time (keep — otherwise reversals lose R28 turnaround), waypoints/passed stations/buses/ferries/cable cars have no stop time (keep — they do not stand or do not have Exact), and the proposed platform upper limit (plan:38,40) is still unsettled (drop or settle before landing 3).

2. edit time risk: [T-8314-plan.md] asks to rebuild only the edited line and affected services, but does not name a dedicated `Op` or require `op_lines` ([ops.rs]) to return `Some(vec![id])` (falling back to `Op::Line` clears `settle_scope` and re-routes/settles broadly). It also asks for "a large-save comparison" ([T-8314-plan.md]) without naming `edit-work.mjs` or a budget row.

3. derived state: none. Only existing derived fields (`LineSvc`/`Run`, `Capacity` platform occupancy in [capacity.rs]) and existing reuse keys ([build.rs], [timing.rs], [gap_pass.rs]) are updated; also update `timed` in [settle.rs] (`was.stand != now.stand`) so `FirstCome` sees changed per-stop stands on shared track.

4. visible: showing an upper bound on the stop-time input ([T-8314-plan.md]) and enforcing an upper limit whose interaction with later departure edits is unresolved ([T-8314-plan.md]) were not in the player-facing text Anita approved ([T-8314-design.md], [L60]); that part waits for her yes while the rest builds.

5. limits: [T-8314-plan.md] says to rewrite R95 ("Clarify R95's configurable minimum") without giving the exact sentence to check against the 30-word limit in `checks/track-rules.mjs` (currently 22 words at [track-rules.md], and a row rewrite needs Anita's `--rules-ok` per [track-rules.md]). No fixed speed/memory stop rule or removed refusal.

6. gaps:
   - **Callers & missing Production files:**
     - [copy.rs] pastes lines in Simple mode (it does not copy `line_daily`) using `RunStop { node, serves, ..*s }`, which would leak `stop_s` onto pasted Simple lines unless cleared.
     - [plats_tests.rs] constructs `RunStop` without `..` and will fail to compile.
     - `close_stand(r).min(TURN_MIN_S)` in [service.rs] ([L1399]), [timing.rs] ([L652], [L877]), [gap_pass.rs], and [move_train.rs] caps a continuing end's stand to 60 s instead of honoring a longer player `stop_s`.
     - Missing from Production files ([T-8314-plan.md]): `gap_pass.rs` (cited at L51), `circuit.rs` (cited at L21), [snapshot.rs] (exports `dwell_s` that [clockDemand.ts] reads for `onS`), `wasm/copy.rs`, and `world/settle.rs`.
   - **Unlanded dependency:** [T-8314-plan.md] requires T-8203's stored `Network::mode`, but T-8203 is not on master ([TASKS.md]) and is not in T-8314's `{waits:...}` ([TASKS.md]).
   - **Track-rules test cap:** [T-8314-plan.md] adds 7 new Rust tests under `sim/src/track/`, but 9 of the 11 rows named at L103 (`R18, R49, R44, R24, R25, R67, R28, R35, R102`) already have 5 tests in [track-rules.md], leaving only 3 open slots (`R71`: 1, `R95`: 2) and naming no tests to merge/delete. The 2 new app tests (L106) omit their `.test.ts` file path and the `docs/` heading their comments will cite.
   - **Commands, budget, master result & fixture:** [T-8314-plan.md] does not spell out exact worker commands to verify against [worker_allowlist.py], omits the changelog `--area`, omits the task's budget row ([CLAUDE.md]), gives no master result for any existing game check, and names neither a fixture from [test-scenes.md] nor the "if it doesn't reproduce in 2 runs, stop and report the shape you need" instruction. (Verified on master: [BASE] is 59 + 69 `.level` files = 128, so +1 gives 129.)

## Goals

- No goal tag on T-8314 ([TASKS.md]).
- goals: none further away ([GOALS.md]).

CHECK: PASS WITH FIXES
