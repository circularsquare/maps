VERDICT: simplest

1. **Simpler model & rule**
   - Reuses the existing `MidRun::UntilClosed` (`trainworld/sim/src/track/wasm/turns.rs:109, 849`) and `MidPieces::Anywhere` (`trainworld/sim/src/track/net/cycle.rs:1221`) paths instead of adding a new mode, pass, or fallback. Only `wasm/saves.rs:328, 369` call `mend_old_cycles`, and only `mend_old_cycles` calls `mend_cycles` (`wasm/mend.rs:66, 88, 108`).
   - rule: A line with no round trip gets the crossovers it needs wherever a train may change tracks or reverse: at stops, junctions and track ends; exceptions:
     - A line that already has a round trip gets none laid automatically by this rule — **keep** (players would otherwise get unasked-for crossovers; matches D1).
     - On loading an old save, the first repair stays on the line's own track and only the second try after joins settle looks everywhere — **keep** (avoids changing routes of lines the first repair already fixes).
     - Auto-build off: a drawn line gets an offer instead of laying automatically — **keep** (otherwise the Auto-build setting stops meaning anything).

2. **Edit time**
   - edit time ok
   - `mend_old_cycles` runs only on old-save loads (`trainworld/sim/src/track/wasm/saves.rs:328, 369`). In play (`wasm/turns.rs:849`), `propose_cands` switches `cands.mid` to `MidPieces::Nowhere` as soon as a cycle closes on existing track (`wasm/turns.rs:120, 687-689`), so `net/cycle.rs:1204` only adds candidates at sparse bare track ends (`net.turn_end(n)` at `net/cycle.rs:1199`) when a line has no round trip or during `check_detour_offer` (`wasm/detour.rs:99, 110`, gated on a changed multi-track hop at `:92`), reusing the per-pass `room`/`turn_room` caches (`net/propose.rs:232, 286`).

3. **Derived state**
   - derived state: none
   - No new cache, table, field, or stored state is added.

4. **Visible extras**
   - visible: as asked
   - T-7503 fixes stopped 0.4 lines with free crossovers on the save update card (Anita 12-22), and T-7460's goal in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L690-L693) explicitly covers "new or loaded". The detour offer (`wasm/detour.rs:99, 110`) suggesting bare-end crossovers after an edit is consistency with the same rule and never lays automatically.

5. **Limits**
   - limits: ok
   - No fixed speed or memory stop rule (compares against T-7501's build in the same run, [T-7503-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7503-plan.md#L101-L112)), no penalty/refusal/test limit removed, and no track rule row added or rewritten.

6. **Gaps**
   - gaps: three fixes needed before launch:
     1. **Unverified/missing check commands:** T-7491's survey tool is not on master (`git ls-files` finds none) and T-7491 is not listed in `## Order` ([T-7503-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7503-plan.md#L73-L80)). Per [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L13-L14), a worker cannot run a script from another worktree (`t7491`). Neither the survey command nor the C01/C08/S31 comparison command against T-7501's build (which will be master by then) is named. Fix: either add T-7491 to `## Order` and name the exact allowlisted commands, or have the orchestrator stage/run the survey and specify the exact work-count command against master. (The other checks—`agent_cargo.py test --full`, `agent_cargo.py wasm`, `node trainworld/checks/held-saves.mjs --landing` with master's result noted, and `node trainworld/checks/gates.mjs --change fix`—are allowlisted and within the `Trip figures, sim` + load-path budget.)
     2. **Rule citation slip:** [T-7503-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7503-plan.md#L11) states "R63 covers junctions", but R63 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L147) is about dropped crossovers not being re-laid (it only holds `t7401` tests because D1 is full at 5). Listing the new bare-end test under R63 still passes `checks/track-rules.mjs` (4 → 5 tests; R27 and D1 are full at 5), so just fix the prose claim at line 11.
     3. **Bookkeeping ownership:** [T-7503-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7503-plan.md#L104) tells the worker to update rows 3 and 7 of [old-saves-0.5.md](file:///C:/Users/anita/projects/maps/trainworld/notes/old-saves-0.5.md#L4-L6), which says the orchestrator updates it at landing with the commit SHA. Note that the worker reports the results and the orchestrator updates the table.
   - Checked and ok: `set_load_level(OLD_CYCLES)` sets both `cycle_lenient` and `conns_old` (`OLD_CYCLES = 73 < STORED_JOINS_LEVEL = 94`, [save.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save.rs#L467-L522)); `load_changes()` reports `mend.laid` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L440-L445)); `held-saves.mjs --landing` master result is stated; 2-run stop instruction is present ([T-7503-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7503-plan.md#L95)); no off-by-default setting; no post-edit step bypassing pricing.

## Goals

- Neither [T-7503](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L718) nor [T-7460](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L690) carries a goal tag in its head line.
- goals: none further away

CHECK: PASS WITH FIXES
