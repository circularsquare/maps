VERDICT: simplest
rule: Adding a stop from a station or waypoint row in Edit stops puts it immediately after that row, before any waypoints that follow it; exceptions: none.
- In [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs) (`origin/claude/t-7783-a` lines 506-538), `put_stop_by_in` already receives `(r, hop, slot)` from `Circuit::gap_beside` ([circuit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/circuit.rs), `origin/claude/t-7783-a` lines 211-221) where `slot` is `None` beside a station. Resolving `None` to `0` (or the hop's waypoint count when `before` is true) inside `put_stop_by_in` and passing `Some(slot)` to `recut` / `insert_stop` removes the `update_runs` fallback branch and adds no state or repair. Leaving `gap_beside` and `via_slot` ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs), `origin/claude/t-7783-a` lines 244-248) unchanged keeps waypoint additions on R53 and avoids out-of-order waypoint search.

2. edit time ok
- Passing `Some(slot)` to `recut` ([ring.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ring.rs#L212-L240)) skips `net.added` and `passed_before`, and calling `Circuit::insert_stop` ([circuit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/circuit.rs#L284-L288)) instead of `update_runs` skips `place(...)`. Counting a single hop's waypoints when `before` is true walks one lap's entries and does not run from current UI calls ([ExactStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/ExactStops.tsx), `origin/claude/t-7783-a` line 132).

3. derived state: none
- No caches, tables, or copies are added; `put_stop_by_in` writes directly through `recut` and `Circuit::insert_stop`.

4. visible: as asked
- No UI, text, or control changes; station row `+` now matches D4 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L112)) and [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L358-L360).

5. limits: ok
- No fixed timing/memory stop rules, no removed penalties or refusals, and no changes to [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L112) (D4 is unchanged at 24 words). The simple-line guard (`d.exact || g.2.is_some()`) remains before slot resolution.

6. gaps: missing scene fixture name and 2-run stop instruction for the new closed-loop test case and game run.
- Readers/callers verified on `origin/claude/t-7783-a`: `gap_beside` is called only by `put_stop_by_in` and `via_slot`; `put_stop_by` is called only from `clockEdits.ts:503` and sim tests (no hover preview; `lineToolAhead.ts:23` returns `null` for `"station" in op`).
- Commands verified against [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210-L305) and [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L6): `agent_cargo.py test --full`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app src/game/exactRows.test.ts` (file exists), and `node trainworld/checks/gates.mjs --change fix` are all allowed and fit the sim/app-logic budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119-L121)).
- Test count: extends `waypoint_row_insertion` (already named on D4 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L112)), adding no unnamed track test.
- Fixes needed in [T-8147-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8147-plan.md#L35-L46):
  - Name `scenes::double_ring()` ([test-scenes.md](file:///C:/Users/anita/projects/maps/trainworld/docs/test-scenes.md#L40)) for the closed exact lap test case at line 35.
  - For the Edit stops game run at line 46, name the scene/save fixture to use or include `"if it doesn't reproduce in 2 runs, stop and report the shape you need"`.
  - Minor line-ref drift on master: [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1822-L1823) (plan cites `1820-1821`).

## Goals
- Head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L358) names no `GOALS.md` goal id.
- goals: none further away (checked all sections of [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md); enforcing D4 on stop insertion affects neither Track 4 nor Track 9).

CHECK: PASS WITH FIXES
