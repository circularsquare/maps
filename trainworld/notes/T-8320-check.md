VERDICT: simplest

1. **Simpler model & rule:** `VERDICT: simplest`
   - Storing clicks as `K_STOP` (bit 16) on `BusRoute::kinds` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L33-L39)) on Auto and in `BusRoute::hand` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L321)) on Manual, while deleting `hand_kept` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L324)), leaves one stored place per mode with no old-save fallback or parallel model.
   - `rule: A bus stop is where you put it, and changing a game-placed stop switches the line to Manual keeping every other stop; exceptions: on Auto a gap of 800 m or more between marks gets a stop about every 400 m (keep: two far clicks still make a whole line), two marks within 50 m merge into one stop (keep: matches HAND_GAP_M), a loop keeps at least one stop between its ends (keep: T-3123), and old lines' unmarked points stay bends so their stops don't move (keep: Saves 1).`

2. **Edit time:** `edit time ok`
   - Adding `K_STOP` points to `fixed` in `plan_by` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L1337-L1455)) is one linear pass over the edited line's own points; `set_bus_hand`, `set_bus_route` (with `off`), and `remove_bus_stop` each plan only the edited line once.
   - `deletePick` ([toolDelete.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolDelete.ts#L110-L115)) already calls `buses.stopAt`, which already returns `{ line, end, id }` ([busLayer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busLayer.ts#L1347-L1360)).

3. **Derived state:** `derived state: none`
   - `K_STOP` is primary player input; `hand_kept` (previously synced across redraws and station deletions) is removed. `bus_quote` ([wasm/bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus.rs#L608)) takes the same `off` list as `set_bus_route`, so preview and edit call the same sim rule.

4. **Visible extras & controls:** `visible: as asked` / `controls: Delete all stops except the ends = Edit stops (BusInspector.tsx, button.btn.text)`
   - All six design changes and the "Delete all stops except the ends" button match Anita's 01-01 approval in [T-8320-design.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8320-design.md#L48-L73) and [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L337-L346); the unasked right-click side toggle is kept out.
   - The new button copies `Edit stops` ([BusInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/BusInspector.tsx#L527)).

5. **Limits & refusals:** `limits: ok`
   - No fixed speed/memory stop rule, no loosened track refusal, and no track rule rows added or rewritten.

6. **Gaps:** `gaps: five small fixes needed before launch`
   - **Unnamed track tests gate (`wasm/bus_tests.rs`):** `checks/gates.mjs` ([gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L211-L222), [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L159-L173)) counts `#[test]` functions in `sim/src/track/**/*.rs` — explicitly including bus tests — and refuses any landing that raises the count of tests unnamed in `docs/track-rules.md`. Landings A, B, C, and E must name which existing `#[test]` functions in [bus_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus_tests.rs) they extend (e.g., `stops_by_hand_clear_the_automatic_ones_and_keep_through_undo_a_redraw_and_a_save` at L385 for A) rather than adding new top-level `#[test]` functions.
   - **Missed callers of changed WASM/app entry points:**
     - `set_bus_route` is called directly by [incremental-state-rows.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/incremental-state-rows.mjs#L267) (will break in C if `off` is a required WASM parameter without updating it), plus ~35 Rust test calls across `bus_tests.rs`, `loop_tests.rs`, `keeps_tests.rs`, and `inactive_tests.rs`.
     - `set_bus_hand` has 36 Rust test call sites across `bus_tests.rs`, `loop_tests.rs`, `keeps_tests.rs`, and `inactive_tests.rs`; [bus_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus_tests.rs#L373-L382) and [bus_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus_tests.rs#L399-L475) assert the old empty-start and `hand_kept` restore behaviour and need updating in A.
     - `bus_quote` is wired through [clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L780-L781) and [clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L134) (missing from Production files), plus 6 calls in `bus_tests.rs`.
     - The Delete key on a selected bus stop (Landing E) lives in [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L1086-L1105) (missing from Production files).
   - **Typecheck omitted for A and E:** [T-8320-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8320-plan.md#L46) lists typecheck only for B, C, and D, though A (`BusInspector.tsx`, `protocolEdits.ts`, `clockEdits.ts`, `busAhead.ts`) and E (`toolDelete.ts`, `remove.ts`, `main.ts`) edit TypeScript too.
   - **Belgrade & Sao Paulo save check in B:** [player-saves.json](file:///C:/Users/anita/projects/maps/trainworld/checks/player-saves.json) holds `player-typical.save` and `player-big.save`, not Belgrade or Sao Paulo (which live under `artifacts/trainworld/perfbench/saves/`, see [test-scenes.md](file:///C:/Users/anita/projects/maps/trainworld/docs/test-scenes.md#L67) and [perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs#L93)). Name the exact save paths and command (or confirm the worker runs a scratch check against them) so B's worker isn't hunting for them.
   - **Fixture instruction:** Name the existing `bus_tests.rs` helper/test to extend (and for game runs, include the "if it doesn't reproduce in 2 runs, stop and report the shape you need" rule if applicable). All other readers (`hand_kept`, `K_*`, `busAhead.ts`), allowlist commands (`agent_cargo.py test --full`), and pricing/charging paths check out.

## Goals
- No `{goal:...}` tag on T-8320 or T-8727 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L337-L346).
- `goals: none further away`

## Specific questions
- **Existing bus lines keep their stops and routes exactly:** Yes. Old lines have no `K_STOP` bit in `kinds`, and `plan_by` only rounds down gaps beside a `K_STOP` mark ([T-8320-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8320-plan.md#L13)), leaving existing lines' `fixed` stops and `round()` spacing ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L1449)) identical to master. `sim/save-levels/T-8320.level` prevents older builds from silently losing `K_STOP` bits.
- **One rule without a second list to keep in sync:** Yes. Auto stores clicked stops only as `K_STOP` on `kinds`; Manual stores stops only in `hand` (clearing `K_STOP` on conversion/redraw); `hand_kept` is deleted, and `off` in C/D is a transient edit/quote argument, not stored state.
- **Landings A to E independent enough to ship apart:** Yes. A ships alone; E depends only on A; B -> C -> D build sequentially on `busDraw.ts` and each leaves a complete, shippable player improvement.

CHECK: PASS WITH FIXES
