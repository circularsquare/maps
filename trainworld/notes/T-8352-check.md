VERDICT: simplest

1. Storing `finalize_line_crossovers` (cleanup + build) as an off-history `Back` (`HistoryMode::Off { with_edit: true }`) reuses the existing follow-up mechanism in [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L192-L298) with no second model or fallback. (Within it, storing one `charge: f64` on `Back` and pricing `make_again` with `partial_cost` is simpler than per-crossover `crossover_built_parts`, and fixes Gap 2 below.)
   - rule: Ctrl+Z takes back your last edit along with any automatic crossover built only for it (returning its price), while keeping crossovers still needed by earlier edits; exceptions: Construct or any other paid edit you make yourself still clears undo, as today (keep — paid edits remain final).

2. edit time ok
   - Leaving Edit stops does the same work as master; undo/redo only touches crossovers built since the last edit. Pricing kept crossovers in `make_again` via `net.partial_cost(&edges, &nodes)` on the crossover edges and their endpoints is O(crossovers) with no whole-world scan.

3. derived state: none
   - The paid construction charge sits on the `Back` entry and is dropped with it; no cache or table needs refreshing after edits. Pricing uses `EditPrice::Replacement(0)` / `partial_cost` rather than a second formula.

4. visible: as asked
   - Refunding the crossover price on undo is already being asked of Anita per the brief; no other unasked visible changes.

5. limits: ok
   - No fixed speed/memory stop rules, no penalties/rules/refusals loosened, and no track rule rows added or changed (0 words). Note: [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1922) is already 1,922 lines on master (78 under the 2,000-line gate), so the plan's "~60 lines" budget is tight.

6. gaps:
   - **`redo` discards `again` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L246-L272)):** When `redo == true`, off-history `Back`s pushed onto `undo` *after* the undo (above `base`) are popped and undone into `again`, then line 271 only replays `after` and drops `again`. Repro: `E1` lays planned `X1` -> `E2` -> Ctrl+Z (undoes `E2`, `redo` has `after = []`) -> Stop editing (`finalize_line_crossovers` builds `X1` onto `undo` without clearing `redo`) -> Ctrl+Y (redo `E2`): `F1(build X1)` is popped, unbuilt, refunded, and discarded, leaving `X1` unbuilt and the line broken. Fix: on redo, also replay any crossover builds from `again` that still stand planned after `after`.
   - **`crossover_built_parts(xo).0` loses money on shared junctions ([costs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/costs.rs#L451-L463)):** `crossover_built_parts` checks `priced_ends(n, |e| e != i && edge_built[e]) < 3` on the post-build network. If `finalize_line_crossovers` builds two crossovers sharing a junction node `n` in one batch, both see `>= 3` and *neither* includes `n`'s junction cost, permanently losing that money on undo. Fix: store the exact `charge: f64` paid on `Back` (subtract on pop), and in `make_again` price the kept crossover batch via `net.partial_cost(&edges, &nodes)` (deduped) before/after and store that exact `charge` on the new `Back`.
   - **Recycled edge IDs and stale `EdgeData` in `make_again` ([store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L456-L461), [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L319-L331)):** `alloc_edge` recycles freed IDs, and an edit `E2` can alter a planned crossover's `EdgeData` (e.g., `way`). Checking only `xo` + planned can match a different edge, overwrite post-undo `EdgeData` with `E2`'s snapshot, or silently fail `commit_recorded` at line 326. Fix: check crossover identity `(xo, edge_a, edge_b, end[0])` and rebuild `Op::Edge` from current `self.net.edge_data(xo)` with `built = true` and `tracks.all_built()`.
   - **Missed `charge > 0` / `build > 0` assumptions in app:**
     - [clockShares.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockShares.ts#L42) (`!(msg.charge > 0)`) and [regionMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/regionMoney.ts#L81-L86) (`e?.built && !x?.built`): negative undo refunds never send `chargeShares`, leaking `heldCharges` and leaving the refund in unassigned `""` while the city/region still shows the construction spend.
     - [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L820): must check `charge !== 0 || tc !== 0` (if a refund equals trains bought, `charge === 0` while `build = -X, trains = +X`); also check line 868 (`if (charge > 0) saves.due = true`).
     - [clockWord.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockWord.ts#L57) (`Math.max(0, charge)` clamps negative undo charge) and [MoneyHistory.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/MoneyHistory.tsx#L220-L225) (`oneOff(e) > 0` and `e.build > 0` hide negative construction in tooltips; check bar chart behavior with negative `oneOff`).
   - **Plan command, budget, and fixture details:**
     - `agent_cargo.py test finalize` matches 0 `#[test]` functions (only a non-`#[test]` helper in [tram_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tram_tests.rs#L1248)); use `t6340_built_automatic_crossover_moves_charged_as_new` ([reach_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/reach_tests.rs#L267)).
     - `Budget row "Edit speed"` ([T-8352-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8352-plan.md#L58)) does not fit (no `edit-work.mjs` needed; use "App logic" + Rust tests).
     - The game run ([T-8352-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8352-plan.md#L35)) names no scene library fixture and omits `"if it doesn't reproduce in 2 runs, stop and report the shape you need"`.

## Goals
- T-8352 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L466)) has no goal tag in its head.
- goals: none further away

CHECK: PASS WITH FIXES
