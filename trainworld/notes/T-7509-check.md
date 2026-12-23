VERDICT: simplest

1. Replacing the "first bundle wins" skip in [order.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/order.rs#L645-L648) (`carry_one`) with a per-place count of lines per zoom-15 bundle fixes the wrong pick in place (~15 lines, 1 production function), with no new layout, stored field, app/shader change, or old-model fallback.
   rule: Lines in a bundle keep one order at every zoom until the bundle opens onto each line's own tracks; exceptions: none (a line with tracks on both sides of another splitting when the bundle opens, and its far copy sliding across as it joins, follow directly from where the tracks lie).

2. edit time ok
   `carry_one` runs per sample `j` of a zoom-14/13 bundle ([order.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/order.rs#L622-L673), called from [mod.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/mod.rs#L183)); counting distinct lines per zoom-15 bundle across `run.hits[j]` touches only that sample's hits (no whole-world scan, cache skip, or whole-save work).

3. derived state: none
   The per-place zoom-15 bundle counts live on the stack inside `carry_one` ([order.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/order.rs#L629-L671)) and are discarded after each place.

4. visible: as asked
   Fixes Reduta's zoom 12–13 order to match 14–15 (her 12-22 report on T-7513/T-7509) and leaves the "drawn once at 14.5" question for Anita without building it.

5. limits: ok
   Stop rules ([T-7509-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7509-plan.md#L75), [L79](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7509-plan.md#L79), [L92](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7509-plan.md#L92)) check layout/side-change counts against master's figures, not fixed speed or memory numbers. No penalty, rule, test limit, or refusal is removed or loosened, and no [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md) row is added or edited (drawing rules live in [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L274)).

6. gaps: three small execution/claim fixes needed before launch:
   - **Warsaw save path and `shoot.mjs` copy**: Step 1 ([T-7509-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7509-plan.md#L78)) does not name the Warsaw save path (`artifacts/trainworld/scratch/t7513/warsaw.save`), and Proof ([L94](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7509-plan.md#L94)) writes `scratch/t7513/shoot.mjs` instead of `artifacts/trainworld/scratch/t7513/shoot.mjs`. Also [shoot.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7513/shoot.mjs#L11) loads `join(HERE, 'warsaw.save')`, so copying only `shoot.mjs` into the worker's scratch folder will fail unless `warsaw.save` is copied beside it or its path is updated.
   - **Before/after shots vs. one Warsaw game run**: Proof ([L94-L95](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7509-plan.md#L94-L95)) asks for Reduta at `12, 13, 13.5, 14, 15 and 16, before and after` (noting `before` is missing at 13.5 and 16) while budgeting `one Warsaw game run`. Taking `before` at 13.5 and 16 needs a second game run before building the new WASM (or make 13.5 and 16 after-only, and note `agent_cargo.py wasm` before the game run).
   - **T-7523 comment not on master**: Step 4 ([L86](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7509-plan.md#L86)) says "Reword its T-7523 comment to what step 1 found", but `places_real_save_settled_lines_dont_overlap` on master ([places_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/places_tests.rs#L1969-L2036)) has no T-7523 comment (depends on T-7513 landing first; note "if present after T-7513").
   - Verified ok: `carry_one` has one caller (`carry_order` at [order.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/order.rs#L619) <- `Laid::settle` at [mod.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/mod.rs#L183)); [places_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/places_tests.rs) is exempt under `UNKEYED` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L154)); [warsaw-line-6-over-5-z14.5.png](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7478/shots/warsaw-line-6-over-5-z14.5.png) and [places_warsaw_line_between_another_ones_tracks_is_beside_it](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/places_tests.rs#L2281-L2295) exist; all worker commands (`agent_cargo.py test`/`wasm`, `node <scratch>/shoot.mjs`, `gates.mjs`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L277-L335); no off-by-default Rust code path (the Rust suite tests `places/` directly) and no edit pricing touched.

## Goals
- T-7509 has no `{goal:...}` tag in its [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L529-L532) head line (its work serves L3 in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L31); L3 stays held by T-7453, T-7461, T-7467, T-7513, T-7516, T-7523 and T-7509's open Anita question).
- goals: none further away

CHECK: PASS WITH FIXES
