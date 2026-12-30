VERDICT: simplest

1. Simplest model: one static `QUOTE_KINDS` map inside [Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx) replaces `KINDS`, `NOUN`, `NOT_TRACK`, `rowName`, and `KindRows`'s inline list ([Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L38-L83), [Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L369-L394)), with no second model or fallback kept beside it.
   rule: Every price row included in the blueprint total appears in the Cost breakdown under its kind's heading (and in By kind), so the rows add up to the total; exceptions: a waiting room upgrade on a planned port or bus station shows only under By kind (keep — the simulation aggregates all station upgrades into one row at [costs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/costs.rs#L181-L184), so splitting it would touch Rust/WASM for a rare case).

   **Plan vs finding ([code-health-2026-12-29-game.md](file:///C:/Users/anita/projects/maps/trainworld/notes/code-health-2026-12-29-game.md#L28-L36)):**
   - **No new `blueprintQuote.ts` file:** plan is right. [Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx) is 510 lines and none of the replaced symbols are exported or used elsewhere.
   - **Line count (-10 vs -35):** plan is right. `rowTip` ([Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L94-L162), 69 lines) keeps its price-factor branches; the replaced code is ~47 lines, so net reduction is ~10 lines, not ~35.
   - **Showing kinds 12, 13, 14, 17 now without waiting for Anita's yes:** plan is right. [ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L63-L70) already promises ports, boats, and ferry routes as kind rows and that parts plus kind rows add to the total, and [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L484-L486) asks for every price kind to be shown.
   - **Omitting kind 6 (terrain):** plan is right. Verified in [costs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/costs.rs#L48-L260) and [money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L497) that kind 6 is never emitted.
   - **Tram car hover noun (`"tram car"` -> `"car"`):** plan is right. `"tram car"` at [Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L59) matches no select branch in [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L318-L319) and falls back to `"item"` / `"Items"`.

2. edit time ok
   Pure UI rendering over the already-quoted `BlueprintItem[]` when Cost breakdown is open; no sim, worker, or edit-path changes.

3. derived state: none
   `QUOTE_KINDS` is a static lookup table; `KindRows` groups the simulation's already-priced `BlueprintItem[]` directly without caching or re-pricing.

4. visible: as asked
   Fixes the four missing quote kinds promised by [ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L63-L70) and the broken tram car hover noun; new heading strings (`Bus stations`, `Ports`, `Boats`, `Ferry routes`) go in the report's string review list per [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L34).

5. limits: ok
   No fixed speed/memory thresholds, no removed penalties, refusals, or test limits, and no track rule changes.

6. gaps: none
   - Readers: `KINDS`, `NOUN`, `NOT_TRACK`, `rowName`, `KindRows` are private to [Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx); leaving `blueprint.kindTerrain` in [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L276) does not fail [i18n.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/i18n.mjs#L114-L122).
   - Claims & commands: verified `blueprintParts` excludes ports and bus stations ([blueprintStretches.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintStretches.ts#L68)), `ferry_tests.rs` and `fleet_tests.rs` cover the sim rows ([ferry_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/ferry_tests.rs#L48-L62), [fleet_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/fleet_tests.rs#L464-L466)), and all commands (`npm run check --prefix trainworld/app`, `node trainworld/checks/i18n.mjs`, `changelog.py add ... --area bug --fix`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L295-L506) and [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L60) and fit the UI/App logic budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118-L119)). Minor note: kind `12` is already in `NOT_TRACK` at [Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L394), so only `17` is newly added to `apart` (the resulting set is identical).
   - No new tests, no existing game checks, no off-by-default settings, and no post-edit pricing changes.

## Goals

- No goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L484).
- goals: none further away

CHECK: PASS
