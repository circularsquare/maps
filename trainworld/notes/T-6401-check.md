VERDICT: simplest
Moving target clamping, cash checking, and sending into `setLineCars` ([world.ts:383-396](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L383-L396)) with `stepLineCars` as a thin wrapper, and extracting `carsCost` from `carShortfall` ([money.ts:53-60](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/money.ts#L53-L60)) so `LongerPlatforms` ([LineInspector.tsx:460-486](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L460-L486)) shares one owner for both train-length targeting and car pricing, eliminates both the 1-car bug and formula drift with no extra layers or worker queries.

2. edit time ok
`carsCost` does O(1) arithmetic on `moneyState` and `world.lineStats[id]` ([money.ts:54-58](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/money.ts#L54-L58)), replacing the O(1) inline formula in `LongerPlatforms` ([LineInspector.tsx:461-463](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L461-L463)). No new worker calls, loops, or whole-world scans.

3. derived state: none
`pendingCars` ([world.ts:374](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L374)) is unchanged; no new signals or cached state are introduced.

4. visible: as asked
Matches [TASKS.md:224-226](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L224-L226): Expand gives the asked car count and charges the price shown. No new controls or player text.

4b. limits: ok
No fixed speed or memory stop rules; no penalties, rules, or test limits removed.

5. gaps: one minor guard placement in `carsCost`
- Readers verified by `git grep`: `stepLineCars` ([world.ts:383](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L383), [LineInspector.tsx:39](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L39), [:427](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L427), [:435](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L435), [:485](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L485)), `carShortfall` ([money.ts:49](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/money.ts#L49), [:53](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/money.ts#L53), [:62](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/money.ts#L62)), `carBuyCheck` ([world.ts:366-368](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L366-L368), [:388](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L388)), `pendingCars` ([world.ts:374-375](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L374-L375), [:384](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L384), [LineInspector.tsx:418](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L418)), and `LongerPlatforms` ([LineInspector.tsx:445](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L445), [:453](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L453)) all match the plan; no test or `checks/` callers break.
- Done commands and fixture (`T-007-real-nyc.save`, typecheck, one game run, `gates.mjs --change fix`) match [CLAUDE.md:169](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L169).
- **Fix:** In [T-6401-plan.md:47-48](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6401-plan.md#L47-L48), put the `!(more > 0)` guard inside `carsCost` (returning `0`), not only in `carShortfall`; otherwise `carsCost(id, <= 0)` can return a positive pre-existing shortfall (`needed > owned` before `pay_owed_step` settles). Keep `carShortfall` gating only `m.mode === "sandbox"` and cash comparison, and keep `const m = moneyState.value;` in `LongerPlatforms` ([LineInspector.tsx:460](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L460)) so the hover stays reactive while `carsCost` uses `.peek()`.

CHECK: PASS WITH FIXES
