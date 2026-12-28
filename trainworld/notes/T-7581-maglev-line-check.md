VERDICT: simplest

1. Reusing `F_MAGLEV` on line strokes, sharing `STROKE_VS`'s high-speed middle branch (`u_kind == 1`), and replacing `fast: boolean` in `diagram/` with a 3-way middle kind adds no second model, no new shader uniform/varying/pass, and no fallback path. Holds identically for either middle color Anita picks (darkened line color or gray).
   rule: A maglev line is drawn like a high-speed line with a different-colored middle that fades out as double tracks part; exceptions: none.
   T-7911 landing 1 compatibility: **holds cleanly**. [T-7911-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7911-plan.md#L124) (and [L168](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7911-plan.md#L168)) only touches `lineTail`/`rowWays` in [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L832-L840) and [L1141-L1143](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1141-L1143), completely disjoint from `strokeFlags` ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L882-L887)).

2. edit time ok
   Only sets an existing flag bit in `strokeFlags` ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L882-L887)) and `aheadStrokes` ([lineAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineAhead.ts#L97)), branches in `STROKE_VS` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L704-L718)), and carries a 3-way value where `fast` already lives in `diagram/`.

3. derived state: none
   `F_MAGLEV` is written where line strokes are already built and in `lineAhead.ts`; the schematic middle kind is computed in `diagramGraph` ([graph.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/graph.ts#L373)) alongside `tram` and `oneWay`.

4. visible: as asked
   Matches Anita's 12-28 request and T-8180's goal ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L274-L276)) once she picks the middle's color; no new player text or unasked UI.

5. limits: ok
   No fixed speed/memory stop rule, no removed penalty/refusal/test limit, no track rule row changes. The one changed assertion in [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L682) (`[F_MAGLEV, 1, 0]` -> `[F_MAGLEV, 1, F_MAGLEV]`) is named and approved in [T-7581-maglev-line-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7581-maglev-line-plan.md#L66-L67).

6. gaps: 3 fixes needed before launch
   - **`shonei-server` rejects `f: 2` in shared schematics:** [shared.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/shared.ts#L1) implements the server-validated v1 drawing format (`f?: 1`, [L12](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/shared.ts#L12)); per [T-2887.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-2887.md#L215), `shonei-server` refuses line flag values other than `0` or `1`. Emitting `f: 2` in `encodeShared` ([shared.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/shared.ts#L67)) without updating and deploying `shonei-server` first will break Community sharing for any network with a maglev line. Either omit `f` for maglev in `encodeShared` until a named `shonei-server` follow-up deploys, or explicitly sequence the server change before this lands.
   - **No schematic unit test file exists on master:** The plan cites "the schematic's" test ([T-7581-maglev-line-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7581-maglev-line-plan.md#L69), [L81](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7581-maglev-line-plan.md#L81)), but `app/src/diagram/` has no `.test.ts` file. Name the new test file to create (e.g. `app/src/diagram/graph.test.ts`) and the docs heading its comment will cite ([ui-diagram.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-diagram.md#L69) "The drawing").
   - **Missing explicit done commands:** Add the worker's allowlisted commands ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210), [L301](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L301), [L495-L506](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L495-L506)): `npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app src/map/strokeWidth.test.ts` (plus the new schematic test), `node trainworld/checks/play.mjs ...`, and `node trainworld/checks/gates.mjs --change feature`.
   - *(Minor notes, no blocker)*: `pick.ts:207` also reads `lookWidth(flags)` ([pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L207), unaffected since `lookWidth(F_MAGLEV)` stays `1`); cable (`F_CABLE`) is already on master ([networkTypes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkTypes.ts#L68), [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L886)); [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L144) has the maglev bullet ready to extend.

## Goals
No goal id in T-8180's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L274)).
goals: none further away

CHECK: PASS WITH FIXES
