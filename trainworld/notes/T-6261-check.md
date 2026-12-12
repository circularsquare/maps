VERDICT: simplest
`besideChanged` ([corridors.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.ts#L368-L453)) already checks `pts`, `ends`, and `changes.has` for every edge and builds `fresh` and `gone`. Reporting `fresh` in `Beside.remade` makes `besideSamples` the single owner of what changed for `steadyBeside`, letting `steadyBeside` drop its `changed` parameter and `C.add` loop ([corridors.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.ts#L733-L738), [lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L801)). All non-`besideChanged` paths in `besideSamples` already return `remade: []` only when nothing changed (`:299-302`) or `remade: null` for a whole pass (`:330`).

2. edit time ok
Removes the per-edit scan of every moved line's whole route (`delta.moved.edges`) through `steadyBeside`'s `C -> C1 -> N -> R -> ownOf` expansion ([corridors.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.ts#L738-L838), [lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L800-L801)). Adding `fresh.keys()` to `out.remade` is O(|fresh|) on data already computed, and `lineBands.ts:915-926` reads `steadyBeside`'s filtered `S.out.remade` ([corridors.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.ts#L1084-L1091)).

3. derived state: none
No new cache or field is added; `Beside.remade` ([corridors.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.ts#L47)) and `Steady` ([corridors.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.ts#L697-L711)) already exist.

4. visible: as asked
Drawn lines and ribbons are unchanged (checked by `?patch=check` and `asWhole` in [corridors.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.test.ts#L83-L93)); edits that reroute long lines show up sooner ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L170-L172)).

4b. limits: end-check stop rule compares against fixed numbers from prior probe notes (`0.67-1.0 s`) instead of master in the same run
[T-6261-plan2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6261-plan2.md#L82-L84) checks `b.corridors` against "master's ... `0.67-1.0 s` `b.corridors` from the probe notes". Step 1 already runs the probe on the unmodified tree before any edit ([T-6261-plan2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6261-plan2.md#L20-L22)); record Step 1's `b.corridors` as the same-run master baseline and compare against that. No penalty, rule, or test limit is removed.

5. gaps: three small fixes (one `unpair` hazard to keep explicit, two minor plan errata)
- **`besideChanged` `unpair` hazard ([corridors.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.ts#L440-L451)):** `fresh.keys()` must be merged into `out.remade` at `:451` only, **not** into `touched` at `:440`; an edge in `fresh` that entered `remake` (so `oldSums.has(f)` is true) but kept its old `samples` (so absent from `remade`) would otherwise be unpaired at `:442` and never restored by `putPair` at `:450`.
- **Readers table:** `steadyBeside`, `Beside.remade`, and `besideIn` readers match `git grep`. One unaffected no-`changes` `besideSamples` reader is missing from the table: [diagram-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/diagram-saves.mjs#L78).
- **Minor errata:** five `steadyBeside` calls in [corridors.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.test.ts#L77-L151) pass `changed` (`:77, :100, :117, :150, :151`), not six; `reach` becomes (rather than stays) the 5th parameter ([corridors.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.ts#L733)). Done command, case 10 fixture (edges 60, 61, 70, 71, 72 remain intact after case 9 deletes 62), and pricing/charging (untouched) are clean.

CHECK: PASS WITH FIXES
