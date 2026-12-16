VERDICT: simplest
Four surgical cuts in [corridors.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.ts): distance filter before `carry` lookup (`:583-590`), per-call carry-on list per edge + allocation-free `carriesOn` (`:247-254`, `:918`), per-edge stamp arrays in `settle` alongside `fate` (`:912-947`), and deleting dead raw pair sums (`:122`, `:351-355`, `:458-477`, `:714-741`). No simpler model keeps output identical without changing fills (per-chain steady would change grouping/tie order).

2. edit time ok
Per-edge carry-on lists and settle stamps are allocated on first touch and dropped at the end of `steadyBeside`, matching `fateOf` ([corridors.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.ts#L912-L917)). Steps 1 and 4 remove work from every edit (`besideChanged`, `:389-482`). No whole-save scan or skipped cache.

3. derived state: none
All new lookup tables live for one `steadyBeside` call. One persistent copy is deleted: raw `made.sums` and `out.pair` on `BesideState` ([corridors.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.ts#L122), `:192`); pairs exist once, on `steadyBeside`'s output.

4. visible: as asked
Pure speedup with byte-identical posted first state (checked by SHA-256 on NYC and Tokyo, packing off and on) and unchanged incremental output. No visual, rule, or text changes.

4b. limits: ok
Stop rules compare against master's step-0 runs in the same session ([T-6269-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6269-plan.md#L91-L94)); step 0's 1/3 check (`:62-63`) is a profile-share premise check, not a fixed speed/memory limit. No penalty, rule, or test limit is removed.

5. gaps: two small plan fixes needed
- **Missed reader / typecheck break:** [corridors.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.test.ts#L53) types `seeing(b: Beside, ...)` and calls `seeing(raw, 53, 52)` at [corridors.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.test.ts#L72) on `besideSamples`' return value (`:49`). Because [tsconfig.json](file:///C:/Users/anita/projects/maps/trainworld/app/tsconfig.json#L19) includes `"src"`, dropping `pair` from `besideSamples`' return type will fail `npm run check --prefix trainworld/app` unless `seeing` is widened to the raw type (add `corridors.test.ts` to Readers and Production files). Also delete now-unused `KEY_M` ([corridors.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.ts#L786)) for `noUnusedLocals`. All other callers verified (`lineBands.ts:809-811`, `clockPost.ts:91`, `diagram/graph.ts:134`, `checks/diagram-saves.mjs:78`).
- **No-op done check:** [T-6269-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6269-plan.md#L150) lists `node trainworld/checks/diagram-saves.mjs`, but [diagram-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/diagram-saves.mjs#L1-L132) is an import-only helper ([INDEX.md](file:///C:/Users/anita/projects/maps/trainworld/checks/INDEX.md#L23)) that runs nothing on its own. Replace with a caller such as `node trainworld/checks/t2405-diagram-hidden.mjs nyc` (Node, no browser) or drop it.
- Fixtures (`resaved-nyc.save`, `resaved-tokyo.save`), scratch scripts (`laps.mjs`, `l3.mjs`), and `PACK_LINES` (`location.port === "8800"`, [lineBands.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineBands.ts#L25)) all exist and match. No new off-by-default setting; no edit pricing/charging touched.

6. goal P2 still untrue: this cut saves ~0.2-0.35 s of NYC's first map against a 6-7 s bench gap to v0.4.7.2 (and doesn't cover Tokyo/Belgrade loads or edits, or players' big saves); held by T-6269 (remaining `n.lines.slots` / rows / WASM `run_bends` cuts), T-6260, T-6595, T-6596 (and nobody yet for players' big saves beyond the three test saves).
goals: none further away

CHECK: PASS WITH FIXES
