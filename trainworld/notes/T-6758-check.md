VERDICT: simplest
Exposing the 16 existing module bindings on `window.tw` ([main.ts:1145-1184](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L1145-L1184), already present in both dev and production builds under `?debug=1` at [main.ts:1032](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L1032)) and switching the 10 `/src/` dynamic imports in `checks/lib.mjs`, `checks/lib/reads.mjs`, and `tools/edit_bench.mjs` gives one code path for Vite and `--dist` without duplicating module state or putting harness logic into the app. All 16 exports exist with those exact names and none clash in `main.ts`.

2. edit time ok
Only adds property references to `window.tw` inside `if (DEBUG)` ([main.ts:1032](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L1032)). Nothing runs on edits, previews, or trials; harness reads run only when invoked by a check or `edit_bench`.

3. derived state: none
Every added `window.tw` entry points directly to the same module binding (function, constant, or signal) that the removed `import('/src/...')` calls read.

4. visible: as asked
`window.tw` is only populated under `?debug=1` ([main.ts:1032](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L1032)); no UI, player text, or changelog item changes.

4b. limits: ok
The stop rule ([T-6758-plan.md:98-100](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6758-plan.md#L98-L100)) checks functional output only and compares any off-track point against master on Vite in the same session; no fixed speed/memory threshold, penalty, rule, or test limit is removed.

5. gaps: one ordering fix in `edit_bench.mjs`
- `dismissLoadDialogs(g.page)` runs at [edit_bench.mjs:1196](file:///C:/Users/anita/projects/maps/trainworld/tools/edit_bench.mjs#L1196), between `openGame` (`:1190`) and `play(...)` (`:1209`). Once `dismissLoadDialogs` drops its `try/catch` and reads `window.tw.startup.value` directly ([lib.mjs:144-150](file:///C:/Users/anita/projects/maps/trainworld/checks/lib.mjs#L144-L150)), the `window.tw.slotLines` guard ([T-6758-plan.md:57-58](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6758-plan.md#L57-L58)) must run **before** `dismissLoadDialogs(g.page)` at `:1196`; otherwise a pre-T-6758 build crashes on `window.tw.startup.value` before reaching the intended error message.
- All other readers, callers, done commands, and fixtures check out: `git grep` confirms no other `/src/` dynamic imports in `checks/lib.mjs`, `checks/lib/`, or `tools/`; every caller of `dismissLoadDialogs` ([edit_bench.mjs:1196](file:///C:/Users/anita/projects/maps/trainworld/tools/edit_bench.mjs#L1196), [t1898-select.mjs:42](file:///C:/Users/anita/projects/maps/trainworld/checks/t1898-select.mjs#L42), [t3109-loopclick.mjs:65](file:///C:/Users/anita/projects/maps/trainworld/checks/t3109-loopclick.mjs#L65), [t3149-clicks.mjs:420](file:///C:/Users/anita/projects/maps/trainworld/checks/t3149-clicks.mjs#L420)) opens the page with `?debug=1`; no new off-by-default mode or edit-pricing step is added.

6. goals: none further away
[TASKS.md:212](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L212) carries no `{goal:...}` tag on `T-6758`, and this debug/harness-only change does not move any goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) further away.

CHECK: PASS WITH FIXES
