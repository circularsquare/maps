**Call made mid-build, 12-30 04:30 (orchestrator, to t2375):** The plan wins over the task's text: URL parameters stay where they are, 44 files for one module is a lot of change for no gain to a player or a reader. Build the plan: the ?debug probes out of main.ts into their own module, loaded only under ?debug, and the ten unused CSS classes gone (check each once more by grep, also names built from pieces). T-8313 waits for main.ts, so nothing beyond that.

VERDICT: simplest

## Now
- **Probes in [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts):** `twViews` ([L494](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L494), used by `reads.mjs`, `smoke.mjs`, `t4214-waiting-clicks.mjs`), `twLife` ([L701](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L701), unused), and `window.tw` ([L1271-L1323](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L1271-L1323), 58 keys) plus the `Debug` HUD, `lag`, and `checkPrecision` ([L1157-L1269](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L1157-L1269)). Grepping `checks/` and `tools/` shows **36** `tw` keys are used (`tool`, `slotLines`, `pointAlong`, `trackAt`, `SLOP_PX`, `trackUnder`, `edit`, `pendingVersion`, `bpPicked`, `clearBpPicked`, `unsettled`, `startup`, `legacyPromptPending`, `typesPromptPending`, `loadChanges`, `invariants`, `figures`, `soundLog`, `noticeLog`, `map`, `overlay`, `renderer`, `clock`, `world`, `selection`, `display`, `shade`, `tools`, `client`, `moneyState`, `incomeByDay`, `lastSaved`, `anchor`, `toLngLat`, `lngLatToPack`, `select`). **22** keys plus `twLife` have zero readers (`today`, `failDemand`, `labels`, `capacity`, `singleStation`, `complexOf`, `checkPrecision`, `pick`, `tripAt`, `lineRunFactor`, `profiles`, `fareZoneTool`, `originMerc`, `toLocal`, `baseFares`, `frame`, `packToLngLat`, `opened`, `lagStart`, `lagStop`, `stats`, `reset`).
- **URL parameters:** 42 files in `app/src` read ~35 names (`debug` in 11, `patch` in 3, `new` in 3, `slotRoom`/`perfOff` in 2; 33 files read one local flag each such as `acct`, `share`, `video`, `lang`, `notiles`, `rawdem`, `quietMs`, `lod`, `bits32`). One central URL module would add a new file plus ~42 imports and is **not shorter** than today — leave URL reading where it is.
- **Unused CSS:** All 10 classes from [notes/T-2360.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-2360.md#L378-L381) are still unused (verified by full-repo grep including prefix-built names): `.acct-signout` (`account.css:58`), `.related-bullet` (`style-inspector.css:492`), `.split-key` (`style-screens.css:205-207`), `.w-mode` (`style.css:473-475`), `.group-chips` (`style.css:532,579`), and 5 in `style-main.css` (`.blueprint-panel`, `.track-modes`, `.blueprint-corners`, `.add-corner`, `.corner-row`).
- **Held files:** [held-files-1230.txt](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/held-files-1230.txt#L22-L74) holds `main.ts` (`t8250`, `t8392`) and `style-main.css` (`t8346`). Read-only shell limits prevented running `git diff` in `.tw-trees/`, so `t5987`/`t8411`/`t8412` were checked via their plans (`notes/T-5987-plan.md`, `T-8411-plan.md`, `T-8412-plan.md`); none touch the 4 free CSS files.

## Change
1. Delete `.acct-signout` from [account.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/account.css#L58).
2. Delete `.related-bullet` from [style-inspector.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-inspector.css#L492).
3. Delete `.split-key` rules from [style-screens.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-screens.css#L205-L207).
4. Delete `.w-mode` and `.group-chips` rules from [style.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style.css#L472-L475) and [L532](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style.css#L532), [L579](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style.css#L579).
5. **Left for later** (held): once `t8250` and `t8392` land, delete `twLife`, the 22 unused `tw` keys, `lag`, and `checkPrecision` from `main.ts`, and move the remaining 36 `tw` keys, `twViews`, and `Debug` HUD into `app/src/debugProbes.ts` loaded via `if (DEBUG) await import("./debugProbes")` before `setupDone()`. Once `t8346` lands, delete the 5 unused classes from `style-main.css`. Leave URL parameters as-is.

## What could go wrong
- **Load order (later `main.ts` step):** A fire-and-forget `import("./debugProbes")` can resolve after `setupDone()`, leaving `window.tw` missing on the first tick. Using top-level `await import("./debugProbes")` before `setupDone()` (as `main.ts` already uses top-level `await`) preserves the exact order.
- **Check needing a probe before the game is ready:** [checks/lib.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib.mjs#L139) (`dismissLoadDialogs`) reads `window.tw.startup` without `?.` while loading, and `smoke.mjs:461`/`video-record.mjs:37` wait on `tw?.clock`/`tw?.map` before `world.value`. Awaiting the dynamic import before `setupDone()` guarantees `window.tw` and `window.twViews` exist before any check runs.
- **Size of the first download:** Splitting `debugProbes.ts` + `Debug.tsx` out of `main.ts` removes ~170 lines of probe glue from the normal bundle (a few KB; gameplay modules stay imported by `main.ts`). Under `?debug=1`, one tiny extra chunk loads once at startup.
- **CSS removal now:** Zero runtime risk; none of the 5 classes appear anywhere in `app/src`, `checks/`, or `tools/`.

## Checks
- Now (CSS only): `npm run check --prefix trainworld/app` and `node trainworld/checks/smoke.mjs`.
- Later (after `main.ts` step): typecheck, `smoke.mjs` with `?debug=1` (`window.tw`, `window.twViews`, `#debug` HUD), `npm run build --prefix trainworld/app` (verify `debugProbes` is a separate chunk), and `checks/lib/reads.mjs` via `play.mjs`.

## My calls (these win over the steps)
- One task, one tree, after t8250, t8392 and t8346 are on master: steps 1 to 5 together, all ten CSS classes and main.ts. URL parameters stay where they are.
- Before a `tw` key goes, grep it once more in checks/, tools/ and in `artifacts/trainworld/scratch/` scripts younger than a week: agents still use those. A key used only in older scratch goes.
- No smoke run in the tree: typecheck, one `play.mjs` run that places a line and reads it back, and one page without ?debug where `window.tw` is absent. The landing runs smoke.
- Astra, about 50 minutes, no strings, no changelog.

## Production files
- `trainworld/app/src/main.ts`
- `trainworld/app/src/debugProbes.ts`
- `trainworld/app/src/ui/style-main.css`
- `trainworld/app/src/ui/account.css`
- `trainworld/app/src/ui/style-inspector.css`
- `trainworld/app/src/ui/style-screens.css`
- `trainworld/app/src/ui/style.css`
