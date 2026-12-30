### Simplicity check

This is the simplest model that works: [`modSettings.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/game/modSettings.ts#L21-L62) validates the file once in [`NewGame.tsx`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/ui/NewGame.tsx#L211-L221) before Start, and [`newGameHeader`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/saveFile.ts#L427-L433) + [`startFares`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/clockState.ts#L37-L40) turn the validated values into ordinary saved game fields (`newHeadway`, `fares`, `modded`). No separate mod store, file reference, or post-edit repair exists, and `MoneyState.modded` reuses the existing reasons array instead of adding a parallel field.

---

### Review by checklist

1. **No settings file — identical behavior, pricing, saves, and shared diagrams:**
   - In [`NewGame.tsx`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/ui/NewGame.tsx#L212-L225), `mod` is `undefined`.
   - [`newGameHeader`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/saveFile.ts#L427-L433) produces `newHeadway: undefined` and `modded: undefined`.
   - [`startFares`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/clockState.ts#L37-L40) spreads `...spec?.mod?.fares` (no-op when absent).
   - [`clockSaveOpen.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/clockSaveOpen.ts#L356-L358), [`clockSaveOpen.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/clockSaveOpen.ts#L395-L421), and [`setNewGame`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/clockSaveOpen.ts#L446-L464) produce identical `cs.fares`, `cs.newLineHeadway` (`{}`), and `cs.modded` (`withModded(undefined)`).
   - [`clockMoney.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/clockMoney.ts#L241) omits `modded` when empty/undefined. Saves, shared saves, and shared diagrams (`diagramCities`) are unchanged.

2. **Bad files — refused cleanly, never a broken save:**
   - [`readMod`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/game/modSettings.ts#L21-L62) rejects:
     - files over 4,096 bytes (`newGame.modSize`),
     - unreadable, truncated, invalid UTF-8, or non-object JSON (`newGame.modRead`),
     - `version !== 1` (`newGame.modValue`),
     - non-string, blank, > 40 code-point, or control/surrogate/line-separator `name` (`newGame.modName`),
     - non-object `minutes` or `fares` (`newGame.modRead`),
     - unknown keys at top level, under `minutes`, `minutes.<kind>`, or `fares`—including `__proto__`, `constructor`, and `prototype` via `Object.keys` (`newGame.modSetting`, key truncated to 60 chars),
     - empty `minutes` and `fares` (`newGame.modEmpty`),
     - non-object `minutes.<kind>` (`newGame.modValue`),
     - non-integer, negative, > 240, `NaN`, or huge `minutes.<kind>.<period>` (`newGame.modMinutes`; `0` is accepted for no service),
     - negative, > 5, > 2 decimal places, `NaN`, `Infinity`, `null`, wrong-type, or huge `fares.<key>` by checking `kindFares(fares)[key] !== fares[key]` (`newGame.modFare`; `0`–`5` in hundredths accepted).
   - In [`NewGame.tsx`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/ui/NewGame.tsx#L218-L221), an error leaves any previously loaded valid `mod` intact and never starts a game with invalid data.

3. **Permanent modded mark, scores kept/marked/hidden (T-8264), no dodge:**
   - [`newGameHeader`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/saveFile.ts#L431) sets `modded: [spec.mod.name]`, merged via [`withModded`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/clockState.ts#L120-L123) in both [`openSave`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/clockSaveOpen.ts#L421) (real networks) and [`setNewGame`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/clockSaveOpen.ts#L459) (empty starts). It does not call `markModded`, so other games in the same tab remain unmarked.
   - Persisted in [`SaveHeader.modded`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/clockSaveOpen.ts#L44), reloaded without the file ([`clockSaveOpen.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/clockSaveOpen.ts#L421)), and preserved in local copies ([`slots.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/slots.ts#L738)) and Community shares/copies ([`sharedSave.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/game/sharedSave.ts#L74), [`sharedSave.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/game/sharedSave.ts#L133-L135), [`sharedSave.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/game/sharedSave.ts#L159-L163)).
   - Scores (T-8264): [`account.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/game/account.ts#L508-L513) and [`sendScores`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/game/account.ts#L537-L575) send `{ mode: "modded", build: BUILD, ...f }` when figures are ready (or latch `{ mode: "sandbox", modded: true }` before then); [`Leaderboard.tsx`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/ui/Leaderboard.tsx#L79-L81) shows `leaderboard.modded`; [`achievementCounts.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/game/achievementCounts.ts#L39) excludes modded games; [`SavesPanel.tsx`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/ui/SavesPanel.tsx#L446-L452) and [`SavesPanel.tsx`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/ui/SavesPanel.tsx#L537) show the mod name on the active save only (including sandboxes).
   - No dodge path found: if `Pending` is lost across reload ([`clock.worker.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/clock.worker.ts#L324-L330)), neither the mod settings nor the mark are applied; editing timetables or fares later never clears `cs.modded`.

4. **Security — no code execution, external loads, or leaks:**
   - [`readMod`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/game/modSettings.ts#L25) only decodes UTF-8 and runs `JSON.parse` on a ≤ 4 KB local `Blob`. No `eval`, `Function`, `fetch`, URLs, or raw HTML.
   - All keys are strictly whitelisted and copied into fresh plain objects; strings are rendered only as escaped JSX text nodes ([`NewGame.tsx`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/ui/NewGame.tsx#L304-L312), [`SavesPanel.tsx`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/ui/SavesPanel.tsx#L449)).
   - Only `mod.name` (previewed to the player) is stored in `SaveHeader.modded`; the score API receives only `"modded"` / `modded: true`, not the filename or contents.

5. **Main thread, clock worker, demand workers, and read-before-load:**
   - [`NewGame.tsx`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/ui/NewGame.tsx#L211-L225) awaits `readMod(file)` while `busy` is `true`, disabling Start ([`NewGame.tsx`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/ui/NewGame.tsx#L314)) and guarding `go()`. No worker can read values before the file finishes loading.
   - Clock worker sets `cs.fares` and `cs.newLineHeadway` in [`openSave`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/clockSaveOpen.ts#L395-L415) and [`setNewGame`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/clockSaveOpen.ts#L460-L462) before `sendOpened()`, `sendState()`, and `buildSnapshot()`.
   - Moving `send({ kind: "newHeadway", seconds: cs.newLineHeadway })` into [`sendOpened`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/clockMain.ts#L847-L850) ensures the main thread receives `newHeadway` ([`clockClient.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/clockClient.ts#L1205)) on both `restart()` and the default-clock init shortcut ([`clock.worker.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/clock.worker.ts#L394-L422)).
   - Demand workers receive `cs.fares` through [`demandFares`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/workers/clockFares.ts#L108-L118) in the snapshot and use line headways created by the clock worker.

6. **Player text ([`text-style.md`](file:///C:/Users/anita/projects/maps/trainworld/docs/text-style.md)):**
   - All new strings in [`en.json`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/i18n/messages/en.json#L1961-L1971), [`en.json`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/i18n/messages/en.json#L2151), [`context.json`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/i18n/context.json#L1956-L1966), [`context.json`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/i18n/context.json#L2146), and [`changelog/next.json`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/changelog/next.json#L5-L16) follow `text-style.md`: plain words, no word-list violations, no dashes/semicolons, action-verb buttons, full-sentence errors with periods and setting names, `"4 KB"` spaced unit, and lowercase 13-word changelog entry.
   - [`docs/modding.md`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/docs/modding.md#L1-L41) and [`modSettings.test.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t3377/trainworld/app/src/game/modSettings.test.ts#L1) match the "After the check" calls in [`T-3377-plan.md`](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3377-plan.md#L7-L11).

VERDICT: PASS
