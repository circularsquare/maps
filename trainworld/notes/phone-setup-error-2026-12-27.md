### 1. Counts in `crashes.json`
From [crashes.json](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/crash7628/2026-12-27-evening/crashes.json):
- **Days & distinct lines:** **1 day** (`2026-12-27`; 0.5.2 went live `2026-12-26 15:35`, with only 8 phone rows on 12-26) and **1 distinct line**: `phone|my4usnvj|page setup threw: undefined is not an object (evaluating <text>)` = **13**.
  - Note: [crashCount.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/crashCount.ts#L32-L34) replaces all quoted strings (`'...'`, `"..."`, etc.) with `<text>`, so every Safari `TypeError: undefined is not an object (evaluating '<expr>')` collapses into that single line regardless of `<expr>`.
- **Earlier builds:** **0** rows of `undefined is not an object` in both `my0yp8h3` (v0.5.1, ~700+ phone rows) and `my1szh8z` (v0.5.1.1, ~1,700+ phone rows). Those builds had only 1 `page setup threw: Script error.` each (`2026-12-24` computer `my0yp8h3`, `2026-12-26` phone `my1szh8z`).
- **Computers:** **0** rows in any build.

---

### 2. Which code reports `page setup threw` and what runs under it
Two places emit `` `page setup threw: ${reason}` ``:
1. **[LoadingScreen.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LoadingScreen.tsx#L203-L211)** (`ef1135a2e` lines 194–202): `window.addEventListener("error", ...)` installed by `startLoadingGate()` ([main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L191), `ef1135a2e:190`) and active until `setupDone()` ([main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L1235)).
   - Runs over: `webgl2State()`, `hasWasmSimd()`, `await lastLoadDied()`, `retryDiedLoad()`/`openLighter()`, `await afterPaint` (when `urlChoice`), `createMap()`, `startShade()`, boundaries/zones/realms overlays, Preact mounts (`MapTopLeft`, `MapToolBar`, `BlueprintBar`, `ModeAura`, `MapSky`, `Dock`, `TopBar`, `ToolNotes`), `NetworkRenderer`, `Overlay`, `ClockClient`, `Tools`, `StationLabels`, `CapacityMarkers`, `showStartMenu()`.
   - Unless `GL_LOST` / `contextsLost()` / `!freshContextWorks()` routes it to `graphicsLostAtStart`, **any** uncaught `window` error (with no `e.filename` origin check) hits `loadCannotFinish(..., true, \`page setup threw: ${reason}\`)`.
2. **[main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L220-L224)** (`startFailed(err)`):
   - Called from demand-pool start (`ef1135a2e:main.ts:232` `workerFilesIn().then(...startDemand...).catch(startFailed)`; in `56ff0943c` [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L245) `try { startPool(); } catch (err) { startFailed(err); }`) and the `showStartMenu` pick callback (`ef1135a2e:main.ts:1031-1044`; in `56ff0943c` [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L1047-L1063): `openLighter`, `switchNow`, `enterGame`, `viewStart`, `client.fitNextGame`, `startLoad`, `pauseNewGame`, `guideNewGame`, `client.start`).

**Key telemetry constraint:** `startCrashCount()` is only started by `requestConfig()` ([account.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/account.ts#L663-L676)), which is called from `startAccount()` ([Dock.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Dock.tsx#L101), [StartMenu.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StartMenu.tsx#L330), or [FeedbackPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/FeedbackPanel.tsx#L145) on opening feedback) or `countGraphicsFailure()` ([LoadingScreen.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LoadingScreen.tsx#L30), only for `graphicsGone`, not `page setup threw`). A synchronous throw in `main.ts` before line 1020 aborts `main.ts` and is **not** counted unless the player taps *Report a problem*. To produce 13 counted rows in one day, `main.ts` almost certainly still reached `Dock`/`StartMenu` (or the throw happened inside `startFailed` after they mounted).

---

### 3. What 0.5.2 (`ef1135a2e`) changed compared with 0.5.1.1 (`d85d89fc7`)
- **`await lastLoadDied()` ([main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L213), `ef1135a2e:212`, T-7765):** In `d85d89fc7:210`, `lastLoadDied()` was synchronous, so every normal visit (start menu, `!urlChoice`) ran **100% synchronously** from `startLoadingGate()` to `setupDone()` with zero `await`s. In 0.5.2, `lastLoadDied()` ([loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L449-L486)) became `async` to call `await slotOpenElsewhere(slot)` ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1849-L1851), `await navigator.locks.query()`). Now **every** page load suspends before `setupDone()` (at least a microtask, and a full async IPC round-trip on iOS OOM/eviction reloads where `LOAD_FLAG` has a `slot`).
- **Multi-step OOM retries (T-7765, [oomRetry.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/oomRetry.ts#L14-L29)):** `retryDiedLoad()` now retries up to 3 steps on phones (phone OOM failure rows dropped from 826/day in 0.5.1.1 to 93/day in 0.5.2), so far more phone reloads also take the `urlChoice` branch and hit `await new Promise((done) => afterPaint(done))` ([main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L252), `ef1135a2e:237`).
- **`startShade(map)` (`ef1135a2e:main.ts:254`, [shadeLayer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/shadeLayer.ts#L261-L272), T-5907):** Added custom WebGL2 shade layer; its `onAdd` runs later on `style.load` and its worker creation is in `try/catch`.
- **`openLighter` / `switchNow` (`ef1135a2e:main.ts:214, 1032-1033`)** and **`onGraphicsLoss` (`ef1135a2e:main.ts:363`, T-7649)**.

---

### 4. Browser features used there vs older Safari / in-app browsers
Because `hasWasmSimd()` ([main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L204), [wasmSimd.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/wasmSimd.ts#L7-L15)) already stops Safari < 16.4 before line 213, devices reaching this code are **WebKit >= 16.4** (iOS Safari or iOS `WKWebView` in-app browsers):
- `navigator.locks` (Safari 15.4+, can be `undefined` in restricted/non-secure `WKWebView`s): `saveFile.ts:1850` accesses `navigator.locks.query()` without a guard, which would throw `undefined is not an object (evaluating 'navigator.locks.query')`, **but** it is inside `try { ... } catch { return false; }`, so it cannot escape.
- `OffscreenCanvas` / `DecompressionStream` (16.4+), `BroadcastChannel` (15.4+, guarded), `requestIdleCallback` (missing in iOS Safari, guarded everywhere), `showPopover` (17.0+, guarded at [tip.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/tip.ts#L225)), `navigator.storage.persist` (guarded at [saveSafety.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/saveSafety.ts#L34)), `document.fonts` (optional-chained at start).
- **iOS `WKWebView` in-app browsers** (Instagram, Reddit, Facebook, TikTok, LINE, WeChat, etc.) and iOS Safari extensions inject scripts at page load that frequently throw Safari's `undefined is not an object (evaluating 'window.webkit.messageHandlers...')` or DOM-hook errors on `window`.

---

### 5. Most likely causes (best two candidates)
1. **Most likely — Unfiltered `window` `"error"` handler catching injected iOS WebView / extension errors during the new `await` window before `setupDone()`:**
   - [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L213) (`await lastLoadDied()`, new in 0.5.2) + [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L252) (`await afterPaint`, hit much more often on phones under T-7765) + [LoadingScreen.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LoadingScreen.tsx#L203-L211) (`window.addEventListener("error")` with no origin/`e.filename` filter).
   - Explains all four facts at once: 0 in 0.5.1/0.5.1.1 -> 13/day in 0.5.2; Safari/iOS-phone-only; no computer rows; and `main.ts` does not abort, so `Dock`/`StartMenu` still mount and `startCrashCount()` automatically reports `loadFailureReport`.
2. **Secondary — An error caught by `startFailed` after `Dock`/`StartMenu` mounted:**
   - [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L220-L224), called from [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L245) (`startDemand`) and [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L1059) (`showStartMenu` pick callback).
   - Emits the exact same `page setup threw:` prefix, and `startAccount()` has already run so it is always counted. No concrete `undefined` deref was found by reading `openLighter`/`switchNow`/`startDemand`/`client.start`, making this less likely than #1, though not ruled out without seeing the stripped `<text>`.

### 6. What would tell them apart
- Put one word for the source in the crash line: `page setup threw (window, foreign):` vs `page setup threw (window, own):` in [LoadingScreen.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LoadingScreen.tsx#L210) (by checking `e.filename` against `location.origin`) and `page setup threw (start):` in [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L223).
- Optionally, in [crashCount.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/crashCount.ts#L34), preserve safe identifier chains inside Safari's `(evaluating '...')` (e.g. matching `/^[\w.$[\]]+$/`) instead of scrubbing them to `<text>`.

### 7. What the player sees
`loadCannotFinish(t("loadingScreen.pageStopped", { reason }), true, ...)` puts up the full-screen `LoadingScreen` modal ([LoadingScreen.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LoadingScreen.tsx#L52-L65)), covering the start menu/map and blocking all keys, with *"The page stopped while starting (<reason>)"* and **Try again** / **Report a problem** (and **Back to start** if a game was named). Under Candidate 1, this falsely blocks the player even though the game's own setup succeeded underneath.

### 8. Does 0.5.2.1 (`56ff0943c`) still have it?
**Yes.** `56ff0943c` still has `const lastDied = await lastLoadDied()` ([main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L213)), the unfiltered `window.addEventListener("error")` ([LoadingScreen.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LoadingScreen.tsx#L203-L211)), the identical `page setup threw:` wording in both places, and `crashCount.ts:34` scrubbing `'...'` to `<text>`. (`my6djlg0` had only been live ~1 hour at snapshot time, with 4 phone rows total.)

### 9. Smallest fix
1. In [LoadingScreen.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LoadingScreen.tsx#L203-L211), ignore `window` `"error"` events that are not from our own scripts (`!e.filename || !e.filename.startsWith(location.origin + "/")`, or `e.message === "Script error."` with no `e.error`), so injected iOS WebView/extension errors during startup `await`s cannot halt the page.
2. In [LoadingScreen.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LoadingScreen.tsx#L210) and [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L223), distinguish `window` vs `start` in the crash report string, and in [crashCount.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/crashCount.ts#L34) keep safe property-chain identifiers inside `(evaluating '...')` so any remaining own-code throw is immediately actionable.

---

### Task draft
- **Title:** Ignore foreign startup script errors and tag page-setup crash rows
- **Context:** v0.5.2 saw 13 phone-only `page setup threw: undefined is not an object (evaluating <text>)` rows on 2026-12-27 (0 in 0.5.1/0.5.1.1). Making `lastLoadDied()` async (`main.ts:213`) opened an `await` window while `LoadingScreen.tsx`'s unfiltered `window` `error` listener is armed, letting iOS in-app browser scripts halt startup; `crashCount.ts:34` also strips Safari's `evaluating '...'` expression. Still present in 0.5.2.1.
- **Goal:** Ignore non-origin script errors in `LoadingScreen.tsx`'s startup `window` error listener so injected WebView/extension scripts cannot trigger the failure screen; tag `LoadingScreen.tsx` vs `main.ts` `startFailed` in `page setup threw` crash lines and preserve safe identifier chains in `(evaluating '...')` in `crashCount.ts` (with unit tests).
