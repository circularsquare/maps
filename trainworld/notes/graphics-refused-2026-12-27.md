### Most likely answer

**Almost certainly only better counting (plus a wording change), not more failures.**
- **How sure:** High (~90–95%). The startup WebGL2 probe that fails with `GL_VENDOR = Disabled` is unchanged from 0.5.1.1, and 0.5.2 explicitly added crash-reporting for startup graphics refusals that 0.5.1.1 silently dropped. The only remaining uncertainty (~5–10%) is how much of 2026-12-27's spike (124 `GL_VENDOR = Disabled` rows vs 0 on 12-26) comes from reload amplification by a few stuck browsers versus many distinct players.
- **One extra word in the row that would settle it:** **`first` / `again`** (e.g. `graphics context refused (start, first)` vs `(start, again)`, tracked in `localStorage` or `sessionStorage` as 0.5.1.1 used to do). If a stuck browser reloads 20 times, `first` fires once and `again` fires 19 times; if 124 distinct browsers hit it once, almost all rows say `first`.

---

### What 0.5.1.1 (`d85d89fc7`) did vs 0.5.2 (`ef1135a2e`)

- **Did 0.5.1.1 count startup refusals at all?** **Normally no.**
  - In `d85d89fc7`, `main.ts:191-197` ran `webgl2State()`, called `loadGraphicsGone(gl2.reason)` (`game/loading.ts:294-298`), and immediately threw `new Error("WebGL2 is not available")`. That halted `main.ts` **before** `StartMenu.tsx:331` or `Dock.tsx:101` could call `startAccountUi()` → `startAccount()` (`game/account.ts:662`) → `startCrashCount()` (`game/account.ts:706`).
  - A startup refusal in 0.5.1.1 was **only counted if the player clicked *Report a problem*** on the failure screen, which triggered `FeedbackPanel.tsx:137` (`if (feedbackOpen.value) startAccount()`), fetching `/noritetsu/config` and starting `startCrashCount()`, whose effects then flushed the already-set signals.
- **What 0.5.2 changed:** Added `countGraphicsFailure()` in [account.ts:673-676](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/account.ts#L673-L676) (*"A refusal can prevent the menu and dock from ever starting the account"*), called automatically on mount in [LoadingScreen.tsx:30](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LoadingScreen.tsx#L30) (`useEffect(() => { if (refused) countGraphicsFailure(); }, [refused])`). Every startup refusal — and every manual reload by a blocked player — is now counted.
- **Lines reported (same two POSTs per refusal in both builds, [crashCount.ts:60-63](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/crashCount.ts#L60-L63)):**
  1. `"load"` kind: `WebGL2 context refused (<reason>)` (truncated to 120 chars by `MAX_LINE`, [crashCount.ts:28,41](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/crashCount.ts#L28-L41)).
     - *Subtle 0.5.1.1 quirk:* Because `main.ts` threw `WebGL2 is not available` after `startLoadingGate()` installed `window.onerror` ([LoadingScreen.tsx:203-239](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LoadingScreen.tsx#L203-L239)), `graphicsLostAtStart()` waited 8 s and then called `loadGraphicsGone("lost while the page started: WebGL2 is not available")`, overwriting `loadFailureReport` ([loading.ts:537](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L537)). In 0.5.1.1, players who opened Feedback after 8 s reported that overwritten string (7 rows in `my1szh8z`). In 0.5.2, `countGraphicsFailure()` fires immediately so `"load"` is sent with the real browser reason before the 8 s timer expires (0 overwritten rows in `my4usnvj`).
  2. `"graphics"` kind:
     - 0.5.1.1 (`d85d89fc7:game/crashCount.ts:42,60`): `graphics context refused (start, first)` or `(start, again)`.
     - 0.5.2 (`ef1135a2e:game/crashCount.ts:42,59`): `graphics context refused (start, step 0)` (T-7765 replaced `first`/`again` with `step ${lighter().step}`, which is always `0` before a save slot is opened).

---

### Per-day and per-line breakdown (`crashes.json`, computers)

| Build | Day | `graphics context refused (start, ...)` | `WebGL2 context refused (...)` distinct lines |
|---|---|---|---|
| `my1szh8z` (0.5.1.1) | 2026-12-24 | `start, first`: 1; `start, again`: 1 (**2**) | `GL_VENDOR = Disabled`: 2 (**2**) |
| `my1szh8z` (0.5.1.1) | 2026-12-25 | `start, first`: 3; `start, again`: 6 (**9**) | `lost while the page started: WebGL2 is not available`: 4; `Web page caused context loss and was blocked`: 3; `GL_VENDOR = Disabled`: 1; `Failed to create WebGL2RenderingContext.`: 1 (**9**) |
| `my1szh8z` (0.5.1.1) | 2026-12-26 | `start, first`: 2; `start, again`: 13 (**15**) | `Web page caused context loss and was blocked`: 7; `GL_VENDOR = Disabled`: 4; `lost while the page started: WebGL2 is not available`: 3; `WebGL creation failed:`: 1 (**15**) |
| `my1szh8z` (0.5.1.1) | 2026-12-27 | 0 | 0 |
| **0.5.1.1 total** | | **26** (6 `first`, 20 `again`) | **26** (7 `GL_VENDOR = Disabled`) |
| `my4usnvj` (0.5.2) | 2026-12-26 | `start, step 0`: **7** | `Web page caused context loss and was blocked`: 6; `WebGL creation failed:`: 1 (**7**; 0 `GL_VENDOR = Disabled`) |
| `my4usnvj` (0.5.2) | 2026-12-27 | `start, step 0`: **227** | `GL_VENDOR = Disabled`: **124**; `Web page caused context loss and was blocked`: **89**; `WebGL creation failed:`: **20**; `lost while the page started: the graphics context was lost`: **2**; `GL_VENDOR = Google Inc. (Mes`: **1**; `Sandboxed = no, Optimus = no`: **1**; `Failed to create a WebGL2 context.`: **1** (**238**) |
| **0.5.2 total** | | **234** | **245** (11-row gap on 12-27: `"load"` posts at [crashCount.ts:60](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/crashCount.ts#L60) before `"graphics"` at lines 61–63; a quick reload/close can abort the second fetch) |
| `my6djlg0` (0.5.2.1) | 2026-12-27 | `start, step 0`: **1** | `Web page caused context loss and was blocked`: **1** |

*(Phones show the same pattern: `start` rose from 7 in 0.5.1.1 to 26 in 0.5.2, plus 1 in 0.5.2.1.)*

**Few browsers reloading vs many players:**
- **What the data can't tell:** `crashes.json` has only daily aggregate counts by `device|build|line` — no session ID, user-agent, or timestamp ([crashCount.ts:4-5](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/crashCount.ts#L4-L5)).
- **What it can tell:**
  1. The 7 distinct browser error messages on 12-27 (Chrome `Disabled`, Chrome `blocked`, Chrome `Mesa`, Chrome `Sandboxed`, Firefox `WebGL creation failed:`, Safari/other `Failed to create`) prove **multiple distinct players/browsers** are hitting this, not a single user.
  2. However, **reload amplification is almost certainly large**: the failure screen tells players to reload from the browser menu ([en.json:1630](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L1630)), and `startCrashCount` caps at once per kind **per page load** ([crashCount.ts:5-6,54-57](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/crashCount.ts#L5-L6)). In 0.5.1.1, **20 of 26 (77%)** computer `start` rows were `again` vs only 6 `first`. And having 0 `GL_VENDOR = Disabled` on 12-26 vs 124 on 12-27 is consistent with both more 0.5.2 traffic on 12-27 and repeat reloads by players whose browser has hardware acceleration off.

---

### What 0.5.2 changed at startup in how contexts are asked for

**Before the refusal point (`main.ts:195`), nothing changed:**
- **Probe & options:** [map/webgl2.ts:16-30](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/webgl2.ts#L16-L30) is identical in `d85d89fc7`, `ef1135a2e`, and `56ff0943c` — one `canvas.getContext("webgl2")` with default attributes, immediately released with `WEBGL_lose_context.loseContext()`.
- **Order & retry:** [main.ts:191-202](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L191-L202) (`startLoadingGate()`, then `webgl2State()`, then throw) and `graphicsLostAtStart()` ([LoadingScreen.tsx:222-239](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LoadingScreen.tsx#L222-L239)) are unchanged.
- **Number of contexts:** Still the same 4 startup contexts if the probe passes: probe ([webgl2.ts:22](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/webgl2.ts#L22)), MapLibre ([mapView.ts:29](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/mapView.ts#L29)), network overlay ([overlay.ts:115](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L115)), start logo ([StartLogo.tsx:30](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StartLogo.tsx#L30)), plus demand overlay when demand views start ([demandOverlay.ts:310](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/demandOverlay.ts#L310)).
- **The shade layer ([shadeLayer.ts:40-43,261](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/shadeLayer.ts#L40-L43), [main.ts:270](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L270)):** A MapLibre `CustomLayerInterface` that reuses MapLibre's existing WebGL2 context (creates **0** new contexts) and only runs after `webgl2State()` and `createMap()`.
- **T-7649 ([main.ts:379](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L379), [loading.ts:274-291](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L274-L291)):** Diagnostics only (writes loss state to `localStorage` on `webglcontextlost`); creates no contexts.
- **T-7765 ([lighter.ts:1-38](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lighter.ts#L1-L38), [graphicsInfo.ts:66-79](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/graphicsInfo.ts#L66-L79), [overlay.ts:31](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L31), [StartMenu.tsx:92](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StartMenu.tsx#L92)):** Replaced browser-wide `graphicsRefusedBefore` (`d85d89fc7:map/graphicsInfo.ts:65`) with per-save `lighter().step`. As a side effect, `StartMenu.tsx:92` no longer skips `<StartLogo />` and `overlay.ts:31` no longer disables MSAA on `step 0` after a prior refusal — but both run **after** `webgl2State()`, so neither can cause a `start` refusal at `main.ts:195`.

---

### What `GL_VENDOR = Disabled` means, what the player sees, and 0.5.2.1

- **Meaning in Chrome and Firefox:**
  - **Chrome/Chromium:** `Could not create a WebGL context, VENDOR = 0xffff, DEVICE = 0xffff, GL_VENDOR = Disabled, GL_RENDERER = Disabled, ...` is Chromium's `webglcontextcreationerror` when GPU/hardware acceleration is disabled in browser settings (or blocklisted/crashed) and no software WebGL fallback (SwiftShader) is available (`0xffff` = no GPU).
  - **Firefox:** Does not emit `GL_VENDOR = Disabled`; it emits `WebGL creation failed:` (20 rows on 12-27) when WebGL2 is disabled or blocklisted.
  - **Can the page do anything about it?** **No.** A page cannot re-enable hardware acceleration or force software WebGL, and MapLibre requires WebGL2 ([webgl2.ts:1-2](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/webgl2.ts#L1-L2)).
- **What the player sees:** Full-screen `alertdialog` ([LoadingScreen.tsx:37-45](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LoadingScreen.tsx#L37-L45)) showing `loadText.graphicsGone` ([en.json:1630](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L1630)): *"The map's graphics stopped working in this browser. Reload the page from the browser's menu. If that doesn't help, close every browser window, then open the browser again. Also try enabling hardware acceleration in the browser's settings."* with only a *Report a problem* button. Nothing else starts.
- **Does 0.5.2.1 (`56ff0943c`) still do it?** **Yes.** `countGraphicsFailure()` ([account.ts:674](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/account.ts#L674), [LoadingScreen.tsx:30](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LoadingScreen.tsx#L30)) and `webgl2State()` are unchanged in `56ff0943c`, and `my6djlg0` already has 1 computer and 1 phone `graphics context refused (start, step 0)` row on 12-27.

---

### Recommendation

This jump is **only better counting** (0.5.2 started counting startup refusals that 0.5.1.1 dropped unless the player opened Feedback), and `GL_VENDOR = Disabled` is browser-side with nothing the page can change. **No fix task proposed.**
