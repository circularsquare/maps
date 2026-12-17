VERDICT: simplest
The plan stores the inputs `Tools.move` actually depends on (spot, zoom, pitch, bearing, tool, world) and skips `cameraMoved` ([trackDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackDraw.ts#L582-L587)) when projecting the recorded spot lands within 0.5 px of `tk.pointer` and the other five match. A mouse-button heuristic would be wrong for right-drag rotate/pitch (where the map spot under the pointer moves); dropping the hook would regress T-4208.

2. edit time ok
Nothing is added per edit, trial, or preview; `cameraMoved` adds one `map.project` per `move` event and avoids rerunning `Tools.move` ([tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L513-L560)) on every drag-pan frame.

3. derived state: none
The recorded key on `Tools` is a memo key for the last `move` call, self-invalidated by its own inputs (camera, tool, world) and cleared in the existing station-settings effect ([tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L213)).

4. visible: as asked
No visible change on drag pan, wheel zoom, zoom buttons, arrow keys, or fly-to; direction arrows are left untouched.

4b. limits: ok
The stop rule compares `drag_pan` p95 against master in the same `bench_hold` run, with no fixed speed or memory number. No penalty, rule, or test limit is removed.

5. gaps: three small fixes before launch
- **Readers:** verified against the code — `cameraMoved` ([tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L238)), `Tools.move` ([main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L780), [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L787), [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L242), `:386`, `:602`, `:610`, `:612`, `:622`, [toolTouch.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolTouch.ts#L100), [toolWait.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolWait.ts#L133), `:139`, [trackDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackDraw.ts#L586)), `tk.pointer` writers ([tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L208), `:236`, `:532`, `:706`, [stationFree.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationFree.ts#L158), plus touch-only [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L849-L850) which `cameraMoved` skips), and `fps_bench.mjs` (no importers) all match the plan.
- **Fix 1 — key `clickWorld()` instead of `world.peek()`:** `Tools.move` and its helpers read `clickWorld()` ([trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L27), `:511`; [toolPoint.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolPoint.ts#L21); [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L440), `:814`), which reflects pending edit patches before `world.peek()` updates ([clickMap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/clickMap.ts#L40-L45)). Record `clickWorld()` (already cached per `pendingRows()` and called each frame by `placeMarks`) so patched edits invalidate the key too.
- **Fix 2 — `fps_bench.mjs` setup & `overlayDrawMs`:** `center` is currently computed and jumped to inside `runSweepInPage` ([fps_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/fps_bench.mjs#L207-L270)), so `--tool` setup must jump the map to `center` first before projecting the nearest station to screen coordinates for `page.mouse.move`/click. Also call `window.tw.overlay.drawMs.clear()` at the start of each phase so the rolling `Ring` ([overlay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L53-L91)) does not mix phases.
- **Fix 3 — allowlist note on done command:** `node --check trainworld/tools/fps_bench.mjs` is allowed for Astra (`codex_rules` in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L520-L523) only forbids `["node", "trainworld/tools/fps_bench.mjs"]`), but would be refused by `_RUN_REFUSED` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L624)) / `agy_deny` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L534-L538)) if reassigned to a Claude or Gemini worker while `fps_bench.mjs` remains in `REFUSED_SCRIPTS`.
- No callers or tests break; no new game mode/option; no edit pricing/charging touched.

6. goals: none further away
T-6892 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L258-L261)) carries no goal tag, and no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true. No refusal or rollback is added.

CHECK: PASS WITH FIXES
