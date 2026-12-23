1.
VERDICT: simplest
One MapLibre `background` layer inserted in `restyle()` before the first symbol layer with `{ duration: 0 }` paint transitions and opacity `0` when off avoids repainting dozens of base map layers and avoids CSS-filtering symbols, real-world rail, or zone overlays; no old system is replaced or kept beside it.

2. edit time ok
Edits, saves, demand, and sim are untouched. When off, the `main.ts` effect does not read the clock and opacity is `0`; when on, a half-degree quantized `computed` clamped to `[-6, +5]` degrees triggers at most 22 base map redraws per sunrise/sunset and zero during day, night, or pause.

3. derived state: none
The tint color is computed on demand from `clock.minute`, `viewCentre`, `viewShift`, and `shade` via a `@preact/signals` `computed`. Remembering the last applied tint in [basemap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/basemap.ts#L353-L369) for `style.load` recovery mirrors `shadeAs` and `labelsAs` and is not derived from edit state.

4. visible: as asked
Matches Anita's 12-22 request in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1122-L1124): "Day/Night shading" toggle under Theme, base map only (light day unchanged, light night darker/bluer, dark night darker/bluer, dark day slightly lighter, warm sunrise/sunset fade), using her exact label wording with no hover.

5. limits: ok
The redraw check counts MapLibre `render` events (work count, not a fixed time or memory threshold), and the paired frame-time check compares on vs. off in the same page against the off-vs-off gap. No penalty, rule, test limit, or track rule row is removed or rewritten.

6. gaps: none
- Shared readers: `sunElevation` is read only by [SkyBanner.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SkyBanner.tsx#L19) (lines 86, 147, 149, 246, 250), whose `STOPS` (`-6`, `1`, `5`, lines 43-50) will share `SUN_EDGES` from [sun.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/sun.ts#L1-L28); nothing is deleted.
- Master claims verified: every fill, road, and boundary in [positron.json](file:///C:/Users/anita/projects/maps/trainworld/app/public/basemap/positron.json#L1) precedes the first symbol layer (`waterway_line_label`); `cityBoundaries.ts`, `realNetwork.ts`, `realStations.ts`, `realmOverlay.ts`, `zoneLoading.ts`, and `setRoadHint` in [basemap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/basemap.ts#L802) all insert at `firstSymbolId`, so they land above the tint; `orderSatellite` ([basemap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/basemap.ts#L468-L482)) moves satellite rasters and kept roads/boundaries before `next(lastLine)`, placing them under the tint; [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L4153) already aliases Theme with `"night"`; [fps_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/fps_bench.mjs#L341) blocks external hosts (`--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1`); `startClock` runs at [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L182) before `map.on("load")` at line 638; `DisplaySettings` in [ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L178-L240) merges defaults so `dayNightShading: false` needs no `VERSION` bump.
- Commands & allowlist: `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change feature`, and running a scratchpad `.mjs` script are all permitted by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L298-L335); the plan notes the paired timing exceeds the standard UI budget because the brief asks for it. No existing TS or Rust suite exercises `basemap.ts` paint, and the scratchpad check tests both `dayNightShading` on and off.

Goals: T-678 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1122).
goals: none further away

CHECK: PASS
