VERDICT: simplest
Single-owner helpers (`metresBetween` and `greatCircleM` in [frame.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/frame.ts), `hexInt`/`hexOf`/`mixHex` beside `rgb` in [palette.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/palette.ts#L297)) remove all inline copies without adding layers or indirection.

edit time ok
Pure arithmetic/string consolidation with no whole-world scans, no skipped caches, and no per-frame hot-path regressions; replacing hoisted `kx` in [colourPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/colourPick.ts#L65-L71), [lineActions.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineActions.ts#L64-L69), and [bridge.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/bridge.ts#L454) adds one `cos` per call on infrequent colour-pick/bridge paths only.

derived state: none
All moved/added helpers and constants are stateless.

visible: as asked
Pure code-health refactor; 111,320-form flat distance sites (panel thresholds/labels only, no demand inputs) shift by up to 0.11%, and colours are bit-identical.

limits: ok
No fixed speed/memory stop rules; no penalties, rules, or test limits removed.

gaps:
- **Missed reader and production file for `faceTones.ts` `mix`:** [faceTones.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/faceTones.ts#L72) exports `mix`, which is imported and called in [faces.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/faces.ts#L10) and [faces.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/faces.ts#L134). Deleting `mix` from `faceTones.ts` breaks `map/faces.ts` unless `map/faces.ts` is added to Readers and Production files and updated to import `mixHex` from `../game/palette`.
- **Missed same-file call sites of `stateRowsParts.ts` `hex`:** plan lists [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L295) only, missing [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L616-L617).
- **Unlisted regex-validated hex parsers:** [shadeLayer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/shadeLayer.ts#L66-L67), [ColourPicker.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ColourPicker.tsx#L12-L15), and [SkyBanner.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SkyBanner.tsx#L35-L39) also parse `#rrggbb` with fallback defaults; fine to leave alone like `diagram/view.ts:187`, but should be noted under "Left alone".
- **Minor call-site notes:** [lineToolAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineToolAhead.ts#L93-L94) and [clockWordLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockWordLines.ts#L28) only need `rgb(op.colour)` directly instead of `hexInt` + bit-shifts; [basemap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/basemap.ts#L309) is a viewport span width (`M_PER_DEG`, matching [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L150)).
- All other readers (`metresBetween`, `groundM`, `EARTH_R`, `M_PER_DEG`, `clockMain.hex`), the done command ([boot-smoke.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/boot-smoke.mjs), [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs)), and worker safety of `palette.ts` match the code.

CHECK: PASS WITH FIXES
