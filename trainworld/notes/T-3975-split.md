# Split plan: T-4798 (turnback crossovers), T-3975 (Build crossovers) and T-5120 (real loops & auto-build)

Updated 2026-11-30 to reflect landed `4798-1` and `3975-1` and fold Anita's 11-30 calls (`T-5120`, full design in `notes/T-5120.md`) into the remaining open stages (`T-5049`, `T-5054`, `T-5052`, `T-5055`). Each remaining stage fits one agent (~150k-400k tokens) and keeps master working.

## Landed stages

### Stage 4798-1 (landed): Crossover spot finder and turnback placement
- Built `sim/src/track/wasm/crossovers.rs` (`plan_crossover`, `free_spans`, `spot_on_piece`, `run_line_turnbacks`, `placed_turnbacks` cleanup) and wired stop/platform/via/twin edits (`notes/T-4798.md`).
- **Reconciled by T-5120:** per-click blueprint placement and 2-platform through-station turns are superseded in `T-5049` / `T-5054` by real loops only, 1-platform default termini (2 with Terminal), and auto-build on exiting Edit stops.

### Stage 3975-1 (landed): Relaxed search and crossover placer in sim
- Built relaxed Dijkstra (`net/paths.rs`: `route_hops_relaxed`, `find_hop_relaxed`, `extract_virtual_hops`) and `plan_crossovers_for_edit` / `apply_crossover_offer` in `wasm/crossovers.rs` (`lines.rs`, `platforms.rs`, `vias.rs`).
- **Extended by T-5120:** `T-5049` adds curvature-proof sliding in `spot_on_piece`, multi-crossover gap budgeting (for triple-track staggered `1-2 / 2-3 / 1-2` and Terminal scissors), and auto-apply/finalize lifecycle.

## Remaining stages (with T-5120 folded in)

### T-5049 (was 4798-2 + T-5120 sim): Real loops, 1-plat/2-plat termini, curvature-proof & finalize API
- **Context:** Remove invisible cross-track turns in `compile.rs` (same-track `way = 3` reversals only, no teleport fallback); make default termini 1-platform (arrival-side crossover + arriving stub `way = 3`) and 2-platform with `TERMINAL`; make `spot_on_piece` curvature-proof and add multi-crossover gap budgeting for triple-track staggered `1-2 / 2-3 / 1-2`; add `auto_crossovers` temporary-blueprint mode during Edit stops + `finalize_line_crossovers(line)` charging immediately on built host track (blueprint on blueprint host track, blueprint fallback if short of cash); refuse deleting a needed crossover by name; convert old saves free at load (`lay_old_turnbacks`, bump save level).
- **Goal:** NYC figure diff identical; real continuous loops everywhere with no teleports; curved and triple-track `1-2 / 2-3 / 1-2` layouts pass Rust tests; built-host finalize charges immediately; deleting a needed crossover refuses by name; old saves load with free built crossovers.
- **Files:** `sim/src/track/compile.rs`, `capacity.rs`, `save.rs`, `net/paths.rs`, `wasm/crossovers.rs`, `wasm/lines.rs`, `wasm/platforms.rs`, `wasm/links.rs`, `wasm/crossover_tests.rs`, `app/src/workers/saveFile.ts`, `pipeline/readsave.py`.
- **Size:** 70-95 min, ~300-400k tokens (split into `5049-a` [crossovers/curvature/packing/finalize] and `5049-b` [`compile.rs` real loops + delete refusal + old saves + NYC diff] if test updates push context over 350k).

### T-5054 (was 3975-2 + T-5120 app): Auto-build on exiting Edit stops, manual offer UI & track numbers
- **Context:** Add default-on `"Auto-build crossovers"` setting (`SettingsTab.tsx`, `ui.ts`); hook `map/tools.ts:exitNow()` (and outside-Edit-stops actions like `Add all passed`) to call `finalizeLineCrossovers(line)` with cost/low-cash toast; when setting is OFF (or `NoRoomForCrossovers`), show the `Build crossovers` offer modal with blueprint S-curve preview and price; expose and display canonical 1-based track numbers `1, 2, 3...` in `stopMarkers.ts`, `PlatformPicture.tsx`, and `TrackPicture.tsx` (shared with `T-5122`).
- **Goal:** Typecheck clean + 1 game run: exiting Edit stops auto-builds & charges crossovers on built track (including triple-track `1-2 / 2-3 / 1-2`), blueprint track waits for Construct, setting OFF shows one-click offer modal, and platform hovers show track numbers `1, 2, 3...`.
- **Files:** `app/src/game/ui.ts`, `app/src/ui/SettingsTab.tsx`, `app/src/map/tools.ts`, `app/src/map/stopMarkers.ts`, `app/src/map/network.ts`, `app/src/ui/ToolNotes.tsx`, `app/src/ui/inspector/PlatformPicture.tsx`, `app/src/ui/TrackPicture.tsx`, `app/src/workers/protocol.ts`, `app/src/workers/clockEdits.ts`, `app/src/game/issues.ts`, `app/src/i18n/messages/en.json` (+ `sources/`, `context.json`).
- **Size:** 55-80 min, ~250-350k tokens.

### T-5052 (was 4798-3, `{after:T-5049}`): Remove drawn turnback strokes and rebuild sandbox starts
- **Context:** Delete `turnbackStrokes` and its shader/renderer path now that turnbacks are real track (keeping passing-track strokes if T-3972 is still open), rebuild sandbox starts with real turnback crossovers, and update track/map docs (`docs/ui-map.md`, `docs/track-and-service.md`, `SPEC.md`).
- **Goal:** Typecheck clean, 1 game run shows real turnback crossovers without drawn fakes, and sandbox starts load cleanly.
- **Files:** `app/src/map/network.ts`, `renderer.ts`, `rendererDraw.ts`, `rendererShaders.ts`, `pipeline/realnet.py` (ship), `docs/ui-map.md`, `docs/track-and-service.md`.
- **Size:** 25-45 min, ~150-220k tokens.

### T-5055 (was 3975-3, `{after:T-5054}`): Crossover offer for a long way around (was T-4793)
- **Context:** On a line's own stop/platform/route click (never on reroutes of other edits), run 3975-1's relaxed search on hops between 2+ track pieces; when the actual route is >=1.5x as long or >=2 min slower, offer the planned crossovers with minutes saved and `"Keep this way"` (always an offer, never silently auto-built).
- **Goal:** Rust test for the 1.5x / 2 min trigger + 1 game run accepting and declining the detour offer; no extra search during track-edit reroutes.
- **Files:** `sim/src/track/wasm/crossovers.rs`, `wasm/lines.rs`, `wasm/platforms.rs`, `app/src/workers/clockEdits.ts`, `map/tools.ts`, `ui/ToolNotes.tsx`, `i18n/` files.
- **Size:** 30-50 min, ~150-240k tokens.

## Shared code and build order
- **Order:** `T-5049` -> `T-5054` -> `T-5055`, and `T-5049` -> `T-5052`. (`T-5052` and `T-5054` can run in parallel once `T-5049` lands, coordinating only `app/src/map/network.ts`.)
- **Coordinate with `T-5122` (Exact stops):** share the canonical 1-based track number helper from sim (`line_platforms` / `stationPicture`) so map hovers, panels, and Exact stops list never drift.

## Calls for Anita (see `notes/T-5120.md` §4 for detail)
- **Resolved 11-30:** highest speed that fits across curvature; real loops only (no invisible teleports); auto-build on exiting Edit stops (default-on setting, charged immediately on built track); 1-plat terminus / 2 with Terminal; triple-track `1-2 / 2-3 / 1-2` stagger; track numbers `1, 2, 3...`.
- **Open calls:**
  1. **Terminal upgrade:** auto-build a 2nd crossover (double/scissors on approach, recommended) vs keep 1 crossover + pooled capacity?
  2. **Blueprint-vs-built & low cash:** confirm per-host-piece charging on exit Edit stops (built track charged immediately and final like Construct; blueprint track stays blueprint; low cash leaves unpaid crossovers in blueprint with notice).
  3. **Through-station terminus with blocked arrival side:** refuse (recommended, matches T-4863 no tail tracks in 0.5) vs allow far-side crossover?
  4. **New UI text (T-5054, T-5055):** setting `"Auto-build crossovers"`, exit toast `"Built {n} crossovers for {price}"`, low-cash notice, `"Track {n}"`, and manual offer / refusal / detour strings listed in `notes/T-5120.md` §4.
