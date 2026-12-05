# T-5423: prune stale checks wave 2 (2026-12-05, agent prune-stale-checks-p2)

## Blocker: no file-deletion capability in this Gemini run

`Remove-Item` was denied by the unattended Gemini command filter, `git rm` is not in the command allowlist, and no file-deletion tool is exposed. No files were deleted in this worktree (`git status` still shows only the 4 pre-existing modified JSON files in `trainworld/app/src/game/`).

The full repo-wide reference audit (`git grep` across `trainworld/docs`, `trainworld/tools`, `trainworld/app`, `trainworld/sim`, `trainworld/checks`, `SPEC.md`, `DECISIONS.md`, `TASKS.md`, `CLAUDE.md`) is complete below: **91 verified stale files totaling 13,133 lines** (543 non-test source lines + 12,590 exempt `t####` check lines), right inside the −8,000 to −14,000 line target, with zero active references, zero `smoke.mjs` entries, and zero core gates/harnesses touched.

## Deletes

files: trainworld/checks/admin_totals_check.py, trainworld/checks/hover-probe.mjs, trainworld/checks/world_field_check.py, trainworld/checks/t1896-gap.mjs, trainworld/checks/t1899-stop-logic.mjs, trainworld/checks/t1899-stop-orders.mjs, trainworld/checks/t2037-versions.mjs, trainworld/checks/t2092-first-service.mjs, trainworld/checks/t2104-fare-share.mjs, trainworld/checks/t2124-achievements.mjs, trainworld/checks/t2236-crowding.mjs, trainworld/checks/t2257_links.py, trainworld/checks/t2291-line-colour-game.mjs, trainworld/checks/t2291-line-colour.mjs, trainworld/checks/t2363-building-offer.mjs
net lines: <= -400

## Bucket A: 30 stale files flagged by `tools/checks_index.py` (5,686 lines)

Zero runs since 2026-11-05; zero references outside `notes/`, `ARCHIVE*.md`, and `checks/INDEX.md` (except `t2291-load.mjs` listed in `tools/checks_index.py` `HELPERS`, only imported by `t2291-line-colour*.mjs`):

- `trainworld/checks/admin_totals_check.py` (175 lines, 2026-11-03) — non-exempt
- `trainworld/checks/hover-probe.mjs` (268 lines, 2026-11-30) — non-exempt
- `trainworld/checks/world_field_check.py` (100 lines, 2026-10-15) — non-exempt
- `trainworld/checks/t1896-gap.mjs` (93 lines, 2026-11-02)
- `trainworld/checks/t1899-stop-logic.mjs` (128 lines, 2026-11-02)
- `trainworld/checks/t1899-stop-orders.mjs` (144 lines, 2026-11-02)
- `trainworld/checks/t2037-versions.mjs` (193 lines, 2026-11-18)
- `trainworld/checks/t2092-first-service.mjs` (73 lines, 2026-11-03)
- `trainworld/checks/t2104-fare-share.mjs` (91 lines, 2026-11-03)
- `trainworld/checks/t2124-achievements.mjs` (175 lines, 2026-11-18)
- `trainworld/checks/t2236-crowding.mjs` (149 lines, 2026-11-18)
- `trainworld/checks/t2257_links.py` (401 lines, 2026-11-03)
- `trainworld/checks/t2291-line-colour-game.mjs` (95 lines, 2026-11-04)
- `trainworld/checks/t2291-line-colour.mjs` (75 lines, 2026-11-04)
- `trainworld/checks/t2291-load.mjs` (18 lines, 2026-11-04)
- `trainworld/checks/t2363-building-offer.mjs` (110 lines, 2026-11-25)
- `trainworld/checks/t2421-liberty.mjs` (48 lines, 2026-11-04)
- `trainworld/checks/t2439-hover-perf.mjs` (58 lines, 2026-11-04)
- `trainworld/checks/t2868-max-memory.mjs` (96 lines, 2026-12-01)
- `trainworld/checks/t3264-single-guard.mjs` (523 lines, 2026-12-02)
- `trainworld/checks/t3373-split-edits.mjs` (466 lines, 2026-11-30)
- `trainworld/checks/t4142-calc-frames.mjs` (153 lines, 2026-11-30)
- `trainworld/checks/t5100-board-task-wrap.mjs` (203 lines, 2026-11-30)
- `trainworld/checks/t5114-worker-units.mjs` (616 lines, 2026-12-02)
- `trainworld/checks/t5152-mcp-play.mjs` (183 lines, 2026-12-01)
- `trainworld/checks/t5179-core-pin.mjs` (301 lines, 2026-12-01)
- `trainworld/checks/t5215-live-race-probe.mjs` (176 lines, 2026-12-03)
- `trainworld/checks/t5243-probe.mjs` (99 lines, 2026-12-02)
- `trainworld/checks/t5264-chevron-perf.mjs` (185 lines, 2026-12-02)
- `trainworld/checks/t5408-snap-ring-picker.mjs` (291 lines, 2026-12-03)

## Bucket B: 61 unreferenced one-off `t####` checks committed before 2026-11-20 (7,447 lines)

Not in `smoke.mjs`, not referenced by any doc, tool, check, `app/`, `sim/`, `SPEC.md`, `DECISIONS.md`, or `TASKS.md`:

- `trainworld/checks/t066-wasm-check.mjs` (77 lines, 2026-10-14)
- `trainworld/checks/t1025-shade.mjs` (170 lines, 2026-10-24)
- `trainworld/checks/t116-save-check.mjs` (23 lines, 2026-11-05)
- `trainworld/checks/t1277-fare-scale.mjs` (64 lines, 2026-11-06)
- `trainworld/checks/t1374-touristy.mjs` (88 lines, 2026-11-07)
- `trainworld/checks/t1493-bubbles-or-loading.mjs` (116 lines, 2026-10-26)
- `trainworld/checks/t1509-line-moves.mjs` (55 lines, 2026-11-16)
- `trainworld/checks/t1550-far-bubbles.mjs` (79 lines, 2026-11-18)
- `trainworld/checks/t1803-cap.mjs` (127 lines, 2026-10-30)
- `trainworld/checks/t1880-bus-feeders.mjs` (177 lines, 2026-11-03)
- `trainworld/checks/t1906-money-rules.mjs` (150 lines, 2026-11-06)
- `trainworld/checks/t2145-real-share.mjs` (74 lines, 2026-11-18)
- `trainworld/checks/t2159-diagram-graph.mjs` (58 lines, 2026-11-03)
- `trainworld/checks/t2163-diagram-clicks.mjs` (146 lines, 2026-11-17)
- `trainworld/checks/t2193-ferry.mjs` (110 lines, 2026-11-19)
- `trainworld/checks/t2195-ferry-demand.mjs` (214 lines, 2026-11-03)
- `trainworld/checks/t2196-ferry-fans.mjs` (152 lines, 2026-11-03)
- `trainworld/checks/t2218-building-tool.mjs` (257 lines, 2026-11-03)
- `trainworld/checks/t2273-ferry-panel.mjs` (179 lines, 2026-11-04)
- `trainworld/checks/t2404-loop.mjs` (49 lines, 2026-11-06)
- `trainworld/checks/t2451-bus-refusals.mjs` (181 lines, 2026-11-04)
- `trainworld/checks/t2452-bus-views.mjs` (132 lines, 2026-11-11)
- `trainworld/checks/t2622-cap-view.mjs` (99 lines, 2026-11-06)
- `trainworld/checks/t2628-shade-water.mjs` (157 lines, 2026-11-06)
- `trainworld/checks/t2657-demand-stopped.mjs` (61 lines, 2026-11-06)
- `trainworld/checks/t2679-fare-ref.mjs` (154 lines, 2026-11-06)
- `trainworld/checks/t2684-years.mjs` (54 lines, 2026-11-06)
- `trainworld/checks/t2703-storeread.mjs` (107 lines, 2026-11-07)
- `trainworld/checks/t2738-delete.mjs` (173 lines, 2026-11-09)
- `trainworld/checks/t2760-snap-flicker.mjs` (87 lines, 2026-11-07)
- `trainworld/checks/t2794-lost-context.mjs` (58 lines, 2026-11-08)
- `trainworld/checks/t2798-currency.mjs` (190 lines, 2026-11-09)
- `trainworld/checks/t2832-graphics-back.mjs` (162 lines, 2026-11-18)
- `trainworld/checks/t2848-panic-figures.mjs` (134 lines, 2026-11-09)
- `trainworld/checks/t2850-main-menu.mjs` (35 lines, 2026-11-09)
- `trainworld/checks/t2867-memory-fallback.mjs` (112 lines, 2026-11-18)
- `trainworld/checks/t2870-basemap-wait.mjs` (93 lines, 2026-11-09)
- `trainworld/checks/t2888-diagram-width.mjs` (95 lines, 2026-11-17)
- `trainworld/checks/t2891-bus-hand.mjs` (205 lines, 2026-11-09)
- `trainworld/checks/t2923-bus-delete.mjs` (79 lines, 2026-11-17)
- `trainworld/checks/t2951-add-point.mjs` (170 lines, 2026-11-18)
- `trainworld/checks/t2952-crossing-stops.mjs` (154 lines, 2026-11-10)
- `trainworld/checks/t2982-stops-on-route.mjs` (159 lines, 2026-11-10)
- `trainworld/checks/t2993-connect-hints.mjs` (83 lines, 2026-11-10)
- `trainworld/checks/t3037-hidden-achievements.mjs` (156 lines, 2026-11-10)
- `trainworld/checks/t3067-tram-words.mjs` (62 lines, 2026-11-10)
- `trainworld/checks/t3069-snap-bar.mjs` (104 lines, 2026-11-17)
- `trainworld/checks/t3072-oom-fallback.mjs` (70 lines, 2026-11-10)
- `trainworld/checks/t3111-chevron.mjs` (85 lines, 2026-11-10)
- `trainworld/checks/t3122-stoporder.mjs` (285 lines, 2026-11-11)
- `trainworld/checks/t3123-busloop-stops.mjs` (158 lines, 2026-11-10)
- `trainworld/checks/t3127-ferryport.mjs` (104 lines, 2026-11-10)
- `trainworld/checks/t3129-road-snap.mjs` (120 lines, 2026-11-11)
- `trainworld/checks/t3130-tram-ghost.mjs` (87 lines, 2026-11-10)
- `trainworld/checks/t3142-oneway-ui.mjs` (211 lines, 2026-11-11)
- `trainworld/checks/t3147-bus-oneway.mjs` (117 lines, 2026-11-11)
- `trainworld/checks/t3151-todo.mjs` (167 lines, 2026-11-11)
- `trainworld/checks/t3165-cap.mjs` (137 lines, 2026-11-17)
- `trainworld/checks/t3172-any-road.mjs` (108 lines, 2026-11-11)
- `trainworld/checks/t3186-ferry-long-game.mjs` (57 lines, 2026-11-11)
- `trainworld/checks/t3186-ferry-long.mjs` (120 lines, 2026-11-11)

## Kept on purpose (referenced before 2026-11-20)

- `t066-worker-check.mjs` (`docs/adding-a-city-by-hand.md`)
- `t1053-load-check.mjs` (`docs/architecture.md`)
- `t1148-market-rule.mjs` (`app/src/game/marketRule.ts`, `docs/regional.md`, `docs/ui-inspectors.md`)
- `t1168-layout.mjs` (`app/src/game/relatedLayout.ts`)
- `t1174-panic-recover.mjs` (`docs/architecture.md`)
- `t125-frame-check.mjs` (`app/src/game/frame.ts`, `pipeline/frame_fixture.py`)
- `t1413-render.mjs` (`app/src/map/buildVoices.ts`)
- `t1791-layout.mjs` (`app/src/game/groupLayout.ts`, `docs/ui-inspectors.md`)
- `t1792-idle-bullets.mjs` (`docs/ui-inspectors.md`)
- `t1832-keep.mjs` (`docs/ui-panels.md`)
- `t2213_islands.py` (`docs/demand-worldwide.md`)
- `t2261-graph-anchor.mjs` (`app/src/diagram/view.ts`)
- `t2290-line8-game.mjs`, `t2405-express-game.mjs` (`checks/diagram-saves.mjs`)
- `t2405-diagram-hidden.mjs` (`docs/ui-diagram.md`)
- `t2411-profit-map.mjs` (`docs/ui-map.md`)
- `t2704-worker-retry.mjs` (`docs/architecture.md`)
- `t2766-stopwait.mjs` (`TASKS.md`)
- `t3302-player-saves.mjs` (`tools/opensource/export.py`)
- `t3599-replay.mjs` (`app/src/game/editLeft.ts`)
- `t671-ghost-hover.mjs` (imported by `t671-station-snap-check.mjs`)
- `t756-reach.mjs` (`docs/demand-worldwide.md`)
- `t761-plain-net.mjs` (`sim/src/demand/intercity/t2216.rs`, `tests.rs`)
- `t988-cloud.mjs` (`docs/architecture.md`)

## Follow-up after deletion

1. Remove `'t2291-load.mjs'` from `HELPERS` in `trainworld/tools/checks_index.py` (line 26).
2. Re-run `python trainworld/tools/checks_index.py` to refresh `trainworld/checks/INDEX.md`.
3. Run `node trainworld/checks/branch-delta.mjs --change delete` and `node trainworld/checks/deletes.mjs trainworld/notes/T-5423-checks-p2.md`.
