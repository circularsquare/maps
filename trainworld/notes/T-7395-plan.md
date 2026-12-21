# T-7395 plan: drawing `perfOff` switches (finding 6) — already done by T-7309

**No code landing needed.** [T-7309](file:///C:/Users/anita/projects/maps/.tw-trees/t7227/trainworld/notes/T-7309.md) (landed 2026-12-21, [ARCHIVE.md](file:///C:/Users/anita/projects/maps/.tw-trees/t7227/trainworld/ARCHIVE.md#L86)) already deleted all 10 drawing speedup switches from finding 6 of [code-health-2026-12-13-drawing.md](file:///C:/Users/anita/projects/maps/.tw-trees/t7227/trainworld/notes/code-health-2026-12-13-drawing.md#L115-L132), plus `bandGap` and all 10 timing switches. Only 5 names remain in [perfFlags.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7227/trainworld/app/src/perfFlags.ts#L25): `keepSlack`, `focus`, `fareHold` (demand/game, all used by live checks), `bays` (display rule with a live check), and `carryWasm` (finding 1, under the schematic freeze). Close T-7395 as done by T-7309 and drop finding 6 from T-6456 in [TASKS.md](file:///C:/Users/anita/projects/maps/.tw-trees/t7227/trainworld/TASKS.md#L793).

## Simplest model, track rules, goals
- **Invariant:** `perfFlags.ts` lists only switches with a live check or an explicit freeze; every deleted drawing switch keeps only its default path. Already holds on master, so nothing simpler than zero edits exists.
- **Track rules:** 0 added, 0 removed. **Goals:** none affected.

## Finding 6 switches on master (readers from `git grep` over `app/src`, `checks/`, `tools/`)
Owner of `perfOff`: [app/src/perfFlags.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7227/trainworld/app/src/perfFlags.ts#L25).

| Switch | Status | Readers (`file:line`) | Off branch / action |
|---|---|---|---|
| `strokeCache` | Gone (T-7309 p2) | none (`StrokeCache` class only) | Was: skip stroke texture cache; deleted |
| `strokeCull` | Gone (T-7309 p2) | none | Was: draw all stroke chunks; deleted |
| `strokeLod` | Gone (T-7309 p2) | none (`strokeLod.ts` module only) | Was: draw full strokes zoomed out; deleted |
| `strokeGather` | Gone (T-7309 p2) | none (`StrokeGather` class only) | Was: draw ranges without gather; deleted |
| `trainCull` | Gone (T-7309 p2) | none (`trainCull.ts` module only) | Was: draw all trains; deleted |
| `stationCull` | Gone (T-7309 p2) | none (`stationCull.ts` module only) | Was: eager full station/crowd buffer rewrite; deleted (whole-buffer cull fallback kept by design) |
| `keepGl` | Gone (T-7309 p2) | none | Was: rebuild GL buffers/textures on every edit; deleted |
| `overviewCache` | Gone (T-7309 p1) | none | Was: redraw intercity overview every frame; deleted |
| `msaa` | Gone (T-7309 p1) | none (`overlay.ts:29,113` `msaaHere` only) | Was: force MSAA off; deleted |
| `muteThin` | Gone (T-7309 p2) | none | Was: old dim-others look instead of `MUTE`; deleted |
| `carryWasm` | **Still there** | `app/src/perfFlags.ts:19,25`; `app/src/diagram/view.ts:772`; `app/src/workers/diagram.worker.ts:9` (comment) | Passes `{ carryJs: true }` to run the JS carry solver in `sheetLines.ts`. **Keep** (finding 1 / schematic freeze) |
| `labels` | Gone (T-7309 p1) | none | Was: skip station labels; deleted |
| `overlay` | Gone (T-7309 p1) | none | Was: skip WebGL overlay draw; deleted |
| `markers` | Gone (T-7309 p1) | none | Was: skip capacity markers; deleted |
| `marks` | Gone (T-7309 p1) | none | Was: skip grade marks; deleted |
| `moving` | Gone (T-7309 p1) | none | Was: disable moving-camera throttle; deleted |
| `shadow` | Gone (T-7309 p1) | none | Was: skip label shadow; deleted |
| `hover` | Gone (T-7309 p1) | none | Was: skip hover hit-test; deleted |
| `stillThrottle` | Gone (T-7309 p1) | none | Was: disable still-map throttle; deleted |
| `roads` | Gone (T-7309 p1) | none | Was: skip road tiles; deleted |
| `zoneZoom` | Gone (T-7309 p1) | none | Was: ignore `ZONE_LOAD_ZOOM`; deleted |
| `bays` | **Still there** | `app/src/perfFlags.ts:15,25`; `app/src/map/rendererParts.ts:79-80`; `app/src/map/rendererTrains.ts:12,339`; `checks/t2980-terminus.mjs:39` | `putTrips` drops `bays` so trains stack at arrival track end (`t2980-terminus.mjs` negative control). **Keep** |
| `bandGap` | Gone (T-7309 p2) | none (`bandGapPx` helper only) | Was: zero band gap; deleted |

Note: `?places=1` from [T-7302-build-plan.md](file:///C:/Users/anita/projects/maps/.tw-trees/t7227/trainworld/notes/T-7302-build-plan.md#L106) is not yet on master (0 hits) and is untouched.

## Deletes
None. All 10 finding-6 speedup switches were already deleted by T-7309. `carryWasm` deletes with finding 1 after the schematic freeze ends; `bays` stays while `checks/t2980-terminus.mjs` uses it.

## What the player will see
Nothing. No code changes, no player text, no changelog item.

## Not asked for
None.

## Edit time and derived state
- **Edit time:** ok (no changes). **Derived state:** none.

## Production files
None (no worker run; zero overlap with T-7390's `renderer.ts`, `rendererDraw.ts`, `strokeWidth.ts`). Orchestrator closes T-7395 as done by T-7309 and removes finding 6 from T-6456 in `trainworld/TASKS.md`.

## Done command, tests, estimate
- **Done / tests:** none (no code edited; T-7309 already passed `npm run check --prefix trainworld/app`, `strokeWidth.test.ts`, `gates.mjs`, and a NYC game check).
- **Estimate:** 0 min (no builder needed).

VERDICT: simplest
