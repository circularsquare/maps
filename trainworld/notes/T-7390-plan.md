# T-7390 plan: Clicking the drawn rail picks it at the closest zoom

Written against master. All paths are under `trainworld/`. Serves Goal Track 5 ("Drawing or extending track starts and ends on the track you actually clicked."). No goal is made less true, and the plan matches what Anita asked.

## Why zoom 20.5 picks free ground

At zoom 20.5 in New York, `laneState` (`app/src/map/rendererParts.ts:100-106`) gives `gap ≈ 100 px`, `share = 0.48`, so each track of a plain double lies `0.5 * gap = 50 px` off the centre line (`laneOffPx`) and draws `0.5 * share * gap = 24 px` half-width (`lanes.reach = 74 px`).

Picking does not grow its per-rail tolerance with drawn width:
- **Rails (`trackSnap.ts:34-37, 50, 130-131`):** `edgePx` is fixed at `TRACK_EDGE_PX` (8 px) and `laneReach = edgePx + laneOff` (58 px). Clicking 2 px inside either edge of a rail (28 or 72 px from the double's centre line) is 22 px from that rail's centre: `railHit` returns `r.px = 22 > 8`, and `nearEdges` searches only `laneReach = 58 px`. All four rail clicks return `free`.
- **Loose ends (`trackSnap.ts:40, 49, 53-101`):** Loop 1 checks every track end within fixed `TRACK_NODE_PX` (12 px; 5 px along and 22 px across is 22.6 px > 12 px). Loop 2 (double loose end with single track) checks `across > laneReach` (72 > 58 px). Both reject the two outer loose-end clicks and return `free`.
- **Same fault elsewhere:** `lineTool.ts:127-135` (`trackPoint`, Shift-click waypoints) and `xoDrop.ts:63-70` (`xoAt`, hovering auto crossovers) compare `r.px > TRACK_EDGE_PX` (8 px) directly, and `pick.ts:38` (`lineSlop2`) re-derives the rail half-width by subtracting `laneReachPx - stationStyle.halfPitchPx`.

## Simplest model and invariant

- **One owner of drawn rail half-width:** `laneState` in `app/src/map/rendererParts.ts` already owns the parted rail width (`share * gap`), `reach`, and `laneOffPx`. Add `railHalf = 0.5 * share * gap` to `laneState` (with `reach = 0.5 * gap + railHalf`, identical to before) and export one helper `railHitPx(minPx, railHalfPx)` returning `Math.max(minPx, railHalfPx)`.
- **One cached value on draw:** `NetworkRenderer` stores `railHalfPx` beside `laneOffPx` and `laneReachPx`, updated from `lanes.railHalf` in `strokeUniforms`.
- **Invariant:** At every zoom, the hit half-width of any rail or track end is `railHitPx(minPx, renderer.railHalfPx)`, so a pointer anywhere on a drawn rail (or within `TRACK_NODE_PX` along and `railHitPx` across a loose end) hits that rail or end, while a pointer past the drawn edge misses it.
- **Why nothing simpler works:** Fixed pixel tolerances (8 / 12 / 15 px) fall inside the drawn rail once `railHalf` exceeds them (~zoom 19+). Adding `minPx + railHalf` instead of `Math.max` would extend the hit box 8 px past the drawn edge, breaking `t3162-branch-hit.mjs`'s `past the pair` check (`outer + 8`).
- **Track rules:** Adds 0 rows, removes 0 rows. Enforces existing R37 and R38 (`docs/track-rules.md` Part C: bug fixes leave the table alone).

## Changes

1. **Step 1 — master repro (~10 min):** Start private Vite (`dev-nowatch.mjs`) and run `node trainworld/checks/t3162-branch-hit.mjs http://localhost:<port>/`. Stop rule: if it does not reproduce the 6 zoom-20.5 `free` failures recorded in `notes/T-7346.md`, stop and report.
2. **`app/src/map/rendererParts.ts` (`laneState`, new `railHitPx`):** Compute `railHalf = 0.5 * share * gap`, return it from `laneState`, express `reach` as `0.5 * gap + railHalf`, and export `railHitPx(minPx, railHalfPx)` as `Math.max(minPx, railHalfPx)`.
3. **`app/src/map/renderer.ts` (`NetworkRenderer`) and `app/src/map/rendererDraw.ts` (`strokeUniforms`):** Add `railHalfPx = 0` on `NetworkRenderer` and set `rnd.railHalfPx = lanes.railHalf` next to `rnd.laneReachPx`.
4. **`app/src/map/trackSnap.ts` (`snap`):**
   - Compute `edgePx = railHitPx(station ? SNAP_EDGE_PX : TRACK_EDGE_PX, railHalf)` and `nodePx = railHitPx(TRACK_NODE_PX, railHalf)`, with `laneReach = edgePx + laneOff`.
   - Use `nodePx` for the node hit radius (`best`) and `nearNodes` query radius, so loose ends of single, double, quad and spread tracks grow with rail half-width in all drawing modes.
   - Keep the T-3190 double loose-end loop (it also handles the centre-line loose-end pick at zoom 20.5); its `across > laneReach` check now automatically covers `0.5 * gap + railHalf`.
   - `nearEdges` (`laneReach`), track-tool `railHit` (`r.px > edgePx`), and station-tool edge snap (`bd <= edgePx`) all use the same `edgePx`.
5. **`app/src/map/lineTool.ts` (`trackPoint`) and `app/src/map/xoDrop.ts` (`xoAt`):** Replace bare `TRACK_EDGE_PX` with `railHitPx(TRACK_EDGE_PX, tk.overlay.renderer.railHalfPx)` in both the `edgesNear` reach (`lineTool.ts`) and the `r.px > edgePx` gate.
6. **`app/src/map/pick.ts` (`lineSlop2`) and `app/src/map/crossoverPick.test.ts` (`overlay`):** Read `ov.renderer.railHalfPx` directly in `lineSlop2` instead of subtracting `laneReachPx - stationStyle.halfPitchPx`, and set `railHalfPx` in `crossoverPick.test.ts`'s mock renderer.
7. **`app/src/map/railHit.test.ts`:** Add cases showing `laneState` + `railHitPx` keep `TRACK_EDGE_PX` / `TRACK_NODE_PX` at zoom 17.5, grow to `railHalf` at zoom 20.5 with `laneOffPx + railHalf === lanes.reach`, and accept `outer - 2` / `inner + 2` while rejecting `outer + 8`.

## Readers, from a search

- **`laneState` (owner: `rendererParts.ts:100`):** `renderer.ts:46` (re-export), `rendererDraw.ts:78`, `strokeWidth.test.ts:10, 160, 199, 220, 271, 372, 437, 490, 514, 543, 636, 729, 775, 814, 867, 925, 1004, 1075`.
- **`laneReachPx` (owner: `rendererDraw.ts:229`, stored on `renderer.ts:226`):** `pick.ts:38, 338, 469`, `trackHover.ts:229`, `crossoverPick.test.ts:37`.
- **`laneOffPx` (owner: `rendererParts.ts:110`, cached on `renderer.ts:228` by `rendererDraw.ts:235`):** `trackSnap.ts:36, 303`, `lineTool.ts:127-128, 134`, `xoDrop.ts:63, 69`, `pick.ts:164`, `directionClicks.ts:23`, `trackHover.ts:352`, `crossoverPick.test.ts:38`, `strokeWidth.test.ts:120`.
- **`TRACK_EDGE_PX` (owner: `toolParts.ts:22`):** `trackSnap.ts:34`, `lineTool.ts:128, 135`, `xoDrop.ts:70`.
- **`TRACK_NODE_PX` (owner: `toolParts.ts:21`):** `toolParts.ts:25` (`HELD_NEAR_PX`, `HELD_START_PX`), `trackSnap.ts:40, 49, 94`.

## Deletes

- Removes the hand-subtracted `Math.max(0, ov.renderer.laneReachPx - ov.renderer.stationStyle.halfPitchPx)` rail half-width derivation in `app/src/map/pick.ts` (`lineSlop2`), replaced by `ov.renderer.railHalfPx`. No system replaced; no fallback kept.

## What the player will see

When zoomed all the way in, clicking anywhere on a drawn rail or its loose end reliably picks that rail or end instead of falling through to open ground, whether branching, extending track, placing stations, placing waypoints, or removing crossovers. Clicking past the drawn edge still picks open ground. No new player text; one changelog fix item (area `track` / `--fix`).

### Not asked for

None.

## Edit time and derived state

- **Edit time:** ok. No world scans, no per-edit work, no cache skipped; adds one `Math.max` per pointer move.
- **Derived state:** none. `railHalfPx` is computed from `laneState(zoom)` on each draw beside `laneOffPx` and `laneReachPx`.

## Production files

- `app/src/map/rendererParts.ts#laneState#railHitPx` (new: `railHitPx`)
- `app/src/map/renderer.ts#NetworkRenderer`
- `app/src/map/rendererDraw.ts#strokeUniforms`
- `app/src/map/trackSnap.ts#snap`
- `app/src/map/lineTool.ts#trackPoint`
- `app/src/map/xoDrop.ts#xoAt`
- `app/src/map/pick.ts#lineSlop2`
- `app/src/map/railHit.test.ts#*`
- `app/src/map/crossoverPick.test.ts#overlay`

## Done command, fixture, budget

- **Fixture:** `checks/t3162-branch-hit.mjs` (already reproduces on master: 6 zoom-20.5 failures per `notes/T-7346.md`).
- **Budget:** "App logic" (typecheck + 1 game run showing the fix, plus step 1 master repro; no benchmarks).
- **Commands (all allowed for Gemini Neon):**
  - `npm run check --prefix trainworld/app`
  - `npm run test:ts --prefix trainworld/app src/map/railHit.test.ts`
  - `npm run test:ts --prefix trainworld/app src/map/crossoverPick.test.ts`
  - `npm run test:ts --prefix trainworld/app src/map/strokeWidth.test.ts`
  - `node trainworld/checks/t3162-branch-hit.mjs http://localhost:<port>/` (after restarting private Vite; all checks PASS)
  - `node trainworld/checks/gates.mjs --change fix`

## Estimate

- **Similar finished tasks (`notes/landings.jsonl`):** small app fixes (`t7345` +30/-11, `t7354` +41/-22, `t7342` +37/-26).
- **Estimate:** 35–45 min (10 min master repro + 25–35 min edit, TS tests, and green `t3162` run). **Builder:** Gemini Neon.

VERDICT: simplest
