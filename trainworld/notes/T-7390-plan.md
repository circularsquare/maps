# T-7390 plan: Clicking the drawn rail picks it at the closest zoom

**Call made mid-build, 12-21 16:56 (orchestrator, answering t7390's question 1):** No: :6135 keeps the modules it read for your baseline, and nobody restarts it while you run. When your edits, unit tests and typecheck are finished, start a second server as a background command of its own, node trainworld/checks/dev-nowatch.mjs 6190 (allowed for your tree), and run the final check once with that address: node trainworld/checks/t3162-branch-hit.mjs http://localhost:6190/. If you edit the app again after that, use a new port (6191). Stop the servers you started before you report. If your session can't keep a background server alive, don't work around it: finish everything else, report with the line 'waiting for a fresh server for t3162', and I resume you with one. Question: "Baseline t3162 reproduced six misses on hosted :6135. Plan requires fresh Vite after app edits but brief prohibits restarting it and dev-nowatch caches modules. Does hosted :6135 refresh edits automatically or can you refresh it before the final t3162? I prefer the hosted URL with fresh modules."

**Call made mid-build, 12-21 17:02 (orchestrator, to t7390):** The server on port 6190 is gone (checked: nothing answers there), so nothing is left. Change nothing and run nothing: send the same report again without the blocker line, ending with 'Fate: done'. The code review starts from that report.

Revised after `notes/T-7390-check.md`. Written against master. All paths are under `trainworld/`. Serves Goal Track 5 ("Drawing or extending track starts and ends on the track you actually clicked."). No goal is made less true, and the plan matches what Anita asked.

## Real drawn rail width vs. the six `t3162` misses

Verified from `rendererDraw.ts:67-70, 237, 264, 318` and `rendererShaders.ts:336, 418, 456, 488-489` at zoom 20.5 in New York (`gap ≈ 100 px`, `t = 1`, `grow = 1`, `share = 0.48`, `wLine = 8.58 px`, `wTrack = 3.0 px`, `casing = 2.4 px`, `k = 1`):

- **Blueprint rail (`!e.built` or slot in `e.plannedSlots`):** `lt = u_lanes.w = share * gap = 48.0 px`, `wl = mix(core, lt, t) = 48.0 px`, casing pass has `look = 0` (`bpTrack`), so `w = 48.0 px` → **drawn half-width = 24.0 px**.
- **Built bare rail (Line/Traffic, `!opt.paint`):** `lt = u_width.z = share * gap * (wTrack / wLine) = 16.78 px`, `wl = 16.78 px`, casing pass adds `casing = 2.4 px`, so `w = 19.18 px` → **drawn half-width = 9.59 px** (not 24 px; at zoom 22 it grows to ~24.9 px).
- **Built rail in an overlay (`opt.paint` truthy):** `trackW = wLine`, `lt = 48.0 px`, plus `casing = 2.4 px` → **drawn half-width = 25.2 px**.

**The six `t3162` misses rechecked:** `t3162-branch-hit.mjs:38` calls `cl.edit({ op: 'route', ... })` without constructing (`draw.rs:643`: "Draw a route as blueprint"), so its double track is **blueprint track** (drawn half-width **24.0 px** at zoom 20.5). All six misses — the four rail clicks at `P(-900, 0)` ±28 and ±72 px (22 px from rail centre) and the two loose-end clicks at `P(3000, 0)` ±72 px (5 px along, 22 px from rail centre) — are **real clicks 2 px inside the drawn blueprint rail** (0 of the 6 are on open ground). Using `0.5 * share * gap` for *built* bare track too was the flaw in the first plan: on built bare track at zoom 20.5, clicks 10–24 px from the rail centre are on open ground and must miss.

**Why master misses all six:** `trackSnap.ts:34-37, 40, 49-50, 94, 131` uses fixed `TRACK_EDGE_PX` (8 px), fixed `TRACK_NODE_PX` (12 px), and `laneReach = 8 + 50 = 58 px` (22 > 8 for rails; `hypot(5, 22) = 22.6 > 12` and `72 > 58` for loose ends). `lineTool.ts:128, 135` (`trackPoint`) and `xoDrop.ts:70` (`xoAt`) repeat the same fixed `TRACK_EDGE_PX`.

## Simplest model and invariant

- **One owner of drawn rail width (`app/src/map/strokeWidth.ts`):** Export `CASING_PX` / `casingPx(zoom, dpr, k)` (shared with `rendererDraw.ts:70`), `railHalfPx(zoom, k, lanes, blueprint, overlay)` implementing the exact shader formula (`0.5 * mix(core, lt, t)` for blueprint; `0.5 * (mix(core, lt, t) + casing)` for built), and `railHitPx(minPx, halfPx) = Math.max(minPx, halfPx)`.
- **Cached per draw (`NetworkRenderer` + `rendererDraw.ts`):** Store `builtRailHalfPx` and `bpRailHalfPx` beside `laneOffPx` and `laneReachPx`, updated in `strokeUniforms` from `railHalfPx`.
- **Invariant:** Every rail and track-end hit test compares against `railHitPx(basePx, half)` where `half` is `bpRailHalfPx` if the rail is blueprint (`!e.built || e.plannedSlots?.includes(slot)`) else `builtRailHalfPx`. Nothing past a rail's drawn edge (outside `basePx`) picks it.
- **Why nothing simpler works:** Blueprint and built bare rails draw at different widths at the same zoom (24.0 px vs. 9.59 px at zoom 20.5); a single width either misses drawn blueprint rails or grabs open ground beside built rails.
- **Track rules:** Adds 0 rows, removes 0 rows. Enforces existing R37 and R38 (`docs/track-rules.md` Part C).

## Changes

1. **Step 1 — master repro (~10 min):** Start private Vite (`dev-nowatch.mjs`) and run `node trainworld/checks/t3162-branch-hit.mjs http://localhost:<port>/`. Stop rule: if it does not reproduce the 6 zoom-20.5 `free` failures on blueprint track from `notes/T-7346.md`, stop and report.
2. **`app/src/map/strokeWidth.ts` (new `CASING_PX`, `casingPx`, `railHalfPx`, `railHitPx`):** Move the casing ramp from `rendererDraw.ts:70` here; add `railHalfPx` matching `rendererShaders.ts:336, 456, 488-489` and `railHitPx`.
3. **`app/src/map/renderer.ts` (`NetworkRenderer`) and `app/src/map/rendererDraw.ts` (`frameSetup`, `strokeUniforms`):** Read `casingPx` in `frameSetup`; store `builtRailHalfPx` and `bpRailHalfPx` on `NetworkRenderer` and set both in `strokeUniforms` from `railHalfPx`.
4. **`app/src/map/trackSnap.ts` (`snap`):**
   - Bound spatial queries (`nearNodes`, `nearEdges`) with `maxHalf = Math.max(rnd.builtRailHalfPx, rnd.bpRailHalfPx)` so wide blueprint or overlay rails are always queried.
   - For each track end in Loop 1, accept when `ds < nodePx * nodePx` using that slot's `railHitPx(TRACK_NODE_PX, slotHalf)` (keeping the smallest `ds`).
   - In Loop 2 (T-3190 double loose end, kept because it also handles the centre-line loose-end pick at zoom 20.5), bound `across` by `railHitPx(TRACK_EDGE_PX, edgeHalf) + laneOff` using that loose edge's own built/blueprint half-width.
   - For track-tool `railHit`, compare `r.px > railHitPx(TRACK_EDGE_PX, slotHalf)` using `r.slot`'s built/blueprint state; for station-tool edge snap, compare `bd <= railHitPx(SNAP_EDGE_PX, edgeMaxHalf)`.
5. **`app/src/map/lineTool.ts` (`trackPoint`) and `app/src/map/xoDrop.ts` (`xoAt`):** Bound `edgesNear` with `maxHalf`, and compare `r.px > railHitPx(TRACK_EDGE_PX, slotHalf)` per edge/slot.
6. **`checks/t3162-branch-hit.mjs`:** Compute `half` via `railHalfPx(zoom, 1, L, true, false)` from `strokeWidth.ts` instead of duplicating `(L.share * L.gap) / 2`. No expected result changes (blueprint track at `t = 1` gives the same 24.0 px at zoom 20.5).
7. **Unit tests (`strokeWidth.test.ts`, `railHit.test.ts`):**
   - `strokeWidth.test.ts`: assert `railHalfPx` equals `0.5 * strokeEnd(...).w` for blueprint (`bpTrack`), built bare track, and built overlay track across zooms 10–21.
   - `railHit.test.ts`: assert `railHitPx` keeps 8 px at zoom 17.5, grows to 24.0 px on blueprint at zoom 20.5 (`outer - 2`/`inner + 2` hit, `outer + 8` misses), stays 9.59 px on built bare track at zoom 20.5 (7.6 px hits, 12 px and 22 px open ground miss), and grows to ~24.9 px on built bare track at zoom 22.

## Readers, from a search (and check gaps addressed)

- **`laneState` (owner: `rendererParts.ts:100`):** `renderer.ts:46`, `rendererDraw.ts:78`, `strokeWidth.test.ts:10, 160, 199, 220, 271, 372, 437, 490, 514, 543, 636, 729, 775, 814, 867, 925, 1004, 1075`.
- **`laneOffPx` (owner: `rendererParts.ts:110`, cached on `renderer.ts:228` by `rendererDraw.ts:235`):** `trackSnap.ts:36, 303`, `lineTool.ts:127-128, 134`, `xoDrop.ts:63, 69`, `pick.ts:164`, `directionClicks.ts:23`, `trackHover.ts:352`, `crossoverPick.test.ts:38`, `strokeWidth.test.ts:120`.
- **`TRACK_EDGE_PX` (owner: `toolParts.ts:22`):** `trackSnap.ts:34`, `lineTool.ts:128, 135`, `xoDrop.ts:70`.
- **`TRACK_NODE_PX` (owner: `toolParts.ts:21`):** `toolParts.ts:25` (`HELD_NEAR_PX`, `HELD_START_PX` — preview-hold distances, intentionally stay fixed CSS px), `trackSnap.ts:40, 49, 94`.
- **`laneReachPx` (owner: `rendererDraw.ts:229`, `renderer.ts:226`):** `pick.ts:38` (`lineSlop2`, lines draw at `0.5 * share * gap`, kept as is), `pick.ts:338, 469`, `trackHover.ts:229`, `crossoverPick.test.ts:37`. Kept untouched: select/delete/hover (`topSeg`, `pick.ts:238-247`) intentionally picks a whole double-track piece across its pair including the gap (`crossoverPick.test.ts:85`), not per-rail build snap.

## Deletes

- Removes the duplicate inline casing ramp in `app/src/map/rendererDraw.ts` (`frameSetup`) and the duplicated `(L.share * L.gap) / 2` formula in `checks/t3162-branch-hit.mjs`, both replaced by `strokeWidth.ts`. No system replaced; no fallback kept.

## What the player will see

When zoomed all the way in, clicking anywhere on a drawn rail or its loose end — blueprint or built — picks that rail or end instead of open ground, while clicking open ground beside a narrower built rail still picks open ground. No new player text; one changelog fix item (`track` / `--fix`).

### Not asked for

None.

## Edit time and derived state

- **Edit time:** ok. No world scans, no per-edit work, no cache skipped; one `Math.max` per candidate rail/end.
- **Derived state:** none. `builtRailHalfPx` and `bpRailHalfPx` are computed from `railHalfPx` on each draw beside `laneOffPx` and `laneReachPx`.

## Production files

- `app/src/map/strokeWidth.ts#CASING_PX#casingPx#railHalfPx#railHitPx` (new: `CASING_PX`, `casingPx`, `railHalfPx`, `railHitPx`)
- `app/src/map/renderer.ts#NetworkRenderer`
- `app/src/map/rendererDraw.ts#frameSetup#strokeUniforms`
- `app/src/map/trackSnap.ts#snap`
- `app/src/map/lineTool.ts#trackPoint`
- `app/src/map/xoDrop.ts#xoAt`
- `app/src/map/strokeWidth.test.ts#*`
- `app/src/map/railHit.test.ts#*`
- `checks/t3162-branch-hit.mjs`

## Done command, fixture, budget

- **Fixture:** `checks/t3162-branch-hit.mjs` (reproduces 6 zoom-20.5 blueprint failures on master per `notes/T-7346.md`).
- **Budget:** "App logic" (typecheck + 1 game run showing the fix, plus step 1 master repro; no benchmarks).
- **Commands (all matched by `tools/worker_allowlist.py` for Gemini Neon):**
  - `npm run check --prefix trainworld/app`
  - `npm run test:ts --prefix trainworld/app src/map/strokeWidth.test.ts`
  - `npm run test:ts --prefix trainworld/app src/map/railHit.test.ts`
  - `npm run test:ts --prefix trainworld/app src/map/crossoverPick.test.ts`
  - `node trainworld/checks/t3162-branch-hit.mjs http://localhost:<port>/` (after restarting private Vite; all PASS)
  - `node trainworld/checks/gates.mjs --change fix`

## Estimate

- **Similar finished tasks (`notes/landings.jsonl`):** `t7345` (+30/-11), `t7354` (+41/-22), `t7342` (+37/-26).
- **Estimate:** 40–50 min (10 min master repro + 30–40 min edit, shader-parity + hit unit tests, and green `t3162` run). **Builder:** Gemini Neon.

VERDICT: simplest
