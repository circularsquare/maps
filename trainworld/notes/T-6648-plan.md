# T-6648 plan: outer-track side platforms as wide as normal ones

Written against master 698fbd138 from code only (diagnosis: notes/outer-platforms-size-2026-12-15.md). Paths under
`trainworld/app/src/map/` unless given. Nothing here was run.

**Settled 12-15 mid-build (orchestrator 11):** the plan's two "not asked for" items are not built. A box side with a
closed side (a bare track beyond) keeps master's visibility floor and the existing on-ground bare-track clearance test
(a 3 px floor can't clear a 4 m gap at zoom 14); open sides use the exact open reach with no extra floor; a both-open
box keeps the normal floor.

## Simplest model and invariant
- **Invariant:** on every station box, a side that carries a platform and has no track of its piece beyond it (an
  **open** side) reaches as far past its outermost track, on screen at every zoom, as a plain double box's rim reaches
  past its track: `openReachPx = max(SPAN_RIM_M in px, normalBoxHalfPx - drawnHalfPitchPx)`. A side facing a track
  keeps today's ground rim, at most half the gap, so a bare track stays clear (T-5191, T-5438).
- **One owner:** `openReachPx` (stationGeometry.ts) and its GLSL line in `BOX_HW_GLSL`. Normal, span, Outer and
  one-way boxes all read it; the plain box is the reference it is defined from (the test proves they agree).
- **Why the shader must do it:** the normal box keeps its pixel width from zoom 15 out to 14 (T-553), so the reach is
  a screen quantity that changes per frame. The CPU can't bake it; the shader copy stays, with the CPU twin, and the
  existing test keeps running the GLSL source as JS. Removing the copy is not possible.
- **Why per side:** only the open side grows; the side toward a bare track must not. So a box is asymmetric on screen
  and its middle shifts toward the open side by `(open - closed) / 2` px, more as you zoom out. That is the centre shift.
- **What is stored, unchanged in kind:** `PlatformSpan.hemmed` becomes `open` (2 bits: left, right), set in
  `spanForRun` where `hemmed` was: a side is open when no slot lies beyond it and it is a platform side (face 0, or the
  one-box's face). `hemmed` is "not both open". Nothing new is stored per station; flags carry the 2 bits where
  `ST_HEMMED` was.
- **Ground rim of an open side is `SPAN_RIM_M` always** (no tram share, as a plain tram box's true rim is 4 m too).
  `ONE_FACE_RIM_M` stays only on a one-box platform side that faces a track (two one-way boxes across an island still
  touch, stationWidth.test "facing boxes"). So growth = `openReachPx - SPAN_RIM_M px`, never negative, and needs no
  per-box rim from the CPU.
- Nothing simpler works: a ground-only fix (pass the face in `platformSpans`, the diagnosis's "smallest step") matches
  at zoom 15 in one city only and goes thin zoomed out, which her rule rules out.

## Changes
- **stationGeometry.ts**
  - `PlatformSpan`: `hemmed` -> `open` (bit 1 left, bit 2 right, in the span's left-to-right terms).
  - `spanForRun`: open sides get `SPAN_RIM_M` (k not applied), closed sides as today (`k * (face side ? ONE_FACE_RIM_M :
    SPAN_RIM_M)`, capped at half the gap). Sets `open`.
  - New `mirrorSpan(s)`: negates `off` and swaps the open bits. The only mirror; `stationSpans` and `oneBox` call it.
  - New `openReachPx(perLoc, mPx, st, tram)`: the one owner above. `mPx` = px per metre at the box.
  - `boxHalfPx` -> `boxSidePx(truePx, perLoc, mPx, st, flags, side)`: one side's extent. No `ST_SPAN`: today's
    `max(truePx, normal)`. Span: `truePx` plus the growth if that side is open; floor `normal` when both sides are open
    (today's unhemmed floor), else rim + 1 px (today's hemmed floor).
  - `ST_HEMMED` -> `ST_OPEN_NEG` (262144) and `ST_OPEN_POS` (524288), mapped as `oneBox`'s `side`: the span's right is
    the + side (ST_ONE's). `spanFlags` writes them; `boxKind(flag, perM)` returns `{ tram, open, perM }`.
  - `StationStyle`: new `halfPitchPx` (CSS px, the drawn double's half pitch, `0.5 * G`).
  - `stationShape`: half width = (pos + neg) / 2; `shift` = (pos - neg) / 2 added to every `pts` across value and
    stored as `StationShape.shift`, so picking, the selection outline and glow, the bubble cut-out, annexes and the
    ghost outline follow the box with no change of their own.
  - `BOX_HW_GLSL`: the same `boxSidePx` (one float per call, so the test's GLSL-to-JS reader needs one more argument),
    plus `kAt(y)` from `u_globe_at` (geo.ts `kAtY`: cosh(psi of the anchor - y * 2pi * at.z)). `u_fixed` becomes vec3,
    `.z` the half pitch in device px.
- **trackStrokes.ts** `stationSpans`, `oneBox`: mirror through `mirrorSpan`.
- **rendererShaders.ts**
  - `STATION_VS`: `mPx = kAt(a_st.y + a_shape.y) * perLoc`; pos and neg from `boxSidePx`; `hw` their mean; pass
    `cs - across * shift` as the middle to `centrePoint` and in `v_at.zw` (VS loop and FS then agree with the CPU's
    shifted `pts`). The quad bounds come from the shifted `q` as now.
  - `PLATFORM_VS`: `-hw` -> `-neg`, `hw` -> `pos` in all five modes (strips sit on the unshifted track axis).
- **rendererDraw.ts** `stationsPass`: `u_fixed` vec3 at both sets (station program and platform program), `.z` = `0.5 * G`;
  `rnd.stationStyle.halfPitchPx` set beside the station program's (that pass runs at every box zoom; the platform pass
  starts at 14.5).
- **stationTool.ts** `ghostShape`: `boxKind(spanFlags(span), perM)`. `ghostPlatforms` (the CPU copy of PLATFORM_VS's
  strips): track positions `yAt(...)` and the double's edges minus `rs.shift`.
- **rendererSelect.ts** `stationShapeOf`, `extraShapeOf`; **movePlan.ts** `movePlanStationShapeOf`:
  `boxKind(flag, kAtY(y, the network's anchor))`, as networkEval.ts does with `n.anchor ?? anchor()`.
- **networkStations.ts** `buildStations` (`oneStation`): the span equality compares `open` for `hemmed`.
- **stationWidth.test.ts**: replace the hemmed checks. Must show, for every piece shape, slot set, tram or not, zoom
  14-18 and latitudes 0/47.6/65: open bits exactly as defined; CPU equals the GLSL body for both sides; an open side's
  extent minus its track's px equals the plain double's `boxSidePx - halfPitch` (to 1e-6); a closed side never
  reaches a bare track; a both-open box is never under the normal box. One-boxes: open platform side follows the same
  equality, closed platform side `min(k * ONE_FACE_RIM_M, half gap)`, other side `min(k * SPAN_RIM_M, half gap)`;
  mirrored boxes mirror `open`; facing boxes on [6, -6] still touch; the bulge stays its share of true width.
- **docs/ui-map.md** (the span paragraph and "One-platform stations"): rewrite the hemmed exception and the 6.8 m
  platform side as the rule above; one-way boxes are no longer fixed on the ground on an open platform side.
- **DECISIONS.md** (map look): reach is measured from the drawn double's pitch, so the strips match what is seen.

## Readers, from a search
| Thing | Readers | Owner |
|---|---|---|
| `spanForRun` | stationGeometry.ts:316, :321; stationTool.ts:515, :520, :528; trackStrokes.ts:706 | stationGeometry.ts |
| `platformSpans` | trackStrokes.ts:529; stationFree.ts:116 (ground only, unchanged); stationWidth.test.ts:51 | stationGeometry.ts |
| `.hemmed` | networkStations.ts:460; stationGeometry.ts:654, :656; stationTool.ts:399; stationWidth.test.ts:57, :63, :72, :92 | `PlatformSpan.open` |
| `spanFlags` | lineAhead.ts:310; movePlan.ts:316; networkStations.ts:526, :576, :718 | stationGeometry.ts |
| `boxKind` | movePlan.ts:355; rendererSelect.ts:52, :60; stationWidth.test.ts:62, :115 | stationGeometry.ts |
| `boxHalfPx` / `BOX_HW_GLSL` | stationGeometry.ts:549; rendererShaders.ts:742, :794, :1069, :1087; stationWidth.test.ts:23, :67 | `boxSidePx` + twin |
| `u_fixed` | rendererDraw.ts:517, :808 | rendererDraw.ts `stationsPass` |
| span mirror | trackStrokes.ts:542 (`stationSpans`), :707 (`oneBox`) | `mirrorSpan` |
| `StationShape.pts` as box middle | stationGeometry.ts:598, :693, :834; rendererDraw.ts:1187; demandOverlay.ts:634; dragHandles.ts:89 | `stationShape` (shift baked in) |
| `pts` as track axis | stationTool.ts:624 `platformStripPath` (subtracts `shift`) | stationTool.ts |
| ground width, unchanged | stationCull.ts:147 (pad 4x covers the growth); rendererSelect.ts:340, :384, :390 and stationReachPx :578 (2x max covers it); ComplexMap.tsx:102; lineAhead.ts:396 | the stored shape |
| plain box only, unchanged | rendererDraw.ts:85; stationLabels.ts:441; faces.ts:533 | `plainBoxHalfPx` |

## Deletes
- `PlatformSpan.hemmed`, `ST_HEMMED`, `boxHalfPx` (replaced by `open`, the two open flags, `boxSidePx`).
- The two hand-written mirrors (`{ ...s, off: -s.off }`, `flip * s.off`), for `mirrorSpan`.
- The hemmed assertions in stationWidth.test.ts and the hemmed sentences in docs/ui-map.md.

## What the player will see
Side platforms on the outer tracks of a 3- or 4-track line, from the Outer template or as two one-way stations, are as
wide as a normal side platform at every zoom: at Berlin, zoom 15, about 7.5 m past the track instead of 4 m (Outer) or
6.8 m (one-way), and they no longer thin out toward zoom 14. Only the outer side of the box grows; the middle tracks
stay bare. The same rule widens the outer platforms of other wide stations (platforms on every track of 3+ tracks, or
a double pushed apart): a 4-track station with all platforms gets about 3.5 m more box each side at Berlin zoom 15.
One-platform stations on an open side lose 0.7 m of bulge depth (under half a pixel at zoom 15). No new text.
Changelog: one map-look fix item ("Side platforms on outer tracks are now as wide as other side platforms").

## Not asked for
- A single track with platforms on both sides keeps today's minimum box, so its strips reach about 9.5 m, not 7.5 m,
  at Berlin zoom 15. Narrow it to match (box 15 m wide instead of 19 m)?
- The one-platform bulge is a quarter of the box's ground width. Size it from the box as drawn instead, so it stays a
  quarter of what you see at every zoom (your T-5891 words)?

## Edit time and derived state
- **Edit time ok:** no scans, no caches touched; per frame, one cosh and a few multiplies per station vertex.
- **Derived state: none new.** `open` is worked out where `hemmed` was, from the same slots and faces.
- **Approximations:** the box's shift is rigid (the centre line moves across at its middle), the strips offset along
  local normals: on a curved platform they differ by under 5% of the shift (sub-pixel). Crowd halves on a 2-track
  piece (flag 16) split at the box middle as today, so they move with the shift.

## Production files
- trainworld/app/src/map/stationGeometry.ts#PlatformSpan#spanForRun#mirrorSpan#openReachPx#boxSidePx#boxHalfPx#StationStyle#StationShape#stationShape#ST_HEMMED#spanFlags#boxKind#BOX_HW_GLSL
- trainworld/app/src/map/trackStrokes.ts#stationSpans#oneBox
- trainworld/app/src/map/rendererShaders.ts#STATION_VS#PLATFORM_VS
- trainworld/app/src/map/rendererDraw.ts#stationsPass
- trainworld/app/src/map/stationTool.ts#ghostShape#ghostPlatforms
- trainworld/app/src/map/rendererSelect.ts#stationShapeOf#extraShapeOf
- trainworld/app/src/map/movePlan.ts#movePlanStationShapeOf
- trainworld/app/src/map/networkStations.ts#buildStations  (the span equality inside `oneStation`)
- trainworld/app/src/map/stationWidth.test.ts#*
- trainworld/docs/ui-map.md, trainworld/DECISIONS.md

## Done command, test, budget
- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/map/stationWidth.test.ts`
- `node trainworld/checks/gates.mjs --change fix`
- **One game run** (budget row "UI, text, CSS": typecheck + 1 screenshot): her save
  C:/Users/anita/Downloads/trainsworld-berlin-day-2.save through `node trainworld/checks/play.mjs` (how-to at its
  top), on the builder's own Vite. Frame the four parallel tracks with the Outer template and the two one-way stations
  beside a normal side station; one shot at zoom 15 and one at 14, to `artifacts/trainworld/t6648/`. Pass: the outer
  strips match the normal station's strip in px at both zooms, and the middle tracks show bare. If the save lacks the
  case, stop and say so (no invented map); the orchestrator lists the save under "Her saves" in docs/test-scenes.md.
- No benchmarks.

## Estimate and builder
- T-5891 (same files, one-box drawing and its test) took 24 min (agent-tokens.jsonl, Opus, +233/-242 lines).
- This is about 200 lines across 9 files plus the shader and test rework: **about 50-60 min**.
- **Builder: Astra** (`npm run test:ts` is on its allowlist, worker_allowlist.py:479).

VERDICT: simplest
