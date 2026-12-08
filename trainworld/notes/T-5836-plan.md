I couldn't save the plan file because Write is turned off in this session, so the plan is below. Nothing was run; everything comes from reading the code.

# T-5836 plan: the build snap and its ring sit on the track as drawn (diagnosis landings A and B as one landing)

**Something found while reading: B is mostly done already.**
- The page already stores how far apart double track's two rails are drawn: `rnd.laneRailPx = lanes.t > 0 || bareApart ? gap/2 : 0` (rendererDraw.ts:219).
- That is exactly where the shader puts bare double track's rails: `lane_off = 0.5 * G` (rendererShaders.ts:352), scaled by the piece's lane byte (:423). pick.ts:155 already reads it.
- Only the build snap uses its own numbers: laneState `t`, `DOT_MIN_PX`, `laneOff = gap*t/2`.
- So B shrinks to three steps: rename the value to `laneOffPx`, have the shader read it as a uniform, and have the snap read it. No new geometry.

## Invariant
A track-tool hit is the nearest point on a track as drawn. That means the sim's rails from `slotLines` (edgeDraw); a double drawn as one stroke counts as its middle ± lane × laneOffPx on screen. The ring goes on that point with no shift. A pick (piece, slot, s) is sent unless the nearest and second-nearest drawn tracks are under 1 CSS px apart there.

## What the player will see
- With single track picked, the red ring sits on the track under the pointer at every zoom. That covers each of two tracks pushed apart at a station, and both tracks of an ordinary double once it shows as two. A click branches from that track.
- Zoomed out, where a double is one stroke, the ring sits on the stroke and the game picks the track, as today. It no longer floats up to 6 px beside the stroke.
- Pointing at the empty middle between two widely parted tracks snaps to nothing: no ring, and a click there starts track on open ground. Today that spot snaps to the piece, with the ring between the tracks.
- Doubles look exactly as they do today.

## Changes
- **trackSnap.ts `snap()`, track tool only:**
  - Nearby pieces are still found by `edgesNear` with today's padded reach. `outerTracks` stays; laneReach becomes `edgePx + laneOffPx`.
  - Each piece's distance is to its nearest drawn track: `slotLines` rails with a local `nearestPoint`, as `trackUnder` does (trackPick.ts:117-129). While laneOffPx is 0, a one-stroke double counts as its middle.
  - A piece counts as hit when within `edgePx`. The hit's lx, ly is that point on the track.
- **One helper, `railHit(tk, pts, e, px, py)`,** returns the point, slot, distance, and `same` (the next track is under 1 px away).
  - It replaces `edgeTrackJoin` and the outerPx `bd` sum (trackSnap.ts:139-161).
  - The pick is `{piece, slot, s}` with `s = fractionAlong(centre pts, point) × lengthM`. It is left off when `same` is true.
- **`pickNodeTrack`, branch without slot targets:** the ring offset is the chosen drawn track end minus the node, with no stretch. Where the two nearest ends are under 1 px apart, no pick. The fanned slot targets (T-5185, fanned on purpose) are unchanged.
- **Single-track drawing loop** (trackSnap.ts:122-126, 193-204): drop `laneL.t > 0`. It only existed to skip hits in the gap, which no longer happen.
- **pointerJoin** (trackSnap.ts:552): `laneState(...).t > 0` becomes `laneOffPx > 0`.
- **One parting rule:**
  - rendererParts.ts gets `laneOffPx(lanes, bareApart)`.
  - rendererDraw.ts:219 stores it as `rnd.laneOffPx` and sets a new uniform `u_lane_off`. The shader's bare-track branch uses it in place of `0.5 * G`.
  - Lines keep their own opening ramp (rendererShaders.ts:363-368), which is her look. It differs by at most 0.1 × (4 m on screen), under 1 px, only while 4 m is 7-10 px wide, and equals laneOffPx once the tracks have parted.
- **toolMarks.ts:274:** edge hits draw the ring with `put(tk.ring, h.lx, h.ly)`.

## Deleted
- `dot` on edge hits (toolParts.ts:40).
- `edgeTrackJoin` and `inTrackGap`.
- `DOT_MIN_PX` (toolParts.ts:24).
- The laneOff stretches (trackSnap.ts:368, 380, 498, 520, 526).
- The laneState import, `laneL` and `laneReach` in trackSnap.
- The outerPx sum in hit distance.
- The name `laneRailPx`.

## Kept, and why
- **The `outerTracks` reach padding,** for finding nearby pieces only, per Fable (trackSnap.ts:36-39, 54-55; lineTool.ts:109).
- **`dot` on node hits,** as a plain difference with no stretch. The hit has to stay the node: the sim joins by node id, and `endOf` (tools.ts:487) and trackDraw read the node's point.
- **`dots`:** these are already rail end points (trackSnap.ts:562; toolMarks.ts:131-146).
- **`DEAD_PX`:** pointerJoin still uses it.
- **Station tool hits stay on the centre line.** That belongs to landing C (T-5827), because its box and spots work from the fraction along the centre line.

## Readers (found by search)
- **Snap `dot`/`dots`:**
  - toolParts.ts:39-40; trackSnap.ts:284, 293, 324, 360, 391, 529, 562-579; tools.ts:406; toolMarks.ts:131-146, 274.
  - checks/lib/reads.mjs:480-482 reads `dot` as a local point, which was already wrong. Drop `joinLngLat`.
  - checks/t3162-branch-hit.mjs:118-126 tests node `dot` at the fanned targets, which don't change. Its "≥5.9" expectation may move: update it, don't run the check.
- **`laneRailPx`:** renderer.ts:227, rendererDraw.ts:219, pick.ts:141 and 155, crossoverPick.test.ts:38.
- **`laneState`** (no change outside trackSnap): rendererDraw.ts:71, 167; trackSnap.ts:13, 42, 297, 552.
- **The edge hit's point, which now lies on a track:** tools.ts:486-491 `endOf` (sends x, y to the sim), trackDraw.ts:54, 119, 345, 386, 433.
  - The worker must confirm the sim projects an edge end's x, y onto the piece. The point is off the centre line only by the 2 m to a rail plus any station push. With a pick, the sim uses pick.s.
- **Shader tests:** strokeWidth.test.ts:26-27 and bandConstants.test.ts:96 model the shader's uniforms. Add `u_lane_off` if they reach the bare-track branch.
- **To file, not fixed here:** trains are placed at `laneShiftM = 2 m × t` (rendererDraw.ts:213), while bare track parts at 2 m once `bareApart`. That is a third copy of the parting rule, but outside the snap.
- **docs/track-rules.md:** R37 gains "and the track tool snaps to them".

## Owner
- Where a track is: the sim's rails (`slotLines` over edgeDraw).
- How far apart a one-stroke double's rails are drawn on screen: `laneOffPx`, one function with one value per frame (`rnd.laneOffPx`).

## Size and model
- Opus, one worker, about 90 minutes. Under 150, so no split.
- The diagnosis estimated A at 90 and B at 40; B is now a rename plus a uniform.
- Nearest finished task: T-5823, a track-pick fix of +139/-69 lines, about 33 minutes from launch to landing (launches.jsonl and landings.jsonl).
- I didn't run `agent_tokens.py stats` (this was a read-only planning session). Orchestrator, please confirm the estimate with it.

## Edit time and memory
- Nothing runs on an edit.
- Per pointer move: `nearestPoint` over each rail of the 1-5 pieces within reach. `slotLines` is already cached per piece, so this should stay well under 0.1 ms. A 4-track bundle costs 4 times as much per piece.

## Derived state
None new. `rnd.laneOffPx` is today's `laneRailPx` renamed, set every frame. A pointer move between a zoom and the next frame reads the last frame's value, the same as pick.ts does today.

## Checks (app logic row)
- `npm run check --prefix app`; `gates.mjs --change fix`; the crossoverPick and strokeWidth unit tests.
- Orchestrator: confirm with `tools/worker_allowlist.py` that the worker may run `node trainworld/checks/play.mjs` and the typecheck.
- **One game run on her layout,** T-007-real-nyc.save. Find a double piece with `spread` at a station (add a read in reads.mjs). Zoom until the push is about 75 px, then use the track tool with single track picked:
  1. Hover each pushed-apart track: the ring's centre is within 1.5 px of that rail on screen, its class is `branch`, and `pick.slot` is that track.
  2. Hover the middle of the gap: no ring.
  3. Click the outer track, then open ground: the new single track starts on that slot.
  4. An ordinary double at a zoom where laneOffPx = 0: ring on the stroke, no pick. Where laneOffPx > 0: ring on each rail.
- One screenshot of step 1 goes to artifacts/trainworld/. If her layout doesn't reproduce in 2 runs, stop and report the shape needed.

**For Anita (via the orchestrator):** the one visible change beyond what she asked for: pointing into the empty middle between two widely parted tracks no longer snaps to the piece, and a click there starts track on open ground.

Plan: PASS
VERDICT: simplest (on the edge: lines keep their own opening ramp for her look; under 1 px off, and equal once the tracks have parted)
edit time ok
derived state: none
visible: pointing into the empty middle between two widely parted tracks no longer snaps to the piece; a click there starts track on open ground
gaps: none beyond the readers listed (confirm the sim projects an off-centre edge end; update the t3162 expectation; file trains' laneShiftM)

## Her call (12-08 ~15:46)
"yes when u point at empty space between two widely parted tracks it should snap to nothing." Plan check gaps to answer in the build (notes/T-5836-check.md): the missed laneRailPx reader, the railHit double-offset mismatch, the typecheck command prefix.
