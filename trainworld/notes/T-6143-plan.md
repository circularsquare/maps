# T-6143 plan: every track stays at its real place at every zoom

Written 12-11 against master eaf3b1200. Her words (12-11): "i really never want a track's spot to change position in
world space. currently they're like sliding along the map as we zoom in to spread out." Her clarification the same day:
"what i meant was that the single tracks that make up double track should look the exact same as if they were actually
drawn as two single tracks at that distance in world space". DECISIONS "Map and UI" top entry replaces T-6116's spread
curve. Paths are under `trainworld/app/src/map/` unless they start with `trainworld/`. Nothing here was run.

**Calls from the plan check (orchestrator 8, 12-11; notes/T-6143-check.md "gaps", PASS WITH FIXES), these win over the
text below:** keep `centerOfParts` (T-5247 ramp marks on member previews use it); `trainsPass` keeps `lanes.t` in
`u_lane.y` for train width, only `shiftAt` stops reading it; in `STROKE_VS` gate the one-stroke `+ lfw * G` on `!shared`
so side-by-side bands on a shared double don't widen or overlap; exempt `turnback` from the `lm = 0` clamp; compute
`singleHalf` before `stationsPass` sets `u_lanes`, pass it there, and keep the `one` / `v_lane == 0` guard in
`STATION_FS`. Builder: Claude Opus (the `vite-node` tests are refused to Gemini workers).
**T-6137 landed first (orchestrator 8, 12-11; the order flipped so neither tree waits on the other):** its track strokes
carry smooth per-vertex heading tangents in `band[0..3]` (`trackStrokes.ts#StrokeBuilder.add`, `strokeLod.ts#bandDiffers`
reads only slots 4..5 on track), and its per-track colours and chevrons are gated by `LANE_APART_PX`. So: delete only
the centre-offset slots (4..5) of track `band`, keep the tangent slots and `fillMerged`'s start/end handling, and switch
T-6137's gate to `bareApart` as this plan already says. Re-read those readers on master before editing.
**Her 12-11 answer on ask a-23, in scope here:** "direction view zoomed out: split lengthwise, red beside blue. itll read
as purple but thats okay". In the Direction view, a double drawn as one stroke (before `bareApart`) colours each half by
its own track's heading, the same colours as when drawn apart; no grey for a double whose tracks run opposite ways.

## Simplest model and invariant
- **Invariant (track-rules R38, rewritten): a piece of n tracks is drawn exactly as n single tracks would be, each at its
  real offset in metres (its stored rail) and each with a single track's width for its look, view and zoom, at every
  zoom. Only widths are in pixels; no position reads a zoom curve.** A one-stroke double is a drawing shortcut for its two
  singles while they touch: its width is a single's plus 4 m on screen (`G`), its middle the piece's middle. Trains sit
  on their own track's real offset; every picker measures to the rails where they really are.
- **What follows from it, said plainly:** far out (4 m under a pixel, New York zoom 14 and out) a double's two tracks
  overlap and read as one single track; a quad reads as one track plus a pixel at most. Around zoom 15 (4 m = 2-3 px) a
  double is a single's width plus 2-3 px (a quad plus 6-9 px), its true footprint. Once 4 m passes a track's drawn width
  (about zoom 15.1 in New York, 2.1 px) a gap shows between the tracks and grows. Nothing slides.
- **Store once:** positions are already stored (the sim's rails, `slotLines`). The fix deletes the derived thing T-6116
  added (each track stroke's metres to its centre line, `Strokes.band` on track, and the GPU's `(1 - spread)` move) and
  the T-658 rule that moves a double's line lanes and trains with `t`.
- **Why nothing simpler:** setting `TRACK_SPREAD_PX` so `spread` is always 1 leaves the per-track metres, `drawnRails`,
  `trainSpread` and the `toCentre` branches as dead paths, and leaves lines and trains on doubles sliding from the middle
  to their tracks between 7 and 10 px (T-658), which is the same complaint for the coloured lines she mostly looks at.
- **One flag for "drawn apart":** `bareApart` (4 m on screen exceeds a single track's drawn width), worked out once in
  `rendererDraw.ts#strokeUniforms` and kept on the renderer. It decides the drawing shortcut (one stroke or two), when
  each track's chevrons show (replacing `LANE_APART_PX` as T-6069's gate) and when T-6137's per-track colours show. It
  moves nothing, since one stroke and two cover the same pixels.

## Where positions depend on zoom today (from a search), and who brought each in
| What moves | file:line | Landing |
|---|---|---|
| Every track stroke of a piece drawn track by track pulled `(1 - u_spread)` of its metres to the centre line | rendererShaders.ts:391-392, :422 (`toCentre`) | T-6116 |
| One-stroke double's tracks at `spread × G / 2`; its width `core + spread × G` | rendererShaders.ts:284, :339, :342, :357-358; rendererParts.ts:102, :108 | T-6116 |
| The curve itself | rendererParts.ts:67-70 (`TRACK_SPREAD_PX`), :97-103 (`laneState.spread`); rendererDraw.ts:208-214 | T-6116 |
| Tools' rails moved by spread for picking and snaps | trackStrokes.ts:459-491 (`putTrackSpread`, `drawnRails`, `railAtSpread`), :627-628 (`drawnSlotLines`), :667 (`railHit`); trackPick.ts:107; trackSnap.ts:149, :516; pick.ts:157-162 (`topSeg` `toCentre`) | T-6116 |
| Trains on pieces drawn track by track at `tr.x × u_spread` | rendererShaders.ts:1313 (`shiftAt`); networkEval.ts:362, :371, :324, :420; pick.ts:486; rendererDraw.ts:213, :1045 | T-6116 |
| Producers of the metres | networkEdges.ts:607; trackStrokes.ts:231-234 (`strokesFromPreview`), :268 (`strokesFromDrawn`), :291 (`addDrawn`), :330-335 (`strokesFromEdges`), :453 (`centreBand`); blueprintBox.ts:311-356; toolDelete.ts:468-479; strokePost.ts FIELDS.track `band` | T-6116 |
| A line's two lanes on a double at `0.5 × (t(G - lt) + wl)`, under `G / 2` until `t` = 1 | rendererShaders.ts:365-374 | T-658 (10-19) |
| A double's line stroke grows to the pair's width (`grow`) | rendererShaders.ts:316, :343 | T-658 |
| Trains on a double at `t × G / 2` | rendererShaders.ts:1314 (`u_lane.y`), :1428; rendererDraw.ts:205 (`laneShiftM`), :1041 | T-658 |
| A station's split on single track parts with `t` | rendererShaders.ts:276 (`lfw = lfm × t`), :357, :374 | T-3212 |
| Single-lead crossovers drawn only from `t` > 0, at the lines' `half_` | rendererShaders.ts:271, :333-334; rendererDraw.ts:325, :382 | T-3161 |
| Platform and crowd inner edge from `t` | rendererDraw.ts:801-805, :827 (`doubleOuter`); rendererShaders.ts:928-929 (`yin`) | T-658, T-5092 |
| Per-track chevrons hidden until 10 px | oneWayMarks.ts:412, :440; rendererDraw.ts:468 | T-6069 |

Not tracks, kept: lines sharing a track side by side (pixel slots, bandConstants.ts:82-83, rendererShaders.ts:426-430),
their fold as 4 m goes from 4 to 7 px (`bandOn`, rendererDraw.ts:162), the ribbon pull that keeps lines on parallel
tracks together zoomed out, at most half a line width off their own track (T-2141 `ribbonPull`, oneWayMarks.ts:466,
rendererShaders.ts:1314); trains follow their line's slot so they stay on it. These are the same on single track. The
extension tool's slot targets fan apart under 7 px (trackSnap.ts:691-696): a tool marker, not the track.

## The earlier cases (why "again")
- No earlier ARCHIVE or repeats entry says tracks slide with zoom. The sliding came with **T-6116 (17b70901c, 12-10)**.
- The miscommunication is the width family in notes/repeats.md "Bare double vs quad track zoom-out width mismatch" (her
  11-30 "would rather have them both look thin", 12-03, 12-10 "lets have all 3 of these cases be same width yes"; T-4704,
  T-5068, T-5130, T-5265, T-5750, T-6066, T-6112). T-6066's and T-6112's plans read her "same width" as "case b: far out a
  quad as thin as a single", called that "a position rule", and filed T-6116, which pulls every track to its centre
  line and parts it between 4 and 7 px. She OK'd a static sheet of four zooms, where the sliding can't be seen. She
  meant each track drawn as a single at its real place (her clarification above).
- Older moves of the same kind still in master: T-658's lanes (lines and trains on a double slide out to their tracks
  between 7 and 10 px). Close cousins she ruled on before: T-5836 (12-08, she chose the branch dot on the drawn track
  with no pixel shift) and T-5401 (12-03, "never move already placed track, visually or otherwise").

## Changes
- **rendererParts.ts:** `laneState` drops `spread`; `t` and `narrow` stay as width ramps only (the same for single
  track). `laneOffPx` is half of `gap` where `bareApart`, else 0 (no `t`, no spread). `laneModes`: rails part where
  `bareApart`; lines where `t` > 0 (bands already folded), as today. `reach` is half of (`gap` + `share × gap`) at every
  zoom. Delete `TRACK_SPREAD_PX`.
- **rendererShaders.ts#STROKE_VS:** delete `u_spread`, `sG`, `toCentre`; `G` back where `sG` was. A line's lanes sit at
  `±G / 2` (the lanes' `u_lanes.x / 2`) at every zoom, each a single line's width for the zoom (`mix(core, lt, t)`, what
  single track already draws in lane modes); a line's one stroke is a single line's width plus `lfw × G` (delete
  `grow` and the `gap`/`half_` outline rule). The Traffic view's T-5878 `max` becomes the same sum. A split has
  `lfw = lfm` (delete the `× t`). A turn-back is drawn in lane mode 2 at `±G / 2` once rails are drawn apart.
- **rendererShaders.ts#TRAIN_VS:** `shiftAt` uses `lb.x × G / 2` and `tr.x` (no `u_lane.y`, no `u_spread`); the
  train's narrowing to its true width uses `t` alone, as on single track. **#STATION_FS:** the crowd's inner edge is the
  drawn track's outer edge (`v_lane × G / 2` plus half a single track) at every zoom.
- **rendererDraw.ts:** `strokeUniforms`: `bareApart = G > trackPx`, kept on the renderer; `laneShiftM = LANE_M / 2`;
  delete `putTrackSpread`, `trainSpread`, `u_spread`. `strokeDraws`, `strokesPass`: turn-backs drawn where `bareApart`.
  `rampEndSizes`: `G` for `sG`. `trackChevronStyle`: `apartPx` = the single track's drawn width (sepPx past it).
  `stationsPass`: `doubleOuter` = `G / 2` + `singleHalf`. `trainsPass`: `u_lane` x only, no `u_spread`.
- **oneWayMarks.ts:** `u_apart` reads that width (same uniform, new value; comment). Marks already sit at true places.
- **trackStrokes.ts:** delete `putTrackSpread`, `trackSpread`, `drawnRails`, `railAtSpread`, `drawnSlotLines`,
  `centreBand`, `centerOfParts`; `addDrawn`, `strokesFromDrawn`, `strokesFromPreview`, `strokesFromEdges` pass no band.
  `railHit` measures `slotLines` as stored. Keep `railOffsetsM` (networkEdges.ts `railOffAt` reads it).
- **networkEdges.ts#buildEdges:** no `toCentre`. **strokePost.ts:** `FIELDS.track` loses `band`.
  **rendererStrokes.ts#vaoOf:** comment back to "none on track". **networkTypes.ts:** `Strokes.band` comment.
- **trackPick.ts#trackUnder, trackSnap.ts#trackEndPts, the station tool's reach:** `slotLines` in place of
  `drawnSlotLines`/`drawnRails`. **pick.ts#topSeg:** delete the `toCentre` branch; **#pickHere:** no spread argument.
  **networkEval.ts#tripAt#pointAt#trainCarAt:** delete `spread`. **blueprintBox.ts#pickedLines, toolDelete.ts#drawGone:**
  delete `offs`.
- **T-6137 (tree t6137, not landed):** its "until a double's tracks are drawn apart" reads `bareApart` (about zoom 15.1
  in New York, not 16.5). Whichever lands second rebases; this one first (P1).

## Readers of what moves (from the search)
- `laneState`: rendererDraw.ts:160; strokeWidth.test.ts:22. `laneOffPx` / `rnd.laneOffPx`: rendererDraw.ts:209-210;
  pick.ts:157; lineTool.ts:119-126; xoDrop.ts:63-69; trackSnap.ts:33, :346, :449, :463; trackHover.ts:340;
  railHit.test.ts:37-39; crossoverPick.test.ts:38. Owner: rendererParts.ts `laneOffPx`, set in `strokeUniforms`.
- `bareApart`: rendererDraw.ts:208, :220, :257, :411, :429 (and now :325, :382, :468). Owner: `strokeUniforms`.
- `trackSpread`/`drawnRails`/`drawnSlotLines`: pick.ts:22, :160; trackPick.ts:14, :107; trackSnap.ts:15, :149, :516;
  trackStrokes.ts:667; railHit.test.ts:5, :60-73. All go.
- `trainSpread`: renderer.ts:229; rendererDraw.ts:213, :1045; pick.ts:486; networkEval.ts:308-324, :362, :371, :420. Go.
- `laneShiftM`: rendererDraw.ts:205; pick.ts:476, :486; networkEval.ts:303. Owner: `strokeUniforms`.
- `u_lanes` (stroke): rendererShaders.ts:121, :272, :285, :294, :316; (station): :842, :928-929; rendererDraw.ts:215, :507.
- `doubleOuterPx`/`trackHalfPx`: rendererDraw.ts:804-805, :827; stationTool.ts:588-589; rendererShaders.ts:949, :986, :1006.
- `LANE_APART_PX`: rendererParts.ts:66, :100-101 (width ramps, kept); rendererDraw.ts:468 (gate, goes).

## Deletes
- `TRACK_SPREAD_PX`, `laneState.spread`, `u_spread` (stroke and train shaders), `toCentre`, `sG`.
- `putTrackSpread`, `trackSpread`, `drawnRails`, `railAtSpread`, `atSpread`, `drawnSlotLines`, `centreBand`,
  `centerOfParts`; track strokes' `band` metres in buildEdges, the four stroke builders, blueprintBox, toolDelete,
  strokePost.
- `rnd.trainSpread`, `tripAt`/`pointAt` `spread`.
- The T-658 outline rule for line lanes (`gap`, `half_`), the line stroke's `grow`, T-5878's `max`, the split's `× t`.
- `LANE_APART_PX` as the chevron gate. Docs: ui-map.md "Double track as its two tracks, close in" sequence and T-6116
  sentences; wiki/tracks.md "every piece is as thin as single track".

## What the player will see
Zooming in or out, no track, train or line moves sideways any more. Far out a double or four-track line still looks
like one track. In the middle zooms a double looks a little wider than a single (its real width) and opens into two
tracks with a gap at about zoom 15 in New York, a zoom earlier than before; it no longer collapses and spreads. Lines on
a double split onto its two tracks in place instead of sliding outward, and trains stay on their own track. In the
Direction view each track's arrows show from about zoom 15 instead of 16.5-17. Lines sharing a track still sit side by
side far out and come together as you zoom in, as on single track. No new player text. One changelog item: "Tracks no
longer slide sideways as you zoom; a double is drawn as two single tracks at their real spacing" (area map, `--fix`,
note "fixes unreleased T-6116; supersedes its item").

## Edit time and derived state
- Draw-time only. No scan added; per edit it does less (no per-rail metres in `buildEdges`, no `railAtSpread` cache), and
  track posts lose a field (2 Int16 per segment fewer).
- Derived state: one deleted (track strokes' metres to the centre line). Nothing new kept in sync.

## Production files
- `trainworld/app/src/map/rendererParts.ts#laneState#laneOffPx#laneModes#TRACK_SPREAD_PX`
- `trainworld/app/src/map/rendererShaders.ts#STROKE_VS#TRAIN_VS#STATION_FS`
- `trainworld/app/src/map/rendererDraw.ts#strokeUniforms#strokeDraws#strokesPass#rampEndSizes#trackChevronStyle#stationsPass#trainsPass`
- `trainworld/app/src/map/renderer.ts#NetworkRenderer` (fields, uniform lists)
- `trainworld/app/src/map/oneWayMarks.ts#VS` (the `u_apart` comment)
- `trainworld/app/src/map/trackStrokes.ts#putTrackSpread#trackSpread#drawnRails#railAtSpread#drawnSlotLines#centreBand#centerOfParts#strokesFromPreview#strokesFromDrawn#addDrawn#strokesFromEdges#railHit`
- `trainworld/app/src/map/networkEdges.ts#buildEdges`, `trainworld/app/src/map/strokePost.ts#FIELDS`,
  `trainworld/app/src/map/rendererStrokes.ts#vaoOf`, `trainworld/app/src/map/networkTypes.ts#Strokes`
- `trainworld/app/src/map/pick.ts#topSeg#pickHere`, `trainworld/app/src/map/networkEval.ts#tripAt#pointAt#trainCarAt`
- `trainworld/app/src/map/trackPick.ts#trackUnder`, `trainworld/app/src/map/trackSnap.ts#trackEndPts#slotTargetsAt`
- `trainworld/app/src/map/blueprintBox.ts#pickedLines`, `trainworld/app/src/map/toolDelete.ts#drawGone`
- Tests: `trainworld/app/src/map/strokeWidth.test.ts#*`, `trainworld/app/src/map/railHit.test.ts#*`
- Docs: `trainworld/docs/track-rules.md` (R38), `trainworld/docs/ui-map.md`, `trainworld/wiki/tracks.md`,
  `trainworld/DECISIONS.md` (the 12-11 entry gains "each track drawn as a single at its real offset")
- Overlap: t6137 (rendererShaders.ts, rendererDraw.ts, oneWayMarks.ts): run the usual overlap check at launch.

## Done command and tests
- `npm run check --prefix trainworld/app`; from `trainworld/app`, `npx vite-node src/map/<name>` for strokeWidth,
  railHit, bandConstants, crossoverPick and networkEval `.test.ts`; `node trainworld/checks/gates.mjs --change fix`.
- **strokeWidth.test.ts must show:** for every look and kind at zoom 10, 15 and 17, a double as one stroke covers
  exactly its two tracks drawn as singles at ±2 m, and in lane modes each track's centre is at ±2 m on screen with a
  single track's width; a four-track piece's members at ±2 and ±6 m whatever the zoom; nothing changes where a piece
  switches between one stroke and two. **Stop rule:** any master assert at `t` = 1 (fully apart) that fails.
- **railHit.test.ts must show:** the master cases at spread 1 pass; on the four-rail fixture a pointer on the outer
  rail hits slot 0 at every perPx; rails under a pixel apart are `same`.
- **Game run** (her `artifacts/trainworld/scratch/t6117/fetched/trainsworld-helsinki-day-105.save`, Tallinn piece 273
  as in T-6116's check; own Vite, `node trainworld/checks/play.mjs`): Line view, the same centre at three zooms where
  4 m is 1, 3 and 8 px (about z13.5, z15.1, z16.5 in Tallinn by T-6116's sheet; take the zoom from `laneState`'s `gap`). Read each quad track's screen offset from the piece's middle,
  divided by metres per px: it must equal its stored offset (±6, ±2 m) within a pixel at all three, and a train on the
  quad on its own track. Stitched: `C:\Users\anita\projects\maps\artifacts\trainworld\review\t6143-zooms.png`.

## Estimate and builder
- Similar: T-6116 (the same files, inverse direction) 24 min of builder plus review; T-6112 32; T-5836 30
  (agent-tokens.jsonl, landings.jsonl). This mostly deletes, plus the T-658 lane formula and the trains: **about 75 min**
  with Neon's realistic margin. One landing.
- **Builder: Gemini Neon** (app drawing, per the brief). The `vite-node` tests are refused to Gemini workers
  (notes/T-6112.md): the orchestrator runs them at landing, or the builder is Claude Opus as T-6116's was.

VERDICT: simplest
