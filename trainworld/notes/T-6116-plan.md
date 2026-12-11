# T-6116 plan: far out, every piece draws one track wide (the position half of T-6112)

Written 12-10 against master 232ebc5d8 (T-6112 landed). Her case b (11-30, 12-10): zoomed out a quad or double draws as
narrow as a single, and its tracks part smoothly as she zooms in. Read with notes/T-6112-plan.md and notes/T-6112.md.
Paths are under `trainworld/app/src/map/` unless they start with `trainworld/`. Nothing here was run.

## Simplest model and invariant
- **Invariant (track-rules R38, widened): every track is drawn at its piece's centre line plus `spread` x its true
  offset from that line, one track wide (R38's width). `spread` is one curve of how big 4 m is on screen
  (`laneState`), 0 far out, 1 close in. Every reader of where a track is drawn takes it from there: the stroke shader in
  every look (built, blueprint, ghost, tool pieces, delete preview), `laneOffPx` (picking, the snap), `railHit`, track
  picking, and trains where no line band already moves them.**
- **Store once:** each stroke of a piece drawn track by track (`lp.more`: 3+ tracks, ways, station pushes) carries
  its metres to the centre line, worked out once when the piece is built (the numbers `railOffAt` already gives
  trains and lines), in the stroke's existing `band` metres slot (`a_band_m`; for lines it means "to the ribbon's
  middle", which far out is the same centre line). The GPU moves it by `(1 - spread)` of that. A one-stroke double
  is the same rule: its lanes at `spread * G / 2`, its one stroke `rail + spread * G`.
- **The look call, one place:** `TRACK_SPREAD_PX = [LANE_GROW_PX, LANE_PART_PX]` in rendererParts.ts: tracks start
  to part where 4 m is 4 px and reach their true spacing at 7 px, linear like `grow`. New York: z15.9 to z16.7
  (Helsinki about one zoom further out). Why that curve: lines on a track already fold to the centre line with the
  bands (`bandOn = 1 - grow`, strokeWidth.test.ts "fold onto the centre line"), so a line, its train and its track
  part together. An earlier curve would leave lines folded on the centre after their tracks had parted. Changing it
  is that one line. The test checks it ends at or before `LANE_PART_PX`.
- **Why nothing simpler:** narrower tracks far out leave gaps once `3G` passes a track's width; a track count on the
  GPU brings back what T-6112 deleted and can't follow station pushes or ways; CPU geometry per zoom redoes it per step.

## Changes
- **From the Neon plan check (notes/T-6116-check.md item 5, PASS WITH FIXES), all part of this landing:** `trackSnap.ts`
  `snap` passes the track spread to `railHit` too; `networkEval.ts` `trainCarAt` passes `tripAt`'s spread to `pointAt`
  (detailed trains are picked from z14); `pick.ts` `topSeg` shifts track by the unscaled metres-to-px, never `bandMPx`
  (0 in Level/Speed/Profit), and widens `reachMax` by the track shift; `toolDelete.ts` works out rail offsets before
  trimming; `addDrawn` never moves an eased single; `StrokeBuilder.pack` packs `band` only when set, with
  `strokeWidth.test.ts`'s `quiet` given a zero band and spread 1.
- **rendererParts.ts:** `TRACK_SPREAD_PX`; `laneState` returns `spread`; `laneOffPx` is `spread * gap / 2`.
- **rendererShaders.ts#STROKE_VS:** `u_spread`. In the rails branch (`bareOpen`) and `bpLine`, every `G` becomes
  `u_spread * G` (one stroke, band, the high-speed stripe's gap; a planned line keeps filling the blueprint double's
  middle). Lines, turn-backs and busway roads keep `G`. Every stroke but a line (`u_kind != 1`) is moved along its
  normal by `(1 - u_spread)` x its `a_band_m` metres x `u_band_m`. Work that shift out as one float before the pixel
  floor (inside the slice strokeWidth.test.ts reads) and add it to `off` after.
- **rendererShaders.ts#TRAIN_VS `shiftAt`:** the own-track metres (`tr.x`, both places) times `u_spread`.
- **rendererDraw.ts:** `strokeUniforms`: `u_spread`; `bareApart` = `spread * G` past built track's width;
  `rnd.trainSpread` = 1 where `rnd.bandOn > 0` (bands already move trains with their lines, T-2141), else `spread`.
  `rampEndSizes`: doubles `pieceOuterPx(w, spread * G, 2)`. `trainsPass`: `u_spread` = `rnd.trainSpread`.
  renderer.ts: the two uniform lists; fields `trackSpread`, `trainSpread` beside `laneOffPx`.
- **trackStrokes.ts:**
  - `centreOffsetWalker` moves here (networkEdges.ts re-exports it, so networkLines.ts is not edited). New
    `railOffsetsM(rail, centre)`: per vertex, metres left of `centre`; networkEdges' `railProfiles` calls it.
  - `StrokeBuilder` keeps `band` for any add that passes one (today only line builders); its track pack carries it.
    Metres packed in 0.05 m steps, so a steady offset packs equal numbers and strokeLod's exact `bandDiffers` merges it.
  - Metres to the centre line from `addDrawn` (against `pts`), `strokesFromDrawn` (optional per part) and
    `strokesFromPreview` with `member` (against `centerOfParts` when the parts match point for point, else 0).
  - `railHit` takes the spread: rails drawn track by track are measured where drawn, each vertex moved
    `(1 - spread)` of its `railOffsetsM` toward the centre line. A single (one rail) never moves.
- **networkEdges.ts#buildEdges (`piece`):** where `lp.more` exists, track 0 and each member get metres from
  `railOffsetsM(rail, ownPts)`, negated (toward the centre). **strokePost.ts:** `FIELDS.track` gains `band`.
  **toolDelete.ts#drawGone:** each drawn rail's metres to `strokesFromDrawn`.
- **pick.ts#topSeg:** the network's track is moved by `(1 - trackSpread)` x its metres (the bands' shift path);
  `pickHere` passes `rnd.trainSpread` to `networkEval.ts#tripAt#pointAt` (new `spread`, default 1, scales `off`).
  trackSnap.ts#pickNodeTrack and lineTool.ts#viaTrack pass the renderer's spread to `railHit`.
- **Docs:** track-rules.md R38 (tracks at `spread` x their spacing, far out one track wide; tests add railHit.test.ts);
  ui-map.md "Widths and double track" and "Each track at its own offset" (the spread, its two numbers);
  wiki/tracks.md "Zoomed out, double track is one thick line" -> "Zoomed out, every piece is one track wide; zoomed
  in its tracks part"; DECISIONS.md (map): the curve is the lines' growth, and why.
- **Known and kept** (at most `(1 - spread)` x a track's metres, only z15.9-16.7 NYC): station boxes stay at the
  tracks' true places (they cover the narrower tracks); an offset double drawn as one stroke folds to its rails'
  middle; a Traffic view line with bands off stays on its true track; a built busway is a road. One-way chevrons on
  parted pieces show only from 4 m = 10 px, where spread is 1.

## Readers, from a search (owner after the change)
- `laneState`: rendererParts.ts:92; rendererDraw.ts:158; strokeWidth.test.ts:21, :240. `laneOffPx`:
  rendererParts.ts:102, :107; rendererDraw.ts:207-208; renderer.ts:225-226; pick.ts:155; lineTool.ts:110-111, :117;
  trackSnap.ts:33, :346, :436; trackStrokes.ts:534-547; railHit.test.ts:31-39; crossoverPick.test.ts:38 (own value).
  Owners `laneState`, `laneOffPx`. `bareApart`: rendererDraw.ts:206, :210, :214, :251, :406, :424 (`strokeUniforms`).
- `G` in STROKE_VS: :270 (def); rails :335, :354, :486, `bpLine` :338 take `u_spread * G`; lines and roads keep
  :311, :343, :365, :368, :371, :381. `pieceOuterPx(.., G, 2)`: rendererDraw.ts:332, :339.
- Track `band` (new on track): trackStrokes.ts:46-48, :75-76, :122-130, :147, :162-182; strokePost.ts:24, :28;
  rendererStrokes.ts:195, :201, :238 (comment "none on track" goes), :393, :507, :639-640, :719; strokeGather.ts:
  16-17, :69-70, :120, :129; strokeLod.ts:10-14, :119, :130, :165, :219, :242, :261, :292; lineAhead.ts:83, :219,
  :237 (copy it where present), :95 (a track segment copied into a line set copies `lane` only, and must stay so);
  network.ts:152-157 (`repacked`, generic); pick.ts:153, :196; oneWayMarks.ts:51, :66 (line strokes only);
  STROKE_VS :172, :420 (lines). Owner: the piece's strokes (`buildEdges`), the tools' builders above.
- Member offsets: networkEdges.ts:126 (`centreOffsetWalker`), :145-168 (`railProfiles`, `railOffAt`);
  networkLines.ts:15, :428, :783-784 (trains' `track` table, lines' ribbon). Owner `railOffsetsM`.
- Rails drawn track by track, producers: networkEdges.ts:646, :651-656; `addDrawn` trackStrokes.ts:280 (callers
  aheadShow.ts:44, movePlan.ts:263, stationFree.ts:119); `strokesFromPreview` :207-238 (edgeEdit.ts:65,
  ghostLocal.ts:177, trackDraw.ts:656, `previewStrokes` :243 via blueprintBox.ts:494, :513, nodeDrag.ts:178,
  :193); `strokesFromDrawn` :255-259 (toolDelete.ts:491).
- Trains: rendererShaders.ts:1288-1306 (`trackAt`, `shiftAt`), :1443, :1455, :1484; rendererDraw.ts:1022-1025;
  networkEval.ts:308, :323, :361-371; pick.ts:478 (only caller passing renderer state; main.ts:1088,
  cameraFollow.ts:33, networkTips.ts:76, TrainInspector.tsx:33 pass none and keep the centre line).
- Track picking through `topSeg`: pick.ts:317, :448, :530; trackHover.ts:327.

## Deletes
- `centreOffsetWalker`'s body in networkEdges.ts (moved); `railProfiles`' own offset loop (now `railOffsetsM`);
  StrokeBuilder's `band && this.withStretch` gate; rendererStrokes.ts:238's "none on track".
- strokeWidth.test.ts: "one stroke covers its two tracks at their true spacing" at every zoom (now `spread` x), and
  the `bareApart` block's switch at `G = trackPx` (now `spread * G`); ui-map.md's "±2 m ... `trackPx + G`" sentence.

## What the player will see
Zoomed out, every piece of track is as thin as single track: a double, a four-track stretch, a pair with ways of its
own, a station's pushed-apart tracks, built and blueprint alike, and the track being drawn. In New York at zoom 15,
built single / double / quad: today 2.1 / 4.3 / 8.7 px, after 2.1 / 2.1 / 2.1; blueprint 6.6 / 8.8 / 13.2, after
6.6 each. Tracks part as she zooms in from about zoom 15.9 to 16.7 (one zoom further out in Helsinki), together with
the lines on them. At zoom 16 a built double is 2.7 px (today 6.5), a quad 3.9 (today 15.3). From 16.7 in, nothing
changes. So from zoom 15 to 16 a double can't be told from a single. Trains in Level/Speed/Profit stay on their drawn
track. No new player text. One changelog item: "Zoomed out, double and four-track track is drawn as thin as single
track, and its tracks part as you zoom in" (area map, `--fix`, note "her case b; extends T-6112").

## Edit time
No whole-world scan, no cache skipped. Per rebuilt piece drawn track by track, one walk over its rails (the cached
`railProfiles`); a preview walks its parts once; a pointer move moves only the hovered piece's rails. Patch posts
carry `band` for new pieces only; a whole post is 12 bytes more per track segment on the worker and the page. GPU
memory is unchanged (track already gets a zeroed band buffer, rendererStrokes.ts:201).

## Derived state
None new: the metres are derived from the rails and the centre line when a piece is built, both in its cache key
(networkEdges.ts:620); `spread` comes from the zoom each frame.

## Production files
- `trainworld/app/src/map/rendererParts.ts#TRACK_SPREAD_PX#laneState#laneOffPx`
- `trainworld/app/src/map/rendererShaders.ts#STROKE_VS#TRAIN_VS`
- `trainworld/app/src/map/rendererDraw.ts#strokeUniforms#rampEndSizes#trainsPass`
- `trainworld/app/src/map/renderer.ts#NetworkRenderer` (two uniform lists, `trackSpread`, `trainSpread`)
- `trainworld/app/src/map/trackStrokes.ts#StrokeBuilder#centreOffsetWalker#railOffsetsM#addDrawn#strokesFromDrawn#strokesFromPreview#railHit`
- `trainworld/app/src/map/networkEdges.ts#buildEdges#railOffAt#centreOffsetWalker`
- `trainworld/app/src/map/strokePost.ts#FIELDS`, `trainworld/app/src/map/rendererStrokes.ts#vaoOf` (one comment)
- `trainworld/app/src/map/toolDelete.ts#drawGone`, `trainworld/app/src/map/pick.ts#topSeg#pickHere`
- `trainworld/app/src/map/networkEval.ts#tripAt#pointAt#trainCarAt`
- `trainworld/app/src/map/trackSnap.ts#pickNodeTrack#snap`, `trainworld/app/src/map/lineTool.ts#viaTrack`
- Tests: `trainworld/app/src/map/strokeWidth.test.ts#*`, `trainworld/app/src/map/railHit.test.ts#*`
- Docs: `trainworld/docs/track-rules.md`, `trainworld/docs/ui-map.md`, `trainworld/wiki/tracks.md`, `trainworld/DECISIONS.md`
- Overlap: t6117 (bandRuns.ts, lineBands.ts) untouched. t6081 edits trackSnap.ts `pointerJoin` (here: one argument
  in `pickNodeTrack`); t6080 may touch the preview tools: run the usual overlap check at launch.

## Done command and tests
- `npm run check --prefix trainworld/app`; from `trainworld/app`, `npx vite-node src/map/<name>` for strokeWidth,
  railHit, bandConstants, crossoverPick, lineAhead and networkEval `.test.ts`; `node trainworld/checks/gates.mjs
  --change fix`. ghostLocal.test.ts is the orchestrator's (workers are refused its command, notes/T-6112.md).
- **strokeWidth.test.ts must show** (the shader's own slice, `u_spread` as an input):
  - At spread 1 every assert on master passes unchanged, the T-5878 pair-row block included. **Stop rule:** if one
    fails, stop and report it with its view and zoom.
  - At spread 0, for every look and kind at zoom 10 and 16, a double as one stroke and each member of a four-track
    piece (metres ±2, ±6) cover one track's width centred on the centre line.
  - At spread 0.5, a double as one stroke covers exactly its two members drawn one by one. Its lanes in modes 2/3 sit
    where the members do, and nothing jumps where it switches to track by track (`spread * G` = built width).
  - A planned line on a blueprint double still equals the double's colour pass, at spread 0, 0.5 and 1.
  - `TRACK_SPREAD_PX` ends at or before `LANE_PART_PX`.
- **railHit.test.ts must show:** the 10 cases pass at spread 1. On a four-rail piece (`line(-6)` ... `line(6)`, the
  file's fixture shape) at spread 0.5, a pointer on the drawn outer track hits slot 0, not slot 1. At spread 0 its
  tracks are `same`. The eased single never moves.
- **Game run and her sheet** (her `artifacts/trainworld/scratch/t6117/fetched/trainsworld-helsinki-day-105.save`,
  listed in docs/test-scenes.md, has quads and doubles; own Vite, `node trainworld/checks/play.mjs`):
  - Before any edit (the tree is still master): a four-track piece with a station and a double near it; if no
    blueprint four-track is there, lay one beside them by the player's path (Tracks 4, not constructed) and export
    the save, so both runs load the same one. Shots in Line and Level view where 4 m is 2, 4, 5, 6, 7 and 10 px
    (zoom from `laneState`), pixel counts across single, double and quad (built, blueprint), a train on the quad.
  - The same after. Stitched into `C:\Users\anita\projects\maps\artifacts\trainworld\review\t6116-sheet.png`: rows
    by zoom, before and after per view. **Stop rule:** at 7 and 10 px after equals before in the same run.

## Estimate and builder
- Similar: T-6112 (same shader, 13 files, tests) 37 min launch to landing; T-5836 (`railHit`, `laneOffPx`) 30;
  T-6066 28 (launches.jsonl, landings.jsonl). This adds a data path, trains and her two-run sheet: **about 85 min**.
  If the orchestrator wants margin, split by landing: L1 everything but trains (~65); L2 (new task) "Trains stay on
  parted pieces far out in Level/Speed/Profit": the `TRAIN_VS`, `trainSpread`, `tripAt` lines (~20).
- **Builder: Claude Opus** (map look; `npx vite-node` tests, which Gemini workers can't run). Budget: App logic
  row, plus one `perf_bench` NYC run (bytes and memory) for the posted track `band`, the orchestrator's call.

VERDICT: simplest
