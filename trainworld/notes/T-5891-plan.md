I couldn't save the plan file: the Write tool is disabled in this session, so the full plan is below. Nothing was run; it is written against master 5ccd23b4e, with T-5857 already landed.

# T-5891 plan: one-platform stations all drawn alike

**Ordering:** after T-5861. Paths are under `trainworld/app/src/` unless they start with `sim/` or `docs/`.

## Why they look three ways today
- **A** (a one way station on a plain 4 m double) is drawn as a bar with a bulge, flagged `ST_ONE` (networkStations.ts:476, :519).
  - Its width and bulge come from `oneBar` (stationGeometry.ts:434-437) and the station shader (rendererShaders.ts:736-747). Both mix the box's width on the ground with the track's width in screen pixels (`u_one`, set every frame from line widths at rendererDraw.ts:68-80 and :530-531). That is why the bulge changes size with zoom.
  - Before a double's two rails part on screen, the bar covers the whole stroke, so A looks like it covers both tracks.
  - Its grey platform strip (platform shader mode 4 with `ST_ONE`, :1028-1033) runs out to the bulge, which makes it wider too.
- **B and C** (on tracks pushed apart at the station) get a span over their own track from `spanForRun` (stationGeometry.ts:283-294): 4 m either side, hemmed (kept at its true width), no bulge.
- **Single-track stops** are a fourth variant of A: a bar centred on the track, sized by `u_one_mid`.

## 1. Simplest model and invariant
- **One box rule.** A one-platform station is one span over its one track, laid by `spanForRun` with the side its platform is on:
  - `SPAN_RIM_M` (4 m) past the track on the side away from the platform.
  - `ONE_FACE_RIM_M` (1.7 × 4 = 6.8 m) on the platform's side.
  - Each side is at most half the gap to a neighbouring track, as now.
  - Tram stops scale both by `TRAM_BOX`.
  - The box is always hemmed.
  - The bulge sits on the platform side over the middle half of the platform (`ONE_BULGE_K`, kept). It is `ONE_BULGE_SHARE = 0.25` of the box's true width deep, in metres on the ground.
- **One owner.** A new `oneBox` in trackStrokes.ts is the only producer of this span and its side. Five places call it: the map, the station tool's preview, its placed box, a box drawn ahead, and a move plan. The renderer draws the result as any hemmed span plus the bulge.
- **Inputs, all from the sim's row:** `slotOffs` (from T-5857), `slots`, and `faces`.
  - `station_faces` is widened from anchors to every home-piece station. Its existing default (the outer side of its track on 2+ tracks, stations.rs:199-202) then stays the only copy of that rule.
  - The one input the sim doesn't give is the drawn outside of a single-track stop with no laid face (`stationOutside`). It is read as now.
- **Which stations count:** `slots.length === 1`, an edge laid on at most one side of that track (`(face & 3) !== 3`), and the track doesn't split round a loop there. This needs neither `ClockNode.one` nor `oneHeading`.
- **Invariant:** every one-platform box comes from `oneBox`, and no station box takes its size or place from screen-pixel track widths. The bulge is 0.25 of the box's true width at every zoom. The preview while placing equals the placed box (R36).
- **Why nothing simpler works:**
  - Retuning A's bar to B's numbers keeps pixels inside a ground box, so the swing stays, and it keeps two shapes for one rule.
  - Converting the bar to metres but keeping it beside spans gives the rule two owners (the bar in two shaders plus `stationShape`, spans in `spanForRun`), with a second copy of the neighbour clamp.
  - Having the sim send the box isn't needed. The box is a pure function of the row plus the drawn outside, worked out once per station build and never repaired.
- **Why wait for T-5861:** T-5861 puts every station on track on a home piece, so every one has `slotOffs` and `slots`.
  - Before it, old by-axis node stations have neither. They would need about 15 lines of app geometry (±`HALF_GAP_M` plus `oneSideAlong`) that R37 forbids and T-5862 would delete.
  - T-5891 is P2 and not urgent, so waiting costs nothing.
- **Borderline calls (flagged as "on the edge"):**
  - **One-stroke doubles.** A plain double is drawn as one stroke from zoom 14 to about 17. The box sits at its track's real place, so there it covers its half of the stroke. That matches her "covering just one".
  - **Waiting room.** It is sized by its own box, as on every span box, so it gets smaller on these stations.
  - **Bulge.** It is not clamped against neighbouring tracks.
  - **Single-track side.** It stays derived by `stationOutside`. Storing it would need a laid face on every single-track stop, which is a separate task.

## 2. Steps
1. **sim/src/track/wasm/stations.rs `station_faces` (:171-215):** take the piece from `home_of`, not `anchor_of` (:177), and update the doc.
   - Test `t5891_end_station_faces_name_the_outer_side` in `wasm/onetrack_tests.rs`, on `scenes::node_station()`: `set_station_way(west, …)`, then expect `station_faces(west) == [slot, outer side]`.
2. **workers/stateRowsParts.ts `nodeOwnOf` (:522):** ask `station_faces` wherever `place !== undefined`. Update the doc of `ClockNode.faces` (protocolState.ts:273).
3. **map/stationGeometry.ts:**
   - Add `ONE_FACE_RIM_M` and `ONE_BULGE_SHARE`.
   - `spanForRun(bySlot, a, b, face = 0, k = 1)`: the rim on the face side is `ONE_FACE_RIM_M`, the other `SPAN_RIM_M`, both times k; `hemmed` whenever `face` is set. Other callers keep the defaults.
   - `stationShape`: no bar, no line shift, no `annexHalf`, no `kind.mid`. The bulge is `depth = 2 × ONE_BULGE_SHARE × halfWidth × perLoc`, with `{cy: one × 0.5 × depth, hl: ONE_BULGE_K × halfLength, hw: hw + 0.5 × depth}` (same fields as now).
   - `stationAnnexes` uses `aw = hw`. `stationMarginPx` drops its one-platform term. `boxKind` drops `mid`. Update the doc of `ST_ONE`.
4. **map/trackStrokes.ts `oneBox(offs, slot, face, outside, tram, end?)`:**
   - Returns `{span, side, trackOff, use}`, or null when edges are laid on both sides.
   - Face 0 takes `outside()`, which is already on the box's axis.
   - It mirrors where the box runs against its piece, the same way `stationSpans` does.
5. **map/rendererShaders.ts:**
   - Station vertex shader: for `ST_ONE`, `depth = 2·ONE_BULGE_SHARE·a_shape.w·perLoc`, `v_bulge = (depth, ONE_BULGE_K·hl)`, `v_lane = ±3`, `room = hw + depth`. The `oneBar` variable goes, and the waiting-room line uses `hw`.
   - Station fragment shader: delete the band shift (:888-889).
   - Platform shader: delete `u_one`/`u_one_mid` and mode 4's `ST_ONE` branch.
6. **map/rendererDraw.ts:** delete `cover`/`cr`/`ct`/`one`/`oneMid`/`ls`/`lt` (keep `wl`) and the two `u_one` loops. **map/renderer.ts:** drop the two uniform names.
7. **map/networkStations.ts `oneStation`:** the base box `c` is unchanged, and one-platform stations pass `spans = []`.
   - After `c`, compute `outsideOf` only when the face is 0. Key its cache on `c.line`, not `c`.
   - `oneBox` gives the span, and `spanBox` lays it over the base shape. Store it as `c.one`, and make a new entry `{...c, one}` when it differs, so the change is reported.
   - Flags: `ST_ONE`/`NEG` from `c.one`; `ST_SINGLE` on single track; flag 16 only when not one-platform.
   - One local `boxSpans(c)` helper serves the strips (:595) and the wedges (:670).
   - A one-platform station emits a single mode-3 strip.
   - Delete `oneSide`, `singleTrack`/`singleFace`/`single`/`out`, :588-591 and :631-632.
8. **Stand-ins:**
   - stationAhead.ts `drawnBox`/`heldStationBox` call `oneBox`; `mid` goes.
   - movePlan.ts `addStation` calls `oneBox` when `oldFlag` has `ST_ONE`.
   - lineAhead.ts:294 drops `ST_ONE_MID`.
   - `StationBox.mid` goes (protocolState.ts:670).
9. **map/stationTool.ts:**
   - `placedBox` calls `oneBox`.
   - `ghostShape` drops `mid`.
   - `pickSpans` gains `outside` and returns `side`. With one new slot and no existing one, it calls `oneBox` before the standard-layout return.
   - `stationGhost` passes the side to `boxGhost`, whose unused `_double`/`_outside` become `side` (toolMarks.ts:227, :242 pass 0).
10. **map/trackStrokes.ts:** delete `oneSideAlong`.
11. **map/stationWidth.test.ts:** add pieces `[6,-6]` and `[5,-5]`.
    - For every piece, single slot and face side, check the rims and caps and that the box is hemmed.
    - The two facing boxes on `[6,-6]` touch.
    - The bulge depth per local unit is the same at zoom 14, 16 and 18.
12. **Docs:**
    - docs/ui-map.md :598-607 becomes "One-platform stations"; also update :577 (tram) and :567.
    - docs/track-and-service.md :907-909: replace the bar-and-bulge sentence, including its stale "0.18", with a pointer to ui-map.md.

## 3. Readers, each with its one owner
- **The one-platform box.** Owner: `oneBox` over `spanForRun` (stationGeometry.ts:283).
  - networkStations.ts:445-447, :476, :479-513, :519, :573-634, :670
  - stationTool.ts:387, :397-401, :464-466, :481-530, :563-618, :721-729, :809-812; toolMarks.ts:227, :242
  - stationAhead.ts:44-63, :74-76; movePlan.ts:329-339, :375-377; lineAhead.ts:294; rendererSelect.ts:51-52 (unchanged)
  - Other `spanForRun` callers keep face 0: stationGeometry.ts:310, :315; stationTool.ts:513, :518, :526.
- **The bulge.** Owner: `ONE_BULGE_SHARE`/`ONE_BULGE_K`, drawn by rendererShaders.ts:736-747 and :893-895 and by `stationShape` (:586).
  - Readers of the `bulge` fields, unchanged: stationGeometry.ts:626, :875; demandOverlay.ts:640, :651; rendererDraw.ts:1191, :1194.
- **Pixel covers (all go):** stationGeometry.ts:413-437, :565-566, :605; rendererDraw.ts:68-80, :530-531, :826-827; renderer.ts:429, :436; rendererShaders.ts:18, :633-634, :738-746, :963-964, :1028-1033.
- **`ST_ONE_MID` (goes):** stationGeometry.ts:665-667, :675; rendererShaders.ts:18, :738, :1029; networkStations.ts:33, :519; lineAhead.ts:14, :294; movePlan.ts:11, :332; stationAhead.ts:14, :62.
- **`StationBox.mid` (goes):** protocolState.ts:670; stationTool.ts:387, :729, :811; stationAhead.ts:44, :62, :74-76; lineAhead.ts:294.
- **`oneSideAlong` (goes):** trackStrokes.ts:689; networkStations.ts:56, :476; stationTool.ts:26, :727.
- **`annexHalf` (goes):** stationGeometry.ts:508-509, :586, :719.
- **`station_faces`.** Owner: stations.rs:171.
  - App: stateRowsParts.ts:522, :545; networkStations.ts:483 (goes), :579-586.
  - Sim tests: spread_tests.rs:1276, :1589, :1596 (unchanged).
- **`ClockNode.one`/`oneHeading`:** drawing no longer reads them; stationAhead.ts:92-116 and the panel still do.

## 4. Deletes
- **stationGeometry.ts:** `StationStyle.one`/`oneMid`, `OneCover`, `ONE_END`, `ONE_BUMP`, `oneBar`, `annexHalf`, `kind.mid`, `ST_ONE_MID`, `boxKind().mid`, the one-platform term in `stationMarginPx`.
- **rendererShaders.ts:** `u_one`, `u_one_mid`, the bar block and `oneBar`, the fragment shader's band shift, the platform shader's `ST_ONE` branch.
- **rendererDraw.ts:68-79, :530-531, :826-827; renderer.ts:** the two uniform names.
- **networkStations.ts:** `oneSide`, `singleTrack`/`singleFace`/`single`/`out`, :588-591, :631-632, imports :33 and :56.
- **trackStrokes.ts:** `oneSideAlong`.
- **`mid`** everywhere: stationTool.ts, stationAhead.ts, lineAhead.ts, movePlan.ts, protocolState.ts. Also `boxGhost`'s `_double` and `_outside`.
- **Kept on purpose:** `ST_ONE`, `ST_ONE_NEG`, `ST_SINGLE`, `ONE_BULGE_K`, `stationOutside`, `ClockNode.one`/`oneHeading`.

## 5. What the player will see
Every station with its platform on one track looks the same: a slim box over its own track. It reaches a little past the track on the side away from the platform and 70% further on the platform side. A shallow tab sits at the middle of the platform side, about a quarter of the box's width deep and half the platform long. Box and tab are fixed on the ground, so their shape no longer changes as you zoom.
- One way stations on plain double track stop covering both tracks and lose the big tab.
- Single-track stops get the same box in place of their bar.
- The pushed-apart ones (B and C) get a wider platform side, a wider grey platform strip, and the tab. Two facing ones now touch.
- Riders waiting there fill the whole box as one platform.
- The preview while placing a single platform matches the placed station.
- Tram stops stay 30% narrower.
- A waiting room on these stations is smaller than before.
- No new player text. A changelog item (area map) is drafted: "Stations with a platform on one track all look alike: a slim box over their own track, wider on the platform side, with a small tab that keeps its size as you zoom."

## 6. Edit time
- No whole-world scan in any loop over stops, pairs or lines.
- `oneBox` is constant work per one-platform station, and only stations in the dirty set are rebuilt.
- `station_faces` for home stations costs O(platforms of that node) whenever its row is made.
- No cache is skipped: `stationOutside` stays cached, now keyed on the base line.
- Per frame, two uniforms and the cover maths go.

## 7. Derived state
None new.
- The box is worked out from the row and the drawn outside each time the station is rebuilt.
- Rebuilds are already triggered by `nodeSame` (`slotOffs`, `slots`, `faces`) and by the outside's existing edge and node tracking.
- Removed: the per-frame pixel covers.

## 8. Production files
- **Sim:** wasm/stations.rs, wasm/onetrack_tests.rs
- **App:**
  - workers/: stateRowsParts.ts, protocolState.ts
  - map/: stationGeometry.ts, trackStrokes.ts, rendererShaders.ts, rendererDraw.ts, renderer.ts, networkStations.ts, stationTool.ts, toolMarks.ts, stationAhead.ts, lineAhead.ts, movePlan.ts, stationWidth.test.ts
- **Docs:** docs/ui-map.md, docs/track-and-service.md
- **Overlap:**
  - T-5861 (after T-5978) must land first.
  - T-5858 (trackStrokes.ts) and T-5859 (movePlan.ts) mean a small rebase for whichever lands second.
  - Running trees t5685, t5815 and t5953 share no file.

## 9. Done command, tests, fixtures
- **Budget:** App logic plus the Rust suite (no `--full`) plus screenshots, no benchmarks.
- **Commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
  - `npm run check --prefix trainworld/app` (if Neon gets "tsc is not recognized" again, the orchestrator runs it)
  - stationWidth.test.ts through a scratch `run_stationwidth.mjs` that `loadApp`s it, copied from scratch/t5857
  - `node trainworld/checks/gates.mjs --change fix`
- **Sim fixture:** `scenes::node_station()` (scenes.rs:311), with its `west` station made one-track.
- **Game run (one):** a new game built the player's way through checks/lib/play.mjs (Single platform), modelled on scratch/t5857/check_t5857_plain.js.
  - Shapes: a plain double with a single platform on each track, a pushed-apart pair, and a single-track stop.
  - Check that each box's half width is (4 + 6.8) / 2 m with its middle 1.4 m off the track, that the bulge depth per unit is equal at zoom 15 and 17, and that every strip is mode 3.
  - Two screenshots: `t5891-z15.png` and `-z17.png` in the tree's scratch folder.

## 10. Estimate and builder
- **Size:** about +200 / -190 lines across 1 sim file, 14 app files and 2 docs.
- **Similar landings:** T-5857 took 70 minutes for +127/-121; T-5770 took 77 minutes for +439/-113.
- **Estimate:** 85-100 minutes, Gemini Neon. Every command above is on Neon's list, as T-5857 used them.
- **Split point if it runs long:** step 9's preview-while-placing part (`pickSpans` and `stationGhost`, about 20 lines) becomes its own task. The `mid` removals stay in the first landing.
- **TASKS.md:** T-5891 gains `{after:T-5861}`.

VERDICT: simplest - PASS
edit time ok - PASS
derived state: none - PASS
visible: every one-platform station is the same slim box over its own track, 1.7× wider on the platform side, with a bulge fixed on the ground; the preview while placing matches; waiting rooms on these stations get smaller
gaps: waits on T-5861 (otherwise it needs a fallback that R37 forbids); the "25%" reading is hers to check; below zoom 17 a plain double shows the box over half its stroke (on the edge, as she asked)

**For Anita (to relay)**

Check
- Her "its width can be like 25% the width of the station box" is read as the tab sticking out 25% of the box's width (2.7 m on a 10.8 m box) and running along the middle half of the platform, like A's. If she meant a short tab 25% as long, it's one constant to change.
