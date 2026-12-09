# T-5858 plan: previews draw the trial's rails; track order and drawn-ahead pieces read the drawn rails

Read-only round (Opus, 2026-12-09), written against master 0c75a4a46, after T-5837a, T-5856 and T-5857 landed. Landing d of
notes/T-5837-plan.md. Paths are under `trainworld/sim/src/track/` (sim) or `trainworld/app/src/` (app) unless they
start with `docs/`, `notes/` or `checks/`. Line numbers are master's; the worker re-greps each one.

**This is two landings, not one** (section 10): L1 (this task, T-5858) is the previews the sim answers, sim and app,
about 120 minutes. L2 (a new task, app only, about 45 minutes, after L1) is track order across a place and pieces drawn
ahead of the network. Together they are about 165 minutes, over the 150-minute cap.

## Context

- **What the page still works out itself** (the DECISIONS line "No offsets on the page", her 12-08: "we really want to
  be removing references to center lines wherever possible"). After T-5837a, T-5856 and T-5857, these readers still
  move a centre line sideways by the app's own offsets:
  1. `strokesFromPreviewTracks` (trackStrokes.ts:239) lays each track at `offsetsOf({tracks, spacing})` with
     `parallelTracks`. Readers: the reshape ghost (edgeEdit.ts:65), the node-drag and moved-pick ghost
     (`previewStrokes`, trackStrokes.ts:265), the track tool's local ghost (ghostLocal.ts:169) and the open-ground
     station ghost (stationFree.ts:110).
  2. `addPiece` (trackStrokes.ts:646) does the same for pieces drawn ahead of the network: `strokesFromPieces`
     (stationFree.ts:110; pending.ts:400) and `strokesFromRows` (aheadShow.ts:38; movePlan.ts:293, which is T-5859's).
  3. `slotOffsets` (trackStrokes.ts:434) gives base offsets by slot. Readers: `placeTracks` (oneTrack.ts:69) and the
     open-ground station's box (stationFree.ts:107). T-5857 left both for this task.
- **The sim already answers most of these with a trial network.** `preview_edge` (wasm/edits.rs:456),
  `preview_moved` (edits.rs:738, behind `preview_move_node` and `preview_move_nodes`), both move-plan versions
  (wasm/move_plan.rs:164, :250) and `preview_free_station` (wasm/stations.rs:487) each run the real edit as a trial. But
  they send the fit's centre line, plus a "lane" that is really a track count (`lane_of`, edits.rs:1157: 3 to 16 for 3+
  tracks), and the page spreads the tracks itself. So a preview of 3 or more tracks shows them evenly spaced: no
  station pushes, no eases at a joint, the default spacing instead of the one set. A shifted double is previewed on its
  centre line.
- **One preview already does it right:** `preview_route` reads `preview_route_pieces` (wasm/draw.rs:665) inside its
  trial (`trial_light` closure, draw.rs:313-330), with an unchecked sketch as the fallback when the trial is refused.
  This plan puts every other trial-based preview on the same path.
- **Step 1 of the T-5837 plan's landing d ("does each preview have a trial network?")**, answered by reading:
  - Reshape, node drag, moved pick, both move-plan versions, open-ground station: yes, each already runs a trial.
  - The track tool's local ghost (`ghost_tangent`, wasm/stroke.rs:817): no. It runs on the page with no network on
    purpose (T-4210, T-5443), so it has no eases to show; the worker's answer replaces it. Its tracks can still be laid
    by the sim, by the same spacing rule a new piece gets (`Tracks::slot_off_m`, tracks.rs:401) and the same lateral rule
    `preview_route_pieces` uses. That keeps the page free of offset code without making the ghost wait.
- **Found on the way:**
  - `EditWord.pieces` (protocolState.ts:720, type `NewPiece` :701) has no producer anywhere in app/src. pending.ts:400
    is dead code.
  - Node-drag previews also go through `parallelTracks` (`previewStrokes`). T-5837's plan did not name them.
  - The open-ground station's sim piece takes the track tool's spacing (`route_op` → `tracks_spaced`,
    draw.rs:593, `route_pitch`) and side platforms on each track (stations.rs:568). The ghost assumes 4 m and no
    pushes. So its track ghost and box are wrong today for 3+ tracks.
  - One meaning per number: preview `lanes` mean a lane width (0 to 255) in route previews (`lane_at`, draw.rs:816) but
    a track count in edge previews (`lane_of`). edgeEdit.ts:63-64 reads a lane under 255 as a track count, which would
    misread a real eased lane. This plan leaves one meaning: lane width.

## 1. Simplest model and invariant

- **Model: every track position the page draws is a point of a rail the sim laid.**
  - A preview of an edit draws the rails of the trial network the edit was checked on (`preview_route_pieces` over the
    pieces the edit changes), read inside that trial as `preview_route` already does.
  - A preview with no network (the local ghost) has its rails laid by the sim from the piece's spacing rule.
  - A piece drawn ahead of the network is drawn from the rails the edit's patch already carries (T-5837a,
    clockPatch.ts:61-70), with the network's own rule for one stroke or track by track (`drawnEdge`).
  - Track order across a place is read off those rails.
- **Invariant:**
  - After L1: no preview the sim answers is drawn from a centre line plus app offsets. `strokesFromPreviewTracks`,
    `strokesFromPieces`, `partLanes` and `preview_part_lanes` are gone.
  - After L2: `slotOffsets` and `slotOrder` are gone. `addPiece`'s offset branch has one reader left (movePlan.ts,
    T-5859), and T-5859 deletes it with `shifted` and `parallelTracks`, so the typecheck then enforces the rule.
  - A preview's `lanes` are lane widths only.
- **Why nothing simpler works:**
  - *Send each preview's per-track offsets and keep `parallelTracks`.* Fewer sim lines, but the page would still
    work out positions, which is the thing her rule removes. An ease or a station push also changes along the piece,
    so one offset per track is not enough.
  - *Draw 3+ track previews only from the worker's newest answer and drop the local ghost for them.* No `ghost_tangent`
    change, but the ghost would lag the pointer for 3+ track, which T-4210 and T-5443 removed.
  - *Read rails with a second WASM call after each trial.* That means two trials per pointer move.
  - *Fold `preview_route_pieces` into `rail_polylines_in` now,* so one function draws built track and previews. That is
    the end state, but it changes how every preview is stitched, sped and laned. It is T-5881's job
    ("the preview's ease_spans copy"). This plan routes every preview through `preview_route_pieces`, so T-5881 has one
    preview function to fold.
- **Cost in landings:** two (L1 about 120 min, L2 about 45). The T-5837 plan's 90 minutes was written before the
  node-drag previews, the open-ground station's pushes and the dead `EditWord.pieces` were found.

## 2. L1 steps (T-5858: previews the sim answers)

Steps name places by file and function. Line numbers are in the readers table (section 3) only; the worker greps.

**Step 1. wasm/draw.rs and wasm/stroke.rs: one trial-and-draw helper, one lateral rule**

1. draw.rs, beside `preview_route_pieces`: a type alias `Drawn` for the tuple `preview_route_pieces` already returns
   (points, speeds, lanes, member).
2. draw.rs, a new `TrackApi` method `trial_drawn`, generic over an inspect result and a draw result. It takes the op, an
   inspect closure over the trial world, and a draw closure over a network. It returns the trial's result (with the
   inspect value) and the draw value, if any.
   - The body is `preview_route`'s trial-then-fallback block, moved: try the op with `trial_light`, running inspect and
     draw on the trial world.
   - On a refusal, sketch the op unchecked, run draw on the sketched network, then unsketch.
   - Doc: "a refused ghost is drawn where it would lie".
3. draw.rs, a new `TrackApi` method `put_drawn`: `preview_route`'s block that swaps the answer's polyline for the drawn
   points, moved. It does nothing when the answer is a refusal stub (5 numbers) or the drawn points are empty.
   Otherwise it cuts the answer at the polyline's start, appends the drawn points, and sets `preview_speeds`,
   `preview_lanes` and `preview_member`.
4. draw.rs `preview_route`: calls both. Its crossings and ways stay in its inspect closure. Its behaviour is unchanged.
5. stroke.rs, beside `render_samples`: a new free fn `left_of`. It moves a point `off_m` ground metres left of heading
   `th`, scaled by `kk`: the rule `preview_route_pieces`' inner `point_at` uses today. `point_at` calls it. This is
   one lateral rule for both previews until T-5881.
6. draw.rs `tracks_spaced` becomes a free fn taking the track count and the pitch. Its one caller, `push_pieces`,
   passes the route pitch.
7. edits.rs `lane_of`: 0 for single track, 255 for anything more. Its doc says a refused preview with no rails to draw
   is one stroke. The 3..16 track-count meaning goes.

**Step 2. wasm/edits.rs and wasm/move_plan.rs: reshape previews draw the trial**

1. edits.rs `Reshape`: `before` and `after` change from vertex lists to the neighbour pieces' ids (optional). Set them
   in `reshaped_inner` where it handles each dragged neighbour. Their only readers are the two previews below.
2. edits.rs `preview_edge`:
   - The pieces are `before`, the edited piece and `after`, in stroke order.
   - It runs `trial_drawn` with the reshape's op, a no-op inspect, and `preview_route_pieces` over those pieces as
     draw.
   - It builds the answer with `preview_out` as today, then calls `put_drawn` with the polyline start after the vertex
     rows.
   - The fit-and-stitch block for `before` and `after` goes.
3. move_plan.rs `preview_edge_plan`: the same, with the move plan's trial ops as the op. Its fit-and-stitch block goes.
   It clears `preview_member` at its top, as `preview_edge` does.

**Step 3. wasm/edits.rs and wasm/move_plan.rs: node and pick drags draw the trial**

1. edits.rs `moved_by_inner`: the shapes tuple gains the piece id first, at each of its three pushes, where the piece
   id is in hand. Update the tuple type in `preview_moved`, `moved`, `moved_by` and `moved_by_inner`.
2. **Clear the preview fields before any early return** (check finding 2). Today `preview_move_node`,
   `preview_move_nodes` and move_plan.rs `preview_move_nodes_plan` return the 3-number refusal without clearing
   `preview_speeds`, `preview_lanes`, `preview_member` and `preview_marks`. Once the worker reads speeds for node
   previews (step 6), a refusal after an earlier answer would read the old speeds and throw the length check. Each of
   the three clears those four fields first, as `preview_route` and `preview_edge` do at their tops.
3. edits.rs `preview_moved`:
   - The changed pieces are the shapes' ids.
   - It runs `trial_drawn` with the op, a no-op inspect, and as draw `preview_route_pieces` over each piece on its own
     (one `Drawn` per piece).
   - The answer's layout stays: ok, cost, edge count, then per edge its vertex count, vertex rows, point count and
     points.
   - Each edge's points are its drawn points when there are any. Otherwise they are its fit's samples as today, with
     its fit's speeds and `lane_of` lanes.
   - `preview_speeds` and `preview_lanes` are the edges' own, joined with one -1 speed and one 0 lane between two
     edges. Skip the joining entry next to an edge with no points, so that the speeds count is always the points count
     minus one, as in the route preview.
   - `preview_member` is true when any edge's is. `preview_marks` stay from the trial result.
4. Delete `preview_part_lanes`: the field and its initialiser in wasm.rs, its setter in `preview_moved`, and its export
   in snapshot.rs.

**Step 4. wasm/stations.rs: the open-ground station's answer carries its rails and slot offsets**

1. wasm.rs, beside `preview_way`: three new `TrackApi` fields, initialised empty: `drawn_want` (the pieces whose rails
   the next station trial should read), `preview_rails` and `preview_slot_offs`.
2. stations.rs `free_station`:
   - At its top, clear `preview_rails` and `preview_slot_offs`.
   - Right before it calls `station_ops` with the route, set `drawn_want` to the route's new pieces when dry, else none.
3. stations.rs `attempt_with`, its `trial_light` branch:
   - Take `drawn_want` before the trial.
   - In the inspect closure, when there is a want:
     - read `rail_polylines_in` over those pieces;
     - find the station anchored on them with `platforms_on`, as `station_beside` does;
     - read its `station_slot_offs` (T-5857's owner of a station's per-track offsets).
   - On success, store both in `preview_rails` and `preview_slot_offs`.
4. polylines.rs, beside `preview_platform_way`: two exports. `preview_rails` is "`rail_polylines` of the last
   open-ground station preview's piece". `preview_slot_offs` is "its station's `station_slot_offs`".

**Step 5. wasm/stroke.rs: the local ghost's tracks laid by the sim**

1. `ghost_tangent` gains the track count and the pitch as its last two arguments.
2. When the ghost is drawn track by track, it lays each track with `left_of` at that slot's base offset. That is 3 or
   more tracks, or a double whose pitch is not `TRACK_PITCH_M`. The offsets come from `tracks_spaced` (step 1.6) and
   `Tracks::slot_off_m`, at the fit's render chainages, slots in order.
   - The tracks are concatenated. The speeds are each track's render speeds, with one -1 between tracks.
   - Otherwise the output is unchanged: one centre line.
   - This is `preview_route_pieces`' rule for a piece with no eases or pushes. Doc: "nothing of the network is read,
     so a start's ease or a station's push shows once the worker's answer replaces it".
3. The layout is unchanged. The speeds count now includes the breaks.

**Step 6. App: the worker sends what the sim drew**

1. clock.worker.ts `handlePreviewTrack`: `member` is read from `preview_member` for edge previews too, not only route
   previews.
2. clock.worker.ts `sendNodePreview`:
   - Add the speeds and lanes from `preview_render_speeds` and `preview_render_lanes`, with the same two length checks
     `handlePreviewTrack` makes, and `member` as there.
   - Drop the part boundaries and `partLanes`. The message carries speeds, lanes and member as the route preview's
     does.
3. protocolState.ts, the `preview` message:
   - Delete `partLanes` and `parts`.
   - Rewrite the `lanes` doc: "lane width per segment, as `speeds`: 0 single (or each track of a piece drawn track by
     track), 255 a 4 m double".
   - clockClient.ts drops both where it builds the `PreviewAnswer`.
4. clock.worker.ts, the `previewStation` handler: for an open-ground station that passed, read `preview_rails` through
   `railsByPiece`. Take each piece's tracks in slot order and convert each with `planeToLocal`, as `mapPatch` in
   clockPatch.ts does. Send them with `preview_slot_offs` as an optional `drawn` field (rails and slot offsets) when
   there are rails.
   - protocolState.ts: the `stationCheck` message gains the optional `drawn` field.
   - clockClient.ts: the `checkStation` callback type (the exported function and the class method) gains a last
     optional `drawn` argument, passed where the station answer is dispatched. Its other callers ignore it (section 3).
5. protocolState.ts: delete `NewPiece` and `EditWord.pieces`. In pending.ts, delete the line in `wordShow` that reads
   them and its `strokesFromPieces` import.

**Step 7. App: one drawing path for previews**

1. trackStrokes.ts `previewStrokes`: one `strokesFromPreview` call over the whole answer, with its speeds, marks, lanes
   (255 when absent), the given high-speed flag and `member`. Not a placement. The per-part merge goes.
2. edgeEdit.ts `edgePreviewStrokes`: one `strokesFromPreview` call with the answer's speeds, marks, lanes (when
   absent: 0 for single track, else 255), the piece's high-speed and tram flags, and `member`. The track-count read of
   the first lane goes.
3. nodeDrag.ts `placeTangent` (check finding 4): pass the answer's speeds to `endHeading`, reversed in the branch that
   reads the preview the other way round. `endHeading` already skips segments with a negative speed. Without that, the
   tangent guide of a 3+ track loose-end drag starts at the last track's end.
4. ghostLocal.ts:
   - `lay` passes the spec's track count and spacing to `ghost_tangent`.
   - Heights are laid per part. A part is the points between two negative speeds (speed k is the segment from point k
     to k + 1), each part from the start's height to the end's along its own length.
   - The answer's `member` is set on the `PreviewAnswer` itself, which already has the field (check finding 3). It is
     true for 3 or more tracks, or a double whose spacing is not twice `HALF_GAP_M`: the same test as step 5.2.
   - Its lanes are 0 when member or single, else 255.
   - `laidStrokes` keeps its signature. It becomes one `strokesFromPreview` call (a placement) with the answer's
     speeds, lanes, the spec's high-speed and tram flags, and the answer's `member`.
5. trackStrokes.ts, two new functions:
   - `addDrawn` draws one piece into a stroke builder as the network draws it from its sim rails, given an optional
     `DrawnEdge`:
     - with none, the piece's points as one stroke: lane 255 for a double, 0 for single track or a busway;
     - a one-stroke double (`oneStroke`) at its rails' middle (`midOf`) with its lane;
     - else each rail on its own, with `F_MEMBER` when there are several.
   - `strokesFromDrawnPiece` wraps `addDrawn` in a builder with the minimum segment length `strokesFromPieces` uses,
     and builds it.
6. stationFree.ts:
   - `ans` keeps the answer's `drawn` and the track count it was asked for.
   - `piece()` works out its `DrawnEdge` once: `drawnEdge` (networkEdges.ts) over the answer's rails in slot order,
     not apart, against the piece's line, when the answer is for this spot's key and has rails; else none. It keeps
     the result in the object it returns. `track()` reads that captured value, never `ans`. This matters because
     `freeClick` clears `ans` before it calls the track for the drawn-ahead piece (check finding 5). The click takes
     the rails `piece()` captured before that clear.
   - `track(ghost, bad)` is `strokesFromDrawnPiece` with blueprint flags, plus placement for the ghost and bad when
     refused, with the edge id stationFree uses today. That draws this spot's rails when its answer has come, else
     the line as one stroke.
   - The box span is the first `platformSpans` span over the answer's slot offsets and every slot. It is used for 3 or
     more tracks when the newest answer is for the same track count, else none. The box width is the same for any
     heading, so the newest answer's offsets serve the next spot too.
   - The redraw key in `freeGhost` also says whether this spot's rails are in.
   - Imports: `slotOffsets`, `strokesFromParts`, `strokesFromPieces` and `strokesFromPreviewTracks` go; `drawnEdge`
     and `strokesFromDrawnPiece` come in.
7. trackStrokes.ts: delete `strokesFromPreviewTracks` and `strokesFromPieces`. `parallelTracks`, `shifted`, `offsetsOf`
   and `addPiece` stay: `addPiece` still has `strokesFromRows` (L2 and T-5859).

**Step 8. Tests**

1. **New, wasm/lane_preview_tests.rs, `t5858_previews_draw_the_trial_rails`.** The fixture is a blueprint copy of
   `scenes::four_track()` (scenes.rs) without its `construct_all`: 4 tracks over 4 km, island stations at 500, 2000 and
   3500, so the tracks are pushed apart at each station. Three cases:
   - **Reshape:** `preview_edge` on the main piece with one corner at (2000, 150), then `set_edge_pis` with the same
     corner, then `rail_polylines_of` that piece. Split the preview points at negative speeds into 4 parts. Assert:
     - every preview point is within 5 cm of one rail of the committed piece;
     - `preview_member`;
     - at x = 2000 the outermost parts are more than three track pitches plus 1 m apart, which proves the pushes are
       drawn.
   - **Drag:** `preview_move_node` on the east end node to (4000, 300), against `move_node`'s rails. The same
     assertions, and the speeds count is the points count minus one. Then one refused drag (too far, as drag_tests.rs
     makes one) right after: its speeds and lanes are empty (step 3.2).
   - **Open-ground station:** `preview_free_station` with 4 tracks passes, then `add_free_station` with the same
     arguments. Assert:
     - `preview_rails` equals `rail_polylines_of` of the new piece, point for point (both come from
       `rail_polylines_in`);
     - `preview_slot_offs` equals `station_slot_offs` of the station in `last_stations`;
     - the slot offsets are not 4 m apart throughout, so the platforms' pushes reach the preview.
   - Free ends from `test_util`, as the file already imports them.
2. **New, wasm/tests/stroke_tests.rs, beside `the_ghost_tangent_is_the_previewed_route`:
   `t5858_the_ghost_tangent_lays_each_track_as_the_preview`.**
   - From a free start, at pitch 4 and 6 (`set_track_spacing`): `ghost_tangent` with 4 tracks against `preview_route`
     between the same free ends with 4 tracks.
   - The 4 parts equal the preview's 4 parts as sets, point for point within 1 mm.
   - Use end points where the preview lays one piece (`route_pieces` has one entry).
3. **Restated:**
   - lane_preview_tests.rs `edge_and_node_previews_carry_their_edge_lanes`: for 3 and 4 tracks the lanes are 0 with
     `preview_member`. The node half reads `preview_render_lanes` (aligned with the speeds) instead of
     `preview_part_lanes`.
   - stroke_tests.rs `the_ghost_tangent_is_the_previewed_route`: its `ghost_tangent` call passes 2 tracks at 4 m.
   - checks/t3134-single-ghost.mjs: the node drag is summed like the reshape and checked with the same `only(…, 0)`
     helper, in place of the `partLanes` and `parts` check.
   - **app/src/map/ghostLocal.test.ts** (check finding 1):
     - In its sweep, the "quad", "three" and "wide double" specs now get one part per track. For those, split the
       points at negative speeds and check each part:
       - it starts its slot's base offset from the start, within 1 mm, and ends that far from the pointer;
       - it turns one way only;
       - the heights run from the start's to the end's;
       - lanes are 0, and `member` is set.
     - Single and plain-double specs keep today's assertions.
     - Its `laidStrokes` stroke counts block stands as written.
4. **Running ghostLocal.test.ts and the t3134 check:**
   - The worker runs ghostLocal.test.ts as T-5857's worker ran stationWidth.test.ts: a scratch `.mjs` in its
     `artifacts/trainworld/scratch/<tree>/` folder that `loadApp`s it (checks/lib.mjs). Gemini has no `npx vite-node`.
   - If the test's WASM module cannot load that way, the worker says so in its report, and the orchestrator runs the
     test at landing.
   - The worker does not run checks/t3134-single-ghost.mjs (no standing checks in a tree). The orchestrator may run
     it once at landing.
5. **If a case doesn't reproduce in 2 runs** (the blueprint four-track pushes nothing apart, or the drag is refused),
   stop and report the shape. Don't add switches.

**Step 9. Docs**

- docs/track-rules.md:
  - R37, code column: add `wasm/draw.rs` `trial_drawn` and `preview_route_pieces`;
  - R37, check column: add `wasm/lane_preview_tests.rs` (`t5858_previews_draw_the_trial_rails`);
  - R36 (a preview is a dry run of the real edit): add the same test to its check column.
- docs/ui-building.md:
  - in "On open ground" (station tool), after "drawn as the track ghost", add "(each track where the station lays it,
    pushed apart by its platforms, once the worker has answered for the spot; a moment before, one stroke on its
    line)";
  - where a drag "previews the new shape" (blueprint reshaping), add "each track drawn where the edit lays it";
  - after "The track ghost of a piece of 4 draws each track" (station ghost), add "where it will be built".
- notes/T-5858.md: the worker's notes, and a pointer here.

## 3. L1 readers, found by search (owner first)

| Thing | Owner | Readers |
|---|---|---|
| `strokesFromPreviewTracks` (goes) | trackStrokes.ts:239 | edgeEdit.ts:23, :65; ghostLocal.ts:12, :169; stationFree.ts:15, :110; trackStrokes.ts:265 (`previewStrokes`) |
| `strokesFromPieces` (goes) | trackStrokes.ts:311 | pending.ts:16, :400 (dead: no producer of `EditWord.pieces`); stationFree.ts:15, :110 |
| `previewStrokes` (one call) | trackStrokes.ts:255 | blueprintBox.ts:34, :494, :513; nodeDrag.ts:28, :178, :193 (signature unchanged) |
| `PreviewAnswer.partLanes` / `preview_part_lanes` (go) | sim edits.rs:739, wasm.rs:213, snapshot.rs:262 | clock.worker.ts:1134-1135; clockClient.ts:1354; protocolState.ts:810; trackStrokes.ts:261; lane_preview_tests.rs:70; checks/t3134-single-ghost.mjs:90, :106 |
| `PreviewAnswer.parts` (goes) | clock.worker.ts:1123-1135 (`sendNodePreview`) | trackStrokes.ts:256 only; clockClient.ts:1354 (passes on); protocolState.ts:815; checks/t3134-single-ghost.mjs:90, :106 |
| `PreviewAnswer.lanes` (one meaning: width) | sim `preview_lanes` | trackDraw.ts:656 (route, already widths); edgeEdit.ts:63-66 (rewritten); ghostLocal.ts:161, :170; previewStrokes (new); checks/t3134-single-ghost.mjs:92-104 |
| `PreviewAnswer.member` | sim `preview_member` (snapshot.rs:254) | trackDraw.ts:656; now also edgeEdit and previewStrokes |
| `lane_of` (0/255 only) | edits.rs:1157 | edits.rs:497, :739, :1078 (`preview_out`, used by route, edge and move-plan previews); move_plan.rs:210 |
| `Reshape.before/after` (become ids) | edits.rs:576-591 | edits.rs:476-496; move_plan.rs:189-209 (both rewritten); `reshaped_inner` callers edits.rs:406, :467, move_plan.rs:146, :171 (`op` only) |
| shapes tuple (gains id) | edits.rs:934, :964, :1020 | edits.rs:726, :752, :767, :885; move_plan.rs:232 (`_`), :266-282 |
| `ghost_tangent` (two new args) | stroke.rs:817 | ghostLocal.ts:132; stroke_tests.rs:281; wasm.rs:515 (export) |
| `laidStrokes` | ghostLocal.ts:167 | trackDraw.ts:442, :459, :649; ghostLocal.test.ts:5, :122 |
| `ghostTangent` per-track output | ghostLocal.ts:115 | trackDraw.ts:386; ghostLocal.test.ts sweep :28-30 ("quad", "three", "wide double"), asserts :70-79 (restated, step 8.3) |
| node-preview `pts` with track breaks | edits.rs `preview_moved` | nodeDrag.ts:251, :257 (`placeTangent` → `endHeading`, which skips breaks only when given speeds: step 7.3) |
| preview fields left over from an earlier answer | edits.rs:722 `preview_move_node`, :785 `preview_move_nodes`; move_plan.rs:250 `preview_move_nodes_plan` | read by clock.worker.ts `sendNodePreview` after step 6.2 (length check throws on stale speeds: step 3.2) |
| `tracks_spaced` (free fn) | draw.rs:593 | draw.rs:610 (`push_pieces`); new: stroke.rs `ghost_tangent` |
| `point_at` lateral → `left_of` | stroke.rs (new) | draw.rs:800-805; stroke.rs `ghost_tangent` |
| `attempt_with` (reads `drawn_want`) | stations.rs:321 | stations.rs:318 (`attempt`), :808 (`station_ops_with`); only `free_station` sets the want |
| `stationCheck` message (gains `drawn`) | clock.worker.ts:1042, :1054, :1061, :469 | clockClient.ts:1358-1359 → `checkStation` callbacks: stationFree.ts:126 (reads `drawn`); stationTool.ts, ferryDraw.ts:508, :536 and checks/t1870-station-follow.mjs:74 (all ignore the new argument) |
| `ans` (stationFree.ts module state) | stationFree.ts:43 | `freeGhost` :131-132; `freeClick` clears it at :155 before `p.track(false)` at :160, so `piece()` captures the drawn edge (step 7.6) |
| `slotOffsets` | trackStrokes.ts:434 | stationFree.ts:107 (L1); oneTrack.ts:8, :69 (L2) |

Not changed, read only: `preview_route_pieces` (draw.rs:665, owner of how a previewed piece is drawn until T-5881),
`rail_polylines_in` (polylines.rs:202), `station_slot_offs` (net/stations.rs), `drawnEdge` (networkEdges.ts:229),
`railsByPiece`, `planeToLocal` (clockMain.ts:481).

## 4. L2 (new task, app only): track order and drawn-ahead pieces read the drawn rails

Suggested title "Track order and drawn-ahead track read the drawn rails", line track-drawing, {after:T-5858}, Neon or
Sonnet, about 45 minutes. Its Deletes block is at the end of this section. Copy it into the new task's note so
`--deletes` reads it. Steps name places; line numbers are in the readers below.

1. **trackStrokes.ts, new `pieceDrawn`:** a piece's drawn centre line and its rails, by id.
   - Look in the patched view (the `patchedNetOf` reader) when it holds the piece, else in `shownNet`.
   - The rails are the view's `DrawnEdge` rails, or the centre line alone when it has none.
   - Undefined when neither view holds the piece.
2. **oneTrack.ts `placeTracks`:**
   - **Reference:** the first piece's `pieceDrawn` line. Its middle is from `pointAlong` (stationSnap.ts) at one half,
     and its direction is that of the line's segment there (`nearestPoint`).
   - **Each picked piece:** its `pieceDrawn`. With none, skip the piece, with a dev-only `console.error` as `looseAt`
     does.
   - **Each slot below its track count:**
     - its rail is that slot's rail, or the one line when the rail count differs (a busway);
     - `across` is the signed distance of that rail's point nearest the reference middle, left of the reference looking
       a to b, in local units with y south, using the left normal `shifted` uses.
   - `slot`, `dir` and the sort stay. The node-midpoint `mid`, the lateral from latitude and longitude, the `same`
     flip and the `slotOffsets` import go.
   - Doc: "ordered from the north side across, each track where the sim draws it, measured at the first piece's
     middle".
3. **aheadShow.ts `draw`:**
   - It reads the tools' view with `clickNet` (clickMap.ts) over the drawn network.
   - Each laid piece carries an optional drawn edge:
     - the view's `DrawnEdge` when the view's points for that id are the very points being drawn;
     - null when they are but it has no `DrawnEdge`;
     - absent when the view has other points for it.
   - `strokesFromRows`' piece type gains that optional field and passes it to `addPiece`.
4. **trackStrokes.ts `addPiece`:**
   - Given a drawn edge or null, it is `addDrawn` (L1). Null means the network draws the piece on its line.
   - With the field absent (only movePlan.ts now), it keeps today's offset branch until T-5859.
   - Its doc says which reader is left.
5. **Delete `slotOffsets` and `slotOrder`** from trackStrokes.ts. types.ts: the `offsets` field's doc says "by slot:
   the sim's rails (`pieceDrawn`)".
6. **docs/ui-building.md, the track picture:** "...shows the place's tracks as short strokes from its north side (west
   for north-south track), in the order they are drawn across the place".
7. **Done:**
   - `npm run check --prefix trainworld/app`;
   - `node trainworld/checks/gates.mjs --change refactor --deletes <its note>`;
   - one game run on a new game: a 4-track piece with an island station, picked, and the bar's track picture listing
     4 tracks in drawn order (read through the panel's labels with `play.mjs`); then Add a track, with the drawn-ahead
     strokes read before the network lands (`aheadNow` in aheadShow.ts).
8. **L2 readers** (owner first):
   - `placeTracks` (oneTrack.ts:51): trackHover.ts:367, TrackPicture.tsx:47, TrackInspector.tsx:116.
   - `PlaceTrack.across`: oneTrack.ts:71 only (the sort).
   - `slotOffsets` (trackStrokes.ts:434): oneTrack.ts:8, :69 after L1.
   - `slotOrder` (trackStrokes.ts:430): `slotOffsets` only.
   - `strokesFromRows` (trackStrokes.ts:323): aheadShow.ts:38; movePlan.ts:293 (T-5859).
   - `clickNet` (clickMap.ts:43), read only.
9. **L2 Deletes:**
   - symbols: slotOffsets, slotOrder
   - net lines: <= 0

## Deletes

symbols: strokesFromPreviewTracks, strokesFromPieces, partLanes, preview_part_lanes, NewPiece

- **What goes:**
  - `strokesFromPreviewTracks` and `strokesFromPieces`;
  - `previewStrokes`' per-part merge (about -30 lines);
  - the reshape previews' fit-and-stitch blocks (edits.rs and move_plan.rs, about -45);
  - `preview_part_lanes`, `partLanes` and `parts`;
  - `lane_of`'s track-count meaning;
  - the dead `EditWord.pieces`.
- **What each held up, and what holds it now:**
  - `strokesFromPreviewTracks` drew 3+ track previews where the answer had no per-track points. Every answer now has
    them: the trial's rails (steps 2-4), or the sim's lay of the local ghost (step 5).
  - The fit-and-stitch blocks drew the neighbour piece a reshape drags along. `preview_route_pieces` over
    `[before, id, after]` draws all three, stitched as the route preview's pieces are.
  - `partLanes` told `previewStrokes` each dragged piece's count. The per-segment `lanes`, `speeds` breaks and `member`
    say it now.
  - `strokesFromPieces` drew a word's new pieces and the open-ground station ahead of the network. The first had no
    producer. The second is `strokesFromDrawnPiece` from the answer's rails.
- **Gate kind:** `--change fix` (3+ track previews move to where the track is built).
- **Not deleted here:** `parallelTracks`, `shifted`, `offsetsOf` and `addPiece`'s offset branch (movePlan.ts through
  `strokesFromRows`, T-5859); `slotOffsets` and `slotOrder` (L2); `centerOffsetM` (see "Not in this task").

## 5. What the player will see

**L1.** While reshaping blueprint track, dragging a track end or node, or moving a picked stretch, a piece of 3 or
more tracks now previews each track where the edit will lay it. Tracks part around island and side platforms,
ease where they meet track at another spacing, and sit at the spacing the piece has. Before, the preview drew them
evenly spaced 4 m apart. The same holds for a double that is wider than 4 m, pushed apart at a station or shifted off
its line; before, it was previewed as one stroke on the piece's line. Constructed track dragged into a move plan
previews the same way. A station placed on open ground with 3 or more tracks shows its track ghost where the
station lays it, platforms' pushes and the track spacing setting included, and its box covers those tracks. Before
the worker has answered for a spot, which takes a moment, that piece shows as one wide stroke on its line. The track
tool's ghost while drawing 3 or more tracks looks as before: it is now laid by the game's own rules. Reshape and
drag ghosts now carry each segment's speed, as the drawing ghost already does. No new player text. One changelog item
(`--fix`, track drawing): "Previews of three or more tracks, and of wide or pushed double track, show each track
where it will be built."

**L2.** Usually nothing. The selection bar's track picture and the track panel's "Track 2, eastbound" numbering list
tracks in the order they are drawn, where a bundle's pieces curve away from each other. Right after an edit, before
the map catches up, track drawn ahead of the network shows 3 or more tracks and pushed doubles on their real rails
instead of evenly spaced. No player text, no changelog item.

## 6. Edit time

**Edit time ok.**

- **Reshape and drag previews:** the same trial per answer as today (`trial` is `trial_light` with a no-op closure,
  world/history.rs:250-251). It adds `preview_route_pieces` over the 1 to 3 changed pieces, sampled per track. This
  is no new whole-world work:
  - one `spread_all` index (net/spread.rs:1593), a lazily built index over stations with pushes, where the trial
    dirtied it, which the route ghost already pays per answer;
  - no scan inside a loop over pieces, stops or lines;
  - no cache skipped.
- **On the edge:** a refused reshape or drag answer now also sketches the op unchecked to draw it where it would lie
  (one sketch and unsketch), as the route ghost already does (draw.rs:323-330). Dragging past a refusal on a big
  save is where to look first if a drag feels slower. No benchmark is asked for: the same work already runs on every
  route ghost frame.
- **Open-ground station:** `rail_polylines_in` for one new piece and one `station_slot_offs`, inside the trial it already
  runs per spot.
- **Local ghost:** per frame, track count × samples of pure geometry, no network read.
- **L2:** `placeTracks` runs one `nearestPoint` per rail of the picked pieces per panel render. `aheadShow` does one map
  lookup per drawn-ahead piece.

## 7. Derived state

None.

- The preview fields (`preview_rails`, `preview_slot_offs` and the existing speeds, lanes and member) are rewritten
  by each preview call and live only until the next, like `preview_way`.
- `drawn_want` is taken by the one trial it is for.
- The page keeps the answer's rails only beside that answer (`ans` in stationFree.ts).
- L2 reads the network the page draws, or the patched view, at the moment it asks. It stores nothing.
- Removed: the page's per-track spread of previews, the per-part track counts, and the dead `EditWord.pieces`.

## 8. Production files

- **L1 sim:**
  - code: wasm/draw.rs, wasm/edits.rs, wasm/move_plan.rs (`preview_edge_plan` only), wasm/stations.rs (`free_station`,
    `attempt_with`), wasm/stroke.rs, wasm/polylines.rs (two exports), wasm/snapshot.rs, wasm.rs (fields);
  - tests: wasm/lane_preview_tests.rs, wasm/tests/stroke_tests.rs.
- **L1 app:** workers/clock.worker.ts, workers/clockClient.ts, workers/protocolState.ts; map/trackStrokes.ts,
  map/edgeEdit.ts, map/ghostLocal.ts, map/stationFree.ts, map/nodeDrag.ts (`placeTangent` only); game/pending.ts.
  Test: map/ghostLocal.test.ts.
- **L1 check:** checks/t3134-single-ghost.mjs.
- **L1 docs:** docs/track-rules.md (R36, R37), docs/ui-building.md (:769, :829, :1135), notes/T-5858.md.
- **L2:** app/src/map/trackStrokes.ts, app/src/game/oneTrack.ts, app/src/map/aheadShow.ts, app/src/game/types.ts (a
  doc line), docs/ui-building.md (:956).
- **No overlap with sim/src/track/wasm/platforms.rs, route_search.rs or lines.rs** (T-5916's and T-5684's trees).
- **Overlap to rebase:**
  - **T-5978** (running, tree t5978) edits wasm/draw.rs :127-273 (`clear_station_ops`, `fresh_nodes`). L1 edits draw.rs
    :288-354, :593-610 and :665-850. These are separate hunks, so a rebase.
  - **T-5891** (planned) edits wasm/stations.rs, protocolState.ts and trackStrokes.ts, in other functions (station
    box rows, `ClockNode`). Rebase whichever lands second.
  - **T-5859** edits wasm/move_plan.rs `move_plan_rows` and movePlan.ts. L1 touches only `preview_edge_plan` in
    move_plan.rs. T-5859 stays {after:T-5858} and should also wait for L2, since it deletes `addPiece`'s offset
    branch once movePlan.ts is the last reader.
- **Untouched:** net/, world/, wasm/across.rs, wasm/wedge.rs, networkEdges.ts, networkStations.ts, stationTool.ts,
  movePlan.ts, clickMap.ts, clockPatch.ts.

## 9. Done commands, fixtures, stop rules (L1)

- **Budget row:** App logic, plus the Rust suite for the sim change (no `--full`: no route or capacity moves). No
  benchmarks.
- **Commands** (Neon's allowlist, as T-5857 used them):
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
  - `npm run check --prefix trainworld/app`. If "tsc is not recognized" comes back, as it did for landing a's Neon,
    report it and the orchestrator runs it.
  - `node trainworld/checks/track-rules.mjs --enforce`
  - `node trainworld/checks/gates.mjs --change fix --deletes trainworld/notes/T-5858-plan.md`
- **Game run (one):**
  - New game. Built the player's way through checks/lib/play.mjs: a 4-track blueprint piece about 3 km long with an
    island station near its middle.
  - Ask the clock client for a node preview of the piece's end and an edge preview with one corner, as
    checks/t3134-single-ghost.mjs asks for its reshape and drag. Report for each: `member`, the part count, and the
    outer parts' spread at the station.
  - Also run ghostLocal.test.ts through a scratch `.mjs` (step 8.4) and report its result, or that it could not load.
  - Then a 4-track open-ground station with the track spacing at 6 m: report that the answer's `drawn` has 4 rails and
    that the slot offsets are 6 m apart or wider.
  - One screenshot of the drag ghost to `artifacts/trainworld/scratch/<tree>/t5858-drag.png`.
- **Fixtures to copy:** `four_track` in wasm/tests/scenes.rs (without `construct_all`); the imports at the top of
  lane_preview_tests.rs; `tangent_start` in stroke_tests.rs for the ghost's shape.
- **Stop rules:**
  - A reshape or drag whose pieces are not live in the trial (`preview_route_pieces` returns no points: move-plan ids
    that change in `move_plan_ops`). Stop and report the preview, the ids and what the trial holds. Don't fall back to
    the fit silently.
  - A preview point more than 5 cm off every committed rail. That is the sim's own two rail formulas disagreeing
    (T-5881). Report the point, the piece and both positions. Don't widen the tolerance.
  - `strokesFromPreview` throws "Preview speed/segment length mismatch" on a reshape or drag ghost. Report the answer's
    point and speed counts. Don't drop the speeds.
  - No station is found on the new piece in the open-ground trial (`platforms_on` empty). Report and stop.
- **Must hold as they are:** lane_preview_tests.rs `route_preview_lanes_follow_the_track_count` and
  `flyover_preview_has_single_legs_on_a_double_route`; offset_tests.rs (its route preview member cases);
  tests/drag_tests.rs; tests/reach_tests.rs; move_plan_tests.rs; polylines_tests.rs
  `t5857_station_offsets_are_the_drawn_rails`; station_tests.rs `preview_station_agrees_with_add_station`.

## 10. Estimate and builder

- **Similar landings, launch to landing** (launches.jsonl, landings.jsonl):

  | Task | Lines | Minutes | Notes |
  |---|---|---|---|
  | T-5857 | +127/-121 | 70 | sim and app |
  | T-5856 | +181/-150 | 60 | app |
  | T-5854 | +347/-764 | 59 | app |
  | T-5836 | +132/-188 | 29 | app |
  | T-5837a | +314/-162 | about 320 | app and worker, with a rerun and a review |

- **L1:** about +300/-190 lines, about 110 of them tests, over 9 sim and 9 app files (and ghostLocal.test.ts), plus a WASM build and one game
  run. **About 120 minutes, Gemini Neon** (track default). Every design call is settled above. The open ones are stop
  rules, not choices.
- **L2:** about +60/-55 lines, app only, one game run. **About 45 minutes**, Neon or Sonnet.
- **Why not one landing:** together about 165 minutes. L2 shares only trackStrokes.ts with L1 and needs L1's
  `addDrawn`, so it goes after L1 and can launch the moment L1 lands.
- **Orchestrator edits to TASKS.md:**
  - T-5858: title "Previews read rails from the sim"; Context "L1 of notes/T-5858-plan.md: reshape, drag and
    open-ground station previews draw their trial's rails, the local ghost's tracks laid by the sim; Neon, about 120
    minutes"; Goal unchanged.
  - New task for L2, as section 4 says.
  - T-5859 gains {after:} the L2 task too.

## Not in this task

- **edgeEdit.ts `piLocal` (:136-156) with `centerOffsetM` (trackStrokes.ts:478):** the reshape squares are placed off
  the centre line by the piece's mean offset along an app miter. This is page offset code that T-5859's typecheck
  rule would not catch, since it calls neither `shifted` nor `parallelTracks`. Suggest adding it to T-5859 or T-5881:
  `edge_pis` could send each square where it is drawn.
- **networkEdges.ts `isApart` and `isWideDouble` over `offsetsOf` (:208-209, :613):** they decide from base offsets
  whether a double is drawn track by track, while `drawnEdge`'s `pairLane` already decides it from the rails. That is
  two owners of one look decision; a fold for T-5881 or the code health review.
- **`preview_route_pieces` against `rail_polylines_in`:** two sim samplers of one rail. That is T-5881. This plan only
  makes every preview use the first.
- **A station sliding along its piece in a drag:** its piece's pushes move, but that piece is not in the drag's
  shapes, so its tracks are not previewed. The same as today.

## For the orchestrator

- **Not what the T-5837 plan's landing d said:**
  - It is two landings.
  - Node-drag and move-plan previews are readers too.
  - The local ghost has no trial and gets the sim's lay instead.
  - `EditWord.pieces` is dead code.
- **On the edge, not a question for her:** before its answer arrives, a 3+ track open-ground station shows one wide
  stroke on its line, for a moment per spot. The alternative was showing the previous spot's rails at the old
  heading, which lags the box.
- **Tell Anita after L1 lands** (Test, once built where she plays): drag the end of a 4-track blueprint piece that has
  an island station. Each track's ghost should part around the platforms as the built track does.

VERDICT: simplest (every preview drawn from the rails its trial lays, through the one `preview_route_pieces`; the local ghost laid by the sim's spacing rule)
edit time ok (one `preview_route_pieces` over the changed pieces inside the trial each preview already runs; on the edge: a refused answer's unchecked sketch, as the route ghost already pays)
derived state: none
visible: 3+ track and wide or pushed double previews (reshape, drag, moved pick, move plan, open-ground station) show each track where it will be built; the open-ground station's box covers its tracks as laid; reshape and drag ghosts carry segment speeds; L2: track picture order and drawn-ahead stand-ins follow the drawn rails
limits: over one landing, so split: L1 about 120 min (T-5858), L2 about 45 min (new task, after L1)
gaps: edgeEdit `piLocal` and `centerOffsetM`, and `isApart` over offsets, stay (named for T-5859 and T-5881); the reshape and drag 5 cm tolerance rests on T-5881's two samplers agreeing; ghostLocal.test.ts is run by the worker through a scratch loadApp `.mjs`, or by the orchestrator at landing if its WASM can't load there
check answered (notes/T-5858-check.md): ghostLocal.test.ts restated and its run named (steps 8.3-8.4); preview fields cleared before the three early returns (step 3.2); `member` set on the PreviewAnswer, no `laidStrokes` signature change (7.4); `piece()` captures the drawn edge before `freeClick` clears `ans` (7.6); ferryDraw.ts added to readers; `placeTangent` passes speeds (7.3); steps are places by file and function
