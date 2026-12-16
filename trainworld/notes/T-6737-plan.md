# T-6737 plan: station platforms drawn between their tracks across a spacing change

**Call made mid-build, 12-16 15:23 (orchestrator, answering t6737's question 1):** From the orchestrator: The plan's checks: the three screenshots in one NYC game run, the stationWidth unit test, the t2217 check, typecheck and gates. They are the plan's own done check, not extra. No benchmarks. Question: "Brief limits UI checks to one screenshot plus typecheck. Newer approved plan names three screenshots in one NYC run, stationWidth and t2217 tests too. I recommend the plan checks, no benchmarks. Which budget applies?"

**Call made mid-build, 12-16 15:35 (orchestrator, to t6737):** Review findings: Opus visual review PASS (artifacts/trainworld/claude-reviews/t6737-visual.md). Neon code review (artifacts/trainworld/gemini/t6737-review.md), one finding to fix: rendererDraw.ts binds u_offsets on TEXTURE13, which is strokeProg's u_sel_edges (rnd.selEdgesTex), right before trackStrokes draws, so selected-track edges would read the platform offsets. Bind the offsets on a texture unit nothing else uses, chosen where the other units are listed so there is one place that names them; don't restore-after as a patch. Check it with one NYC screenshot with a track selected beside a station, plus typecheck and gates, then report.

**Call made mid-build, 12-16 15:37 (orchestrator, answering t6737's question 1):** From the orchestrator: Unit 9 with one shared binding list for the stroke and station passes, as you recommend: unused during those passes is what matters, and the list makes the next clash show up in one place. Keep the below-16 convention. Question: "All units 0 through 15 appear across the whole renderer. Unit 9 is unused throughout strokes and stations, only bound later by trains, as Neon suggests. Unit 16 would be globally unique but curvedTerminus.test.ts documents a below-16 convention. I recommend 9 with a single shared binding list for the interleaved stroke and station passes. Do you mean unused during these passes or globally unique?"

Against master d6b199118, from the code only (nothing run). App only; paths under `trainworld/app/src/` unless they
start `docs/` or `checks/`. The bug (artifacts/trainworld/review/t6727/built.png, NYC, a 200 m island across regular
12 m | high-speed 4 m): the rails narrow inside the box while the grey strip stays 12 m wide. Built rails stay put and
a station sits over whatever track is under it (a-2026-12-16-11, answered no from her 12-12), so the drawing follows.

## Simplest model and invariant
- **Invariant: a station's box and platform strips are laid from where its own tracks are drawn at each point along the
  platform; the middle sample (`slotOffs`) is never stretched over the whole length.** R37 applied to platforms.
- **Nothing new is stored or asked of the sim.** For every anchor station the sim already sends each platform track's
  drawn polyline across joints (`station_platform_way`, T-5770). `platformWayLine` (map/stationGeometry.ts) samples each
  at the 13 box points, averages them into the box line and drops the rest. It keeps it instead: each track's offset
  left of the box line at each point (the **lateral table**), from the same loop.
- **Keyed by the middle offset, not by slot.** Each way row carries `off_at_s`, the same number as `slotOffs[slot]`
  (both `rail(e, key).off_at(s)`). `offAlong(table, point, middleOff)` is piecewise linear across the rows (exact at
  every track; past the outer ones it keeps the nearest track's shift), so nothing maps keys to slots, and the ghost's
  pick rows (offsets only) can use it later.
- **No table** where no track moves more than `standardLayout`'s 0.01 m off its middle offset: every station but those
  over a spacing change or taper, which draw exactly as today.
- **Strips:** each edge at point i is its track's `offAlong` there. **Box:** stays one width (box shader, outline, hit
  test and waiting rooms read one half width), spanning its tracks' envelope over all 13 points.
- **Why nothing simpler:** straightening the rails under the platform was refused (a-2026-12-16-11); a box per piece
  misses a taper's ease inside one piece; one scale factor per point is exact for two tracks only, not 3+ with their
  own pushes. A box narrowing with the rails needs a width per point in shader, outline and hit test: "Not asked for".

## Track rules (docs/track-rules.md, 107 rows)
Added 0, removed 0: platforms drawn from the per-track paths is the only sane reading of R37. Its code column adds
`app/map/stationGeometry.ts` `platformWayLine`, its check column `app/map/stationWidth.test.ts`. Nothing to fold.

## Changes (one landing, Astra)
1. **map/stationGeometry.ts**
   - `platformWayLine` also returns the lateral table: per way row, its middle offset then its offset (ground m, left
     looking along the line, a to b) at each of the 13 points, measured from the line it returns along that point's
     normal, rows sorted by middle offset; absent as above. It returns line and table together, so its three readers
     unwrap the line: `PlatformLines` (step 3), `buildMovePlanDraw` (step 8) and the ghost's `platformWayLocal`
     (workers/clock.worker.ts), which indexes the result as an array today and takes only the line in this landing.
   - New `offAlong` (as above) and `offRange` (a track's least and greatest offset over the 13 points).
   - `spanForRun` and `platformSpans` take an optional table: the run's lo and hi come from `offRange` of each slot's
     middle offset. The rim cap toward a neighbour track stays at the middle.
2. **map/trackStrokes.ts:** `stationSpans` and `anchorSpans` pass the table through; a station with a table is never
   `standardLayout` (it gets spans). `OneRow` gains the table and `oneBox` spans its track with it; `trackOff` stays
   the middle offset.
3. **workers/platformLines.ts `PlatformLines`:** `of` and `peekOf` return the line with its table, one object, the same
   object while unchanged. An anchor's kept entry is reused only when line **and** table are equal (a symmetric push
   change leaves the line equal and moves the table). Node stations (`lineOf`) have no table.
4. **Rows:** `RowEnv.platformLine(Now)`, `NodeOwn`, `nodeOwnOf`, `nodeRow`, `nodeSame` (workers/stateRowsParts.ts) carry
   `lineOffs` beside `line`, compared by identity as `line` is. `ClockNode` (workers/protocolState.ts) and `TrackNode`
   (game/types.ts) gain `lineOffs`; `nodeOf` (workers/clockSnapshot.ts) copies it. `stationGeo` (workers/clockDemand.ts)
   reads the line from the new object.
5. **map/networkStations.ts `buildStations`:**
   - Box spans (`stationSpans`, `oneBox`, the planned-platform boxes) take `n.lineOffs`.
   - A station with `lineOffs` counts as drawn track by track (its `each` is `drawnEach` or a table present). Otherwise
     side platforms on an unspread 4 m double reaching into a 12 m double take mode 4 (fixed screen px, no offsets) and
     sit inside the 12 m rails; with it they take mode 3 from their track's offset, which the table moves per point.
   - Strips: where the table exists, each strip (main and extra boxes, the one-box strip too) gets a row of 13 point
     pairs in a new buffer: how far its two packed edges move from their middle values at each point (zero for a
     direction column, none for mode 4). Its row number + 1 goes in the packed column's free bits above the uses
     (bit 7 up; exact in a float up to about 131k rows); 0 means no row. One buffer serves both strip sets.
6. **map/networkTypes.ts `NetworkBuffers`:** the new buffer (absent when empty); `networkFromState` (map/network.ts)
   returns it.
7. **Renderer:** `setNetwork` (map/renderer.ts) uploads it as a texture (`TexName` in map/rendererParts.ts gains its
   name, so the renderer's `tex` record gains the key; `platU`'s uniform list gains the sampler);
   `stationsPass`'s `drawPlatforms` (map/rendererDraw.ts) binds it on a unit not bound in that pass. `v_w` becomes an
   interpolated varying in both `PLATFORM_VS` and `PLATFORM_FS` (flat today), so each triangle's edge smoothing and
   chevrons take the width at their own point, a pinched one included.
   `PLATFORM_VS` (map/rendererShaders.ts): decodes the row; each vertex adds its point's pair to the strip's two edge
   columns (z, w) before working out y0/y1. The too-thin check stays on the middle values; a vertex where the strip pinches collapses to
   zero width (never moves the whole strip). `PlatGather` (map/stationCull.ts) copies the packed column as is: no edit.
8. **Other box drawers, one argument each:** `drawnBox` (map/stationAhead.ts) and `placedBox` (map/stationTool.ts)
   pass `nd.lineOffs` / `node.lineOffs`; `buildMovePlanDraw` (map/movePlan.ts) keeps the table `platformWayLine` gives
   it for an anchor and passes it to `oneBox` and `stationSpans`.
9. **docs/ui-map.md** "Inside the white": the grey strips follow the tracks along the platform where their spacing
   changes, and such a box is as wide as its widest point. **docs/track-rules.md** R37 as above.
10. Changelog (track, `--fix`): "Station platforms across a change in track spacing are drawn between their tracks
    along the whole platform", `--note "fixes unreleased T-6727 (c715)"`. No player strings.

## Readers, from a search (owner first)
- `platformWayLine` (stationGeometry.ts:188): platformLines.ts:201, movePlan.ts:289, clock.worker.ts:1213-1223
  (`platformWayLocal` reads it as an array: `wl.length`, `wl[i]`; unwraps the line).
- Strip shader's own state: renderer.ts:119 (`tex` record), :435 (`platU` uniforms); `v_w` at rendererShaders.ts:1074
  (VS), :1167 (FS), read at :1191 (edge smoothing) and :1194 (chevrons). `each` at networkStations.ts:602, read :607, :616.
- `PlatformLines.of`/`peekOf` (platformLines.ts:155, :178): clockMain.ts:363-365; stateRowsParts.ts:100, :102, :567;
  clockDemand.ts:334; checks/t2217-buildings.mjs:32; checks/incremental-state-rows.mjs:66 (passes it through).
- `ClockNode.line`, beside which `lineOffs` goes (protocolState.ts:292): stateRowsParts.ts:166, :577, :587;
  networkStations.ts:463, :469-470, :481, :711-712; stationTool.ts:720; clockSnapshot.ts:428.
  `TrackNode.slotOffs` (types.ts:209, filled at clockSnapshot.ts:436): stationAhead.ts:64-65; stationTool.ts:729-730.
- `stationSpans` (trackStrokes.ts:535): networkStations.ts:456, :716; stationAhead.ts:65; stationTool.ts:730;
  movePlan.ts:312. `anchorSpans` (:522): :541; stationWidth.test.ts:72. `platformSpans` (stationGeometry.ts:305):
  trackStrokes.ts:529; stationFree.ts:116 (no table); stationWidth.test.ts:73. `spanForRun` (:285): :317, :322;
  trackStrokes.ts:705; stationTool.ts:515, :520, :528 (ghost, no table yet).
- `oneBox` (trackStrokes.ts:693): networkStations.ts:510; movePlan.ts:311; stationAhead.ts:64; stationTool.ts:497
  (ghost), :729; stationWidth.test.ts:91-118.
- Strip rows `stationPlatforms`/`extraBoxes.plats` (networkStations.ts:579-651): network.ts:403; networkTypes.ts:197,
  :227; renderer.ts:862-883, :905-927; stationCull.ts:235 (station index only), :518-559 (`PlatGather` copies the
  four floats). The packed column is decoded only at rendererShaders.ts:1105.
- Middle offsets kept on purpose: networkStations.ts:671 (`trackShiftM`, wedges); stationTool.ts:603 (ghost strips).

## Deletes
None. The shader's per-strip edges become per-point (replaced, not kept beside). No switch, probe or script.

## What the player will see
A station whose tracks change spacing along its platform (a regular | high-speed joint, two doubles of different
spacing, a taper under the platform) has its grey strips between and beside its tracks the whole way, narrowing where
they narrow. Its white box is as wide as its widest point, so no track leaves it, with more white at the narrow end;
its waiting room sits beside that box. Boxes drawn while an edit is calculating and in a move's plan match. Every other
station looks as before. Until the ghost follow-up, the station tool's hover ghost there still draws from the middle.

## Not asked for (out of the build)
- The white box stays one width, as wide as the platform's widest point. Should it narrow with the tracks instead? That
  needs the box shader, its selected outline and its click area to take a width at each point.

## Left (proposed; the orchestrator files or drops them)
- **The ghost** (P3, about 45 min, Astra, after this): `stationCheck` sends the preview way's table (clock.worker.ts
  `platformWayLocal`); `pickSpans` and `ghostPlatforms` (stationTool.ts) read it. Seen only while hovering.
- **End stations** (`slotsOn`, lengthened across joints since T-6728): their box line comes from the pieces' centre
  lines, so no table and the middle span. Folding both box-line paths into the sim's way (`station_platform_way` for
  any home piece) is larger; a lead, not yet a task. Wedge insets (`trackShiftM`) keep the middle too (rare).

## Edit time and derived state
- No whole-world scan in any loop, no skipped cache, no new sim call. The table comes out of the loop `platformWayLine`
  already runs (13 points per track), for the rows already rebuilt. `buildStations`' strip loop already visits every
  station; a strip with a table adds 13 lookups. The texture holds rows only for such strips (none on today's saves).
- Derived: `lineOffs`, made with the box line in one call and kept in the same `PlatformLines` entry; `nodeSame`
  compares it as it does `line`, so a kept row can't hold a stale table. The strip-row buffer is remade with
  `stationPlatforms` each build. Nothing goes in the save.

## Production files
- trainworld/app/src/map/stationGeometry.ts#platformWayLine#offAlong#offRange#spanForRun#platformSpans
- trainworld/app/src/map/trackStrokes.ts#anchorSpans#stationSpans#OneRow#oneBox
- trainworld/app/src/workers/platformLines.ts#PlatformLines
- trainworld/app/src/workers/stateRowsParts.ts#RowEnv#NodeOwn#nodeOwnOf#nodeRow#nodeSame
- trainworld/app/src/workers/protocolState.ts#ClockNode
- trainworld/app/src/workers/clockDemand.ts#stationGeo
- trainworld/app/src/workers/clockSnapshot.ts#nodeOf
- trainworld/app/src/game/types.ts#TrackNode
- trainworld/app/src/map/networkStations.ts#buildStations
- trainworld/app/src/map/networkTypes.ts#NetworkBuffers
- trainworld/app/src/map/network.ts#networkFromState
- trainworld/app/src/map/renderer.ts#setNetwork
- trainworld/app/src/map/rendererParts.ts#TexName
- trainworld/app/src/map/rendererDraw.ts#stationsPass
- trainworld/app/src/map/rendererShaders.ts#PLATFORM_VS#PLATFORM_FS
- trainworld/app/src/workers/clock.worker.ts#platformWayLocal
- trainworld/app/src/map/stationAhead.ts#drawnBox
- trainworld/app/src/map/stationTool.ts#placedBox
- trainworld/app/src/map/movePlan.ts#buildMovePlanDraw
- trainworld/docs/ui-map.md, trainworld/docs/track-rules.md (R37 code and check columns)

**Tests** (not file claims): app/src/map/stationWidth.test.ts; checks/t2217-buildings.mjs (reads `PlatformLines.of`).

## Tests and done command
- **stationWidth.test.ts**, one new block: a way in `station_platform_way`'s packed layout shaped like `eased_joint`
  (docs/test-scenes.md, 12 m meeting 4 m), two straight rails narrowing to about 7 m over the platform's last third. It
  shows: the line is today's; the table's middle point equals each row's `off_at_s`, and its end points each rail's
  distance from the line, within 1 cm; the strip edges at the narrow end lie inside the rails; `stationSpans` with the
  table reaches past both rails at the wide end; parallel rails give no table. Existing asserts unchanged.
- **One game run** (play.mjs, NYC `?new=1`, T-6727's steps): a regular double, a high-speed double from its end, a 200 m
  island clicked just past the joint on the wide side, one on the narrow side reaching across, and a side-platform
  station (both outer faces) clicked on the unspread 4 m side reaching into the 12 m double, all constructed; a
  screenshot of each at zoom 15.5 or more, beside artifacts/trainworld/review/t6727/built.png (master, same steps).
  **Stop rule:** a rail on a grey strip, a side strip inside its rails, or a rail outside the white in any shot means
  not done.
- `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/map/stationWidth.test.ts`;
  `node trainworld/checks/t2217-buildings.mjs`; `node trainworld/checks/gates.mjs --change fix`. Budget "App logic", no
  benchmarks, no Rust. checks/incremental-state-rows.mjs would catch a stale `lineOffs`: the orchestrator's call.

## Overlap and estimate
- t6729 edits workers/protocolState.ts (`platNext` comments): text rebase. t6751 edits map/corridors.ts only.
- Launch to landing of similar app work: T-5857 (offsets onto the row, +127/-121) 70 min; T-5770 (the sim's way into
  the box line, +439/-113) 77; T-6727 59; T-5891 (one-platform box, +233/-242) 38. About 200 lines over 20 files with
  one shader pair: **80-90 min, Astra.** If it runs over, step 8 is the part to hand to the ghost follow-up.

VERDICT: simplest
edit time ok
derived state: lineOffs, kept with the box line in one PlatformLines entry and compared in nodeSame
visible: strips follow the rails along the platform; the box spans its widest point; ghost unchanged until its follow-up
