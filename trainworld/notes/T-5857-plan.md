# T-5857 plan: station boxes and faces read the sim's per-track offsets (T-5837 landing c)

Line numbers are from master as read on 12-08, after T-5837 landing a and T-5827. This revision answers the four gaps in notes/T-5857-check.md: placed faces on eased doubles, blueprintBox's imports, the wedge pick, and the screenshot folder. Everything else the check passed is kept.

## Context
- **How it works today:** the app works out where a station's box spans and platform faces go across its piece.
  - `slotOffsets(e, anchorAt(...))` (app/src/map/trackStrokes.ts:480-483) is each track's base offset plus `platformPush` (:419-423). `platformPush` is an app copy of the sim's station push.
- **What goes wrong:** that sum misses eases and E16 linked-end ramps. Where a 12 m double narrows to 4 m, the box and faces sit off the tracks as drawn.
- **The box choice is wrong too:** the check that picks between the standard box and spans also reads base offsets (`isWideNarrowEdge`, :537-542, plus a spread re-check at :557). So an eased double gets the narrow standard box.
- **The faces choose the wrong mode:** the placed faces pick between "beside each track" (shader mode 3) and "beside the double's one stroke" (mode 4) with `drawnEach(pe0)` (networkStations.ts:592, trackStrokes.ts:587). That is 3+ tracks or a spread only. An eased double is drawn track by track, but it gets mode 4 (rendererShaders.ts:1020-1032), which is anchored at the one-stroke double's pixel edge around the box centre. So its outer faces land on the tracks.
- **The ghost has the same fault:** `pickSpans` (app/src/map/stationTool.ts:481-534) mixes the same app numbers with the pick rows' `off`. That column also lacks the ease (across.rs:484).
- T-5891 (one-platform stations drawn three ways) waits on this task.

## Simplest model and invariant
- **Model:** the sim answers one question once: where is each track of this station's piece, at the station.
  - The answer is `Network::station_slot_offs(n)` = `slot_offs_at(slot_place(n))` (drawn.rs:174 over net/stations.rs:543). It covers every slot, in slot order, as base + ease + station push + E16 ramp. That is exactly what `rail_polylines` draws.
  - The page keeps it on the station's row as `ClockNode.slotOffs`, next to `slots` and `faces`. The same `nodeOwnOf` call makes it (stateRowsParts.ts:508-525).
  - Planned stations in a move plan carry the same number in `move_plan_rows`, worked out in the planned view those rows are already built in (move_plan.rs:517).
  - The ghost reads only the pick rows' `off`. The sim fills it from the same drawn offset plus what placing adds.
  - **Whether a piece is drawn track by track** has one owner: the drawn edge the sim's rails already make (`DrawnEdge.lane`, built once by `drawnEdge`, networkEdges.ts:242). `lane` is 0 when the two rails of a double are drawn apart. `drawnEach(e, d)` reads it. Placed faces, ghost faces and the Build tab outline all ask `drawnEach` and nothing else.
- **Invariant:**
  - Every box span and platform face the page draws for a track sits within 1 cm of `track_off_at(piece, key, mid)`, the offset the sim draws that rail at the station middle (R37).
  - Faces are laid beside each track exactly where the piece is drawn track by track (`drawnEach(e, d)`), and beside the one stroke otherwise.
  - The ghost's offsets and face mode equal the placed station's (R36).
  - No app code works out a station offset from `offsets` or `spread`.
- **Why nothing simpler works:**
  - **The number already exists in the sim.** `slot_offs_at` is already used by `lane_window` (across.rs:157-171). The whole sim side is one 3-line Network function and one wrapper.
  - **The T-5837 plan's route is bigger and still incomplete.** It adds a slot column to platform-way rows (PLAT_STRIDE 4 to 5), keeps `off_at_s` in platformLines, and takes node stations' offsets from rail ends.
    - Platform-way rows hold only the station's own tracks (`anchor_keys`, net/stations.rs:1123). Spans need every track of the piece: rims clamp against bare neighbours (`spanForRun`, stationGeometry.ts:283-294), and faces loop over every slot (networkStations.ts:583-587).
    - Node stations would work out offsets from rail geometry in the app.
    - That route touches polylines.rs, platformLines.ts, stationGeometry.ts and clock.worker.ts. This one touches none of them.
  - **Measuring offsets from landing a's drawn rails in the app** would work out again what the sim already has.
  - **Leaving the pick's `off` alone** keeps the ghost off the eased tracks, and the box jumps on the click (R36).
  - **Faces by `!!spans.length`** (the check's first suggestion) is not used. A shifted 4 m double, or a standard double with planned slots, has spans but is drawn as one stroke. That stroke's two rails are a pixel gap apart, not 4 m (`lanes.gap`, rendererDraw.ts:803-805), so mode 3 would put its faces inside the stroke. The drawn edge's `lane` says which case it is, and nothing needs to be worked out again.
- **On the edge:**
  - **Move-plan rows:** `move_plan_rows` gains slot offsets now, although T-5859 reworks those rows. It is the only way `platformPush` can go in this landing, because movePlan.ts:329-331 feeds it the planned spreads. T-5859 builds on it.
  - **Base `slotOffsets`:** a base-only `slotOffsets(e)` (no `at`, no spread) stays for two non-station readers that T-5858 rewrites from rails:
    - `placeTracks` (oneTrack.ts:69).
    - The free-station preview (stationFree.ts:107).
    - T-5858 then deletes it together with `slotOrder`.
  - **`drawnEach` keeps two terms** (`tracks > 2 || spread`) beside the lane. A shifted single and a pushed single both have a one-rail `DrawnEdge` with lane 0, so the lane alone can't tell them apart. For doubles, the lane decides.

## Steps
1. **net/stations.rs, beside `slot_place` (:543):** add `pub fn station_slot_offs(&self, n: u32) -> Vec<f64>` = `self.slot_place(n).map_or(vec![], |(e, s)| self.slot_offs_at(e, s))`.
2. **wasm/stations.rs, beside `station_slot_place` (:132):** add `pub fn station_slot_offs(&self, node: u32) -> Vec<f64>` that calls it.
3. **wasm/across.rs `station_pick_with` (:484):** add the ease, as `lane_window` does. Reuse `own` (:447, already `track_off_at(l.piece, l.key, mid) * k`) so `track_off_at` runs once per lane:
   - `let ease = own / k - net.spread_push_at(l.piece, l.key, mid, &[]) - net.edge_recs[l.piece as usize].slot_off_m(l.slot);`
   - Then `l.off / kh + if l.turned { -(ease + post_push) } else { ease + post_push }`.
   - The pushes stay as they are. Update the doc at :446 and the `station_pick` doc at wasm/stations.rs:101-102 ("as drawn there: eased, ramped, then pushed").
   - **wasm/wedge.rs `station_pick_wedge` (:712-786) needs no change.** It is the second producer of the column. Its `off_m` (:771) is measured from the drawn platform ends (`platform_ends_in`, :753, or `track_off_at`, :756), so it already carries eases, ramps and current pushes. Name it in the doc at :446 as the wedge's side of the same column.
4. **wasm/move_plan.rs `move_plan_rows` (:542-581):**
   - Each node row and each anchor row ends with `[n, offs...]` from `net.station_slot_offs(id)`, inside the planned view. A junction gets n = 0.
   - Update the layout doc at :485-490.
5. **New test in wasm/polylines_tests.rs:** `t5857_station_offsets_are_the_drawn_rails`.
   - **`scenes::eased_joint()`:** find an `s` on `narrow_piece` where the `slot_offs_at` spacing is between 4 and 12 m. Read `station_pick` there, then place a 2-track `TEMPLATE_SIDE` station there (use PLATFORM_MIN if 120 m is refused). Assert:
     - the station's offsets differ from ±2 m by more than 0.5 m;
     - each offset is within 1 cm of the signed lateral offset of that slot's `rail_polylines_of(&[piece])` rail at the station middle (this also pins the sim's two copies, `RailAt::off_at` and `track_off_at`, at stations);
     - the pick rows' `off` match it within 1 cm.
   - **`node_station()`:** Mid has 3 offsets, equal to `slot_offs_at(xm, end)`.
   - **`four_track()`:** B's offsets equal `slot_offs_at(main, mid)` (the pushed-apart case).
6. Run `agent_cargo.py test`, then `agent_cargo.py wasm`.
7. **Rows:**
   - protocolState.ts `ClockNode` (:227-300) gains `slotOffs?: number[]`.
   - stateRowsParts.ts `NodeOwn` (:168) gains it.
   - `nodeOwnOf` (:519) reads it where `place !== undefined`.
   - `nodeRow` (:530-534) spreads it.
   - `nodeSame` (:544) compares it with `sameNumbers`.
8. **trackStrokes.ts:**
   - New `standardLayout(offs)`: true for one track within 0.01 m of the centre line, or two tracks `2 * HALF_GAP_M` apart about it.
   - `anchorSpans(offs, slots, force = false)` returns `[]` when offs or slots are missing, or when `!force && standardLayout(offs)`. Otherwise it returns `platformSpans(offs, slots)`.
   - `stationSpans(offs, slots, force, end?: { first; pts; atA })` mirrors the spans when `runsAgainst(...)`.
   - `slotOffsets(e)` loses `at` and the spread branch.
   - `drawnEach(e, d?: DrawnEdge)` (:587) becomes `e.tracks > 2 || !!e.spread?.length || (e.tracks === 2 && d?.lane === 0)`. Its doc says the drawn edge decides for doubles.
9. **Callers:**
   - **networkStations.ts:**
     - :445 becomes `stationSpans(n.slotOffs, n.slots, !!n.plannedSlots?.length, end)`.
     - :580 becomes `n.slotOffs ?? []`.
     - :592 becomes `drawnEach(pe0, edgeDraw.get(piece!))`, with `edgeDraw` added to the `eb` destructure at :291. This is the placed-faces fix: an eased double (lane 0) gets mode 3, and a one-stroke double keeps mode 4.
     - :671 becomes `st[idx].slotOffs`.
     - :713 becomes `stationSpans(n.slotOffs, n.plannedSlots, true, end)`.
     - Imports: `anchorAt` (:55) and `slotOffsets` (:58) go. `drawnEach` (:56) stays.
   - **stationAhead.ts :57-59:** call `stationSpans` with `nd.slotOffs`.
   - **stationTool.ts `placedBox` :726-728:** call `stationSpans` with `node.slotOffs`.
   - **stationTool.ts `pickSpans`:**
     - Offsets come from the pick rows only.
     - The plain test becomes `!across && standardLayout(offs) && !subset && !(hasNew && hasHave)`.
     - frac, curOffs, apart, spread, wide and useOffs go.
     - Both `each: true` returns (:523, :533) become `each: across || subset || (hasNew && hasHave) || drawnEach(e, tk.pickNet?.edgeDraw?.get(h.edge))`. The ghost's faces then use the placed rule. Across, subset and merge boxes keep today's per-track faces, because their box is not centred on a one-stroke double.
     - Import at :26 becomes `{ drawnEach, oneSideAlong, standardLayout, stationSpans }`.
   - **movePlan.ts:**
     - `parseMovePlan` (:32-41) reads `[n, offs...]` after each node and anchor row.
     - types.ts `MovePlanNode` and `MovePlanAnchor` (:471-495) gain `slotOffs`.
     - `addStation` (:298) passes them to `stationSpans`.
     - `plannedSpread` (:329) goes.
   - **blueprintBox.ts:305:** outline by the same rule:
     - `const d = n?.edgeDraw?.get(e)`
     - `each = row && (s !== undefined || row.tracks === 1 || drawnEach(row, d)) ? slotLines(a, row) : null`
     - `all = each ?? [d ? midOf(d) : a]`
     - Import at :34 becomes `{ drawnEach, midOf, previewStrokes, slotLines, strokesFromEdges }` (`isWideNarrowEdge` goes; `midOf` is trackStrokes.ts:605).
10. **stationWidth.test.ts:** `pieces()` gives slot offsets directly (the same eight shapes), then calls `anchorSpans(bySlot, slots, true)`.
11. **Docs:**
    - docs/ui-map.md :561-567: spans apply where the tracks as drawn are shifted, eased or pushed apart; offsets come from `station_slot_offs`; faces sit beside each track where the piece is drawn track by track.
    - docs/track-rules.md R37: the code column adds `net/stations.rs` `station_slot_offs`; the check column adds the new test.
    - The comment at stationGeometry.ts:297.
12. Run the done commands below.

## Readers, from a search (each with its one owner)
- **A station's per-track offsets.** Owner: `Network::station_slot_offs` (new), over `slot_offs_at` (drawn.rs:174) and `slot_place` (net/stations.rs:543). Every reader moves to it:
  - networkStations.ts:445 (box spans), :580 (faces), :671 (wedge insets), :713 (blueprint boxes)
  - stationAhead.ts:59
  - stationTool.ts:728
  - movePlan.ts:331 (through `move_plan_rows`)
  - stationWidth.test.ts:39, :43
- **The pick rows' `off`.** Two producers, one column:
  - across.rs:484 (`station_pick_with`) gains the ease (step 3).
  - wedge.rs:771 (`station_pick_wedge`) already measures the drawn platform ends; unchanged.
  - Readers: stationTool.ts:489 (the only app reader, `PICK_COL.off` at infoRows.ts:61).
  - Sim test readers: across_tests.rs:69 (an uneased quad), and spread_tests.rs:736, :777, :803 (straight doubles and quads, pushed but not eased). All unchanged, because the ease there is 0.
- **Whether a piece is drawn track by track.** Owner: `DrawnEdge.lane` from `drawnEdge` (networkEdges.ts:242), read through `drawnEach(e, d)` (trackStrokes.ts:587).
  - Readers: networkStations.ts:592 (placed faces), stationTool.ts:523/:533 (ghost faces), blueprintBox.ts:305 (Build tab outline).
- **`isWideNarrowEdge`.** Readers: trackStrokes.ts:558, stationTool.ts:503, blueprintBox.ts:305 (import :34). All go.
- **`anchorAt` (trackStrokes.ts:581).** Readers: networkStations.ts:580, :671; stationTool.ts:497; trackStrokes.ts:575.
  - Not the same function: toolDelete.ts:184/:196 has its own local `anchorAt`, which stays.
- **`platformPush`.** Its only reader is trackStrokes.ts:482.
- **`slotOffsets`.**
  - Keep the base form: oneTrack.ts:69 and stationFree.ts:107.
  - Stop using it: networkStations.ts:580/:671, stationTool.ts:498/:502, trackStrokes.ts:555/:557, stationWidth.test.ts:39.
- **ClockNode rows.**
  - Type and row code: protocolState.ts:227; stateRowsParts.ts:168, :508-525, :528-535, :539-544.
  - The three `nodeOwnOf` calls: stateRows.ts:614 (whole read), :645 (scoped read), :783 (patch).
  - checks/incremental-state-rows.mjs (:112-116) compares kept rows to a whole read as JSON, so it would catch a stale `slotOffs`.
- **The `move_plan_rows` layout.** Owner: move_plan.rs:491.
  - Readers: movePlan.ts:17-52; clockMain.ts:666 (passes it on); move_plan_tests.rs:53-56 (reads only rows[0] and rows[1], so unchanged).
- **`ClockEdge.spread` stays.** It is still read by `drawnEach` (:587), `isApart` (networkEdges.ts:209), networkEdges.ts:610/:624, `addPiece` (:702), `spreadMost` (:426, until T-5856) and movePlan.ts:108.

## Deletes
- trackStrokes.ts:417-423 `platformPush`
- trackStrokes.ts:478-483 `slotOffsets`' `at` parameter and spread branch (the base form stays for T-5858)
- trackStrokes.ts:535-542 `isWideNarrowEdge`
- trackStrokes.ts:548-561 `anchorSpans`' edge parameter and its base-vs-pushed re-check
- trackStrokes.ts:579-582 `anchorAt`, and the `fractionAlong` import (:31) if nothing else uses it
- stationTool.ts:497-503 and :509, and `anchorAt`, `isWideNarrowEdge` and `slotOffsets` from its import (:26)
- networkStations.ts:580, :671 (`slotOffsets(pe, anchorAt(...))`) and imports :55, :58
- blueprintBox.ts:34 `isWideNarrowEdge` import
- movePlan.ts:329 `plannedSpread`
- stationWidth.test.ts:39 `slotOffsets`
- Kept on purpose: toolDelete.ts's own `anchorAt`; `slotOrder` and base `slotOffsets` (T-5858 deletes them); `ClockEdge.spread`; `drawnEach` (gains the drawn edge).

## What the player will see
A station on track where a wide double narrows to a normal one now has its box over both tracks as they are drawn there, and its platform edges sit beside each track. Before, it got the plain narrow box, so a track could run outside it, and the platform edges were laid as if the double were one stroke. The preview while placing matches the placed station, box and platform edges both, so nothing jumps on the click. That now holds on a shifted 4 m double too. The blue boxes of a planned move use the same numbers. In the Build tab, a picked double is outlined the way it is drawn: on its one stroke where it is one (a shifted 4 m double included), on each track where it eases apart. Stations on plain track, on three or more tracks, or pushed apart by island or side platforms look the same as now. A box is still one width along its length, so where the tracks keep narrowing under the platform, its edges fit at the middle and drift a little toward the ends.

## Edit time
- **Per edit:** one more WASM call for each station that a read takes again (the anchors near the touched pieces, touched.rs:308). Each call does one `track_off_at` per slot. No new whole-world work per edit or preview.
- **Faces:** one `edgeDraw` lookup per station with laid faces, inside the loop over stations that already runs each build (networkStations.ts:572). No new scan.
- **On the edge:** this uses an existing pattern that is a whole-world scan.
  - For a piece that has pushes, `spread_push_at` (drawn.rs:52-57) filters every push in the world. On load that costs stations × slots × pushes.
  - `station_platform_way` already pays the same for `line` in the same call (`RailAt::new`, polylines.rs:51).
  - My guess is under 10 ms on NYC's load, and nothing per edit.
  - Indexing `Spreads.pushes` by (piece, key) would make both constant time. File that only if a later perf_bench shows it.
- **Preview:** `station_pick` adds one `spread_push_at` per lane and reuses `own`. It is the same kind of lookup as `pushed_at_excluding` beside it, and it is gated to pieces with pushes. The ghost stops running `slotOffsets` twice per frame and reads `drawnEach` once per frame.
- **Move plan:** one `slot_offs_at` per planned station, in the planned view that is already built.
- No cache is skipped.

## Derived state
None new.
- `slotOffs` is the sim's answer stored on the row.
- The same `nodeOwnOf` call refreshes it as refreshes `line`, `slots` and `faces`, so it is never staler than the platform line it is drawn against.
- A changed value makes a new row (`nodeSame`), and networkStations redoes that station (`nodeDiff`).
- The face mode reads `DrawnEdge.lane`, which is built from the sim's rails each time they change. The faces loop reads it fresh every build.
- Removed: the app's copy of the station push, the point-to-share projection, the base-offset width test, and pickSpans' current-vs-planned comparison.

## Production files
- **Sim:** net/stations.rs, wasm/stations.rs (a function and a doc), wasm/across.rs, wasm/move_plan.rs, wasm/polylines_tests.rs
- **App:**
  - app/src/workers/: protocolState.ts, stateRowsParts.ts
  - app/src/map/: trackStrokes.ts, networkStations.ts, stationAhead.ts, stationTool.ts, movePlan.ts, blueprintBox.ts, stationWidth.test.ts, stationGeometry.ts (a comment only)
  - app/src/game/: types.ts
- **Docs:** docs/ui-map.md, docs/track-rules.md (R37's code and check columns)
- **Read only:** drawn.rs, net/spread.rs, wasm/wedge.rs, spread_tests.rs, across_tests.rs, networkEdges.ts, networkTypes.ts, rendererShaders.ts, rendererDraw.ts, stateRows.ts, oneTrack.ts, stationFree.ts
- **Overlap with other tasks:**
  - T-5856 deletes `spreadMost` at trackStrokes.ts:426, right next to `platformPush`. That means a small rebase whichever lands second.
  - T-5858 edits trackStrokes.ts and stationFree.ts. It should be {after:T-5857}, since it deletes the base `slotOffsets`.
  - T-5859 builds on step 4's rows.
  - The running trees (t5676, t5835b, t5813) share none of these files.

## Done command and tests
Budget row: App logic, plus the Rust suite for the sim change. No benchmarks.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
- `npm run check --prefix trainworld/app`. Landing a's Neon got "tsc is not recognized" here. If that happens again, the worker reports it and the orchestrator runs the typecheck.
- stationWidth.test.ts, run through `node <scratch>/run_stationwidth.mjs` that `loadApp`s it (checks/lib.mjs:226). `<scratch>` is the worker's folder `artifacts/trainworld/scratch/<tree>/` (worker_allowlist.py:104-107), named in the brief. This is how landing a ran railHit.test.ts; Neon has no `npx vite-node`.
- `node trainworld/checks/gates.mjs --change fix`
- **Sim fixtures:**
  - `scenes::eased_joint()` (wasm/tests/scenes.rs:170), `node_station()` (:311), `four_track()` (:234).
  - Imported as in polylines_tests.rs:441-451. Pick rows are read as in across_tests.rs:59-70.
- **Game run (one):**
  - New game, built the player's way through checks/lib/play.mjs: a double at 12 m spacing, carried on at 4 m from its end, then a 2-track side station on the narrowing.
  - Read the box half-width and faces against the rails in `edgeDraw`. Check that the station's two outer faces in `stationPlatforms` use mode 3 (beside each track) and start outside the outer rails.
  - One screenshot to `artifacts/trainworld/scratch/<tree>/t5857-eased.png`. The orchestrator copies it to `artifacts/trainworld/review/` if Anita should see it (orchestrator-ref.md:81).
  - Model it on landing a's game check (notes/T-5837.md).
- If a shape doesn't reproduce in 2 runs, stop and report the shape needed.
- **Orchestrator, optional at landing:** run checks/incremental-state-rows.mjs once.

## Player text
No new in-game strings. One changelog item, `--fix`, area track drawing: "Station boxes on track where a wide double narrows sit on the tracks as drawn there."

## Not in this task
- **`lateralKey` (stationTool.ts:854):** the T-5837 plan moved it to railHit's slot. It reads no offsets: it is a 1 m cache key that decides when the ghost asks the sim again, so changing it is outside this goal.
- **Base `slotOffsets` and `slotOrder`:** these go in T-5858.
- **The sim's two copies of a track's offset:** the new test pins them at stations. Folding them into one stays a sim task.
- **The wedge pick's placing push:** `station_pick_wedge` has no term for the push that placing would add (across.rs:448-449 has one). That is unchanged here, and no wedge shape is in this task's goal.
- **Ghost faces on a pushed piece away from its pushes:** the placed station uses per-track faces there (`drawnEach` is true for any spread), while the ghost uses the standard box with no runs. This was already so before this task and is unchanged.

## Estimate and builder
- About 165 lines added and 105 removed, over 5 sim and 11 app files.
- Similar finished landings, timed from launch to landing:

  | Task | Lines | Minutes |
  |---|---|---|
  | T-5770 (sim reader and app readers) | +439/-113 | 77 |
  | T-5827 | +55/-44 | 61 |
  | T-5796 | +103/-27 | 48 |
  | T-5837a (with a stop, a review and a perf_bench) | +314/-162 | about 170 |

- **85-95 minutes, Gemini Neon** (her 12-08 call: Neon builds all track rework). Every command above is on Neon's allowlist (worker_allowlist.py:146, 165, 183, 187), except possibly the typecheck noted above.
- **Orchestrator edits to TASKS.md:**
  - Rewrite T-5857's Context to this model: no PLAT_STRIDE change, no platformLines change, faces by the drawn edge, Neon instead of Opus, about 90 minutes.
  - T-5858 gains {after:T-5857} and "delete base slotOffsets and slotOrder".

edit time ok - PASS (on the edge: the existing whole-list push filter, paid once per station on load and once per lane per preview on pushed pieces)
derived state: none - PASS
visible: as asked, plus the ghost matching the placed box and platform edges on eased track and on a shifted 4 m double, and a picked double outlined as drawn in the Build tab
gaps: the eased-joint station may need PLATFORM_MIN to be accepted on the narrowing; the typecheck may need the orchestrator (the check's four gaps are answered in steps 3 and 9, Readers and Done)
VERDICT: simplest - PASS
