# T-6948 plan: the draw anchor moves only when float32 rounding at the view would show

**Call made mid-build, 12-17 23:50 (orchestrator, to t6948):** I restored the four game json files to your tree's HEAD (that reset is mine, my brief was wrong to give it to you). Carry on with the plan.

**Call made mid-build, 12-18 00:01 (orchestrator, to t6948):** The t2261 timeout is not your change: t2261 imports REAL_SAVE (the NYC save), and the US packs are offline since 12-17 (world data's US rebuild), so its first diagram build can't finish. Don't change t2261's save. Record t2261 as owed until NYC packs return, then run t4170 if it doesn't need NYC (same reason otherwise), the undo check if it runs on a non-US save, and your timing probe on artifacts/trainworld/perfbench/saves/asianita-day633.save (the long z10 pan, your tree only; master's figure is in notes/T-6946.md: 4 re-anchors, 450-820 ms each). Report with the timing; Fate: done if those pass, with the owed NYC checks named.

Written against master 5d2fad292 by p6948 (read-only). Profile behind it: notes/T-6946.md cause 1. Nothing here was run.

## What the anchor is for, and why a shader offset can't replace the move
- The anchor exists only for float32 precision near the view. The worker keeps every position in float64 world units and
  only its post subtracts the anchor and rounds to float32 (T-6785, T-6786); every matrix is composed in float64 per set
  (gl.ts `localCamera`, `mul4(cam.merc, localToMercMatrix(a))`), so the renderer already draws any set at any anchor.
- Drawing old buffers at a new anchor through a uniform offset is exactly what happens today when the anchor stays put:
  the rounding was fixed when the post rounded to float32, and no shader offset recovers it. A move has one effect, fresher
  rounding near the view, and needs a re-post and re-upload. So the question is only *when* rounding near the view shows.
- No anchor at all (hi/lo float pairs in every shader and local-unit reader; 97 files import geo.ts) is several landings
  and buys nothing more here: the rule below already gives zero moves at city zoom.

## Model and invariant
- **Invariant: at every moveend, the view centre is within ANCHOR_REACH_PX = 2^20 CSS px (at the current zoom) of the
  anchor, measured in local units; the anchor moves only when that breaks.** A float32 offset of D px rounds by at most
  D x 2^-24 px, so rounding at the view stays under 1/16 px per term (storage and the shader's product), at any zoom.
- The pixel reach replaces ANCHOR_ZOOM 10. Distance is `toLocal(view, a)` times `pxPerUnitAt(zoom)`, the float32 magnitude
  itself (k included). Reach in local units: z10-11 more than the world (never moves), z12 20,000 km, z14 5,000 km,
  z16 1,250 km, z18 313 km, z20 78 km, z21 39 km, z22 20 km.
- **Floor: ANCHOR_REACH_M (100 km of ground) stays as a minimum**, so `anchorWanted` moves only when both are passed. Why:
  a move snaps to the 1 degree grid, which leaves the view up to about 78 km of ground from the new anchor. Below that, at
  z21-22 (and z20 at high latitudes), a pan across a half-degree line would flip the nearest grid point and re-anchor
  every moveend. With the floor, a fresh anchor always starts inside its own reach, as today; at z21-22 rounding is then
  bounded by 100 km plus the snap, exactly today's bound. Keeping the old constant is simpler than a latitude-aware grid.
- Rejected: "no move while no network is near the view" (chunk boxes) still stalls every 100 km inside her network and
  needs a second condition for previews over empty ground; the pixel rule is about the view, so it covers both.
- Edits: a click is only good to a pixel, and snapping to track goes by edge or node id (toolPoint.ts sends `edge`), so
  1/16 px changes no edit. Track rules rows: 0 added, 0 removed.

## What the player will see
Panning at city zoom, across empty ground or across her own network, no longer freezes for half a second every 100 km.
Zooming in close (zoom 16 or deeper) more than about 300-1,250 km from where the map last settled still causes one freeze
when the zoom ends, as before. Track and trains look the same. Not asked for: nothing.

## Readers (grep, one owner: geo.ts `anchorWanted`)
- Rule and caller: geo.ts:96-109 (`ANCHOR_REACH_M`, `ANCHOR_ZOOM`, `anchorWanted`), clockClient.ts:397-405 `followView`
  (once per moveend, main.ts:465-467; also called directly by t4170-one-path.mjs:250). Nothing else reads the two constants.
- Matrices, where precision is decided (unchanged, already float64): gl.ts:201-207 `localCamera`, rendererDraw.ts:1149,
  :1184, trainSound.ts:387. Previews moved between anchors: clockClient.ts:426-432, pending.ts:155,168.
- Caches keyed on `anchor().version` (rebuild less often, contract unchanged): commuterView.ts:277,305,421,456,513,534,584,
  1212,1274; intercityView.ts:561; reversalMarks.ts:102,111; endMarkers.ts:119; joinButtons.ts:70; snapIndex.ts:69;
  stationFree.ts:109; stationLabels.ts:220,252,399,415,555; clockPatch.ts:48,102; clock.worker.ts:1120,1150-1153,1187.
- Checks that force a move at city zoom: t2261-graph-anchor.mjs:42-44 (zoom 11; would pass without any move) and
  t4170-one-path.mjs:248-261 (`jumpTo` and `followView` at zoom 10 to London and back to the site; would wait 30 s and
  fail "not as set up"). Both move to zoom 18 (London from New York and back are thousands of km, past the 313 km reach).
- t4075-on-track.mjs:16-23 still holds: each save opens a fresh game with the New York anchor, and its zoom 15 jump to
  Tallinn or Amsterdam (over 5,000 km of local units) passes the 2,500 km reach; the NYC save is already within 100 km.
- Checks that jump far at city zoom and then read drawn positions now read them at a far anchor, off by up to about 1 m
  (smoke.mjs:176, t2125-edit-note.mjs:162, t3239-hsr-market-route.mjs:47, t2613-terrain-net.mjs:147); 1 m is under a tenth of a pixel at those zooms, and smoke runs at landing.

## Costs
Edit time: none. Pan time: one `toLocal` and a compare per moveend, as now; her 570 km z10 pan goes from 4 re-anchors
(450-820 ms each, plus a pick grid rebuild) to 0. Derived state: none added; the anchor stays the one stored value.

## Deletes
- `ANCHOR_ZOOM` (ANCHOR_REACH_M stays, as the floor); docs/world.md's "at zoom 10 or deeper" and "within a few hundred
  km" wording.

## Production files
- trainworld/app/src/map/geo.ts#anchorWanted#ANCHOR_REACH_M#ANCHOR_ZOOM (new ANCHOR_REACH_PX; the floor's comment; header)
- trainworld/checks/t2261-graph-anchor.mjs (both jumps at zoom 18; fail unless `tw.anchor().version` rose after each)
- trainworld/checks/t4170-one-path.mjs (step 7's `jumpTo` and `followView` at zoom 18 instead of 10)
- trainworld/docs/world.md (item 2 and the "One draw anchor" bullet: the 2^20 px reach and why)
- trainworld/DECISIONS.md (the lie: rounding up to 1/16 px at the zoom in view, not about 1 cm at every zoom 10+)

## Done command and tests
- `npm run check --prefix trainworld/app`; `node trainworld/checks/t2261-graph-anchor.mjs http://localhost:<port>/`;
  `node trainworld/checks/t4170-one-path.mjs http://localhost:<port>/` (all three allowed for Gemini and Claude); gates
  `--change fix`. smoke.mjs is refused to workers: the orchestrator's landing run covers it. No unit test: the rule is one comparison. Changelog: one
  item, map area, "Panning at city zoom no longer freezes every 100 km on big saves".
- Timing (one run before, one after, a Claude builder under `bench_hold.ps1 -Cores 4`; Gemini may not run it): copy
  artifacts/trainworld/scratch/d6946/probe2.mjs into its own scratch folder with the URL set to its own Vite, and run only
  scen3.json's `far-z10` (Kansas, zoom 10, 10 one-way strokes of 600 px) on artifacts/trainworld/perfbench/saves/
  asianita-day633.save, after the "Calculating trips" card is gone. Report for both: frames over 50 ms, worst frame,
  and anchor version before and after the pan. Stop rule: after shows no anchor move and no `NetworkRenderer.setNetwork`
  long task in the pan, and a worst frame below master's in the same run. Left over: zone arrivals (cause 3, 85-156 ms).

## Estimate and builder
About 30 minutes for code, check and docs (T-6937, a 50-line app fix: 31.5 min), plus about 20 for the two timing runs
(the save calculates trips for about 4 minutes after loading). Builder: Sonnet (Astra fine for the code alone).

## Plan check, answered
1. VERDICT: simplest (a pixel reach replaces ANCHOR_ZOOM, the old 100 km stays as the floor; the no-anchor model is several landings).
2. edit time ok (moveend only, constant time).
3. derived state: none.
4. visible: as asked.
5. limits: ok (no fixed number; the stop rule compares with master in the same run; ANCHOR_ZOOM held up float32 precision, which the pixel rule keeps; the 100 km floor keeps the grid snap from re-anchoring every moveend).
6. gaps: none; goal P1: true for this cause (no edit queues behind a re-anchor after a city-zoom pan); the goal as a whole is held by other edit-speed tasks.
