# T-7697 · Network on the map

The sim owns the rails and line paths. Drawing, trains, following, arrows and picking use the
same place along the drawn stretch. Keep the map rules and their deciding numbers here, with
one route to the owner of the track, boarding or naming rule. No game change.

Scope is ui-2 rows 1, 2, 8 and 9 in docs/ui-map.md. The old layout had already gone from this
tree, including the places switch. The bus corridor already said 500 m. Keep all headings and
the labels other files cite, including Opening day, One-platform stations and Single-lead
crossovers. The combined name the places tests use now points to both sections. Edit note has
its own heading. Keep the traffic scale in ui-demand-views.md, "Line width by riders".

## Corrections and readers

Paths below start in sim/src/track or app/src. The map readers include workers/clockMain.ts,
workers/linePlaces.ts and linePlaces.worker.ts, map/networkEdges.ts, networkLines.ts, networkEval.ts,
renderer.ts, rendererDraw.ts, rendererShaders.ts, drawnJoins.ts, oneWayMarks.ts, pick.ts and
trackHover.ts. SettingsTab.tsx and main.ts pass the saved choice from game/ui.ts.

- Two-line 55% outer edge and 110% minimum span → every shared Line slot uses 0.8 of the base
  ramp. See workers/linePlaces.ts (widths), places/slots.rs (Slots::even), map/bandConstants.ts
  (BAND_SHARE, bandWidth) and rendererShaders.ts (strokeEnd, including the device pixel floor).
  The 15% gap uses the base slot even in Traffic (rendererDraw.ts, bandGapPx).
- Whole-piece reservations → the layout reads drawn rows, with membership and widths along the
  bundle. See wasm/polylines.rs (cut_rows, line_polylines_by), places/mod.rs, near.rs, order.rs,
  slots.rs (cuts, by_width) and table.rs. map/linePlace.ts stores moves at 13, 14, 15 and 17.2.
- Return always borrows the outward band or has none, first stroke off-spine, stopS cuts in the
  renderer → each run uses its matched rows and windows, including shared strokes, branches and
  parts of pieces. See map/networkLines.ts (planOf, rowStrokes, runEntries, pairCrossovers,
  pieceStrokes). F_WAY_BACK hides a covered return until growth reaches 0.5 while unplaced
  (rendererShaders.ts). The regional cut remains separate in diagram/cut.ts.
- Fixed 80 m single, 300 m hold and 40 m double taper → drawn.rs reads stored profiles.
  ends.rs (end_eases), lateral.rs (ramp_lens, old_ramp) and params.rs distinguish new smooth
  ramps (80 m base, scaled above 6 m) from old profiles. LEG_REACH_M still travels in draw_params
  but map/trackStrokes.ts setDrawParams ignores that field. The 40 m lead remains (drawn.rs
  lead_len), for a gap over 0.5 m (ends.rs leads_at).
- Blueprint immediately moves built rails → a held spread draws future rails separately until
  construction (wasm/move_plan.rs held_rails_rows, map/movePlan.ts, wasm/tests/reach_tests.rs).
  Double drawn together except for ways and spreads → also separate for planned tracks, different
  point counts or gaps over 4.05 m (compile.rs drawn_by_track, map/networkEdges.ts isApart and
  pairLane). The 4 m pitch is standard. A one-track station does not split (terminalBays.ts splitsAt).
- Width examples were ramps. Actual scales use map/strokeWidth.ts trackPx and linePx. Direction
  also uses the line ramp for track (rendererDraw.ts byOverlay). Built doubles growing over
  4/7 to all of their own width → growth follows bundle opening with a local spacing floor
  (rendererParts.ts laneState, bandFold, viewStrokeSetup, rendererShaders.ts growth and strokeEnd,
  strokeWidth.ts lineSpreadPx). The pale Traffic band starts with opening outside boxes, not at
  lane t > 0 (rendererDraw.ts ribbon, rendererShaders.ts trafficBand). Planned line width and
  station caps depend on places (bpLine, boxLimit, trackCap), with Traffic capped in boxes.
- Top line wins the click → draw order (map/networkTypes.ts lineDrawOrder) and the click cycle
  differ (main.ts selectAt, map/pick.ts chooseShared and cycleShared, trackHover.ts lineSizeAt).
  Station over a train selects the station (pickHere). Train pill minimum examples → screen
  width times 2.2 / 0.75 (rendererDraw.ts u_min_px). follow=false disables lag (guardTrainsOn).
- Height and Elevation display → Level (map/trackHover.ts height). Solid red below 40 → blended
  speed stops (game/palette.ts SPEED_STOPS, map/rendererShaders.ts speedRgb). Capacity or crowding
  → both can show (trackHover.ts lineTip). Save order of track bullets → chosen order
  (trackTagRows.ts lineBullets, game/placeLineOrder.ts). Profit per km → chosen distance unit,
  coverage only for positive costs (trackHover.ts stretchMoneyRows).
- Automatic complex links have a player separation exception (complexes.rs). Bound names are
  in ui-inspectors.md "Renaming". Map labels use workers/stateRows.ts foldComplex and
  map/stationLabels.ts complexWide.
- Eight samples a second → half as often in motion, hidden pages and gaps over 150 game seconds
  skipped. Left-behind riders wait the whole gap plus half the preceding one. Missing notes are
  assigned together on arrival, not necessarily on load (map/stationLife.ts sample, read,
  boardedAt, lineNotes). Accessories 2.5% each → 4%, 4%, 3% (faces.ts ACC_CHANCE, pickLook).
- Last second → 0.9 s, up to three arrivals, second speed caps each group at two (stationSound.ts
  play). Construction alone waits for acceptance → several edits wait, including waypoint
  changes. A locally refused headway only knocks (map/buildSound.ts soundOf, afterEditSound,
  GAP_S, game/world.ts queueRowHeadway). Added the 1 s chime gap. The placing tools play at the
  click (map/trackDraw.ts and map/stationTool.ts), separately from the panel edit hooks.
- Edit exclusions also include lineExact and fareRef (game/editCap.ts noteEdit, workers/editTraits.ts).
  Five minutes without settling → five idle or twenty total, held demand resets both, average day
  shares weekday (game/editNote.ts). A period losing its trains loses its boardings in the estimate
  (game/profitEstimate.ts estimateChange). game/lineFigures.ts owns the separate 8 s no-solve wait.

- Restored the parted bare track width in Line and Traffic (map/rendererDraw.ts, the width uniform
  and the station pass). The station complex link now names the Stations section and the label
  rule spells out the single label below zoom 13 (map/stationLabels.ts complexWide).
- game/demand.ts defines finalWorld. game/editNote.ts reads it. The Profit tag on bare track has
  two rows (map/trackHover.ts profitRows). Capacity, Speed and Profit use the mode's vehicle
  word, including cabins on master since T-8117 (trackHover.ts lineTip, edgeVehicles, trackFacts).

## Cuts

138,226 → 130,541 characters counting LF including the last newline. Removed old settings migrations,
old placement history, sample tag and edit-note text and the Tokyo comparison (notes/T-2180.md).
Kept the reason for counting trips, the face odds, sound gains and variants. Complex naming and
the crowded stretch calculation point to their owners. No second copy of the Traffic scale.
