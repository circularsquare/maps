# T-6169 plan: Profit view colours each stretch between stations again

Written 12-11 against master 917cc6953. Paths under `trainworld/app/src/`. Nothing here was run.

## Diagnosis, checked against the code
- Right. `trackStretches` (game/stretchMoney.ts) walks whole edges and stops only at nodes with `platform > 0` or not
  two built edges. An edge is a piece (`TrackEdge`, game/types.ts:124); an anchor station is a node *inside* a piece
  (`TrackNode.anchor`, types.ts:198-199: "no track end at it"), so it is the end of no edge and never cuts a stretch.
- The colour is per edge id too: `ratio[edge]` (stretchMoney.ts:256-268) is a texture the stroke shader reads by
  `a_edge` (map/rendererShaders.ts:471-477). So fixing the walk alone is not enough: one piece can now hold several
  stretches, and the renderer has no way to colour part of a piece.

## Simplest model and invariant
- **Invariant:** every Profit colour change on rail track is at a station (node or anchor), a junction or a track end,
  and between two of those the track has one ratio; the stretches still sum to the lines' fares and upkeep exactly.
- **Store the station's place once:** the sim already returns where an anchor stands on its piece
  (`station_slot_place`, sim stations.rs:132, element 1, m from end a). nodeOwnOf reads it and drops it
  (workers/stateRowsParts.ts:513). Keep it as `TrackNode.anchorM`, next to `anchor`. Nothing is derived and repaired.
- **Money by place, not by edge:** every amount is placed as (edge, from m, to m, money) spread evenly. Fares and a
  station's upkeep already go on stop-to-stop line pieces (`stretchEdges` by `stopS`); running trains and edge upkeep
  cover the whole edge. A part of an edge takes each amount by overlap. Same totals, so the sums hold.
- **Renderer:** a piece with stations on it gets a cut table in the profit texture; each track fragment finds its
  part from how far along the piece it is. Track strokes already carry that distance per segment (`Strokes.dist`,
  map/networkTypes.ts:86, CPU only), and track's `a_full.x` is unused (only line strokes read it).

## Changes
- **game/types.ts** `TrackNode`: `anchorM?: number`. **workers/stateRowsParts.ts** `NodeOwn` and `nodeOwnOf`: keep sp[1]
  as `anchorM` where `anchor` is set; carry it where the node row is built and compared (stateRowsParts.ts:542,
  protocolState.ts:698, clockSnapshot.ts:433).
- **game/stretchMoney.ts**
  - `stretchEdges`: each stop-to-stop piece as [edge, from, to] in metres from the edge's end a (path entry `p & 1`
    is the way, as game/oneWay.ts:29 reads it). `spread` and `part` place amounts with their span.
  - `trackStretches`: units are parts of edges, cut at built rail anchors (`anchor === e.id`, `platform > 0`, not
    bus or port) at `anchorM`. The walk at nodes is unchanged; entering a cut edge it takes the end part and stops.
  - `StretchMoney`: `stretches: StretchFigures[]` and `stretchAt(edge, m)` replace `stretchOf`; `edges` stays (per edge
    and line totals). `ratio`: uncut edges as now; a cut edge holds a negative index to a tail entry: count, cut
    fractions of `lengthM`, then each part's ratio (`NO_PROFIT` stays 1e30, ratios are never negative).
- **map/networkEdges.ts** `piece`: every rail's `dist` measured from the piece's end a (the `more` rails and split lanes
  start at their first point's place on `lpts`, as `fractionAlong` measures it, map/stationSnap.ts:277).
- **map/strokeLod.ts**: keep `dist` on merged segments (each its first's; today an empty array, :220).
- **map/rendererParts.ts** `fullAttr`, and its track caller `fullFrom` (rendererStrokes.ts:209): track's x is `dist`.
- **map/renderer.ts** `setProfit`: turns the tail's fractions into local units along each piece's drawn centre
  (`net.edgePts`), and again when a new network is drawn.
- **map/rendererShaders.ts**: one GLSL `profitAt(edge, along)` (texture and tail); `rampBlend` takes its target so the
  ramp has one source in both stages. VS: on a cut edge, a flat tail index and a varying distance along the piece;
  STROKE_FS picks the colour per fragment and applies the same hover and mute touches (`touchedRgb` moved to shared GLSL).
  Uncut edges keep the VS path.
- **map/oneWayMarks.ts**: each chevron gets its distance along the piece (it has `s.dist`, :327) and calls `profitAt`.
- **map/trackHover.ts** `profitRows`: the pointer's metres on the edge (`fractionAlong` x `lengthM`, as
  map/toolDelete.ts:178) into `stretchAt`.
- **checks/t2411-profit-map.mjs** :61 reads `sm.stretches`. **docs/ui-map.md** :409: "between two stations (a station
  inside a piece too), junctions or track ends".

## Readers of what changes (grep)
- `stretchOf`/`ratio`: main.ts:380-381, map/trackHover.ts:277, checks/t2411-profit-map.mjs:61; the texture:
  rendererShaders.ts:473, oneWayMarks.ts:493, rendererDraw.ts:148-152 and :413 (ghost pass binds it), renderer.ts:409-473.
- `Strokes.dist`: oneWayMarks.ts:69-73, :327, :368-379 (measured from `s.dist[0]` or per run, so a start other than 0
  is fine; check), lineAhead.ts:217, :235 (lines only), networkLines.ts:273-275 (lines).
- `a_full.x` on track: rendererShaders.ts:324-329, :463, :526 all need `u_kind == 1` or the full pass, which skips track.

## What the player will see
- In Profit, each stretch between stations is its own colour again: quiet line ends red, busy middles blue. The hover
  shows that stretch's figures. No new text, no control. Changelog: one item, area map, `--fix`.

## Check (App logic: typecheck + 1 game run)
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- One run with `play.mjs` on artifacts/trainworld/scratch/t6147/fetched/trainsworld-new-york-boblovespi-day-506.save:
  Profit on; print the stretch count, that the stretches' profit equals the lines' minus bare track (within $1), and
  that every built anchor with a running line on its piece ends a stretch; one screenshot at zoom 14 on a line with
  anchor stations, colour changing at stations.

## Production files and overlap
- game/stretchMoney.ts, game/types.ts, workers/stateRowsParts.ts (+ protocolState.ts, clockSnapshot.ts if they copy
  fields), map/networkEdges.ts, map/strokeLod.ts, map/rendererParts.ts, map/rendererStrokes.ts, map/renderer.ts,
  map/rendererShaders.ts, map/oneWayMarks.ts, map/trackHover.ts, checks/t2411-profit-map.mjs, docs/ui-map.md.
- Tree t6164 changes rendererShaders.ts, t6167 trackHover.ts (another function): launch after t6164 lands.

## Estimate
- Similar: T-6137 (shader look per track, +181/-82) 42 min; T-5748 (part of a piece in the shader, +176/-78) 21 min.
- About 220 lines: **60-80 min**, Claude Opus (money placement is a quiet-wrong risk).

VERDICT: simplest. A per-segment ratio attribute would re-upload all track every day shown and still miss a straight
piece drawn as one segment past a station; inserting stroke points at stations would tie track geometry to stations.
