# T-7924: monorail track is drawn as a beam with a dot at each pillar

**Call made mid-build, 12-26 16:30 (orchestrator, to t7924):** The review of T-7924 has three findings; fix these and nothing else. (1) Built monorail's pillars can't be made out from zoom 15 up in the Line view: a built track is about 3 px wide there, so a pillar is a dark tick of 1 to 2 px and monorail reads as thin plain track. See artifacts/trainworld/scratch/t7924/review/sheet.png (columns mono2, mono1), closeups.png and light16.png. Planned pillars and the Level view read well: keep those. Pillars on built track in the Line view must read as dots at zoom 15 to 17, light and dark, with nothing wider than regular track (Anita's rule), so work with the beam's share of the width and the pillar's tint. (2) rendererShaders.ts, the busway branch of the wires: ROAD is set when !bpShape && !placement, so reshaping a planned busway now draws it as a see-through built road. Use the road boolean there. (3) beamWidth is worked back from e0.cw, which strokeEnd already clamped to 1 px and, on selected parted track, widened by extra, so the casing and colour passes get different pillar spacing. Have strokeEnd return the track's own width before look, ghostMargin and the clamp, and use that in every pass. Then run the typecheck, strokeWidth tests, shader-varyings, preview-strokes and gates, and take one light and one dark screenshot at zoom 16 of the same routes.json.

**Call made mid-build, 12-26 16:33 (orchestrator, answering t7924's question 1):** Yes, your pick: tint the casing at the pillar dots on built monorail in the plain Line view, so the dots are about 4 px and stay inside regular track's outline. Every other track kind's casing stays exactly as it is, and the dot must be readable in light and dark. Keep the beam as wide as reads best beside it. If the dots then look too heavy along a long track, prefer a little less tint over fewer dots. Question: "At zoom 16 each built rail in Line view has only about 2 px of colour and another 2.4 px of casing. The first plan keeps casing untinted, which limits dots to 1 or 2 px even at maximum tint. May I tint the existing casing at pillar dots only for built plain-view track (my pick, to make roughly 4 px dots within the regular track outline), or keep casing untinted and use only a thinner beam and full tint inside those 2 px?"

First part of landing 10 of the new modes plan (notes/T-7581-plan.md). The monorail track kind is in the simulation since T-4483; the map
draws it as train track. No tool offers it, so no player sees a change, and nothing goes behind the rules switch (T-7694).

Her look, 12-24 ("ok looks fine to me", with "nothing wider than regular track"): one thin beam with a dot at each pillar
(artifacts/trainworld/scratch/t7581/map-looks.png). Sizes and the dot's shade below are mine, for her to judge on 8800 once a button exists.

**The rule:** what a piece of track looks like is one number, worked out from its kind in one function. No drawing code
works it out again from booleans.

App paths are under `trainworld/app/src/`. Written 12-26 at 2d2b05bdc by reading; nothing was run.

## Today

A stroke's flags hold three bits: high speed (256), tram (4096), busway (16384, always with tram). Six places put them together by
hand from `hsr`, `kind` and `trackLook`: networkEdges.ts `buildEdges`, trackStrokes.ts `strokesFromRows` and `strokesFromPreview`
(two booleans its callers fill in), lineAhead.ts `withLook`, edgeEdit.ts `edgePreviewStrokes`, ghostLocal.ts `laidStrokes`. A fourth look would
be a third boolean in each.

## Steps

1. **networkTypes.ts**: `F_LOOK = F_HSR | F_TRAM | F_BUSWAY` and `F_MONORAIL = F_BUSWAY` alone (a busway stays `F_TRAM | F_BUSWAY`), with a
   comment that the three bits are read as one number. The other three combinations stay free: landings 11 and 12 take two.
   `strokeLook(kind)`, one table by track kind number: regular 0, high speed `F_HSR`, street tram and tram `F_TRAM`, busway both, monorail
   `F_MONORAIL`. It goes in trackStrokes.ts, which already imports trackKinds.ts and which the page and the worker both use.
2. **The six places** call `strokeLook(kindOf(piece))`. `strokesFromPreview` takes `look = 0` in place of `hsr, tram`; `previewStrokes(a, hsr)` keeps its
   own argument and passes `F_HSR` or 0. Callers that change: edgeEdit.ts:59, ghostLocal.ts:180, streetSnap.ts:357 and :397 (`F_TRAM`),
   trackDraw.ts:460 and :691 (the picked track type's kind, from `trackSettings`). realSnap.ts passes neither today and doesn't change.
   `withLook` keeps its one exception, that a line over a piece takes the tram look only.
3. **Readers of the bits**: a test for one look compares all three (`(flags & F_LOOK) === F_MONORAIL`). By name: visibility.ts `strokeMode` (busway,
   then tram, then high speed, else train, so monorail is hidden with trains until it has a mode of its own), and the vertex shader's
   `hsr`, `tram` and `busway`. pick.ts:216 and drawnJoins.ts:84 ask `F_TRAM` of line strokes, which never carry the monorail look: no change.
4. **The beam**, in rendererShaders.ts. The stroke's own width, casing and hit area stay a regular track's, so nothing else in the vertex shader
   moves. For monorail track (`u_kind == 0` or the ghost, never a line) the vertex shader sets a new flag `BEAM`, the inset
   `v_wire_hw = 0.5 * (1.0 - BEAM_K) * ` the track's width without its casing, and the pillar spacing `v_wire_dash`. Both varyings are unused on
   this track (no wires), so no varying is added. In the fragment shader, before the colour is worked out:
   - along the beam, coverage is the stroke's own with its half width less the inset, round ends included;
   - at each multiple of the spacing along the piece (`v_along`), a disc of the stroke's full half width;
   - the pixel's alpha is the larger of the two, and a pixel with none is discarded (the Reach view writes a depth for every pixel it keeps, so an empty
     one would cut a hole in track it crosses).

   A pillar belongs to one straight segment of the stroke: draw its disc only where the nearest multiple of the spacing falls on this segment's own length
   (`v_cap.x + (nearest - v_along)` between 0 and `v_cap.x + v_cap.y`), never out in its round ends. Else a dot near a bend is drawn twice, and one past a piece's end beside
   the next piece's first. The tram's wire branch (from `float dWire`, rendererShaders.ts:872) must be skipped for `BEAM`: it would read the inset as a wire.

   Every pass (casing, blueprint rails and middle, the ghost's three layers, the selected pass) goes through the same lines with its own width,
   so the casing follows the beam and the dots without a rule of its own.
   In the pass that paints the track's colour, the disc is that colour mixed 0.35 towards black (towards white in the dark theme; a uniform set beside `u_wire` in rendererDraw.ts).
   The fragment shader can't tell that pass from the casing and outline passes, so the vertex shader hands it the strength in `v_wire.w`, unused on this track: 0.35 there, 0 in the others.
   `BEAM_K = 0.6` and the 0.35 go in strokeWidth.ts beside `WIRE_SHARE`.
   Spacing: `max(5 track widths, 30 m)`, as the busway's dashes follow the zoom. Real pillars stand 20 to 30 m apart.
   `BEAM` takes bit 10 of `v_stroke_flags`; the Reach view's rail number there (`rail << 10` and `>> 10`) moves to 11, its only two places.
5. **Double track** follows by itself: two strokes once its tracks part, one stroke with one row of dots while they touch.

## Not changed

- A line over monorail track is drawn as over train track. Trains, the hover's track count icon and color, the map filter, ramp marks: as train track's
  until the mode has its own row (second part of landing 10).
- While a node or a box of picked track is dragged, `previewStrokes` draws monorail as regular track, as it draws trams today. Not reachable
  without a button; second part.
- No name, icon or mode color, no text. Track rules: none added or reworded (R38, one width per kind, holds: the stroke's width stays regular track's).

## What the player will see

Drawing a busway: its preview has one dashed middle, as the planned busway already does, in place of the two wires of a tram. It follows from the one table.
Nothing else. No strings, no changelog item.

## Edit time and derived state

One table read per piece in place of three tests. A few more operations a pixel, on monorail track only. Derived state: none. No pass over the world.

## Tests

- `strokeWidth.test.ts` runs the vertex shader's text (its list of names needs `BEAM` and `monorail`): one case added, that monorail track's width, casing and place equal regular track's at every zoom
  it already walks, single and double. Its comment cites R38. No expected result changes; if one would, stop and ask.
- Existing checks: `node trainworld/checks/shader-varyings.mjs`, `node trainworld/checks/preview-strokes.mjs` (no edit unless the arguments it passes to `strokesFromPreview` change).
- One game run in the tree (`play.mjs`), a new game: a double and a single monorail piece with a curve and a ramp (the `route` edit with `track: 5`, as no tool
  offers it), planned, then built; beside it regular, high-speed, tram and busway track. Screenshots at zoom 13, 15 and 17, light and dark, and one of the Level view. The
  other four kinds must look as on master.

**Done when** the five kinds can be told apart in the zoom 15 screenshot, dots don't bead or double at a piece's joints, and typecheck, gates and the two checks pass.
Put the zoom 15 screenshot's path in the report, for Anita.

## Production files
- `trainworld/app/src/map/networkTypes.ts#*`
- `trainworld/app/src/map/trackStrokes.ts#strokeLook#strokesFromPreview#previewStrokes#strokesFromRows` (new: strokeLook)
- `trainworld/app/src/map/networkEdges.ts#buildEdges`
- `trainworld/app/src/map/lineAhead.ts#withLook`
- `trainworld/app/src/map/edgeEdit.ts#edgePreviewStrokes`
- `trainworld/app/src/map/ghostLocal.ts#laidStrokes`
- `trainworld/app/src/map/streetSnap.ts#StreetSnap`
- `trainworld/app/src/map/trackDraw.ts#standIn#ghostStrokes`
- `trainworld/app/src/map/visibility.ts#strokeMode`
- `trainworld/app/src/map/rendererShaders.ts#*`
- `trainworld/app/src/map/renderer.ts#Renderer`
- `trainworld/app/src/map/rendererDraw.ts#*`
- `trainworld/app/src/map/strokeWidth.ts#*`
- `trainworld/app/src/map/strokeWidth.test.ts#*`
- `trainworld/checks/preview-strokes.mjs#*`
- `trainworld/docs/ui-map.md`

Doc: one sentence in docs/ui-map.md, where the widths of track are described.

## Size

About 110 lines and 60 minutes, app only. Sonnet can do steps 1 to 3; the shader wants a careful eye, so Opus or Astra for the whole.
