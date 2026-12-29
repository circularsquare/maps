# T-8262 — Direction for buses and ferries

**Call made mid-build, 12-29 13:48 (orchestrator, to t8262):** Neon's review found two small faults, C:/Users/anita/projects/maps/artifacts/trainworld/review/t8262-T-8262-final-20261229134349419249-neon.md. (1) lineAt must not let the selected line win while it is muted (being edited), as the shader does. (2) The tie tolerance of 1e-6 is squared pixels on Float32 points: compare in pixels with half a pixel's slack. Fix both, extend the unit test by one case each, typecheck, that test, gates, and report in 8 lines. No game run.

## Calls after the check (12-29), these win over the text below

1. No tooltip change and no string at all: Speed and Profit don't name buses either. en.json and context.json stay out.
2. No Belgrade timing run and no shader work for bends: one colour per drawn segment. Lines without a loop fill one colour at once.
3. The hover's arrow stays, with an empty label for screen readers beside the line's name (never "track" for a bus or ferry). In Direction the hover reaches a route on a built busway without asking for profit figures; Profit keeps its own condition.
4. Opposing lines on one road: the top line's colour shows, as in Line, Speed and Profit. Selecting a line shows its own.
5. If the shape to test doesn't come up in two runs of the game, stop and report which one you need.

## Today

- Direction draws the track itself at line width, with no line strokes. East is red, north purple, west blue, south yellow, southwest green and both ways grey. Colours blend around curves. Automatic directions are 33.75% paler than manually set ones.
- Colours show at every zoom. A joined double shows both colours side by side. Contrasting chevrons appear from zoom 13 on single track and when parallel tracks separate. Hover shows a matching arrow, automatic or manual status and available direction edits.
- There is no colour legend. The hover explains the display.
- Built bus and ferry routes are plain track grey, including one-way loops. They keep their widths, casing, ferry dashes and ordinary hover. Planned routes keep their blueprint appearance. No bus or ferry chevrons appear in Direction.

Sources on master: `trainworld/docs/ui-map.md:394-417`, `trainworld/app/src/map/directionColour.ts:27-77`, `trainworld/app/src/map/rendererShaders.ts:612-654`, `trainworld/app/src/map/trackHover.ts:351-415`, `trainworld/app/src/ui/DemandSelector.tsx:126,166-169`, `trainworld/app/src/map/busLayer.ts:1039-1045,1258-1269`.

## Simplest model

**Colour each part of each route by the way that line runs there.** Use T-8261's answer to the same question that decides where arrows belong. No road ownership table, new saved state, matching between lines or repair after edits.

The saved route is the source. Road graph IDs would depend on loaded tiles. T-8261 already caches the two-way intervals by route array. Its agreed tolerance is 2.5 ground metres, independent of zoom and level.

`trainworld/TASKS.md:289-294`, `trainworld/notes/T-8261-plan.md:15-33,65-83`, `.tw-trees/t8261/trainworld/app/src/map/busWay.ts:14-15,35-69`.

Build on T-8261 in the same tree, separately committed. Source references below are relative to `.tw-trees/t8261/trainworld/app/src/` unless stated otherwise.

## Build

- Colour only roads followed by a drawn route. Ordinary return services are two-way throughout. On one-way loops, both passes of a retrace take `dirBoth`. Separate carriageways keep their own heading colours.
- Several lines going the same way share the colour. Opposing lines keep their individual colours. Preserve the existing draw order, selected-line redraw and click cycle. Selecting either reveals its direction. Never combine separate services into a two-way line.
- Include ferries. They already supply exactly the same route and loop information. Colour the dashed sailing route, keeping continuous casing and plain grey landing strokes. `map/busLayer.ts:522-537,776-782,1030-1033`, `../../docs/ui-map.md:1225`.
- In `local()`, include the ends of T-8261's intervals in `cuts(l)` in every display. Walk them in order alongside any existing Profit cuts. Split only inside a segment, once at coincident cuts. Keep cumulative distances, stop positions and dash continuity. Do not project stops solely to make direction cuts. `map/busLayer.ts:711-776,843-858,1318-1327`.
- In `segColours()`, give Direction its own branch before Speed and Profit. Walk each built route's range and intervals together. Use `directionRgb(shades, dx, dy, way, true)` with way 1 along the route or 3 both ways. Pack the returned RGB directly. Leave Reach alone. `map/busLayer.ts:1258-1284`, `map/directionColour.ts:49-64`.
- Start with one heading per straight drawn segment. **On the edge** for long, sharply joined bends. Track interpolates tangents, whereas the existing bus buffer holds one colour per segment. Check actual curves before adding shader work for smoother bends.
- Keep normal widths at every zoom, 45% of rail line width, BRT 1.4 times that, casing 60% of rail casing. Preserve inactive fading, selection, blueprint visibility and edit previews. `map/busLayer.ts:60-66,258-305,959-980,1219-1230`.
- Keep ends and lane markings from zoom 11, built lane borders once 5 CSS pixels wide, stops and transfers from zoom 13. Keep T-8261's Line-view arrows from zoom 12. Direction uses colour without additional bus chevrons. `map/busLayer.ts:1030-1065,1090-1097`, `map/oneWayMarks.ts:26-29`.
- Bus lanes retain their existing borders and blueprint bands. Built BRT track is one road with no rail direction. Reuse Profit's kerbs-only treatment in Direction so its fill and centre dashes cannot tint the route underneath. Keep planned busways unchanged. `map/networkEdges.ts:487-493`, `map/rendererShaders.ts:617-620,644-645,954-959`.
- Keep the existing absence of a legend. Add the matching coloured `wayArrow` to a built route's hover, pointing along the segment on screen, double-headed on two-way parts. Reuse the same segment classification and existing direction labels. Keep riders and the line name. No direction editing hints or landing arrows. `map/trackHover.ts:143-165,210-224,394-415`, `map/trackTagRows.ts:106-117`.
- Let Direction hover reach the route on a built busway as Profit does, without requiring profit data. Preserve clicks opening the busway inspector. `map/pick.ts:601-609`, `map/busLayer.ts:1157-1168`.

## Cost

- Add the current shades to Direction's colour cache key. Recolour and upload once on entering Direction, changing theme or rebuilding geometry. Switching between Line and Direction needs no geometry rebuild. `map/busLayer.ts:711-714,943-957,1245-1248`.
- Steady frames add no CPU search through routes and no draw pass. The GPU draws the extra pieces at interval boundaries. Recolouring is linear in drawn segments plus intervals. Hover examines the picked route. No comparison of every line with every other line.
- Belgrade has 34,097 bus segments (`trainworld/notes/T-8261-plan.md:110`). Measure entering the view and panning there. I have no measured frame times.

## Player text

| Key | Where | Old | Proposed | Why |
|---|---|---|---|---|
| `demandSelector.trackDirection` | Button | Direction | Direction | Keep |
| `demandSelector.trackDirectionTip` | Hover | Show track direction colors | Show direction colors for tracks, buses and ferries | Existing verb, expanded meaning |
| T-8262 | Changelog, schematic | new | added buses and ferries to the Direction view | Past tense, short |

`i18n/messages/en.json:848-849`, `i18n/context.json:856-857`, `trainworld/docs/text-style.md:9-25,34-37`, `trainworld/docs/changelog-style.md:8-12,20-21`. Update the context note and take the changed English through the usual text review.

## Production files

- `trainworld/app/src/map/busLayer.ts`
- `trainworld/app/src/map/trackHover.ts`
- `trainworld/app/src/map/pick.ts`
- `trainworld/app/src/map/rendererShaders.ts`

## Tests and done when

- Extend `trainworld/app/src/map/busWay.test.ts:16-28` with colour and cut tests for ordinary returns, Waterloo Road, divided streets, partial retraces, loop closure, coincident Profit cuts, all four headings and southwest. Check both themes and unchanged ferry dash distances.
- In game, check overlapping lines going the same and opposite ways, selecting each, BRT lanes and busway hover, planned routes, a one-way ferry and its landings. Check zooms 10, 11, 12, 13 and close up, including while trips calculate.
- Done when the hover agrees with the visible route, changing theme or editing a loop refreshes it immediately, and Line, Traffic, Speed, Profit, Level and Reach retain their previous appearance. Run typecheck, tests, gates and i18n checks.
- Update `trainworld/docs/ui-map.md:394-417,497-530` and `trainworld/docs/ui-demand-views.md:69-74`. Record the changelog item above.
- Read-only review. No files changed or game checks run. The curve appearance and frame cost remain unverified.

VERDICT: PASS — reuse T-8261's per-route intervals and the existing track direction colours.
