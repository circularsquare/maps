# T-8627: save the network diagram as SVG

A player asked for SVG or PDF; Anita passed it on (12-31). App only, for 0.6 if clean by noon on January 1. SVG only: a PDF would need a library and fonts for every script in the
file, and any SVG program saves a PDF.

**What a player sees.** The Save picture button in the diagram opens a small menu under it, the same kind as Choose cities: "PNG" and "SVG". PNG does what the button does today. SVG downloads
"{name} diagram.svg": the whole diagram as shown (modes, hidden lines, water, bullets, line width, light or dark), unselected, like the PNG.

**How.** `picture()` in `app/src/diagram/view.ts` frames the diagram (bounds, names level, scale) and calls `paint`, `paintCityNames`, `paintNames` and `paintTerminalBullets` on a 2D context.
- Split it: the framing, used by both, and the two writers. One painter for both, so the SVG never drifts from the picture: no second drawing of the diagram.
- New `diagram/svgContext.ts`: an object with the part of a 2D context those four use (setTransform, save, restore, globalAlpha, stroke and fill styles, lineWidth, caps, joins, setLineDash, beginPath to
  closePath, arc, roundRect, fillRect, stroke and fill with or without a path, fillText, strokeText, measureText, font, textAlign, textBaseline) that writes SVG elements. Anything else throws, so a later painter change can't
  be lost quietly. Its type is a `Pick` of CanvasRenderingContext2D, and the painters take that type: the typecheck then lists what is missing.
- A `Path2D` can't be read back. Where the painters make them (`toPath` in draw.ts, the water's, the borders') make them through one helper that also keeps the path's own commands, and the SVG writer reads those.
  Count the memory: keep the source arrays that exist already, no copies.
- Numbers to 2 decimals. Groups by kind (water, borders, lines, stations, names) with ids if it costs nothing, so a player can edit it.
- Names are `<text>` with the page's font family first and plain fallbacks after; right-to-left and CJK names as the PNG shows them. No embedded font.
- The size limits of the PNG don't apply: take the largest names level up to `PICTURE_PITCH_PX`.
- No anchors, scripts or the player's other data in the file; text is escaped.

**Tests.** `svgContext.test.ts`: escaping, a transform, a dash, a path with a quadratic. One game look: the typical save with water and bullets on, PNG and SVG saved, the SVG drawn in a page beside the PNG
at the same size; both screenshots, and the SVG's size in MB and time to make it on the typical save and the big one.

**Strings:** "PNG", "SVG" (not translated), the button keeps "Save picture". Changelog: "save the network diagram as SVG". Docs: the diagram's section. Share and community pictures: unchanged.

## Production files
- `trainworld/app/src/diagram/svgContext.ts` (new)
- `trainworld/app/src/diagram/svgContext.test.ts` (new)
- `trainworld/app/src/diagram/view.ts`
- `trainworld/app/src/diagram/draw.ts`
- `trainworld/app/src/diagram/names.ts`
- `trainworld/app/src/diagram/cityNames.ts`
- `trainworld/app/src/diagram/terminalBullets.ts`
- `trainworld/app/src/ui/DiagramButton.tsx`

## After the plan check (Neon, 12-31; notes/T-8627-check.md)

- Also needed: `lineDashOffset` and the fill rule of `fill(path, rule)`. Not needed: `measureText`, `closePath`.
- Paths come from `toPath` (draw.ts) and `diamondPath` (terminalBullets.ts): a `WeakMap` from the Path2D to its source (the Float64Array or the d string) that both fill. The sources are held already.
- Two decimals are of the picture's pixels, after the transform, not layout units: small pieces (`speck`, `riverEnds`) would vanish otherwise. A dash of 0 (monorail's dots) is written as 0.01. The halo is a stroked text under the filled one.
