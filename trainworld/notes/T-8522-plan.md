# T-8522 plan: rubber-tired lines get a thin black middle, monorail lines white dots

Anita 12-30: rubber-tired "a super thin black line running down the middle. maybe like 1/8 the width of the line"; monorail "small white dots ... evenly spaced ideally ... diameter is a third the width of the line. and semi far apart. like the pillars". Starts from master, which has T-8520 (a7751f3fa, same shader). Budget row: UI. No Rust, no strings.

**Rule**: a line on rubber-tired track has a black middle an eighth of its width, a line on monorail track white dots a third of its width. One down a double while it is one stroke, one down each track once it parts. Exception: no dots on a crossover folded into a double (40 m long; it would put a dot beside the double's own).
## What the code does today
- **A line's strokes don't know these two kinds.** `lineLook` (networkTypes.ts) answers 0 for both, and `strokeFlags` (networkLines.ts) and `aheadStrokes` (lineAhead.ts) name only high speed, tram, cabin and maglev.
- **Pillars' phase**: `a_full.y`, the distance from the start of a run of joined segments, made by `fullAttr` (rendererParts.ts). It carries round curves but starts again at every piece, so at 480 m spacing a line of 600 m pieces would get one dot a piece, bunched at the joins.
- **A running distance exists already**: `Strokes.dist`, posted with every line segment and kept by the simplified copies. But `rowStrokes` starts it at 0 for each stroke shared by both directions (`chain = NaN`), which is every ordinary double.
- **Budget**: varyings are full (8 vectors), so none is added. `v_wire`, `v_wire_hw`, `v_wire_dash` and the 8 fade bits are free on lines of these kinds. `v_stroke_flags` has bit 31 left. No new attribute; one new vec2 uniform (at least 256 vectors allowed, well under 120 used).
## Steps
1. **Looks.** In networkTypes.ts one table `LINE_LOOKS` by train type: cabin, maglev, monorail, rubberTyred. `strokeFlags` and `aheadStrokes` both read it in place of their chains (high speed and tram stay, they also ask the track). `lineLook` returns `F_MONORAIL` and `F_RUBBER` as themselves; `lookWidth` stays 1 for both.
2. **Phase** (`linePhases(lr)`, new, beside `drawnRows` in railPolylines.ts; used by `rowStrokes` for `type === "monorail"` only). Walk `lr.rows` in order, one running distance `d` per chain (run and branch), and give each stroke its start:
   - a row drawing itself: start `d`, then `d += its length`;
   - a row drawn by a stroke row on its own piece, first time met: if both have the same `dir` the stroke starts at `d`, else at `-(d + length)`; then `d += the stroke's length`. Dots at multiples of the spacing are the same set mirrored, so a minus sign is all a reversed stroke needs;
   - the same stroke met again: `d` becomes its start plus length, or minus its start when run the other way;
   - a crossover folded into a double counts the double's stroke like any other row, its direction from both rows' `dir` and `runsAgainstStroke` (points are kept in the piece's own order, `dir` is the way they are travelled): a run takes the crossover in place of the double, so leaving it out would put an uneven gap wherever trains turn at one;
   - run 1's spine starts at minus run 0's end, so where the two directions have tracks of their own their dots still lie beside each other; where run 1 first goes on past the last stop to turn, it starts at run 0's end itself. The platform stub past a run's last stop (`LINE_TERMINAL`) starts at that run's end. Other branches start at 0.
   Pass that start as `dist0` to `lines.add`. Length is over the points that are drawn, in local units.
3. **`fullAttr`**: for a segment whose look is `F_MONORAIL` on a line (`colour !== TRACK`), `a_full.y` is `dist[i]`; everything else as now (the signature gains `flags`). `aheadStrokes` copies `dist` for the strokes it keeps and takes the track's for those it adds, today all 0.
4. **Spacing**, one value a frame for every monorail line: `dotSpacing(linePx, pxPerM)` in strokeWidth.ts. With `r = 30 * pxPerM / linePx`: `n = max(0, ceil(log2(5 / r)))`, spacing `30 * 2^n` m, visible spacing `S = r * 2^n` line widths, odd dots' strength `smoothstep(5, 5.8, S)`: about a fifth of a zoom level, so few zooms show every second dot pale. So they are fully gone when the spacing doubles, and nothing jumps. rendererDraw.ts sets `u_dots = (spacing in local units, odd strength)` from `lineWidthPx(zoom, dpr, k, lanes)` and the value `u_band_m` has. From the frame and never the stroke's own width: a muted, crowded or shared stretch would otherwise change spacing partway. At New York's latitude: 960 m at zoom 9, 480 at 12, 120 at 15, 60 at 16, 30 from about 17.
5. **Vertex shader**: a branch after the high speed and maglev one, `u_kind == 1 && (monorail || rubber) && !casing && !full && !placement && lm != 1` (and `!pairXo` for dots); the branch below it for bare track gets `u_kind != 1` on its `rubber`.
   - Per end, `split = builtLine && lm == 0 ? smoothstep(0.75, 1.0, pairW / lineWidth) : 0`; offset `max(0.01, 0.5 * pairW * split)`; width taken from `mix(cw, lineWidth, split)`, times 1/8 or 1/3 (`RUBBER_LINE`, `DOT_SHARE` in strokeWidth.ts). The gap opens at `pairW = lineWidth`, so the middle slides into two during the last quarter zoom before it. The 0.01 px makes the fragment shader draw a middle under a pixel one pixel wide and fainter, not two.
   - Rubber: `v_wire_dash = -1` as the bare track (the line runs into the round ends), fade 1, color `touchedRgb(vec3(0))`, so it lightens, mutes and highlights as its line does.
   - Dots: new flag `DOTS = 1 << 31`; `k = (v_cap.x + v_cap.y) / localLen`, `v_along = a_full.y * k + v_cap.x`, `v_wire_dash = u_dots.x * k`, fade = `u_dots.y`, color `touchedRgb(u_wire)`. Measured in ground units and scaled by the segment as drawn, so the phase also holds on the globe and on a stroke shifted off its track round a curve.
6. **Fragment shader**: `else if (strokeFlag(DOTS))` beside `BEAM`: `n = round(v_along / v_wire_dash)`; a disc at that place and at `abs(v_cap.z) == v_wire.w`, radius `r = max(v_wire_hw, 0.5)`, times `(v_wire_hw / r)^2`, times the fade when `n` is odd. No limit to the segment's own length: a round cap lies over the segment before it, so it must draw that one's dot too.
7. **Schematic: NOT in this landing.** Anita wants to see on the map whether the pattern looks good first; this step waits for that. Today a high speed line has a stripe of the background color, maglev a gray one, trams two wires. Same here: `DiagramMiddle` gains `"rubberTyred"` (black, 1/8 of the stroke) and `"monorail"` (round dots: `setLineDash([0, 8 * sw])`, width `sw / 3`, color `tramWire(theme)`). The path is one line end to end, so spacing is even; none on a line under a pixel, as now. regions.ts's signature gets codes 3 and 4. Shared pictures keep only high speed's stripe, as they already drop maglev's.
8. **Docs**: ui-map.md (the two bullets on monorail and rubber-tired track, one sentence each on their lines). One changelog item.
## Cost
Edits: `linePhases` runs only when a monorail line's strokes are rebuilt, once over points that build already walks. Other lines: nothing. A line is rebuilt as one object and its segments are then all new in the patch, so a kept run never holds an old phase. Stored data: none new. Drawing: no extra pass.
## Where it shows
- **Sharing track**: each line has its own middle or dots in its band; dots of two monorail lines side by side don't line up, since each counts from its own first stop.
- **Station boxes**: redrawn with the same phase, thinner as the line is there. **Selected** lines: wider, same spacing. **Muted**: 45% as wide and faded. **Planned**: drawn too, black lightened as the line's color is.
- **Traffic**: shares of the riders' width, spacing from the Line view width: the widest line's dots are about 1.2 line widths across, 5 to 10 apart. The pale riders band gets none. **Level, Speed, Profit, Direction, Reach** draw no lines, so no change. **Trains** are drawn over it.
- **Dark theme**: black stays black, dots take the tram wires' off-white.
## Flaws left as they are
- White dots don't show on a white line, nor the black middle on a black one; the high speed middle and tram wires have the same limit.
- One uneven gap where a loop closes, where a branch leaves, and where a way back on its own track rejoins. Adding a stop before the first one shifts all the dots along.
- On the tightest rubber-tired curves (25 m) close in, the black line can step by about 0.3 m at each 8 m segment. Below zoom 9 dots are under half a pixel and read as a faint lightening.
## Tests
strokeWidth.test.ts, run from the shader's source as its neighbors are:
- `dotSpacing` over zooms 3 to 22, latitudes 0, 41 and 60, line sizes 0.5, 1 and 2: 30 times a power of two; `S` from 5 to 10 whenever above 30 m; each change with zoom is a doubling with the odd dots at 0.
- Both kinds, Line and Traffic, single and double: total width 1/8 or 1/3 of the stroke; one middle until `pairW` is 0.75 of `lineWidth`, `pairW / 2` off it from 1; nothing in the casing pass or lane mode 1; no dots on a folded crossover.
- Two joined segments, the second drawn 10% longer than its track: `v_along / v_wire_dash` is equal at the joint.
- **Changed expected results, approved here**: the look table's `[F_MONORAIL, 1, 0]` becomes `[F_MONORAIL, 1, F_MONORAIL]`, `[F_RUBBER, 1, 0]` becomes `[F_RUBBER, 1, F_RUBBER]`.
drawnJoins.test.ts (it has `makeRow`): `linePhases` over a double, a double stored the other way, then each direction on its own track: each start equals the end before it, or its mirror.
Commands: `npm run test:ts --prefix trainworld/app -- src/map/strokeWidth.test.ts` (and drawnJoins), then the typecheck.
## Pictures (one game, `--cores 1`, New York; lay one line of each kind with 4 stations, a curve, and a single track end)
Each kind at zoom 11 and 16; each at 16.5, 16.8 and 17.2 on the double (one middle, sliding, two); monorail over a piece join on the curve at 14 and 17; both in the dark theme. Look for: a wider or narrower gap at a join, a half dot, dots that jump between zoom 15.6 and 15.7, where the spacing goes from 120 to 60 m. If a gap at a join is off by more than a tenth, stop and report the rows of that line.
## Production files
- `trainworld/app/src/map/strokeShaders.ts`
- `trainworld/app/src/map/strokeWidth.ts`, `trainworld/app/src/map/strokeWidth.test.ts`
- `trainworld/app/src/map/rendererDraw.ts#strokeUniforms`, `trainworld/app/src/map/renderer.ts` (the uniform's name in its list), `trainworld/app/src/map/rendererParts.ts#fullAttr`
- `trainworld/app/src/map/networkTypes.ts#lineLook`, `trainworld/app/src/map/networkLines.ts#strokeFlags#rowStrokes`, `trainworld/app/src/map/lineAhead.ts#aheadStrokes`
- `trainworld/app/src/workers/railPolylines.ts#linePhases` (new), `trainworld/app/src/map/drawnJoins.test.ts`
- `trainworld/docs/ui-map.md`, `trainworld/changelog/next.json` (through its tool)
