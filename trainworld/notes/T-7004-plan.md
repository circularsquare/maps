# T-7004 plan: a high speed double's middle stays a third, pale close in, white further out

**Call made mid-build, 12-18 13:34 (orchestrator, to t7004):** Opus visual review: artifacts/trainworld/claude-reviews/t7004-visual.md (FIX - 3). Finding 1 is a real fault: the pale middle covers the crossover just outside the New York Road box (nyroad-line z17.6, z17.8); crossovers must draw over the middle, as they do over a regular line's gap. Fix finding 2 as it says, and for finding 3 reshoot with the camera on the line from z17 to z18 so the close-in look can be compared with her picture (artifacts/trainworld/review/t7003-her-pale-middle-zoomed-in.png). Master beside after, view toggle checked. Rerun tests and report.

**Call made mid-build, 12-18 13:53 (orchestrator, to t7004):** Opus second look: artifacts/trainworld/claude-reviews/t7004-review2.md (FIX - 2; its first three findings closed). Finding 1: find why the stretches past the New York Road crossovers and on the curve between stations 34 and 14 draw track by track (two separate singles, or crossover-piece length). If those are two single tracks side by side, leave them (out of this task) and say so with the reason; if they are one double drawn in pieces, cover them. Finding 2: shoot one frame of a high speed double with no trains (faded, 55%) at z17.6, master beside after; if a seam shows at each track's inner edge, fix it. Also make docs/ui-map.md match what the pale now does (bare track and lines under it show through, as with a regular double's gap). Rerun tests and report.

**Call made mid-build, 12-18 13:59 (orchestrator, answering t7004's question 1):** Option B: keep T-7004 shader-only. I'll file the stroke_groups window split as its own task (it changes how every line's double pairs, so it gets its own review and sweep). Name the stretch as a known gap in your report and finish finding 2 and the docs line. Question: "Finding 1 root cause: edge 26 (351.6 m HSR double between station 34 and NY Road crossover) is one 2-track double piece, not two singles. polylines.rs stroke_groups only pairs tracks with exact same_window; station 34 splits track A into [0,170]+[170,336] while track B is one [0,336] row, so neither pairs and both draw as lane=0 singles. Option A: split overlapping windows in sim/src/track/wasm/polylines.rs stroke_groups (Rust + WASM rebuild, ~10 min) so edge 26 pairs into LINE_PAIR and gets the pale middle here. Option B: keep T-7004 shader-only and file a follow-up task for polylines.rs wind"

Written 12-18 against master 449307059 plus T-7003 as planned and building (tree t7003: a one-track high speed stroke's
white times `1 - t`). Read only; nothing run. Paths under `trainworld/app/src/` unless they say otherwise.

Her words, 12-18 ~12:50: "bring back ... this look. when zoomed in. where it looks like theres a thin middle track and
a pale fill. the thing i want to avoid is how if we zoom out a little bit, the thickness of the side strokes grows as a
fraction of the thickness of the whole thing and the middle part disappears. the middle part should be a constant
third and just flip to white once u reach the appropriate zoom."

## What her two pictures show
- **t7003-her-pale-middle-zoomed-in.png:** a high speed line (green), Line view, on live (0.4.7.4 / 0.5.0.3), a double
  whose tracks have parted (`t > 0`). Live's lane mode 1 band between the tracks: line colour 60% toward the casing
  (pale), with a centre line in the line's own colour (high speed only, `max(0.3, 0.08 x 4 m)` half width). Not master
  (master's Line view has no band; master's Traffic band carries a white third, not a green line) and not Traffic's
  riders band (that is riders-wide, here the pale ends exactly at the tracks). The band stops at the station box, as
  live skips mode 1 inside boxes. Crop: artifacts/trainworld/scratch/p7003/her-in.png.
- **t7003-her-middle-gone-zoomed-out.png:** the same a little further out, still `t > 0`: each track is
  `mix(line width, 0.6 x 4 m, t)` wide, so the two overlap and cover the band; solid, no middle. Below `t = 0` live
  then draws the white stripe. Master's Line view does the same with a see-through gap instead of the band: the gap
  closes as the tracks widen, and its white third (T-6967) is all that stays.

## Simplest model and invariant
- **Invariant:** a built high speed line stroke on two tracks (Line view, outside station boxes) is three parts across:
  two outer parts in its colour and a middle half width `max(cw / 6, the real gap's half width)` (`innerGap`), never
  see-through. The middle is `mix(white, pale, t)` and carries a centre line a third of the middle wide, coloured
  `mix(middle, line colour, t)`. Pale is the line colour `PALE_SHARE` (0.6) toward the casing, live's and Traffic's
  pale band.
- **Where it flips:** over `t` from 0 to 1 (`laneState`, `u_lanes.y`: 4 m on screen from 7 to 10 px; Leeds about z16.3
  to 16.8), the same zooms over which T-7003 takes a single's white away. At `t = 0` it is pixel for pixel master's
  white third; at `t = 1` it is her picture. No step anywhere: `t` and `cw` move smoothly with zoom.
- **Why a third of `cw`, not the real tracks:** zoomed in a third is close to the real gap anyway (at 4 m = 10 px the
  real middle is 25% of the band, at 16 px 35%). Further out the real tracks overlap; the third keeps the middle and
  thins the outer parts instead, which is her ask. Where the tracks really are further apart (far in, beside an island)
  the middle widens to the real gap and the outer parts keep the track's width, so nothing swells.
- **Why nothing simpler works:** colouring the existing see-through gap pale still loses the middle as the gap
  closes; bringing back live's mode 1 band brings back the solid frames she wants gone.
- **Track rules:** 0 rows added, 0 removed. R38 (n tracks drawn as n singles) is about widths; the outer edges stay
  where the tracks are.

## Regular lines
A regular double in the same place: one stroke, see-through gap opening as the tracks part, solid further out, no
marking (her 12-14 "lets simplify and remove it", DECISIONS.md). It has no middle to keep, so it stays. This brings the
pale fill back for high speed doubles only, by her 12-18 words. Single track (T-7003): white narrowing away over the
same zooms, solid close in.

## Changes
- **rendererShaders.ts `STROKE_VS`:** in the high speed white branch, for a built line on two tracks (`builtLine &&
  lfm > 0`) outside boxes (`u_cap <= 0`): set a new `MIDDLE` flag bit (in `TOUCHED_GLSL`'s list, no new varying), the
  middle colour into `v_wire.rgb` (`mix(u_wire, pale of v_color, t)`), `t` into `v_stripe.w` (free on `LINE_GAP`
  strokes, whose `v_stripe.xy` is the gap). A `PALE_SHARE` constant (0.6) replaces the 0.6 in Traffic's band line.
- **rendererShaders.ts `STROKE_FS`:** in the `LINE_GAP` branch, a `MIDDLE` stroke skips the see-through cut; its
  middle half width is `max(v_wire_hw, gap)`; it paints the middle colour there with the wire's coverage expression
  (so at `t = 0` it matches today's white exactly), then the centre line at a third of that, coloured
  `mix(middle, c, v_stripe.w)`; no separate wire mix for it. Round ends: the middle runs into the cap as the colour does.
- **strokeWidth.ts `HSR_WHITE_SHARE`:** comment: the middle third of a two-track stroke, white far out, pale close in.
- **docs/ui-map.md** "High-speed track": the T-6967 sentence on the gap taking over becomes the rule above in two
  sentences. **DECISIONS.md** Map: her 12-18 12:50 call, the pale middle back for high speed doubles only (narrows
  12-14's no-fill for them), and why a third of the band.
- **Changelog:** one item, area schematic: "High speed double track keeps a middle a third of its width at every
  zoom: white zoomed out, pale with a thin centre line zoomed in." `--note "after T-7003; supersedes the gap look of
  unreleased T-6900"`.

## Readers, from a search (owner in brackets)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| high speed white branch | rendererShaders.ts:601-605 (T-7003 adds `1 - t`); strokeWidth.test.ts:161-163, :196-240 | `STROKE_VS` |
| gap (`LINE_GAP`, `innerGap`, `v_stripe.xy`) | rendererShaders.ts:149, :255, :473, :597-600, :686-696; strokeWidth.test.ts:39, :59, :167-195 | `STROKE_VS` |
| wire colour, coverage | rendererShaders.ts:603-606, :703-712; rendererDraw.ts:205 (`u_wire`); strokeWidth.test.ts:241-262 | `STROKE_FS`; shadeTable.ts `tramWire` |
| pale 0.6 | rendererShaders.ts:622 (Traffic band) | `STROKE_VS` `PALE_SHARE` (new) |
| flag bits | rendererShaders.ts:149; strokeWidth.test.ts:59 | `TOUCHED_GLSL` |
| `t` | rendererShaders.ts:356; rendererParts.ts `laneState` | `laneState`, unchanged |

## Deletes
- The literal 0.6 in the Traffic band line; the T-6967 ui-map sentence on the gap taking over.

## Traffic view
Unchanged in this landing, and the sweep must show it unchanged. Traffic's tracks are separate strokes drawn over the
riders band (lane modes 1, 2, 3), so giving them a constant third means a Traffic-only width branch on the tracks.
T-6998 landing 2 already moves Traffic lines onto the Line view stroke (`builtLine` without `!trafficLine`); this rule
then applies there with no extra code, the riders band behind it as an on-purpose difference. If a release goes out
before T-6998 landing 2, a stopgap is about 30 min more (that branch, deleted again by T-6998). I'd wait.

## What the player will see
Line view, high speed double track: zoomed out unchanged, a band with a white middle a third of its width. Zooming in,
from where the tracks start to part (about z16.3 at Leeds) to where they have parted (about z16.8), the middle stays a
third and turns from white to a pale tint of the line's colour, with a thin line of the line's colour down its centre.
The two outer parts never swell over the middle, so there is no solid moment. Far in and beside island platforms the
middle is the real space between the tracks, pale. Inside station boxes, as today: the box shows between the tracks.
Regular lines and Traffic view: unchanged.

## Not asked for (one question each)
- None. Idea: Traffic's riders band could take the same centre line now (it is already pale), with no width change;
  it would still be hidden while the tracks overlap.

## Edit time, derived state, goals
Render only: a few shader operations per fragment on high speed strokes; no new pass, buffer, cache or per-edit work.
Derived state: none. Goals: L1 (width) untouched, outer edges unchanged; L4 trains stay on their rails.

## Production files
- trainworld/app/src/map/rendererShaders.ts#STROKE_VS#STROKE_FS#TOUCHED_GLSL
- trainworld/app/src/map/strokeWidth.ts#HSR_WHITE_SHARE (comment only)
- trainworld/app/src/map/strokeWidth.test.ts#*
- trainworld/docs/ui-map.md; trainworld/DECISIONS.md; trainworld/changelog/next.json (through tools/changelog.py)
- Overlap: T-7003 (tree t7003) edits the same branch: build on its landing, ideally the same builder resumed.

## Tests and done
- Fixture: strokeWidth.test.ts's `env`/`drawnOf` harness and the T-6967 loop; the FS part from `STROKE_FS`'s own
  source, as the wire coverage test reads it.
- **Middle loop:** high speed, Line view, lane 1 and 2.5, mute 1 and `MUTE`, alone or a 2-line ribbon, box cap 0, zoom
  9-20 every 0.05. It must show: the stroke is flagged `MIDDLE`; the middle half width equals `max(cw / 6, innerGap)`;
  no fragment inside the stroke is see-through; the middle colour weight is `t` and the centre line a third of the
  middle; at `t = 0` the painted middle equals T-7003's white third; between neighbouring zooms the middle's width
  changes by no more than its formula plus the existing 0.5 px bound.
- **Unchanged:** box cap 4 keeps today's see-through gap; regular and tram lines keep the cut; Traffic strokes unflagged.
- Changed expectations: the continuity loop's "transparent centre" for high speed out of boxes becomes 0 (the middle
  is filled), its "centre white" stays `max(stripe, gap - width)` as the middle width. Any other: ask.
- `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/strokeWidth.test.ts
  src/map/bandConstants.test.ts`; `node trainworld/checks/shader-varyings.mjs`; gates `--change fix`.
- **Zoom sweep (deciding check):** z14 to z18 every 0.2, Line and Traffic, master with T-7003 vs after, a regular line
  in frame: her Leeds save (artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save) at the New York Road
  approach and Swan St / Edward St (copy artifacts/trainworld/scratch/t6967/sweep_leeds.js), and the spot of her two
  12:50 pictures if the orchestrator has its save. Plus one frame through a station box and one beside an island at
  z17. Name any frame where the middle is not about a third (or the real gap), shows a step between neighbours, or
  where Traffic or a regular line differs from master.

## Estimate
Similar: T-6967 landing 1 (+30/-28 plus a 14-18 sweep, about 70 min); T-6900 step 1 (+40/-38, 15 min). About 25 shader
lines, the middle loop and the sweep: **about 50 min**. Builder Neon, resumed from t7003.

VERDICT: simplest
