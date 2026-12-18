# T-7003 plan: zoomed in, single track high speed is a plain solid line

**Call made mid-build, 12-18 12:42 (orchestrator, to t7003):** Opus visual review: artifacts/trainworld/claude-reviews/t7003-visual.md (FIX - 4, all evidence gaps, no code fault found). Reshoot: (1) master beside after for every frame (serve master's build on a second port, same save and camera); (2) New York Road with Line view really selected (check the view toggle took before each shot, e.g. compare with the Traffic shot); (3) Traffic from z16.2 to z16.6 every 0.05, master beside after, to show whether the white fades or drops; (4) one frame at z17+ with a regular line beside a single high speed line; (5) say whether the red/orange stripe on the yellow below z16.3 is on master too. Fix code only if the master comparison shows a real fault. Report with the sheet paths.

Written 12-18 against master 449307059 (STROKE_VS last changed by d1c42354d). Read only; nothing run. Paths under
`trainworld/app/src/` unless they say otherwise. Rewritten after her 12-18 ~12:45 change of target: keep master's high
speed look, no return to 0.4.7.4 (she found 0.4 inconsistent: one single-track branch solid, the other striped).

Her words: "i'd like to reverrt the zoomed in single track high speed look (line and traffic modes) to just look like a
solid line. there's no second track, so conceptually theres no like white stripe. this'll make it look
indistinguishable from a normal track, thats okay"; "i think the zoomed out single track high speed look is okay as
current". Double track: unchanged.

## Master today (d1c42354d, T-6967 landing 1)
`STROKE_VS` (rendererShaders.ts): every high speed line stroke that is drawn as one (`lm < 2`), or covers one track
(`lfm <= 0`), paints a white centre `HSR_WHITE_SHARE / 2 * cw` wide each side (a third of its colour width), no fade,
in Line and Traffic view, at every zoom. So a single track line, and each per-track row (crossovers, four-track
pieces, planned track: lane 0), keeps a white third close in: her "each individual track looks like 2 small strokes".
A double (one stroke over both tracks, `lfm > 0`) keeps the third while its tracks overlap; as they part, the
see-through gap (`LINE_GAP`) opens in the middle and takes over.

## Simplest model and invariant
- **Invariant:** a high speed stroke covering two tracks draws its white third as today. A stroke covering one track
  draws the same white third times `1 - t`, where `t` is how far a double's two tracks have parted (`laneState`,
  `u_lanes.y` in the shader: 0 until 4 m on screen is 7 px, 1 at 10 px).
- **Where "zoomed in" starts:** where a double's tracks start to part (`t > 0`), the moment its gap can begin to open.
  At Leeds that is about z16.3 to z16.8; in New York z16.7 to z17.2. Below it nothing changes; above it a single is a
  plain line. Single and double change over the same zooms: while the double's gap opens, the single's white narrows to
  nothing.
- **No jump:** `t` is a smooth function of zoom, so the white's width goes down continuously. Below a pixel the
  fragment shader already draws it one pixel wide and that much fainter (d1c42354d's coverage), so it fades out
  rather than vanishing.
- **One factor, one place:** the existing high speed branch; `lfm` (how far apart the stroke's tracks are, 0 for one
  track) and `t` are already there. Traffic view gets it for free: its single-track strokes and the riders band under
  a single (mode 1, `lfm` 0) take the same factor. A station's split (single track opening into a double, `lfm > 0` on
  the segment) counts as two tracks, as the double it opens into.
- **Why nothing simpler works:** keying on the line's width or the gap alone would make single and double change at
  different zooms (a single has no gap); a hard cut at `t > 0` is a one-frame jump.
- **Track rules:** 0 rows added, 0 removed (R38, E19 untouched).

## Changes
- **rendererShaders.ts `STROKE_VS`:** in the high speed white branch, the half width gains the factor
  `(lfm > 0 ? 1 : 1 - t)`. Comment, one line: her 12-18 rule, one track has no white once a double's tracks part.
- **strokeWidth.ts `HSR_WHITE_SHARE`:** doc comment says "a third of the stroke on two tracks, and on one track until a
  double's tracks part" instead of "in every view and form".
- **docs/ui-map.md** "High-speed track": one sentence after the white-third sentence: a stroke on one track (single
  track, or one track of a crossover or four-track piece) loses its white as a double's tracks part, from 4 m at 7 px
  to 10 px on screen, so close in it looks like any other line.
- **DECISIONS.md** Map: her 12-18 12:45 call (keep master's look; single track solid close in; why not 0.4's).
- **Changelog:** c795 (T-6967, unreleased) says "always show their white centre line"; reword its text to "high
  speed lines show a white centre line a third of their width; on single track only when zoomed out", note
  `T-7003 narrows c795`. No new item.

## Readers, from a search (owner in brackets)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| high speed white | rendererShaders.ts:601-605; strokeWidth.test.ts:161-163, :196-240 | `STROKE_VS` |
| `HSR_WHITE_SHARE` | strokeWidth.ts:21; rendererShaders.ts:20, :605; diagram/draw.ts:12, :780; strokeWidth.test.ts:12, :162-163, :179, :197, :232; docs/ui-map.md:251 | strokeWidth.ts, unchanged value |
| `t` (`u_lanes.y`) | rendererShaders.ts:356, :419, :421; rendererParts.ts `laneState`; rendererDraw.ts `strokeUniforms` (`u_lanes`) | rendererParts.ts `laneState`, unchanged |
| `lfm` | rendererShaders.ts:356, :458, :460, :597, :603 | `STROKE_VS`, unchanged |
| wire coverage | rendererShaders.ts:703-706, :711; strokeWidth.test.ts:241-262 | `STROKE_FS`, unchanged |
The diagram (diagram/draw.ts `paint`) has no zoom of this kind and stays as is.

## Deletes
None in code. The ui-map.md phrase "in every view and form" for the white.

## What the player will see
Zoomed out, nothing changes: every high speed line has its white centre line. Zooming in, from where double track
starts to show its two tracks (about z16.3 at Leeds), a high speed line on single track loses its white line
gradually, gone by about z16.8, and from there looks exactly like a regular line. The same in Line and Traffic view,
and on single tracks of crossovers and four-track stretches. Double track is unchanged: zoomed out one band with the
white, zoomed in two strokes with the map between them.

## Not asked for (one question each)
- None for this change. Idea: if the sweep shows the per-track rows of a four-track stretch looking odd beside a
  double that keeps its white over the same zooms, say so then; the rule treats each row as one track, as she said.

## Edit time, derived state, goals
Render only: one multiply per vertex; no per-edit work, cache or scan. Derived state: none. Goals: none made less
true (L1 widths untouched).

## Production files
- trainworld/app/src/map/rendererShaders.ts#STROKE_VS
- trainworld/app/src/map/strokeWidth.ts#HSR_WHITE_SHARE (comment only)
- trainworld/app/src/map/strokeWidth.test.ts#*
- trainworld/docs/ui-map.md; trainworld/DECISIONS.md; trainworld/changelog/next.json (through tools/changelog.py)
- Overlap: only the stopped tree t6967b touches these (remove it first). T-6998's landings start after this one.

## Tests and done
- Fixture: strokeWidth.test.ts's `env`/`drawnOf` harness and its T-6967 invariant loop.
- **Invariant loop** (the T-6967 loop, extended): high speed line x Line and Traffic x built or planned x lane 0, 1
  and 2.5 x alone or a 2- and 3-line ribbon x box cap 0 or 4 x muted x selected x crowded x every lane mode `laneModes`
  draws x zoom 9-20 every 0.05. It must show: on lane 0 (one track) the white half width is
  `HSR_WHITE_SHARE / 2 * cw * (1 - t)`; on lane 1 and 2.5, `HSR_WHITE_SHARE / 2 * cw` as today (0 on parted rails);
  and, for lane 0, between neighbouring zooms the white changes by no more than its own formula's change plus the
  loop's existing 0.5 px bound (no jump).
- Changed expectations (her 12-18 words authorise them): line 162's single white (gains `1 - t`) and the lane 0 cases
  of line 232. Any other changed expectation: ask.
- `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/strokeWidth.test.ts
  src/map/bandConstants.test.ts`; `node trainworld/checks/shader-varyings.mjs`; gates `--change fix`.
- **Deciding check, zoom sweep:** her Leeds save (artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save),
  Line and Traffic, z14 to z18 every 0.2, master vs after, a regular line in frame: the blue line's two singles joining
  a double into the New York Road box (her 12:03-12:05 pictures, t6967-her-two-singles-into-double.png) and the Swan
  St / Edward St view. Copy `artifacts/trainworld/scratch/t6967/sweep_leeds.js`. Name any cell where a single shows
  white above z16.8, where anything differs below z16.3, or where a double differs at all.

## T-7001 afterwards
T-7001 (tram follows high speed's rules, keeping its two thin lines zoomed out) becomes the same one factor on tram
wires: a tram stroke on one track loses its wires as a double's tracks part (`1 - t`), so a single tram track close in
is a plain line; a tram double keeps two wires zoomed out and one on each track close in, as today. Widths, splits and
bare track already match. Open for her: a single tram track zoomed out keeps two wires (today) or one thin centre
line, like high speed's one stripe. About 20 min once she answers; it could ride in this landing if she answers first.

## Estimate
Similar: T-6900 step 1 (+40/-38, shader and test, Astra 15 min); T-6968 alone was planned at 20 min. One shader line,
a comment, the test loop's lane 0 expectation, two doc lines and the sweep: **about 30 min**. Builder Neon.

VERDICT: simplest
