# T-6066 plan: one width rule for every track in every view

Written 12-10 against master 30b74fdbd. Diagnosis: `artifacts/trainworld/review/track-width-diagnosis-2026-12-10.md`
(why T-5265 didn't hold: T-5750's `lfd = member ? 1 : lfw`, b8dbf7aea). Her rule, 12-10 ~12:50: "lets have all 3 of
these cases be same width yes" (bare track drawn track by track; far out, a double or quad as one stroke; coloured
lines on single and double). Paths are under `trainworld/app/src/` unless they start with `trainworld/`. Nothing here
was run.

## Simplest model and invariant
- **Invariant (R38, rewritten to her 12-10 rule): a stroke's width is decided by its kind (bare track, line, view),
  the zoom and its track kind (tram, high speed), and never by how many tracks its piece has.**
  - Every built track is `trackPx(zoom, view)`: single, each track of a double, bundle or crossover, a station split.
  - Every built line is `linePx(zoom)` in the Line view (Traffic view: its riders' width, unchanged), on any piece.
  - A piece drawn as one stroke is exactly what its tracks drawn one by one at their true spacing would cover,
    `trackPx + (n - 1) * G` (G = 4 m on screen). Far out G is under a pixel (0.3 px at z12, 0.55 at z13), so a
    double reads as one track's width there.
- **Widths, decided 12-10:** bare track at today's single-track scale (0.71 x the track ramp, her 12-02 "the thinner
  variant"); Line view lines at today's double-track scale (1.24 x `LINE_PX`, her 12-07 "as thick as live"). So lines
  on double keep their width and lines on single track widen; bare double and bundle tracks get thinner.
- **One owner:** a new `map/strokeWidth.ts` holds the two ramps and the two kind scales; the shader takes its
  constants from it (as it takes `SINGLE_WIDTH` now) and every CPU reader calls it.
- **Why nothing simpler:** setting one constant again (what T-5265 did) leaves five CPU readers with their own
  single/double split and a test that checks `core` only, which is how T-5750 flipped it back unnoticed. The check
  below measures the drawn width in every lane mode, so the next flip fails with the rule's name.
- **What this does not do (her case b, strictly):** between z14 and z15.5 a double's one stroke is up to 2x a single
  track (two tracks 2.1 px wide, 2.2 px apart). Making it exactly one track's width there means pulling every track
  toward its piece's middle far out, and bundle tracks are separate polylines at their true offsets
  (`networkEdges.ts#piece`, `tp.more`), so that needs a new per-vertex "metres from the piece's middle" value through
  StrokeBuilder, the LOD bands, the gather and the shader, with trains, the snap and picking reading the same ease.
  That is a second landing (about 60-80 min), only if she still sees a difference after this one.

## Changes
- **New `map/strokeWidth.ts`** (one owner):
  - `TRACK_K` 0.71 and `LINE_K` 1.24 (the kind scales); `TRACK_PX` (today's `wTrack` stops) and `LINE_PX` (moved
    from `rendererParts.ts`, re-exported there so existing importers keep working).
  - `trackPx(zoom, dpr, k, overlay)`: one track's width; overlay (Level/Speed/Profit) on the line ramp.
  - `linePx(zoom, dpr, k)`: a Line view line's width.
  - `pieceOuterPx(track, G, n)`: `track + (n - 1) * G`, for the CPU readers that need a double's outer width.
- **`map/rendererShaders.ts#STROKE_VS`:**
  - `lfd` and `member` are read only for blueprint and ghost (`bpShape`), which keep `SINGLE_WIDTH`/`DOUBLE_WIDTH`
    with their easing and their 2 px double floor (T-3136, T-4704).
  - Built strokes: `tk` is `TRACK_K` for track, `LINE_K` for lines, 1 for tram, turn-back and Traffic lines;
    `lineK` reads it. No track-count term.
  - `eachCore` goes: in Level/Speed/Profit each track is `core`, the same as single.
  - Bare track one stroke stays `max(core, core + G)` with `bw = core`; track by track `mix(core, lt, t)` for every
    count. Lines keep `grow` (it is the pair stroke covering both rails, T-5878, not a count factor).
- **`map/rendererDraw.ts`:**
  - `frameSetup`: `wLine`, `wTrack` from `strokeWidth.ts`; the station cover's `core` and `sCore` become one
    `linePx`-based core (tram keeps `TRAM_WIDTH`).
  - `strokeUniforms`: `bareApart` is `G > trackPx` for the view (tracks no longer overlap), replacing the
    `DOUBLE_WIDTH` threshold; `laneOffPx` and its readers follow unchanged.
  - `rampEndSizes`: built single and double from `trackPx` and `pieceOuterPx`; blueprint slots unchanged.
  - The box-through widths in `drawStations` (`singleHalf`, `doubleOuter`): from `trackPx` instead of raw `wTrack`,
    so they match what the shader draws.
- **`map/networkLines.ts#strokeFlags`:** line strokes stop setting `F_MEMBER`; after this change nothing reads it on a
  line stroke (`lineAhead.ts` copies it through; keep the copy, it is harmless, or drop it in the same edit).
- **Docs:** `trainworld/docs/track-rules.md` R38 rewritten to the invariant above (her 12-10 rule), test column
  `strokeWidth.test.ts`; `trainworld/docs/ui-map.md` the built-track paragraph (the `T-5130 ... T-5750` sentences)
  replaced by two sentences stating the rule and the two widths.

## Readers, from a search (each with its owner after the change)
- `SINGLE_WIDTH`, `DOUBLE_WIDTH`: rendererShaders.ts:28 (def), :293 (bp/ghost only after), rendererDraw.ts:19, :73,
  :218, :342, :347 -> `strokeWidth.ts` for built, rendererShaders.ts for blueprint/ghost.
- `DOUBLE_FLOOR_PX`: rendererShaders.ts:31, :398 (blueprint/ghost only already).
- `F_MEMBER`: set at networkEdges.ts:616, :646, networkLines.ts:1095, trackStrokes.ts:206, :277, lineAhead.ts:90;
  read only at rendererShaders.ts:287 -> after: read for `bpShape` only.
- `lfd`, `tk`, `tkShape`, `lineK`, `eachCore`: rendererShaders.ts:288, :293-297, :334, :338, :342-344, :356, :398;
  bandConstants.test.ts:90-98 (slices `trafficLine` .. `lineK`, loops `lfd`).
- `bareApart`, `laneOffPx`: rendererDraw.ts:218-223, :227, :264; rendererParts.ts:109; renderer.ts:226; pick.ts:155;
  lineTool.ts:110-117; trackSnap.ts:33, :346, :436; trackStrokes.ts:499-542 (`railHit`); railHit.test.ts:37-39;
  crossoverPick.test.ts:38. Owner: `laneOffPx` in rendererParts.ts; only its `bareApart` input moves.
- `wTrack`, `wLine`: rendererDraw.ts:58-59, :104, :227, :287, :332, :389, :394, :474, :803-805.
- `LINE_PX`: rendererParts.ts:35 (def), renderer.ts:43, :138, rendererDraw.ts:21, :58, :67.
- Tests reading the shader slice: strokeWidth.test.ts:25-81 (widths), :100-156 (T-5878 pair stroke covers its rails).

## Deletes
- Built strokes' single/double scale: the `lfd`/`tkShape` path for anything but blueprint and ghost.
- `eachCore` and its Level/Speed/Profit half-width branch.
- The `DOUBLE_WIDTH` `bareApart` threshold; `rampEndSizes`' `each`/`dCore` split for built track; the cover's
  separate `sCore`.
- `F_MEMBER` on line strokes (networkLines.ts `strokeFlags`).
- `wTrack`'s inline stops in rendererDraw.ts (moved to `strokeWidth.ts`).
- strokeWidth.test.ts's "single thinner than double" assert; the `lfd` loop in bandConstants.test.ts.
- The T-5130/T-5265/T-5733/T-5750 history sentences in ui-map.md and the shader comment above `bareOpen`.

## What the player will see
In every map mode, track is one width per zoom whether it is single, double, a four-track stretch or a crossover, and
a line is one width whether it runs on single or double track. Bare double and four-track stretches get thinner (each
track as thin as single track), and lines on single track get wider (as wide as on double). Far out a double is about
as thin as a single track; from about z14 to z15.5 it is two touching tracks, so up to twice a single track's width
until its tracks show apart. Blueprint and the track ghost look as before. No new player text. One changelog item:
"Track and lines are drawn the same width on single, double and four-track stretches" (area map, `--fix`).

## Edit time
No change: widths are per-frame uniforms and constants in the shader; no scan, no cache skipped, no per-edit work.
Stroke flags lose one bit on line strokes (no rebuild cost).

## Derived state
None. The shader constants are interpolated from `strokeWidth.ts` at compile, as `SINGLE_WIDTH` is now.

## Production files
- `trainworld/app/src/map/strokeWidth.ts` (new)
- `trainworld/app/src/map/rendererShaders.ts`
- `trainworld/app/src/map/rendererDraw.ts`
- `trainworld/app/src/map/rendererParts.ts` (re-export of `LINE_PX`)
- `trainworld/app/src/map/networkLines.ts`
- `trainworld/app/src/map/strokeWidth.test.ts`
- `trainworld/app/src/map/bandConstants.test.ts`
- `trainworld/docs/track-rules.md` (R38), `trainworld/docs/ui-map.md`

## Done command and tests
- `npm run check --prefix trainworld/app`
- From `trainworld/app`: `npx vite-node src/map/strokeWidth.test.ts`, `npx vite-node src/map/bandConstants.test.ts`,
  `npx vite-node src/map/railHit.test.ts`, `npx vite-node src/map/crossoverPick.test.ts`
- `node trainworld/checks/gates.mjs --change fix`
- **strokeWidth.test.ts must show:**
  - For Line view track, Level/Speed/Profit track and Line view lines, at growth 0, 0.25, 0.5, 1 and parting
    0, 0.5, 1, in every lane mode the renderer draws (0, 2, 3): the drawn `w` of one track is the same for single,
    double (`a_lane` 1), bundle member, crossover and an open station split.
  - A double's one stroke is `trackPx + G` (its tracks at their true spacing).
  - Traffic view lines unchanged (riders' width on every shape); blueprint double still wider than single far out.
  - The T-5878 pair-stroke coverage block still passes unchanged. If it fails, stop and report the view and zoom.
- **bandConstants.test.ts:** the `lineK` slice without `lfd`; Line view lines still not 1, Traffic lines 1.
- **One game run** (app logic row): on a new NYC game by the player's path, a double given Add a track twice (as
  `trainworld/checks/t3166-quad.mjs` part A does) with a single track built off its end; screenshots at z13, z15,
  z16.5 in Line view, bare and with a line on it, and in Level view, through `node trainworld/checks/play.mjs` on the
  builder's own Vite. Single and each quad track must match by eye and by a pixel count across one track.
- Stop rule: if any assert above fails against the expectation, stop and report (her 12-10 rule), don't retune.

## Estimate and builder
- Similar: T-5733 (same shader lines plus four CPU readers) 30 min launch to landing; T-5750 36 min
  (launches.jsonl, landings.jsonl). This adds a new module, the lane-mode test and docs: **about 60 min**.
- **Builder: Claude Opus** (app logic row; the tests run with `npx vite-node`, which Gemini workers can't run).

VERDICT: simplest for her cases (a) and (c) and for (b) to within the tracks' true spacing; the exact far-zoom
collapse of bundles is the named second landing, not needed unless she still sees it.
