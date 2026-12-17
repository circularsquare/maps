# T-6775 plan: overlapping platforms draw as one grey shape

Written against master b07121b69 (T-6770 landed at 7639ad4fe). Paths are under `trainworld/app/src/` unless they start
with `trainworld/`. Nothing here was run. Her case: artifacts/trainworld/review/t6770-width.png, the darker band where
the two stations' facing strips meet (scene in notes/T-6770.md "Visual check").

## Why overlaps darken today
- `stationsPass` (map/rendererDraw.ts) draws every platform strip in `drawPlatforms`: `PLATFORM_FS` paints black at
  `platAlpha` (0.12 from zoom 15.5), premultiplied, with `blendFunc(ONE, ONE_MINUS_SRC_ALPHA)` (`frameSetup`).
- The stencil test there (`EQUAL pass+1`, op KEEP) only keeps strips inside the station white; it never stops a pixel
  being painted twice. Two strips over one pixel give 0.12 + 0.12 x 0.88 = 0.23 of black: the darker band.
- The same stacking happens wherever any two platform surfaces meet in one pass: two stations' strips (her case), a
  wedge's grey island (`wedgePlatVao`, T-3979) over a strip end, an extra box's strips (`extraPlatVao`, T-5063), and a
  strip's own triangle strip folding on the inside of a tight curve. One fix covers all of them.

## Simplest model and invariant
**Invariant: in each station pass, every pixel of platform surface is painted once, at today's grey.**
- The stencil already marks "inside this pass's white" in its low bits. Add one bit, `PLATFORM_BIT` (0x40, beside
  `STENCIL_BIT` 0x80 for building floors), meaning "platform grey already painted here". A strip fragment is drawn
  only where the bit is clear, and sets it. Nothing is stored or derived: the stencil is cleared every frame.
- **Antialiased edges** need one more step, or the first strip's soft edge row (coverage 0.5-1) would claim pixels
  inside the second strip and leave a faint lighter 1 px line. So the strips are drawn in three steps over the same
  instances, picked by a new `u_step` uniform in `PLATFORM_FS`:
  1. **Fill:** fragments with full coverage only (`aa` reaches 1), base grey, set `PLATFORM_BIT`. Wedge islands are
     drawn in this step too (their fill shader has no soft edge).
  2. **Edges:** fragments with partial coverage only, base grey times `aa`, only where the bit is still clear, no
     stencil write. A soft edge inside another strip is skipped; an outer edge shows as today.
  3. **Chevrons** (T-4998 boarding-only and disembarking-only marks): only fragments with chevron cover, over the
     painted grey (stencil test ignores `PLATFORM_BIT`), alpha `cov x (markA - a) / (1 - a)`. That composites to
     exactly today's `mix(a, markA, cov)`, and keeps the second strip's chevrons visible inside an overlap.
- **Unchanged where nothing overlaps:** the same shader, colour, alpha, `aa` and blend; each pixel of a lone strip is
  drawn in exactly one of steps 1 and 2 (the two discards are complements of one expression).
- **Why nothing simpler works:**
  - One stencil-once step without the edge split leaves the lighter 1 px seam at the first strip's edge (her case:
    the two strips' long edges are about 1-2 px apart, see the png).
  - An opaque colour equal to "0.12 black over white" is wrong over blueprint fill (light blue), over a switched-off
    blueprint (white at 0.3, basemap showing through), and while it fades in between zoom 14.5 and 15.5.
  - MAX/MIN blending can't express "darker but not stacking" for premultiplied black; an offscreen coverage buffer
    works but adds a framebuffer and a composite pass for a 1-bit question the stencil already answers.
- **Track rules: 0 rows added, 0 removed** (drawing only). `docs/ui-map.md` gets one sentence (below).

## Changes
1. **map/rendererShaders.ts `PLATFORM_FS`:** `uniform int u_step`. Step 0 discards when `aa < 1.0`, step 1 when
   `aa >= 1.0`; both output the base `a` with no chevron mix. Step 2 computes chevron `cov` as today, discards when
   `cov <= 0`, and outputs the extra alpha above. The chevron helper and `PLATFORM_VS` are unchanged.
2. **map/renderer.ts `init`:** add `"u_step"` to the `platU` uniform list.
3. **map/rendererDraw.ts `stationsPass`:**
   - A `PLATFORM_BIT = 0x40` constant beside the `STENCIL_BIT` import, with a one-line comment on the stencil layout
     (low bits: pass whites 1-2; 0x40 platform painted; 0x80 building floors).
   - `drawPlatforms`: fold today's two strip draws (gathered `pVao`, `extraPlatVao`, with their texture swaps) into a
     local `strips(step)`. Then: stencil func as today (its mask `~STENCIL_BIT & 0xff` already requires the bit
     clear), `stencilMask(PLATFORM_BIT)`, op `(KEEP, KEEP, INVERT)`; `strips(0)`; the wedge loop as today;
     `stencilMask(0)`; `strips(1)`; func mask `~(STENCIL_BIT | PLATFORM_BIT) & 0xff`; `strips(2)`; then
     `stencilMask(0xff)` (needed: the next frame's `gl.clear` of the stencil obeys the write mask) and disable.
   - The track drawn through the white (the `through` block after the crowds): its func mask becomes
     `~(STENCIL_BIT | PLATFORM_BIT) & 0xff`, or the track would vanish wherever a strip lies.
   - Pass 1 needs nothing: its white mark (`stencilMask(~STENCIL_BIT & 0xff)`, REPLACE 2) clears `PLATFORM_BIT`
     inside the selected stations, so their strips paint fresh over the selected white.
4. **ui/style-screens.css** (placement ghost, the same rule in SVG): `.station-ghost .ghost-platforms` gets
   `opacity: .55` (`.bad`: `.45`) and its paths an opaque `#d8dde6` (no `fill-opacity`). A group's opacity is applied
   to the union, so a ghost's own overlapping strips (a ghost over two runs) show one grey; lone strips look the same.
5. **trainworld/docs/ui-map.md**, the "Inside the white" paragraph, after the strips sentence: "Where strips overlap,
   of one station or of two, the grey is painted once, so the overlap is the same grey [T-6775]."

## Readers, from a search (one owner each)
- **The stencil bits** (owner: rendererDraw.ts `stationsPass`; floors' bit owned by buildingFloors.ts):
  rendererDraw.ts:12 (import), :623-624 (clear per frame), :627 `markStencil` (buildingFloors.ts:43, :495-497,
  writes only 0x80), :778-780 (floors test, mask 0x80 only: unaffected), :800-802 (platforms), :906-909 (pass white
  mark, REPLACE with mask ~0x80: clears the new bit), :932-934 (track through the white: mask changes; :935
  `cache.draw(1)` sets no stencil state of its own, so it inherits the new mask).
  Elsewhere: busLayer.ts:961-962 and :1061-1062 clear their own stencil first (with the write mask back at 0xff);
  strokeCache.ts:125-126 clears its own framebuffer; shadeLayer.ts:148-152 clears through MapLibre, then tests
  `EQUAL 0`.
- **`platProg` / `PLATFORM_FS`** (owner: rendererShaders.ts): renderer.ts:42 (import), :434-435 (compile, uniforms),
  :879-884 and :923-928 (VAOs: no change); rendererDraw.ts:579, :872 (`PlatGather`, stationCull.ts:490: copies
  instances, no change), :804-835 (the draws).
- **Wedge island fill** (owner: rendererDraw.ts `drawPlatforms`): rendererDraw.ts:839-849; renderer.ts:975.
  `WEDGE_FILL_FS` (rendererShaders.ts:1784) unchanged; its white-fill use at rendererDraw.ts:757-768 untouched.
- **Ghost strips** (owner: stationTool.ts `ghostPlatforms`, :551-619): style-screens.css:461-462 only.
Line numbers are from b07121b69; re-grep before editing.

## Deletes
None. (`fill-opacity` on the ghost strip paths moves to their group.)

## What the player will see
Zoomed in past 14.5, where two platforms overlap (two stations side by side with facing platforms, a wedge island
meeting a strip, a strip folding on a tight curve), the overlap is the same light grey as the rest, with no darker
band and no line along the join. Everywhere else the strips look exactly as today. Strips are only ever drawn inside
station whites, so nothing changes over the basemap. Island platforms, one-platform stations, tram stops and
blueprint stations use the same strips and behave the same. Boarding-only and disembarking-only chevrons still show
inside an overlap. While placing a station, the ghost's own strips merge the same way. Two small leftovers: where a
switched-off blueprint's strip (fainter) overlaps a normal one, the overlap takes whichever was drawn first; and the
ghost's strips still sit over a laid station's strips while placing (the ghost is drawn over the map). No new player
text. Changelog (stations, fix): "overlapping platforms are no longer drawn darker where they meet".

## Not asked for
- While placing a station over a laid one, the ghost's grey strips still darken the laid station's strips under
  them. Leave it (it lasts only while placing), or draw the ghost's strips in the map's own pass later?
  **Her answer 12-17 ~00:05: "yes can leave, whatever is simpler to implement."** Not built.

## Edit time and derived state
- **Edit time ok:** no edit or preview work. Per frame, two extra instanced draws of the already gathered strip
  instances per station pass (a few hundred instances); no CPU loop, no scan, no cache skipped.
- **Derived state: none.** The bit lives in the stencil, which is cleared every frame.

## Tests and done command
- No unit test: a shader's per-pixel output is checked by the screenshot, and the rule is unlikely to break quietly
  (CLAUDE.md "Unit tests").
- **One game run, one screenshot**, the T-6770 scene (notes/T-6770.md "Visual check"): NYC, zoom 17, four tracks 10 m
  apart along 40.75 N, a station on slots 0-1 at -73.99308 and one on slots 2-3 at -73.99228, all built, pointer clear.
  Read three pixels from the png: inside the overlap, inside a lone strip, and the station white. **Stop rule:** the
  overlap pixel equals the lone-strip pixel (the png today: the overlap is darker), and the track lines still run
  through the strips. If the track is missing inside the strips, the through-mask edit is wrong; if a lighter line
  shows along a strip edge inside the overlap, the step 0/1 split is wrong.
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- Budget: "UI, text, CSS" (typecheck + 1 screenshot). No benchmarks.

## Production files
```
trainworld/app/src/map/rendererShaders.ts#PLATFORM_FS
trainworld/app/src/map/renderer.ts#init
trainworld/app/src/map/rendererDraw.ts#stationsPass
trainworld/app/src/ui/style-screens.css
trainworld/docs/ui-map.md
```
Read only: map/buildingFloors.ts (`STENCIL_BIT`), map/stationTool.ts (`ghostPlatforms`), map/stationCull.ts.
Overlap with open trees: none (t6726, t6767, t6773 touch none of these files on their own branches).

## Estimate and builder
Astra. About 30 min: T-6770, a drawing change of similar size in the same files' neighbourhood, took 27 min from
launch to landing (launches.jsonl:1378, landings.jsonl:989), with one screenshot.

VERDICT: simplest
