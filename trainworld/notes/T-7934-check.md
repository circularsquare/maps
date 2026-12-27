VERDICT: simplest

1. **Simplest model & rule**
   - No simpler model gives the same result:
     - **Opaque colour** would hide bus lines drawn under track ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L124-L130)), break Profit-view `KERBS`-only transparency ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L658)), and obscure water/parks/streets.
     - **No round caps** opens wedge gaps on the outside of bends while still overlapping on inner bends, junctions and crossings.
     - **Stencil buffer** ("first pixel wins") would let a road's 0.3 body cut out a crossing road's solid kerbs/dashes, and would leave a 1-px bright crack at joints where a segment's cap AA fringe (`a < 0.3`) draws before its neighbour's body (`a = 0.3`).
     - **MAX blending** corrupts bus line hues underneath.
     - **Depth buffer** (`gl_FragDepth = 1.0 - a` quantized to `1/64`, `LESS`) already exists on both `StrokeCache` ([strokeCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeCache.ts#L103-L123), `DEPTH24_STENCIL8`) and the overlay canvas ([overlay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L115), WebGL2 default `depth: true`), and `STROKE_FS` already writes `gl_FragDepth` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L832-L836)).
   - rule: A built busway's road is one even see-through grey shade where its pieces meet or cross, with solid kerbs and dashes, and other track always draws on top; exceptions: up to a 1-px darker arc at a joint's smoothed cap edge (keep — where a weaker AA pixel draws before the neighbour's 0.3 body, avoiding a separate offscreen FBO), and a just-constructed busway may overlap until the network answers (keep — transient `aheadTrackVao` stand-in).

2. **Edit time & runtime cost**
   - edit time ok
   - `drawOrder` ([networkEdges.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L484-L489)) is already an O(E) pass run only when `diff!.rows.length > 0 || diff!.removed.length > 0` ([networkEdges.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L728-L729)); splitting built edges into busways (`e.kind === 4`) then other built track keeps it O(E) with no new scan. `hasRoads` in [renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L851) reads `n.track.flags[0]` in O(1).
   - **Big save / panning**: zero cost in saves without a built busway (`!rnd.hasRoads`) and zero cost on cache hits while still (`!redraw`). On redraws with a built busway, it adds one instanced draw per track colour pass (`kind === 0 && cas === 0`), with vertex early-outs in `STROKE_VS` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L440)). `STROKE_FS` already writes `gl_FragDepth` unconditionally ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L832)), so early-Z is not newly disabled.
   - **MapLibre / phones / WebGL1**: The network overlay is its own `<canvas class="overlay">` ([overlay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L109-L116)), so MapLibre's depth buffer is untouched. WebGL1 is not supported (`overlay.ts:115-116` requires WebGL2, shaders are `#version 300 es`). On phones, `1/64` depth steps (6 bits) easily fit a 16-bit default depth buffer and 24-bit `StrokeCache`, and `u_roads` adds no varyings (staying within Firefox's 8 varying vectors).

3. **Derived state**
   - derived state: `hasRoads` on `NetworkRenderer`, refreshed in `setNetwork` beside `hasBlueprint` ([renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L851)) from `n.track.flags[0]`. Storing it once on upload avoids scanning `n.track.flags` on every draw and has a single refresh point.

4. **Player-visible extras**
   - visible: as asked
   - Settled that other track draws on top where a busway crosses other track (this also matches picking in [pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L363-L375), which picks highest-index-first). Planned busways (`blueprint == true`), placement/ghost (`placement == true`), monorail (`F_MONORAIL`), and tram (`F_TRAM`) all have `road == false` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L397-L401), [L439](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L439)) and are completely unchanged.

5. **Limits & track rules**
   - limits: ok
   - No fixed speed or memory numbers in stop rules; no penalty, rule, or test limit removed; no `docs/track-rules.md` row changed (only one sentence added to [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L139)).

6. **Gaps**
   - gaps:
     1. **Reach view (`u_paint == 5`) depth-buffer clash** ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L330-L344), [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L832-L836)): In Reach view (`nearest === true`), `u_roads = 1` writes busway depths (`0.0` on kerbs/dashes, `~0.7` on body). If `u_roads = 2` re-enables `DEPTH_TEST` without clearing `gl.DEPTH_BUFFER_BIT` again, non-busway track crossing a busway (`gl_FragDepth = dist / (1 + dist) > 0`) will fail the depth test and be clipped under the busway. Fix: clear `gl.DEPTH_BUFFER_BIT` again before `u_roads = 2` when `nearest` is true, and in `STROKE_FS` write `gl_FragDepth` for `u_roads == 1` after line 948 (using final `a` and overriding line 835).
     2. **Transparent cap corners in `STROKE_FS`** ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L840), [L949](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L949)): `STROKE_FS` does not `discard` when `a <= 0.0` outside round caps. When `u_roads == 1`, `STROKE_FS` must `if (a <= 0.0) discard;` (or keep `gl_FragDepth = 1.0`) so invisible quad corners cannot write depth `< 1.0`.
     3. **`hasRoads` bitmask vs monorail** ([networkTypes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkTypes.ts#L51-L54), [renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L851)): Because `F_MONORAIL === F_BUSWAY` (16384) and `BUSWAY_LOOK = F_TRAM | F_BUSWAY`, `hasRoads` must test `(n.track.flags[0] & (F_LOOK | F_BLUEPRINT)) === BUSWAY_LOOK`, not `F_BUSWAY` alone.
     4. **`u_roads` uniform reset & pass scope** ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L133-L349)): Initialize `u_roads = 0` in `strokeUniforms()`, reset `u_roads = 0` at the end of `stroke()`, and only split `u_roads = 1 / 2` when `kind === 0 && cas === 0 && rnd.hasRoads && phase !== "under"` (skipping `u_bp_part === 2` as well avoids wasted draws on blueprint-only passes).
     5. **Minor verification details**: [edits.json](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7924/cmp/edits.json#L1) has track 4 (busway) but no bus route on it, so the worker needs to add a bus line on it to check "a bus line still showing through". [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L39) slices `STROKE_VS` starting at `bpLine =` (after the `u_bp_part` early-out), so it does not actually need `u_roads: 0`. Include `--by <tree>` on `changelog.py add` (`--area track` is valid in [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58)).

## Goals

- T-7934 has no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L500).
- goals: none further away

CHECK: PASS WITH FIXES
