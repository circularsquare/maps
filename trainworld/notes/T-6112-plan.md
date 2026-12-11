# T-6112 plan: every drawing of a rail on one width rule (blueprint and ghost join built)

Written 12-10 against master 8ca3f6945, after T-6066 (1490f84dd). Her 6th report (notes/repeats.md "Bare double vs
quad"; notes/her-8800-2026-12-10-evening.md report 3): blueprint quad and double tracks look different widths at
medium zoom. Read with notes/T-6066-plan.md, notes/T-6066.md and
artifacts/trainworld/review/track-width-diagnosis-2026-12-10.md. Paths are under `trainworld/app/src/` unless they
start with `trainworld/`. Nothing here was run.

## Simplest model and invariant
- **Invariant (track-rules R38, widened): every stroke that draws a rail (built, blueprint, the ghost, a placed
  stand-in, a move plan; any view) is `rail` wide, where `rail` depends on its look, the view, the zoom and its kind
  of track (tram, high speed), and on nothing else. A stroke covering several tracks is exactly those rails at their
  true spacing: `rail + lfw * G` as one stroke, `mix(rail, lt, t)` per track at `±u_lane_off` once apart.**
- **Why the family keeps coming back:** the shader is told a piece's shape (`F_MEMBER`, `lfd`) and has a second rail
  branch (blueprint/ghost on the lines' path, with `grow` = `max(core, G + lt)` and T-658 lanes). Each fix moved one
  constant on one branch. T-6066 made built track ignore `F_MEMBER`; blueprint and ghost still read it.
- **The fix stores less:** `F_MEMBER` is deleted (nothing sends a track count to the GPU), and every rail stroke goes
  down today's `bareOpen` branch. The look only picks the core ramp and the layers drawn from one width (built: + its
  casing; blueprint: casing pass = rails, colour pass = that minus `2 * u_bp.y`; ghost: its three layers and 4 px
  least, as today). A bundle member is then the same input as a single track, so the two cannot be drawn apart.
- **Found on the way:** the ghost already reads `member` wrongly. Ghosts draw as `u_kind 2` (rendererDraw.ts:420,
  :428) but `member` needs `u_kind == 0` for a ghost (rendererShaders.ts:285). So a ghost quad's tracks are 0.71 while
  a ghost double is 1.24 with a 2 px floor: the same bug, reversed.
- **Why nothing simpler:** setting blueprint's `lfd` to 0 (one more constant) keeps `F_MEMBER`, the second branch
  and the 2 px double floor. The next width question would flip it again, as T-5750 flipped T-5265.
- **What this does not do (her case b strictly):** far out, a quad still covers its true spacing (`rail + 3G`).
  Drawing every piece one track wide until its tracks part is a position rule, not a width rule. It is the follow-up
  below. After this landing it applies to all looks at once, because they share one branch.

## Changes
- **`map/strokeWidth.ts`** (stays the one owner):
  - `bpRailsPx(wLine, dpr)`: blueprint's middle and each rail, moved from `rendererDraw.ts#strokeUniforms`. The copy
    in strokeWidth.test.ts goes.
  - `BP_NARROW` and `BP_RAIL_SHARE` move here from rendererParts.ts (check fix 1). rendererParts.ts re-exports
    `BP_RAIL_SHARE`, as it does `LINE_PX`, for `buses.draw` (rendererDraw.ts:108). Importing rendererParts.ts from here
    would close a loop (strokeWidth -> rendererParts -> rendererShaders -> strokeWidth). The tests would then crash
    on import before `globalThis.location` is stubbed.
  - `bpTrackPx(wLine, dpr, grow)`: one blueprint track. The middle is `TRACK_K` of its ramp, easing to 1 as
    `lanes.grow` rises (today's single blueprint, by zoom only), plus its two rails.
- **`map/rendererShaders.ts#STROKE_VS`:**
  - `member` and `lfd` go. Blueprint and ghost `tk` = `mix(TRACK_K, 1, u_lanes.z)`, the same on every piece.
  - The rail branch (`bareOpen`) takes every `u_kind 0` stroke except turn-back, split and busway, plus the ghost.
    The `bpTrack`/`ghost` cases in the lines' one-stroke and lane code go. One stroke: `core + lfw * G`. Per track:
    `mix(core, lt, t)`. Each look subtracts or adds its layers from that.
  - The high-speed factor stays on built one-stroke only (blueprint high speed is drawn as rail, as today).
  - `bpLine` (a planned line) has no `lfd`. As one stroke it is the blueprint middle it lies on:
    `(u_bp.x * tw * tk + lfw * G) * bandW + extra + cas`, with no `+ grow` (check fix 3). Master adds `grow` to the
    whole lane-mode-0 expression, so `bpLine` is taken out of it. Otherwise a planned line would grow past the
    blueprint double's middle once `lanes.grow > 0`. So it still fills a blueprint double's middle (T-331). In lane
    modes it keeps the lines' T-658 shape, as built lines do.
  - The pixel floor is 1 px for every stroke. `DOUBLE_FLOOR_PX` and the blueprint-middle floor case go.
    strokeWidth.test.ts's slice end anchor (`w = max(w, floorPx);`, :29) moves to the new floor line.
  - `SINGLE_WIDTH`, `DOUBLE_WIDTH` and the T-3136 comment go. Their only other readers are listed below.
- **`map/rendererDraw.ts`:**
  - `strokeUniforms`: `u_bp` from `bpRailsPx`.
  - One rule for which lane modes a rail stroke draws (today's `kind === 0 && bareApart ? [1, 2, 3] : modes`,
    `strokeDraws` :253), as a small exported helper beside `laneOffPx` in `map/rendererParts.ts`. `ghostPass`
    (:429) uses it instead of the lines' `modes`, so the ghost parts where built track and the snap do (`u_lane_off`).
  - `rampEndSizes`: every slot (rail, tram, high speed; built and blueprint) is `pieceOuterPx(mix(rail, lt, t), G, n)`
    from strokeWidth.ts. `kS`, `kD`, `pair` and the tram `grow` copy go. `pickBand`: `base` from `bpRailsPx`.
- **`F_MEMBER` deleted:**
  - `map/strokeSlots.ts` (the constant).
  - `map/networkEdges.ts#buildEdges`: the flag at :616, `byTrack`, `flagsOf`'s term, the cache key's term at :624.
  - `map/networkLines.ts#buildLines`: `strokeFlags` :1076. That leaves `isCrossoverEdge` (:1065-1068) and its
    `isFullS` import (:50) unused, so both go (check fix 2).
  - `map/trackStrokes.ts#strokesFromPreview#addDrawn`: the flag at :210 and :281. `strokesFromPreview`'s `member`
    argument stays: its ramp marks read it (:233).
  - `map/lineAhead.ts#aheadStrokes`: :95.
  - `workers/protocolState.ts` :804: the comment only (the `member` field stays, for marks).
- **Docs:**
  - `trainworld/docs/track-rules.md` R38: built, blueprint and ghost; "nothing tells the shader a piece's track
    count". Test column: strokeWidth.test.ts.
  - `trainworld/docs/ui-map.md`: :142's last sentence ("Blueprints and ghosts instead draw double wider...") becomes
    "Blueprint and the ghost follow the same rule at blueprint's width". :160 loses its `F_MEMBER` mention.
- **Known and kept:**
  - Mid-parting (`0 < t < 1`), a line on a double (built or planned) keeps T-658's lanes, which differ slightly from
    the rails' `mix` (T-6066 kept the same for built).
  - Splits, busways and turn-backs keep their own paths. They draw other things, not a track count.

## Readers, from a search (owner after the change)
- `SINGLE_WIDTH`, `DOUBLE_WIDTH`: rendererShaders.ts:28, :294; rendererDraw.ts:19, :331; bandConstants.test.ts:4, :18,
  :33. All go (`TRACK_K`, `LINE_K`, 1 are the kinds left; :33 compares with `LINE_K`).
- `DOUBLE_FLOOR_PX`: rendererShaders.ts:31, :395. Goes.
- `F_MEMBER`: strokeSlots.ts:11; set at networkEdges.ts:616, :624, :646, networkLines.ts:1076, trackStrokes.ts:210,
  :281, lineAhead.ts:95; read only at rendererShaders.ts:285 and strokeWidth.test.ts:8, :61. All go.
- `member` (preview answers, kept for marks): edgeEdit.ts:65, ghostLocal.ts:171, :177, trackDraw.ts:656,
  trackStrokes.ts:233, :244, clock.worker.ts:1149, clockClient.ts:1353, ghostLocal.test.ts:88, :101.
- `bpMid`, `bpRail`: rendererDraw.ts:192-194, :212, :330-339, :352, :360; strokeWidth.test.ts:186-193. Owner
  `bpRailsPx`.
- `BP_NARROW`, `BP_RAIL_SHARE`: rendererParts.ts:25, :28 (defs, moving to strokeWidth.ts); rendererDraw.ts:22,
  :108 (`buses.draw`, through the re-export), :192-193; strokeWidth.test.ts:21, :186-187. Owner strokeWidth.ts.
- `u_bp`, `u_lanes.w`, `bpShape`, `bpLine`, `bpTrack`: rendererShaders.ts:143, :264, :269, :280, :287, :294, :298,
  :316, :339-340, :371-379, :388, :397; strokeWidth.test.ts:52, :55, :193.
- Lane modes: rendererDraw.ts:211 (`modes`), :253 (track), :429-431 (ghost). Owner: the new helper.
- `laneOffPx`, `bareApart`: rendererDraw.ts:207-208; rendererParts.ts:106; picking and the snap read
  `rnd.laneOffPx` (T-6066's list). Unchanged; the ghost now matches them.
- bandConstants.test.ts:94-99 evaluates `trafficLine`..`lineK` with `bpShape: false`. It still parses with no `lfd`.

## Deletes
- `F_MEMBER` and every line that sets, copies or compares it; `isCrossoverEdge` and the `isFullS` import in
  networkLines.ts.
- `member`, `lfd`, the single/double mix, `SINGLE_WIDTH`, `DOUBLE_WIDTH`, `DOUBLE_FLOOR_PX`, the per-look floor cases.
- The blueprint/ghost cases in the lines' one-stroke and lane branches (`ghost ? core`, `bpTrack ? ...` in lane mode 0
  and in the parting code).
- `rampEndSizes`' `kS`/`kD`/`pair` and its tram `grow` copy. strokeWidth.test.ts's `bpMid`/`bpRail` copy and its
  "blueprint double wider than single" assert (:130-132; T-3136, superseded by her 12-10 rule).

## What the player will see
Blueprint track and the track being drawn get the rule built track got in T-6066. Each track of a blueprint double,
four-track stretch or crossover is as wide as a blueprint single track. A blueprint double is no longer drawn at
least 2 px wide far out. Planned lines still fill a blueprint double's middle. Figures in New York at zoom 15
(single / double / quad): today 6.6 / 10.1 / 16.7 px, after 6.6 / 8.8 / 13.2. At zoom 13: today 5.0 / 7.2 / 8.8,
after 5.0 / 5.5 / 6.6. Built track already reads 2.1 / 4.3 / 8.7 at zoom 15. So up to about zoom 14 every blueprint
piece is close to one track wide. From zoom 15 a quad still reads wider than a double, by the 8 m between its outer
tracks. That gap goes only with the follow-up. No new player text. One changelog item: "Blueprint track and the
track you're drawing are the same width on single, double and four-track stretches" (area map, `--fix`, note
"extends T-6066").

## Follow-up (filed as T-6116; a second landing, not this one)
"Every piece one track wide far out" (her case b, 11-30 and 12-10). Each track is drawn at its true offset times one
spread(zoom), so far out every piece is one `rail` wide. Touches:
- track strokes carrying each member's metres from its piece's middle (`StrokeBuilder` packs no band buffer for
  track; strokeGather, LOD);
- the shader's shift;
- `laneOffPx` becoming `spread * G / 2`;
- member picking, the snap, and trains on members.

It also needs one design call. Either every look parts at `lanes.t` (blueprint and built joins stay aligned, but built
track stays merged until about z16.7 instead of z15.8), or each view parts at its own rail width (blueprint quads
overlap from z15.8 to z16.7). About 90 min, maybe two landings. Worth filing now: she has asked for it twice.

## Edit time
No change. Widths are uniforms and shader constants. Deleting `F_MEMBER` removes a term from each piece's cache-key
compare. No scans, no skipped caches, no per-edit or per-preview work.

## Derived state
None. `TRACK_K` is put into the shader at compile time, as now.

## Production files
- `trainworld/app/src/map/strokeWidth.ts#bpRailsPx#bpTrackPx#BP_NARROW#BP_RAIL_SHARE`
- `trainworld/app/src/map/rendererShaders.ts#STROKE_VS`
- `trainworld/app/src/map/rendererDraw.ts#strokeUniforms#strokeDraws#rampEndSizes#pickBand#ghostPass`
- `trainworld/app/src/map/rendererParts.ts#laneOffPx#BP_NARROW#BP_RAIL_SHARE` (the lane-modes helper beside
  `laneOffPx`; the two constants leave, `BP_RAIL_SHARE` re-exported)
- `trainworld/app/src/map/strokeSlots.ts#*`
- `trainworld/app/src/map/networkEdges.ts#buildEdges`
- `trainworld/app/src/map/networkLines.ts#buildLines`
- `trainworld/app/src/map/trackStrokes.ts#strokesFromPreview#addDrawn`
- `trainworld/app/src/map/lineAhead.ts#aheadStrokes`
- `trainworld/app/src/workers/protocolState.ts` (one comment)
- Tests: `trainworld/app/src/map/strokeWidth.test.ts#*`, `trainworld/app/src/map/bandConstants.test.ts`
- Docs: `trainworld/docs/track-rules.md` (R38), `trainworld/docs/ui-map.md`

## Done command and tests
- `npm run check --prefix trainworld/app`
- From `trainworld/app`: `npx vite-node src/map/strokeWidth.test.ts`, `npx vite-node src/map/bandConstants.test.ts`,
  `npx vite-node src/map/railHit.test.ts`, `npx vite-node src/map/crossoverPick.test.ts`,
  `npx vite-node src/map/ghostLocal.test.ts`
- `node trainworld/checks/gates.mjs --change fix`
- **strokeWidth.test.ts must show** (the shader's own slice, as now; shapes told apart only by `a_lane` and the split
  flag, because no other input exists):
  - Looks: Line view track, Level/Speed/Profit track, blueprint (casing pass and colour pass), ghost (layer 1).
    Growth 0, 0.25, 0.5, 1 and parting 0, 0.5, 1, in the lane modes the new helper gives that look. The drawn `w` of
    one rail is the same for single, each track of a double and a crossover's track.
  - Lane mode 0: a double is `pieceOuterPx(rail, G, 2)` in every look. Blueprint's rail equals `bpTrackPx`
    (`bpRailsPx` used for `u_bp`). The ghost is never under `GHOST_MIN_PX`.
  - A planned line on a double, one stroke, equals the blueprint double's colour-pass width under it.
  - The T-5878 pair-row block passes unchanged (its blueprint line now reads no `lfd`). If it fails, stop and report
    the view and zoom.
- **bandConstants.test.ts:** the kinds list without `SINGLE_WIDTH`/`DOUBLE_WIDTH`. The other asserts are unchanged.
- **One game run** (app logic row): a new NYC game by the player's path on the builder's own Vite, through
  `node trainworld/checks/play.mjs`. Lay a double and a four-track stretch side by side as blueprint (not
  constructed; four tracks as `trainworld/checks/t3166-quad.mjs` part A builds them), then hover a four-track route
  so the ghost shows. Screenshots at z13, z15 and z16.5 in Line view. Pixel counts across: blueprint single, each
  blueprint double and quad track once apart, the ghost's tracks. Report them beside master's figures above.
- Stop rule: any assert above that fails against its expectation, stop and report (her 12-10 rule). Don't retune.

## Estimate and builder
- Similar: T-6066 (same shader, a new module, tests, docs: +60/-42) took 28 min from launch to landing; T-5750 took
  36 (launches.jsonl, landings.jsonl). This adds the branch merge, `F_MEMBER` across six files, the lane-modes
  helper, `rampEndSizes` and a wider test: **about 55 min**.
- **Builder: Claude Opus.** The tests run with `npx vite-node`, which Gemini workers can't run (T-5852 plan). It is
  map-look, as T-6066 was.
- Open trees: none touch these files (t5900 changes other map/ and workers/ files only).

VERDICT: simplest for the width family (no input carries a track count; one rail branch). Her far-out "one track
wide" (case b) is a position rule and stays the named follow-up. Without it, she may still see a blueprint quad
wider than a double from zoom 15.
