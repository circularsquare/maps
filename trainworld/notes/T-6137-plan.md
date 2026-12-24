# T-6137 plan: the Direction view colours the track itself

**Call from her (12-11):** "you'e literally asked me whether it's okay to color just segments or whether it needs to be
smooth and i said we should make it smooth. we already have smooth gradients for track elevation, i dont see why a
method like we used there wouldn't work." The colour blends smoothly along a curve, built the way the Level (elevation)
mode blends its colour along a stroke, not stepped segment by segment. Landing waits for T-6143 (tracks keep their
world position at every zoom), which decides when a double shows its two tracks' colours.

**Calls from the plan check (12-11, orchestrator 6, notes/T-6137-check.md):** oneWayMarks.test.ts case 2 is not
unchanged: its two-way filter becomes the new look bits' two-way test (way 3), asserts kept. trackHover.ts reads
trackIsSet too (unchanged). The rightHand guard is not part of this task.

Written 12-11 against master 0dd266a5d (T-6069 landed as 0a5fb3ce2), from reading only. Paths under
`trainworld/app/src/` unless they start with `checks/` or `docs/`. Rules touched: track-rules R55 (set or automatic, the
pale look), R38 (where a piece's tracks are drawn apart; unchanged, read for the zoomed-out look).

## Simplest model and invariant
- **The way is stored once, in the sim**, and reaches the app on the edge rows (`ways`, `oneWay`, `setWay`, `setSlots`),
  read only through `trackWay` / `trackIsSet` (game/trackShare.ts), as T-6069 does. The heading is never stored: it is
  the direction a stroke segment (or chevron) is drawn in, flipped when the track runs b to a.
- **Each track stroke segment carries its own track's look** in free bits of its `a_flags` (bits 16-21, above
  `F_HOLE`; float-exact below 2^24): two 3-bit looks, L and R, each `way` (1 along the points a to b, 2 against, 3 both) plus
  4 when player-set (R55); 0 means no look (ghost, ahead strokes, turnbacks, busways: drawn as today).
  - single track: L = R = its own look;
  - a double drawn as one stroke (`oneStroke`, lanes 2/3 in the shader): L = slot 0 (the left track, lane mode 3,
    as `railHit` documents), R = slot 1 (lane mode 2);
  - a rail of a piece drawn track by track (3+, a station spread, a double with stored ways; `drawnEach`): R = its own
    slot's look, L = the look of all the piece's tracks together.
- **Invariant (I-6137):** in the Direction view a track stroke's colour is `directionRgb(look, d)` (one GLSL function),
  with `look` = lane mode 3 ? L : lane mode 2 ? R : `pairLook(L, R)` (drawn as one), and `d` the segment's own direction;
  chevrons take the same function from their own direction, darkened as in the other track displays. `pairLook`: the
  shared way when both agree, else two-way; set only when both are set.
- **Curve colour, not one colour per track: it is the simpler one here.** The vertex shader already has each segment's
  two ends (`a_seg`), so the colour turns segment by segment (segments are at least `MIN_SEG_M`, 8 m) with no new data.
  One colour per track would need a heading worked out per track on the CPU and stored: more, not less.
- **Why nothing simpler.** A per-edge ways texture (as `u_profit`) still needs each rail's slot in its flags for pieces
  drawn track by track, plus a texture, its post, upload and per-edit patching. Baking a final colour into the strokes
  would make the colour depend on the view. Bits in the flags the post already carries per segment are the least.
- **Zoomed out, before a double's tracks part** (about z16.5 in this view, T-6069's figure): one stroke, `pairLook`.
  An ordinary double (its two tracks run opposite ways) is two-way grey, pale unless both tracks are set; a double whose
  tracks both run east is red. A piece drawn track by track shows the same, since every rail's L is the together look.
  Once apart each track has its own colour, chevrons on top. (The other choice, a stroke split lengthwise red | blue, is
  in "Calls for Anita".)

## Changes
- **game/trackShare.ts:** new `trackLook(e, slot, rightHand)`: `trackWay` plus 4 when `trackIsSet`.
- **map/networkTypes.ts** beside the `F_` flags: `LOOK_SHIFT` (16), `lookFlags(l, r)`, and `pairLook(a, b)` with its
  GLSL twin `PAIR_LOOK_GLSL` side by side (the `levelCode.ts` pattern: TS and GLSL copies of one two-line rule in one place).
- **map/networkEdges.ts#buildEdges** (its `piece`), the one place a piece's flags are made:
  - `looks`, every slot's `trackLook` (`s.rightHand !== false`; none for `kind === 4`), joins the cache key as a string
    like `planned`; a way or mark change remakes only that piece.
  - `flagsOf(t)` ORs rail t's `lookFlags` (rails are in id order; rail t is slot s where `order[s] === t`, as
    networkMarks.ts `tracksForEdge` pairs them). `EdgeEntry.flags` becomes rail 0's full flags (what the post fills the
    piece's segments with); the per-segment `segFlags` is kept whenever any rail's flags differ from rail 0's
    (generalising today's `planned.length` test). The key compares flags without look bits. Readers that test
    `F_SPLIT` use `&` and are unchanged.
- **map/rendererShaders.ts**
  - `STROKE_VS`: `u_by_level`, `u_by_speed`, `u_by_profit` become one `int u_paint` (0 none, 1 level, 2 speed,
    3 profit, 4 direction; `frameSetup`'s `paintCode` already is this). New `uniform vec3 u_heading[5]`.
  - New exported `DIRECTION_GLSL`: `headingOf(vec2 d)` (east, north, west, south by the larger of |x| and |y|, local y
    running south, T-6069's rule) and `directionRgb(int look, vec2 d, vec3 pale)`: way 3 `u_heading[4]`, else
    `u_heading[headingOf(way == 2 ? -d : d)]`; not set: mixed 0.45 toward `pale` (what T-6069's 0.55 opacity gives over the
    casing, but opaque, since see-through strokes bead at every joint).
  - Colour branch: with `u_paint == 4`, `u_kind == 0`, not placement and a look, `v_color = directionRgb(...)` with
    `pale = u_casing_rgb`; no look falls through to today's branches (busway road, blueprint middle, `u_track`).
    Blueprint's lightening after it applies as in the other displays.
- **map/renderer.ts#init:** the stroke uniform list (`u_paint`, `u_heading`). **map/rendererDraw.ts#strokeUniforms:**
  sets `u_paint` (3 only with `profitTex`, as now) and `u_heading` from `headingColoursOf`.
- **map/oneWayMarks.ts**
  - `chevronLook(way, set)` drops `dx, dy`: the track look form (1 along the chevron, 3 two-way, plus 4 set); its five
    callers drop the two arguments. `chevronGroup` tests two-way as `(look & 3) === 3`.
  - `VS` mode 4: `directionRgb(look, a_mark.zw, u_casing_rgb)`, then darkened by `u_darken` as modes 1-3, so a chevron reads
    on its own coloured track; T-6069's 0.55 opacity goes (paleness is in the colour now). `TrackChevronStyle` gains
    `casingRgb`; `OneWayChevrons#init#draw` set `u_casing_rgb`. **rendererDraw.ts#trackChevronStyle** passes it.
- **checks/t3094-oneway.mjs:** its one-way count reads `(look & 3) !== 3` (stride and offset unchanged).
- **map/strokeWidth.test.ts:** its uniform stub takes `u_paint` (overlay 1) for the three.
- **docs/ui-map.md** "Track display", the Direction bullet rewritten: the track line itself takes the heading colour,
  turning along curves; doubles one line until their tracks are drawn apart, grey unless both run the same way; darker
  chevrons on every track; automatic tracks paler. No rule row changes (R38, R55 as they are).

## Readers, from a search (owner in bold)
- **`u_by_level` / `u_by_speed` / `u_by_profit`** (rendererShaders.ts:128-130): rendererShaders.ts:462, :463, :468;
  rendererDraw.ts:148-150; renderer.ts:431; strokeWidth.test.ts:47, :59.
- **`chevronLook`** (oneWayMarks.ts:48): oneWayMarks.ts:85 (line chevrons, not lone: look unread), :150, :156, :336,
  :383; oneWayMarks.test.ts:3, :42. The look read back: oneWayMarks.ts:57 (`chevronGroup`), :426-428, :479, :482 (VS);
  checks/t3094-oneway.mjs:101.
- **A track stroke's flags** (**`buildEdges#piece`**, networkEdges.ts:575-622; type :63): networkEdges.ts:580 (key),
  :672-673, :717 (`& F_SPLIT`); strokePost.ts:65, :68 (post: per-segment array or the piece's one value);
  strokeLod.ts:126, :163 (merges only equal flags; a rail's look is the same along it); rendererStrokes.ts:409 (`!== F_HOLE`,
  holes only); rendererShaders.ts:217-219 (`a_flags`); lineAhead.ts:248 (strips `F_PLACEMENT`). Line strokes make their own
  flags (networkLines.ts:1061-1065) and never read a piece's.
- **A track's way and mark in the app** (**sim**, via `stateRowsParts.ts#edgeRow`; read through trackShare.ts:23, :31):
  networkMarks.ts:167, :171-172; new reader `trackLook`.
- **`TrackChevronStyle`** (oneWayMarks.ts:544): rendererDraw.ts:389, :439, :455-471. **`u_darken`**: oneWayMarks.ts:411,
  :507, :663, :668. **`headingColoursOf`**: rendererDraw.ts:443, :460 (now also `strokeUniforms`).
- Pieces built outside `buildEdges` carry no look and draw as plain track in this view: `strokesFromRows` (trackStrokes.ts:312,
  from aheadShow.ts:44, movePlan.ts:263), `strokesFromDrawnPiece` (stationFree.ts:119), the turnback set.

## Deletes
- The three `u_by_*` uniforms (one `u_paint`).
- `chevronLook`'s heading and its `dx, dy` parameters (the heading is `headingOf` in GLSL, once).
- Chevron mode 4's own 0.55 opacity and its exception from `u_darken`.
- The plain grey track in the Direction view (T-6069's "the track is drawn plain grey").

## What the player will see
In the Direction track display the track line itself is coloured by the way its trains run: red heading east, blue
west, purple north, yellow south, grey on two-way track. A curve changes colour along the way as its heading turns.
Tracks the game set are paler than tracks the player set. Each track still gets its chevrons, now a darker shade of
the track's own colour, as in the Elevation, Speed and Profit displays. Zoomed out, a double or wider track is one
line: grey when its tracks run opposite ways, coloured when they all run the same way. Once its tracks are drawn apart
(about zoom 16.5) each track shows its own colour. Track still being drawn ahead of the game, and the ghost, look as
they do now until the map catches up. Other displays look as before.

## Edit time
- No whole-world scan inside a loop over stops, pairs or lines; no cache skipped. A way or mark change already marks its
  row new (`edgeSame`); its piece is now made again too (the `looks` key), one piece's points and strokes, where today the
  kept piece is reused. The lines on it are already redone for the changed row.
- Full builds (load, anchor move) add one `trackLook` per track: linear, once.
- No new buffer, texture or upload: the looks ride in the flags the post already sends per changed piece. No benchmark.

## Derived state
The look bits in a piece's stroke flags are a copy of the sim's ways and marks. Owner `buildEdges#piece`; kept in sync by
its cache key (`looks`), refreshed from the edge rows (owner `edgeRow` / `edgeSame`). Nothing else new.

## Production files (paths from `trainworld/`)
app/src/game/trackShare.ts#trackLook · app/src/map/networkTypes.ts#LOOK_SHIFT#lookFlags#pairLook#PAIR_LOOK_GLSL ·
app/src/map/networkEdges.ts#EdgeEntry#buildEdges · app/src/map/rendererShaders.ts#DIRECTION_GLSL#STROKE_VS ·
app/src/map/renderer.ts#init · app/src/map/rendererDraw.ts#strokeUniforms#trackChevronStyle ·
app/src/map/oneWayMarks.ts#chevronLook#chevronGroup#trainChevrons#sampleOneWayTracks#oneWayTrackChevrons#edgeMarkAt#VS#TrackChevronStyle#OneWayChevrons ·
app/src/map/oneWayMarks.test.ts#* · app/src/map/strokeWidth.test.ts#* · checks/t3094-oneway.mjs · docs/ui-map.md
- Open trees (12-11): t5919b, t6070r, t6119 touch only market-rows.json and registry.json; t5900 (stale) touches
  game/ui.ts and other map files, none of these. T-6135 (not launched) touches trackHover, main.ts, TrackPicture: no overlap.

## Done command, tests, fixture, budget ("App logic")
- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app -- src/map/oneWayMarks.test.ts`: case 1 now shows each sampled chevron's
  direction points the way trains run (east: x > 0; "west via way 2": x < 0; north: y < 0, local y running south; "south
  via way 2": y > 0) and its look is 1 or 3, plus 4 when set; cases 2-3 unchanged.
- `npm run test:ts --prefix trainworld/app -- src/map/strokeWidth.test.ts`: passes as on master (widths unchanged).
- 1 game run (`checks/play.mjs`) on `T-007-real-nyc.save`, Direction view: one screenshot at z14 (singles coloured,
  ordinary doubles grey) and one at z17 over an east-west double and a curve (two colours apart; the curve turning). A
  north-running track is purple, not yellow (the GPU's y sign). Then Reverse direction on a one-way single track in the track
  picture (T-6069 found the NYC doubles refused it) and that track's colour flips in the same run.
  Stop rule: the colour does not change after Reverse in that run, or a stroke shader compile error in the console.
- `node trainworld/checks/boot-smoke.mjs --city nyc`; `node trainworld/checks/gates.mjs --change feature`
- No new unit test: `pairLook` is two lines and the game run's zoomed-out shot shows it.

## Estimate and builder
T-6069 (+212/-121, shader and chevron work) landed 47 min after launch; T-6116 (+274/-144, stroke shader) 36 min.
This is about +150/-50 with one game run: **about 55 min**. Builder: Gemini Neon (`npm run test:ts` is the allowed form).

## Player strings
None new or changed (the Direction button and its hover stay). Changelog: one item, "The Direction track display colors
the track itself by the way its trains run, with darker chevrons on top" (area track), `--note "supersedes c523, unreleased T-6069"`.

## Calls for Anita (none blocks the landing)
- Zoomed out, before a double's tracks are drawn apart (about zoom 16.5), it is one line: grey unless both tracks run the
  same way. The alternative is the line split lengthwise, red beside blue (about 10 more lines in the shader), which blurs
  toward purple, the north colour, where it is under 3 px wide. Grey is planned.
- Automatic two-way track is pale grey (#b6b6b6 mixed toward white), which may read faint on the light map: worth a look.

VERDICT: simplest
