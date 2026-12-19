# T-7174 plan: zoomed out, lines stay on their own tracks (8800 and dev builds)

Neon's check (notes/T-7174-check.md, FAIL) is folded in: lines sharing a pair of tracks keep sharing bands (its point 4), and every
test and fixture that changes is listed with what it will expect (its point 5).
Neon's second check (notes/T-7174-check2.md, FAIL) is folded in: the slide is added on top of today's stored zoom-15 place
instead of replacing it, so `Val.v` stays constant per piece and no intercept reaches the 64 m clamp; bends carry their own
count of lines, so the slide never changes a line's width; the Guro numbers are corrected. That makes it two landings.
Neon's third check (notes/T-7174-check3.md, PASS WITH FIXES) is folded into landing 1: every stride-2 reader of the line bend
table, one `BEND_FLOATS` constant with 4 floats a bend (one texel each, no repacking), the two `ribbonSlots.ts` bend sites, and
strokePost.test.ts. Its claim that the stroke bend texture is already four floats does not hold (it is `rg32f` today,
rendererStrokes.ts:126); it becomes `rgba32f`. Landing 1 is written to be built on its own.
Revised 12-19 against master df9bdeebb. Read from code, her screenshots (scratch/warsaw1219/draw/her-9..14) and T-7156's Warsaw
sweep. No game, build or test was run. App paths are under `trainworld/app/src/map/`.

## For her first: what she will see that differs from today (8800 and dev builds; published builds don't pack and don't change)
- **Today:** wherever a line's two ways run on separate tracks up to 70 m apart, it is drawn as one band down the middle of
  them at every zoom out to about 16-17, then snaps back onto each track over 25-30 m where the tracks part.
- **After:** a line stays on its own tracks while those tracks are further apart on screen than the bands of the lines on and
  between them would need. Zoomed out past that, it becomes one band in the middle of its tracks, as today, so lines sharing a
  pair of tracks are still N bands far out, not 2N. Between the two it slides straight from one to the other as you zoom.
  It is never more than a quarter of its ribbon's width off its own track. Line widths stay as they are today.
- **Her spots, by zoom (Warsaw):** east throat (yellow and green on two tracks about 30 m apart): on their own tracks at about
  zoom 14 and in, two bands in the middle at about 13, sliding between. Solipse (red, 40-60 m apart): on its tracks from 13 in.
  Warszawa Wschodnia: yellow on its own tracks into the station from about 14 in. No jogs, humps or connectors at any zoom.
- **Seoul's Onsu** (her T-6495 look A choice, 12-14): three bands from about zoom 15 in, two from about 14 out, sliding
  between. A's handover was at fixed zooms 15 to 15.5; here it follows how far apart the tracks are.
- **Seen while zooming:** in the slide, the copies of two lines sharing a pair of tracks pass over each other once (the east
  throat between about 13 and 14), as T-6495's plan said of look A ("one of them may slide across another line").
- **Traffic view:** unchanged (one band per line, as T-6495 settled).
- Goals: L3 ("Lines get as close to covering their own track as they can, spreading out only where they would overlap") gets
  truer; L1 ("A line's width depends only on how many lines run beside it") holds, by landing 1; no refusal or undo.
- Ask Anita: zoomed in, a line on two separate tracks stays on both; zoomed out it folds into one band in their middle, the
  fold starting where its tracks are about as far apart on screen as its bands are wide. OK?

## Her three spots: the cause (from code; landing 2's step 1 confirms it)
- `ribbonSlots.ts#members` puts each line in a ribbon once, at the mean of every rail it uses (R39; ui-map "Each occupied rail
  counts once in its line's mean, even when the two directions use separate pieces"). With packing on a walk links tracks out
  to 70 m (`steadyBeside` reach, `HOLD_M`, the 70 m window in `fitGroups`), so the pull is 10-35 m at every zoom bands are on.
- Where the walk lets go the line list is the same, so `easeChain` keeps one run and the middle jumps between two samples 25 m
  apart with no ease; where the list changes, `straight` cuts the ease to 30 m at the first turn (`BAND_RAMP_M`).
- her-9/10: yellow and green ride their two tracks' middle, then drop to the lower one in one sample. her-11/12: yellow rides its
  parting tracks' middle, then drops onto its platform track. her-13/14: red alone sits mid-gap, then jumps to each track.

## Simplest model and invariant
**Invariant: with packing on, each stroke's place is one stored function of the band pitch: below a line's handover pitch h, its
own rail plus the pushes other lines need; from 2h up, today's place (one band per line from the middle of its rails); straight
between. h is the line's rails' largest gap divided by the number of lines on and between them. The line's count of lines
beside it, which sets its width, follows the same two layouts and never the slide.**
- Two layouts from one merge loop (refactor `placeAt`'s loop into one function over a member list, run twice): units (a line on
  one rail; a paired E19 stroke is one unit) in ground order, and lines as today.
- **How it is stored (check 2):** each knot's zoom-15 tangent (slot, metres) and its merge bends stay exactly today's lines
  layout. The units layout and the slide are added as the difference from it: a few more bends, all active only below 2h. So
  `Piece.v` and `Val.v` never change along a piece (check 2's frozen-`v` point cannot happen), the stored metres are today's and
  stay inside `BAND_M_RANGE` (its clamp point cannot happen), and the Traffic view and every zoom-15 fixture read today's values.
- **Bends carry their count change (check 2's width point):** today the shader and `addHinge` take every bend's count of lines
  from `2 * abs(delta)`, which only fits a merge; a slide bend would add lines that aren't there and switch the two-line widening
  (`pairExtra`) off on one line of a pair. Each bend gets a third number, its change in that count: a merge writes today's
  `2 * abs(delta)`, a slide bend 0, and the handover writes the units layout's count below h and the lines layout's above. One
  format, read by `addHinge`, `bandBounds` and the shader text built from the same file.
- Why N bands: from 2h up the lines layout is today's, which shares bands. Why no jumps from walks: below h a unit moves only when
  another line touches it (screen-sized); from 2h up the pull is at most half the gap, under a quarter of the ribbon's width.
- Units of one line never touch below their handover (it starts where its rails' bands would meet), so no same-line rule.
- **Units order:** the shape's network order, except units on the ground between two units of one line go between them, in
  ground order (Onsu's middle line); only between a line's own units, so a shallow flyover (her-10, red over yellow) keeps
  today's order.
- **Why nothing simpler works:** units alone at every zoom double shared pairs far out (check 1); a longer or slope-capped ease
  keeps the 20-35 m pull; any distance threshold on the mean jumps by half that distance; folding the slide into the tangent hits
  check 2's three faults. This is T-6495 landing 2's design (her look A) with the handover set by the tracks' gap.
- **Rules:** R39 rewritten (27 words): "With packing on, a stroke starts on its own rail and slides to its rails' middle past its
  line's handover pitch; other lines push, one pitch apart." Rows added 0, removed 0. E19 and R38 untouched.

## Landing 1: bends carry their own count of lines (no visible change; about 60 min)
Why: today the count of lines beside a line at another zoom (`n`, which sets the two-line widening `pairExtra`) is worked out from
each bend as `2 * abs(delta)`, which is only right for a merge of two groups of lines. Landing 2 adds bends that move a line
without merging anything. Storing each bend's own count change makes that possible; this landing changes the format only.
**Invariant:** a bend is (place, shift change, count change, unused) in the line bend table, `BEND_FLOATS` = 4 numbers, one GPU
texel; every reader steps by `BEND_FLOATS`, and every bend written today carries count `2 * abs(delta)`, so all output is unchanged.
- **`bandConstants.ts`:** export `BEND_FLOATS = 4`. `Bend` gains `count`. `profileWithBends` writes it into the profile tail
  (profile bends go from 2 numbers to 3: place, shift, count; `knotBends` and `knotBand` read 3). `bendWriter` pushes 4 numbers a
  bend into the table. `visitBends` reads 4 and passes the count; `addHinge` adds `count * (share - (at < 0 ? 1 : 0))` instead of
  `2 * abs(delta) * (...)`. `bandBounds` reads the shift only, at the new stride. `sameEnd` compares `n * BEND_FLOATS` numbers from
  `p * BEND_FLOATS`. Shader text: `BAND_GLSL` fetches `.rgb` from an `rgba32f` texture, one bend a texel; `trainBandGLSL`'s
  `curveBend(i)` reads texel `u_curve_tail + i` (`.xyz`), no longer two bends a texel; `bandEnd` takes the count from the third number.
- **`ribbonSlots.ts`:** `placeAt` sets `count: 2 * abs(delta)` on every merge bend; `turned` keeps `count` (it flips only `delta`);
  `differs` compares `count` too; `profileWithBends`' callers unchanged.
- **The line bend table's other readers (stride 2 today):** `strokePost.ts` (`bendCount`, the `room` sizing, `end`, the patch tail
  check `range.start * 2 !== old.length` and `tail.length` parity) all step by `BEND_FLOATS`; `lineAhead.ts` (`offsets` in bends:
  `size / BEND_FLOATS`, `start * BEND_FLOATS`); `rendererStrokes.ts#strokeBends` (`rgba32f`, row bytes `BEND_ROW * 16`);
  `rendererTrains.ts#curveTable` (one bend a texel: count `bends.length / BEND_FLOATS`, cap `byteLength / 16` unchanged, append
  start `range.start`, no longer times 2).
- **Not this table:** `rendererTrains.ts` `case "bends"` (:191), `networkEval.ts#bendAt` (:258) and `trainCull.ts`:51 read the
  track curve offsets `n.bends` (stride 3), not line band bends. Untouched.
- **Memory:** the line bend table goes from 8 to 16 bytes a bend (GPU and the posted buffer). Small next to the stroke buffers;
  no benchmark asked.
- **Tests:** `bandConstants.test.ts` (its `texelFetch` mock at :59 and the table-length assert at :82 move to the new stride;
  every value it checks is unchanged) and `strokePost.test.ts` (bends built as `{ at, delta, count }`, the arena lengths at :45 and
  the append start at :51 in the new stride; same behaviour). These are setup and layout changes, not changed results.
  `strokeWidth.test.ts`, `ribbonSlots.test.ts`, `drawnJoins.test.ts`, `lineAhead.test.ts` pass unchanged.
- **Done:** `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/bandConstants.test.ts`, and
  the same for `src/map/strokePost.test.ts`, `src/map/strokeWidth.test.ts`, `src/map/ribbonSlots.test.ts`, `src/map/drawnJoins.test.ts`,
  `src/map/lineAhead.test.ts`; `node trainworld/checks/gates.mjs --change refactor`; on your own Vite, NYC (`T-007-real-nyc.save`)
  and Warsaw (`artifacts/trainworld/scratch/warsaw1219/warsaw-day-357.save`, her9 spot `[21.0645, 52.2535]`) at zoom 14 with trains
  running, each beside master's at the same view after `wait.final()`.
- **Stop rules:** any pixel difference from master in those two shots (report the place); a test listed as unchanged fails.
- **Production files:** `app/src/map/bandConstants.ts#BEND_FLOATS#Bend#profileWithBends#knotBends#knotBand#visitBends#addHinge#bandBounds#bendWriter#sameEnd#bandGLSL#BAND_GLSL#trainBandGLSL`,
  `app/src/map/ribbonSlots.ts#placeAt#turned#differs`, `app/src/map/strokePost.ts#bendCount#lay#*` (the patch path at :175-238),
  `app/src/map/lineAhead.ts` (the bend offsets at :230-240), `app/src/map/rendererStrokes.ts#strokeBends`,
  `app/src/map/rendererTrains.ts#curveTable`, `app/src/map/bandConstants.test.ts`, `app/src/map/strokePost.test.ts`.
- **Builder:** Astra (app only); Neon if Astra is out of usage until 18:22. Change kind: refactor. Budget: typecheck, the suites
  above, the two screenshot pairs.

## Landing 2: the handover (about 100 min)
1. **Step 1, before coding:** on the Warsaw save at her13 (`[20.9145, 52.2065]`, zoom 14), print red's two strokes' knots (m and
   bends). Expected: m about plus and minus half the gap in the held stretch, 0 outside, changing inside one 25 m step. If not,
   stop and report.
2. **`context#members`:** also return the units (per shape entry from `read.ids` / `read.edges`, one per distinct rail set of the
   line's strokes there, via `covers`), in the order above, each with its line, track and rail key. The lines list stays.
3. **`context#placeAt`:** the merge loop as one function, run over lines (today) and units. Per line, h (no handover for a line on
   one rail). Each value keeps today's tangent and merge bends, plus the difference bends (units layout below h, straight to the
   lines layout at 2h, nothing above), with counts as above. `contacts` and the ribbon record (`ribOf`) stay the lines layout's.
4. **`context#valAt`:** pick the stroke's own unit (line, track, rail key) for the units side.
5. **`sweepKnots` thinning:** `thinPitches` gains the pitches of zoom 13 and 16, so a knot is kept wherever the slide differs in
   her range.
6. **Docs:** track-rules R39 as above (check column adds the new tests). ui-map.md "Tracks side by side": the mean sentence, "(a
   line on two of its tracks: their mean)" and "one slot per line ..." gain the handover; the `members` comment follows.

## Readers, from a search
- `members`: ribbonSlots.ts:363 only. `placeAt`: :427 only. `valAt`: :492. `Place.mem` / `values`: :428. `RibbonRead.ids` / `edges`:
  :363; tests ribbonSlots.test.ts:175, :288, :706, :731.
- `Val.K`, `Val.v`, `Piece.v` (lines layout, unchanged): ribbonSlots.ts:471, :560, :571, :679, :681, :716, :723, :925, :987.
- Ribbon records (owner `ribOf`, lines layout, unchanged): ribbonSlots.ts:184, :213-250, :458; trafficBands.ts:66, :117-131.
- Line band bends (owners: `profileWithBends` for the profile tail, `bendWriter` for the table; landing 1 changes their format):
  bandConstants.ts `visitBends` :169-176, `addHinge` :192-200, `bandBounds` :203-222, `bendWriter` :227-260, shader `bandEnd`
  :306-325, `BAND_GLSL` :332-333, `trainBandGLSL` `curveBend` :341-344, `sameEnd` :354-366, `knotBends` :429-433, `knotBand` :437;
  ribbonSlots.ts `turned` :817, `differs` :926; strokePost.ts:79-93, :175-181, :231-239; lineAhead.ts:232-239;
  rendererStrokes.ts:118-129; rendererTrains.ts:171-181 (`curveTable`); trackStrokes.ts:97, :193, :212-233 (holds and posts the
  table as one Float32Array; no stride in it). Tests: bandConstants.test.ts:59, :75, :82; strokePost.test.ts:14-17, :36-72.
- Not line band bends: rendererTrains.ts:191 and networkEval.ts:258 (`n.bends`, track curve offsets, stride 3), trainCull.ts:51.
- The count bends make (`n`) is read by `pairExtra` in rendererShaders.ts:320 and drawnJoins.ts:75.
- Network order stays owned by lineBands.ts `networkOrder` (:1211), untouched.

## Deletes
- `2 * abs(delta)` as the count in `addHinge` and the shader (landing 1). The ui-map sentences in landing 2's step 6, as worded.

## Tests and fixtures that change, with what they will expect (ask with question.py; listed for approval at launch)
- ribbonSlots.test.ts "Guro rail mean" (:985, pitch 3 m): was each stroke at its line's two-rail mean; now m 0 and v 0 for every
  stroke (lines 0 and 1: rails 14 m apart, 2 lines on and between, h 7 m; line 2: 14 m apart, 1 line, h 14 m).
- "platform move with unchanged centre line" (:989, pitch 3 m): was m -9; now m 0 (line 2's h is 18 m after the move); the half
  that says line 2 is worked out again stays.
- **Unchanged, and why:** every assert that reads the stored zoom-15 tangent without a pitch, since the tangent stays today's:
  "both directions share the -37 m middle across pieces" (:1007; a new assert beside it says that at the zoom-15 pitch both
  strokes draw on their own rails, h 14 m being over 12.4 m), ribbonSlots.z15.json, Toompuiestee's one-slot assert (:470),
  checkAll's "a line twice" (:201), the walk-pool emulation (:733-757). The joint check at 8.8, 21.4 and 36 m (`endOf`) stays as
  it is and must still pass. bandConstants.test.ts and strokeWidth.test.ts unchanged. If any of these fails, stop and report.
- **New tests** (pack on, copied from the Guro blocks at :970 and :993 and the Toompuiestee block at :457):
  - Solipse shape (one line, two pieces 40 m apart): at the pitches of zoom 14, 15 and 16, each stroke is on its own rail.
  - East throat shape (Toompuiestee's, tracks 30 m apart): below 15 m pitch each stroke is within half a pitch of its own rail;
    at 30 m and up, both lines are two bands at the tracks' middle (N, not 2N); continuous at 15 and 30 m; both lines' counts
    equal at every pitch from zoom 13 to 16 (so both draw the same width).
  - Onsu shape (one piece; L1 on +12 and -12, L2 paired on +2 and -2): below 12 m L2's band lies between L1's two; at 24 m and
    up, two bands.
  - Check 2's worst case (5 lines across 60 m): the stored metres equal today's and are inside 64 m.

## What the player will see
Nothing in published builds, and nothing anywhere from landing 1. On 8800 and dev builds after landing 2, the look at the top.
No new player text; no changelog item, since no published build packs lines.

## Not asked for (ideas, out of the build until she says yes)
- With pulls bounded, the 50 m hold and 70 m reach only cost work per edit: shrink them toward 30 m later?
- The pack's 70 m window can split two tracks 5 m apart at its edge, so they overlap far out: split only where neighbouring
  tracks are over 70 m apart?
- Is packing then ready for published builds (her 12-11 switch, `PACK_LINES`)?

## Edit time and derived state
- **Edit time ok.** Per place, a second merge pass over the units (at most the shape's entries, about twice the lines where lines
  use two tracks), cached per walk group like the first. No new scan, cache or whole-save pass; `redo` unchanged. Landing 1 adds
  one float per bend to an upload that is already sent.
- **Derived state: none.** Both layouts and the difference are worked out per call from strokes and rails.
- **Bend count:** a knot gains the units layout's bends and up to three handover bends. `bendWriter` throws past 127 (`RADIX`): if
  the Warsaw or NYC load throws, stop and report the place.

## Production files
- Landing 1: as listed in its own section.
- Landing 2: `app/src/map/ribbonSlots.ts#members#placeAt#valAt#sweepKnots`, `app/src/map/ribbonSlots.test.ts`, `docs/track-rules.md`
  (R39), `docs/ui-map.md` ("Tracks side by side").
- Read only: lineBands.ts, trafficBands.ts, rendererShaders.ts, drawnJoins.ts. Overlap: tree t7152 edits docs/track-rules.md (other rows).

## Done command and game run (landing 2; landing 1's is in its own section)
- `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts`, the same for
  `src/map/bandConstants.test.ts`, `src/map/strokePost.test.ts`, `src/map/strokeWidth.test.ts`, `src/map/drawnJoins.test.ts`;
  `node trainworld/checks/gates.mjs --change fix`.
- Landing 2's game run, own Vite, `wait.final()` before each shot (T-7156's shots caught the loading box): Warsaw
  (`artifacts/trainworld/scratch/warsaw1219/warsaw-day-357.save`) at her three spots from scratch/t7156/sweep.mjs every 0.5 from
  zoom 13 to 16, and the her9 east throat every 0.2 from 14 to 18 (her 12-17). Seoul Onsu at 13, 14, 15 and 16 from
  `trainsworld-seoul-day-26.save`. Shots to `artifacts/trainworld/scratch/t7174/`.
- **Stop rules:** step 1 doesn't show the pull; an assert listed as unchanged fails; a load throws on bends; a spot still shows a
  connector steeper than its tracks, or two lines of one ribbon at different widths, at any of the 0.5 zooms (report, don't tune).

## Estimate and builder
- Similar: T-6238 105 min (+419/-207), T-6495 landing 1 89 min (+249/-133), T-7156 102 min.
- **Landing 1 about 60 min** (+80/-45, format only, eight files). **Landing 2 about 100 min** (+230/-60). If landing 2 must be shorter: the
  between-units order as its own landing (about 40 min), with a line whose units straddle another line kept on the lines layout
  until then (today's look there). The orchestrator files the second id.
- **Builder: Astra** for both (app only, shader text included); Neon if Astra is out of usage until 18:22.
- Closes T-6495 too if she accepts the look (its landing 2 is this, with the gap-based handover).

VERDICT: simplest
