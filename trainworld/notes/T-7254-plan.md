# T-7254 plan: every line keeps one width along a bundle, through splits and swaps

**Call made mid-build, 12-20 15:01 (orchestrator, answering t7254's question 1):** Run the five named TS tests, typecheck and gates. For the picture: the house rule for any change to how lines are drawn is a zoom sweep, one frame every 0.2 zoom from 14 to 18, so a width jump can't hide between frames. Do that sweep in your tree on one Warsaw swap from swaps.txt (wait.final() first), on one sheet, and judge it yourself for width jumps and shearing. Skip the master comparison. That replaces the one-screenshot budget for this task. Question: "The launch budget specifies one screenshot and typecheck, while the approved plan names five TS tests and a master comparison zoom sweep. I recommend running the five named tests, typecheck and gates, and using the one allowed screenshot on a Warsaw swap from swaps.txt with wait.final(), skipping the sweep and master. OK or use a different scope?"

**Call made mid-build, 12-20 15:05 (orchestrator, to t7254):** The extrapFn ReferenceError is test setup, not a result: strokeWidth.test.ts still calls a helper that no longer exists. Replace each obsolete helper call with the current equivalent and keep every assert and expected value. If an assert itself checks the old sheared corner (the very thing the plan removes), delete that assert and say so. Then run the five named tests, typecheck, the Warsaw zoom sweep (every 0.2 from 14 to 18, one sheet, judge it yourself) and the gates, and report. If any other expected result would have to change, stop and ask.

**Call made mid-build, 12-20 15:08 (orchestrator, answering t7254's question 1):** Use T-7295 (filed now for that Warsaw I5 drawn gap: Line 1 piece 449, there on master since T-7258, not yours). Pass --banner-task T-7295, finish the sweep, and mention the banner in one line of your report. Question: "The prescribed Warsaw save loaded, but play.mjs do wait.final() returned red invariant banner (1) I5 drawn gap, since opening. The shader changes no endpoint positions. Which open P1-P3 task covers the banner for play.mjs reload --banner-task so I can finish the requested sweep? I propose using that task and reporting the banner."

**Read first (9c): landing B changes the look of every bundle.** No constant width is possible without either bundles
getting wider or lone lines getting thinner. Her own words pick wider bundles ("if theres one line it gets the width of
one line", 12-19; "partly overlapping ... 1.0-2.0x as thick as one line. thats fine and more consistent", 12-19), and so
does the track-rules precedence ("4. Looks: uniform width, tight packing": uniform width ranks first). It also undoes
her 10-29 call `BAND_SHARE` = 0.8 (a band is 0.8 of a line). So landing B waits for her yes (question under "Not asked
for"). Landing A (the shear) changes no width rule and launches now. No goal is made less true (GOALS "Lines and
trains on the map" 1 and 3 stay true; 1 becomes stronger).

Written against master 4c65180e9. App paths are under `trainworld/app/src/map/`. Nothing was run. Her save is binary past
its header, so I did not confirm the red/green spot in it; her pictures show a stop marker at the split. The builder
finds the three-track stretch where both lines run (or the orchestrator asks her for coordinates). It is not T-7174's
spot 1 (green and yellow, [21.0708, 52.2566]).

## The two causes
1. **Width follows ribbon membership.** In the Line view a line's width is `bandWidth(lineK, bandOn * widthLoss)`
   plus `pairExtra(n)` minus the casing gap (`strokeEnd` in rendererShaders.ts). Alone it is `LINE_K` (1.24) line
   widths, 10.6 px at z15. In a ribbon it is 0.8 line widths minus the 1 px gap, 5.9 px. `widthLoss` and `n` are read per
   knot, and a contact ramp eases between them (`rampStart`, `widthRamp`). So where a ribbon gains or loses a member
   (tracks part, a line folds), the line changes width. Her top green: a member left of the split, alone right of it.
2. **Shift is added after the width, along the track's normal.** `STROKE_VS` main builds each quad as
   `nrm * side * we/2 + dir * ext + mix(axis0 * shift0, axis1 * shift1, u)`. `nrm` is the normal of the unshifted
   track segment. Where the shift differs between a segment's ends, the quad is a parallelogram: its width across its own
   path is `we * cos(atan(dShift/len))`. The shift is in line widths, the ease in metres, so the slope grows as you zoom
   out. At a 30 m ease (`BAND_RAMP_M`, used where the track turns) and z14, a one-pitch swap thins a line to about half.
   The same shear hits track easing from double to single (`lane_off` shift) and singles easing onto a double.

## Simplest model and invariant
**Invariant: a line's stroke has one width per view, zoom and kind, measured across its own drawn path; nothing
beside it changes that width. Neighbours that converge may overlap; they never thin.** (Traffic keeps its riders'
width per stretch, which changes only at stations; station boxes keep their cap, T-236.)
- A: build each quad around its own drawn segment (shifted ends), so its normal is the drawn path's. One helper in
  `STROKE_VS`, read by every pass (casing, colour, red band, pale band, tracks).
- B: width reads no membership. Pitch = one line width plus the gap, so bands tile at full width.
- **Why nothing simpler:** a per-line or per-stretch width (thin wherever a line is ever bundled) is derived state that
  an edit elsewhere changes, and it still jumps at its ends. Offsetting each band from the ribbon's drawn middle (exact
  for a ribbon moving sideways as a whole) needs per-joint mitres from neighbouring segments, which the vertex shader
  doesn't have. Rotation per band costs nothing and only lets neighbours overlap where the whole ribbon moves steeply
  (slope over about 0.45). Her 12-19 words accept that overlap.
- **Track rules:** rows added 0, removed 0. The invariant is the only sane reading of precedence item 4, "uniform
  width". R39's code column drops `bandWidth` (deleted); its rule text, her approved wording, is unchanged.

## Landing A: rotate, not shear (about 45 min, Astra)
- `rendererShaders.ts#STROKE_VS` main: work out both shifted ends first (`s0 + axis0 * e0.shift`, `s1 + axis1 *
  e1.shift`), then `dir`, `nrm`, `len` from them. The half width, the cap overhang `ext`, `u`/`denom`, `v_cap` and
  `v_along` all use the drawn segment. Put the corner math in one GLSL function (`strokeCorner`) so
  strokeWidth.test.ts can slice and run it as it does `strokeEnd`. Joints are already round (`v_cap`, T-673), so rotated
  neighbours meet without gaps.
- Test (`strokeWidth.test.ts`, property test of the invariant, written after the fix): for end shifts with slopes 0,
  0.5, 2 and 5 against the segment length, each corner lies half the width from the drawn centre line, square to it.
  On master it fails for any slope above 0.
- Docs: ui-map.md "Lines sharing track side by side": "A band is shifted along its own segment's normal" becomes
  "Each band is drawn square to its own drawn path, so a line keeps its width where it moves across".

## Landing B: one width in and out of bundles (about 90 min, Astra; after her yes)
- `bandConstants.ts`:
  - `BAND_SHARE` becomes the pitch: `LINE_K` + 0.12. The gap is 0.12 line widths, today's gap (0.8 x 15%) at default
    width; it is no longer capped at 1 px.
  - `rampStart` goes: a line is a member from the pitch where the bands meet (a step at `contact`). `addHinge`,
    `bendWriter` and `bandEnd`'s GLSL read the step. `widthLoss` is now 0 or 1 ("in a ribbon"), since no width reads it.
    Rename it `shared` where it is touched (`bandAt`, `knotBand`, networkLines.ts, pick.ts).
  - `lineShiftPx` loses `pairEdgePx`. Its callers: rendererShaders.ts, drawnJoins.ts, pick.ts, oneWayMarks.ts.
- `rendererShaders.ts#strokeEnd`: the width is `lineWidthEased(u_width.x * wmul * lineK, ...)` in and out of a ribbon.
  Built lines keep their double-track spread (`pairW` = the full `loneSpread`). Blueprint lines keep their own width
  (`bandW` = `muteW`). This makes T-6725's goal true: close T-6725 with this landing. `bandCap`'s divisor is the new
  pitch.
- `oneWayMarks.ts` (chevron width), `pick.ts#topSeg` (`bw` drops `loss`), `drawnJoins.ts#drawnEnd`/`bandViews` (drop
  `pairEdge` and `gapPx`), `rendererDraw.ts` (drop `u_band_gap`), `rendererParts.ts` (drop `BAND_GAP`).
- `ribbonSlots.ts`: `q` (:400) stores membership 1, not `1 - BAND_SHARE`. Everything else reads `BAND_SHARE` and follows.
- Tests: `bandConstants.test.ts`, the alone/band block (:153-172): every kind is the same width alone and in a ribbon of
  1-6; a ribbon of n is n pitches wide; neighbours leave exactly the gap. :270-304 against the new pitch.
  `strokeWidth.test.ts`: the `pairExtra` checks (:150-162) go; shader and CPU still agree.
  `ribbonSlots.test.ts`: expectations made from `BAND_SHARE` follow it. **Any literal expectation that moves because
  the pitch grew** (fit groups, `ribbonSlots.z15.json`): list it, old and new, for question.py at launch; anything else
  that moves, stop and ask.
- Docs: ui-map.md :147-151 (delete "The added spacing fades to zero inside a ribbon"), :275-285 (slot 80%, pair 55%,
  gap 15%/1 px become: each line keeps its width, bands one line plus a gap apart), :330-331 (delete "A lone line narrows
  gradually..."), :353-355 ("a line alone on its track narrows to a band..." goes). track-rules.md R39 code column.
  DECISIONS.md: her 10-29 `BAND_SHARE` 0.8 replaced, with her yes's ask id.

## Readers, from a search (owner of each)
- Quad geometry (owner `STROKE_VS` main): rendererShaders.ts:523-535, :546. Already square to the drawn path, unchanged:
  pick.ts:233-237 (distance to the shifted segment). Rigid marks along the track, unchanged: oneWayMarks.ts:466-476
  (chevrons), rendererShaders.ts:1730 (train boxes). Ends only, unchanged: drawnJoins.ts:91-99.
- Width (owner `bandConstants.ts`): bandWidth/pairExtra/GLSL :10-41; rendererShaders.ts:303-325, :355, :497;
  drawnJoins.ts:46, :78-84; oneWayMarks.ts:456; pick.ts:242, :252-253; rendererDraw.ts:200; rendererParts.ts:80.
- Ramp and membership (owner `bandConstants.ts`): :57-68 `LOSS`, `rampStart`, `SOLO_CONTACT`, `widthRamp`; :196
  `addHinge`; :248-255 `bendWriter`; :319 `bandEnd` GLSL; :446 `knotBand`; ribbonSlots.ts:400, :414, :449, :889;
  networkLines.ts:528, :554 (carries it, stays as `shared`).
- Tests reading these: bandConstants.test.ts:2, :91-102, :153-172, :270-304; strokeWidth.test.ts:16, :88, :150-162,
  :271-276, :372-377, :437-442, :793, :870-886; ribbonSlots.test.ts:93, :141, :294-1055 (`BAND_SHARE` as the pitch).

## Deletes
- A: the quad's offset along the unshifted track normal.
- B: `bandWidth`, `bandFraction`, `BAND_WIDTH_GLSL`'s `bandWidth`, `pairExtra` (TS and GLSL), `PAIR_HALF`, `rampStart`,
  `LOSS`'s width role, `BAND_GAP_PX`, `BAND_GAP_SHARE`, `bandGapPx`, `u_band_gap`, `BAND_GAP` (`?perfOff=bandGap`),
  `strokeEnd`'s gap carve and `bandShare` spread fade, `lineShiftPx`'s `pairEdgePx`, pick.ts's `loss`, the three ui-map
  sentences above.

## What the player will see
- **A (both views, all builds):** where lines swap places in a bundle, or a line eases off its track into a bundle and
  back, each line keeps its full width across the move. Today it thins, to about half on a steep ease zoomed out. Track
  narrowing from double to single keeps its width the same way. Where a whole bundle moves sideways steeply, neighbours
  may overlap a little instead of all thinning.
- **B (Line view, all builds):** every line is one line's width everywhere: alone, in a bundle, splitting off. Her top
  green stays one width. Bundles get wider. At z15 a line is 10.6 px; two lines are about 22 px across (today about 14),
  three about 34 (today about 21). The gap between bands stays about 1 px at default width (2 px at width 2). Wider bands
  mean lines at medium zoom move off their tracks a little sooner, still only where bands would overlap. Far out
  (folded into one stroke) and the Traffic view are unchanged by B. Blueprint pairs look like built ones (T-6725).
- Changelog: one item per landing (map area, `--fix`).

## Not asked for
- Landing B makes every bundle about 1.7x as wide as today, so each line keeps one width. OK to build?
- The steep eases themselves (30 m where the track turns): a line could never move sideways more steeply than its track
  turns (notes/warsaw-drawing-2026-12-19.md has a draft task). File it?
- Trains and one-way arrows on a swapping band point along the track, true on the ground. Turn them with the band?
- GOALS "Lines and trains on the map" 1 could read "A line is drawn one width along its whole path." Reword it?

## Edit time and derived state
- A is shader math, per vertex per frame, a few more operations. No per-edit work, no cache touched.
- B changes constants and drops shader terms. `ribbonSlots` runs per edit as now. A wider pitch can merge more tracks
  per walk, so more bends; `bendWriter` throws past 127, and a load that throws is a stop. No whole-world scan is added.
  One `edit_bench` NYC run after B (orchestrator's builder, bench_hold), against master's figure in the same run.
- Derived state: none.

## Production files
- A: `app/src/map/rendererShaders.ts#STROKE_VS#strokeCorner`, `app/src/map/strokeWidth.test.ts#*`, `docs/ui-map.md`.
- B: `app/src/map/bandConstants.ts#BAND_SHARE#bandPitch#bandWidth#bandFraction#pairExtra#BAND_WIDTH_GLSL#bandGapPx#rampStart#widthRamp#addHinge#bendWriter#bandAt#knotBand#bandGLSL#lineShiftPx#LINE_SHIFT_GLSL`,
  `app/src/map/rendererShaders.ts#strokeEnd#STROKE_VS`, `app/src/map/drawnJoins.ts#bandViews#drawnEnd`,
  `app/src/map/oneWayMarks.ts#*`, `app/src/map/pick.ts#topSeg`, `app/src/map/rendererDraw.ts#*`,
  `app/src/map/rendererParts.ts#BAND_GAP`, `app/src/map/networkLines.ts#bandPoints`, `app/src/map/ribbonSlots.ts#placeAt`,
  `app/src/map/bandConstants.test.ts#*`, `app/src/map/strokeWidth.test.ts#*`, `app/src/map/ribbonSlots.test.ts#*`,
  `app/src/map/ribbonSlots.z15.json`, `docs/ui-map.md`, `docs/track-rules.md` (R39 code column), `DECISIONS.md`.

## Done command and checks (each landing)
- `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/strokeWidth.test.ts`,
  the same for `bandConstants.test.ts`, `ribbonSlots.test.ts`, `drawnJoins.test.ts`, `strokePost.test.ts`;
  `node trainworld/checks/gates.mjs --change fix`.
- Game run, own Vite, `wait.final()` before each shot, master beside the tree. Zoom sweep every 0.2 from z14 to z18 on
  one sheet (her 12-17 rule), before and after, of (1) her red/green spot in
  `C:\Users\anita\Downloads\trainsworld-trainsworld-warsaw-day-356-day-378.save` and (2) one swap in a bundle (from
  `artifacts/trainworld/scratch/diag-warsaw/swaps.txt` on the same save). Copy T-7174's sheet
  (`artifacts/trainworld/scratch/t7174/warsaw-z13-18.png`). Output to `artifacts/trainworld/scratch/t7254/`.
- Stop rules: the A corner test fails; an unchanged test fails; a load throws on bends; a frame shows a line changing
  width along its path (A: at a swap; B: anywhere), or a gap at a joint that master doesn't have.
- Budget: "App logic" plus the sweep; B adds one `edit_bench` NYC run (asked in the report).

## Relation to other tasks
- T-6495 (lines pushed apart, never pulled together) is about where lines sit, not width; it doesn't cover this. B's
  wider pitch only pushes lines further apart.
- T-6725 (blueprint pairs widen like built) is done by B: close it with B.
- Not covered: steep eases (Not asked for, second item).

## Estimate and builder
- Similar Astra runs on these files: T-7104 6 min, T-6176b 16 min, T-7174 27 min a run (agent-tokens.jsonl), with sweeps
  and test churn on top. A about 45 min (+40/-10). B about 90 min (+120/-110). Two landings in one tree is possible,
  but A should not wait for her answer on B. **Builder: Astra** for both (app only).

VERDICT: simplest
