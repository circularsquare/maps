# T-6147 plan: lines sharing a ribbon agree on its middle

**Call before the rework (orchestrator 11, 12-11, her yes to a-2026-12-11-39; diagnosis notes/tsq-gaps-2026-12-11.md):**
this landing also removes T-2141's ribbon pull cap (`bandConstants.ts#ribbonPull` returns its input; every reader goes
through it and `RIBBON_PULL_GLSL`), so the Times Sq gaps become the in-pair gap. Her rule for where lines sit (12-11):
"lines sitting 20 m off their tracks is fine and desired as long as there are other lines that are drawn in the way
that prevent the line from sitting on their tracks". So a ribbon holds together only where its lines would not fit on
their own tracks; across a gap wide enough for them, lines go back to their own tracks: change the hold (`HOLD_M`,
`SPAN_M`) to that test rather than a fixed width, and write the rule in the doc that owns line drawing. Also fix every
real finding in artifacts/trainworld/gemini/t6147-review.md (FAIL). Done when, on her save at zoom 15.5: the three Times
Sq gaps are within about 1 px of the in-pair gap, lines sit nearer their tracks than master (diagnosis: 13 m mean today,
about 5.6 m expected), and no line sits off its track where nothing is drawn in its way. One before/after sheet of Times
Sq at zooms 14, 15.5 and 17 to artifacts/trainworld/review/t6147-tsq2.png. The W 4th St order flip stays T-6148's.

**Call from the plan check (orchestrator 8, 12-11; notes/T-6147-check.md, PASS WITH FIXES):** its item 5 names three
logic bugs in this spec (lineBands.ts / ribbonSlots.ts) and a stale line reference. Check each against the code before
building, fix the real ones as it states, and list in your report what you changed from this text and why.

Written 12-11 against master 540c447b2, read-only. Diagnosis: notes/sidebyside-loops-2026-12-11.md (stages 1 and 2; the pull
cap and her no-quick-swap rule are T-6148). Paths are under `trainworld/app/src/map/` unless they start with `trainworld/`.
Fixture save (her report's save, the player's NYC day 506):
`artifacts/trainworld/scratch/t6147/fetched/trainsworld-new-york-boblovespi-day-506.save`.

## Checked on her save (scripts in artifacts/trainworld/scratch/diag-sidebyside, outputs in the planner's scratchpad)
- **Times Square (her kinks): the diagnosis holds.** From 100 to 280 m north the 1/1X/2/3 tracks and the N/Q/R/W tracks
  are one 8-line ribbon (4 tracks, 8 m apart in each pair, 19 m between the pairs). Red lines put the middle between the
  red tracks, yellow between the yellow ones: the lines' middles spread 26-41 m (analyze.mjs `ORDER`), because from a red
  track the yellow tracks it is not directly beside count as 0 m away (`read.pair` has no entry). With one middle per
  place the gap error against the slot pitch falls from 9-25 m to about 1 m (`RIGID`; cap removal alone: 8-23 m).
- **Her note ("too far from their actual track locations, not too close") fits this.** Each pair centres an 8-line-wide
  ribbon on its own two tracks, so both halves are pushed outward. Mean distance from a band to its own track at a 20 m
  line width, 100-280 m: today 27 m (max 50); one shared middle with T-2141's cap 23 m (47); shared middle, no cap
  (after T-6148) 18 m (36); at an 8 m line width 10 / 9 / 3-5 m. The shared middle never put a band further from its
  track in that stretch. Choosing the mean of the lines' tracks over the midrange of the tracks saves another 1 m.
- **W 4th St (her loops): mostly not this task.** On her save the lines already agree on the middle within 1-3 m from 60
  to 400 m. The loops are the ribbon's own order changing: E C A B D F up to 120 m, E B D C A F from about 160 to 360 m,
  back by 420 m (the F track crosses the C/A track twice there; the B/D slots move left of C/A although their track
  stays rightmost). `RIGID` keeps all 11 swaps. T-6147 does not remove them; see "Missed by the diagnosis".

## Simplest model and invariant
- **Invariant (I-mid):** inside a ribbon, at every place, a band is drawn at the ribbon's middle there plus its slot. The
  middle is one value per place, read by every line of the ribbon from one stored record. The track a stroke is drawn
  on, and where its line's eases fall, never change it.
- **The middle is the mean of the member lines' track offsets** (a line on two tracks of the ribbon: the mean of those).
  Line-view slots sum to zero (`slotShift`), so this puts every band as close to its own track as one shared middle can,
  in the least-squares sense, at every zoom. It is the answer to her note, and as cheap as the midrange used today.
- **Stored once, where the ribbon is decided:** lineBands' walk (`ribbonAt`) already finds every track linked at a place,
  with chained local offsets (`off`, `rel`). It now keeps them with the walk's record (`DepPool`), beside the shape code
  it already stores per sample. ribbonSlots reads every track's offset from that record and nothing else: `RibbonRead.pair`
  (the averaged pair offsets) goes from the interface, so no later rewrite can fall back to a per-track middle.
- **Metres are a value per place, never eased.** A line's metres at each sample centre are that place's value; linear
  between. Pieces split only on ribbon, slot and sign. Where metres jump (the set of tracks changes), that is a ribbon
  change, eased by its slot step: each knot's metres are the step-weighted mix of the pieces' metres at that place.
- **Why nothing simpler works:** fixing `read.pair` alone leaves fault 2 (each line eases the same metres over its own
  250-800 m curve, so lines disagree wherever the tracks splay: T-007's W 4 St). Removing the cap alone (T-6148) leaves
  Times Sq at 8-23 m of gap error. A "same middle" rule applied after easing would repair derived state per line.
- **T-2140's rule, kept by construction:** T-2140 gave one placement per ribbon change because each line eased the
  metres itself. Here metres are not eased per line at all. Slot eases stay per line; since T-6077 ribbons are per
  sample and shared by the walk, so one ribbon change lands on every member track within one sample (25 m).

## Changes
- **lineBands.ts#bands (`ribbonAt`, `addDep`, `newDepPool`, `DepPool`):**
  - `DepPool` gets two columns parallel to `flat`: each walk track's sample and its offset (m, left of the walk's frame,
    turned by `rel`). `ribbonAt` writes them from `all` in `addDep`. The own-ribbon short cuts (big, over `SPAN_M`, over
    `MAX_TRACKS`, alone) store one track at 0.
  - Root the chain at the walk's lowest edge id (neighbours visited in edge order), so the offsets do not depend on
    which track asked first. t4153-net's kept-against-whole check is the proof.
  - `RibbonRead` gains `place(e, i)`: the walk that set sample i of e (`ribPool.dep`), as its tracks, their samples and
    their offsets left of e's a to b measured from e. `pair` is dropped from the returned object.
- **ribbonSlots.ts#context (`placeAt`, `valAt`):** the tracks and offsets come from `read.place(e, i)` only (the `S.edge` /
  `S.off` loop, `eds`, `trOff`'s `read.pair` fallback go); each track's share for `covers` is its sample's centre (own
  track: the span's own share, as now). `Place.mid` is the mean over covering member lines of their tracks' offsets.
- **ribbonSlots.ts#lineSlots (`easeChain`, `put`), `sameVal`:** pieces split on `rib`, `slot`, `s` only (`MID_TOL` goes).
  Each piece keeps its spans' (chain metre at span centre, metres) pairs; the step-skip test loses its `m` term.
- **ribbonSlots.ts#sweepKnots (`SweepIn`, `SweepOut`):** `pw` becomes per-piece metre lists. Knots are added at every
  span centre. A knot's metres are the sum over pieces of weight times that piece's metres at the knot (linear between
  its points, held at its ends). `moves` no longer reads metres. A span-centre knot whose shift, width and metres all lie
  on the line between its kept neighbours within one Int16 step (`BAND_RANGE/32767`, `BAND_M_RANGE/32767`) is dropped:
  lossless once stored in `Strokes.band`.
- **ribbonSlots.test.ts:** two shapes from her save, and the property.
  - **Times Sq shape:** four straight parallel tracks 900 m long on their own nodes, 8 m apart in two pairs, 19 m between
    the pairs (so the outer tracks are never directly beside), one line per track. Each line's middle (its track's y plus
    its metres) at every knot equals the mean of the four tracks' y, within `TOL`. Neighbouring bands sit exactly one slot
    pitch apart (middle plus slot). Run on master first: it must fail there (the two red tracks alone put the middle about 4 m and 13.5 m from the first).
  - **W 4 St splay:** two tracks of two lines each, 6 m apart, splaying to 18 m over 400 m, then parallel. At every knot,
    each line's middle equals the tracks' mean y at that place within `TOL`; no slot changes. Fails on master (metres
    eased over 350 m).
  - `checkAll` unchanged; Bastioni, Kaubamaja and the rest must still pass (their slots are untouched).
- **trainworld/docs/ui-map.md**, the side-by-side paragraph: "centred on its tracks' middle" becomes one middle per place,
  the mean of its lines' tracks, stored with the ribbon and read by every line. Metres follow it every 25 m, never eased
  except across a ribbon change. **trainworld/docs/track-rules.md** R39: "around one middle per place that every line of
  the ribbon reads". **trainworld/DECISIONS.md** (map look): the mean, not the midrange, and why.

## Readers, from a search (owner of each)
- `RibbonRead` (owner: lineBands.ts#bands): lineBands.ts:19, :45, :81, :95, :1104; ribbonSlots.ts:30-41, :214;
  networkLines.ts:1112 (`bands.ribbon` into `ribbonSlots`); ribbonSlots.test.ts:12, :45, :47, :204, :261.
- `RibbonRead.pair`: ribbonSlots.ts:248 only (goes). `beside.pair` itself stays for the order: lineBands.ts:1082 (`shapeOf`).
- `DepPool` (owner: lineBands.ts#bands): :296-306, :955-956 (`holds`), :1012 (`addDep`), :921-925 (reset with the shapes).
- `MID_TOL` / `sameVal`: ribbonSlots.ts:19, :318, :390, :533 (go). Piece `m` / `pw`: :445, :454, :458, :560, :628.
- Knot metres (`KNOT` slot 4, written ribbonSlots.ts:520; format unchanged, values change): networkLines.ts:389
  (`bandPoints`); trackStrokes.ts:135-136 (`Strokes.band` 4-5); rendererShaders.ts:406 (`toCentre`), :441 (`toMid`);
  pick.ts:165, :197-198; oneWayMarks.ts:82; bandConstants.ts:192 (`sampleOnStroke`, trains); networkEval.ts:371.

## Deletes
- `MID_TOL` and its two uses; the metres test in `sameVal` and in `easeChain`'s step skip.
- `RibbonRead.pair`; `placeAt`'s `S.off` loop, `eds` loop and `read.pair` fallback (`trOff` from the walk instead).
- Per-piece constant `pw` in `SweepIn`.

## What the player will see
At Times Square the red and yellow lines are centred on all four tracks together. Each half moves inward, closer to its
own tracks, and the gap between red and yellow keeps the same width as the tracks wander, so the kinks go. Until T-6148
the gap is still wider than the gap inside a pair, by T-2141's pull cap. Wherever tracks splay round a platform, the bands
follow the tracks' middle closely instead of on a slow S-curve. The W 4th St loops on her save stay (see below). No new
controls, no new text. Changelog: one fix item, "Lines drawn side by side stay centred on their shared tracks"
(`--fix`, map area).

## Edit time and derived state
- **Edit time:** no whole-world scan. `place()` is a lookup in a walk of at most 64 tracks, cached per place per call as
  now. `ribbonAt` writes two numbers per walk track. More knots: one per 25 m sample in a ribbon where metres bend, minus
  the lossless drop. Report the line segment count on her save (`dump.log` "count") against master's in the same run:
  146,627 today. The orchestrator judges any rise; no threshold here.
- **Derived state:** none new. The offsets live in the walk record beside the shape code and are kept or dropped with
  it by the same `holds` rule (lineBands.ts:946-964), and reset with it (:920-925).

## Production files
- `trainworld/app/src/map/lineBands.ts#bands#addDep#newDepPool` (`DepPool`, `ribbonAt` inside `bands`)
- `trainworld/app/src/map/ribbonSlots.ts#RibbonRead#context#lineSlots#sameVal#sweepKnots` (`MID_TOL`, `SweepIn`)
- `trainworld/app/src/map/ribbonSlots.test.ts#*`
- `trainworld/docs/ui-map.md`, `trainworld/docs/track-rules.md`, `trainworld/DECISIONS.md`
- **Read only:** networkLines.ts, trackStrokes.ts, bandConstants.ts, corridors.ts.
- **Overlap with T-6143 (landing now):** none by file or function. It edits rendererShaders.ts#STROKE_VS#TRAIN_VS#STATION_FS
  and rendererDraw.ts#strokeUniforms#strokeDraws#strokesPass#rampEndSizes#trackChevronStyle#stationsPass#trainsPass
  (also pick.ts#topSeg, trackStrokes.ts); T-6147 edits none of these. Both read `Strokes.band`'s metres: STROKE_VS's
  `toCentre` (rendererShaders.ts:406), which T-6143 deletes, and `toMid` (:441). The format is unchanged; only the values
  change. Launch after T-6143 lands so the one game run sees both.

## Done command and tests
- `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts` (first on master for the two new shapes: they
  must fail; then all pass), and the same for `src/map/corridors.test.ts` and `src/map/bandConstants.test.ts`.
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/t4153-net.mjs 2 12 artifacts/trainworld/scratch/t6147/fetched/trainsworld-new-york-boblovespi-day-506.save --traffic`
  (kept against whole, so the walk's offsets don't depend on which track asked first). Stop on its first error.
- Her save, both trees in one run (copy dump.mjs and analyze.mjs to your scratchpad):
  `node dump.mjs <tree> <save> "^Times Sq" "@-73.9841,40.7597" tsq.json`, then
  `ORDER=1 node analyze.mjs tsq.json 20 46,47,48,49,35,7,38,26`. The "middles spread" at 100-280 m is 26-41 m on master
  and must come out at the sample-interpolation level, the same as `RIGID` on master. Also report W 4th St
  (`"^W 4th St" "W Houston"`, all lines): the swap count stays about master's 11; that is expected.
- One game run: `node trainworld/checks/t2222-band-sweep.mjs http://localhost:<port>/ --line` (metres within
  `BAND_M_RANGE`, no jumps between joined segments).
- `node trainworld/checks/gates.mjs --change fix`
- Fixture: the `net` and `run` helpers at the top of ribbonSlots.test.ts (shape 7 is the nearest to copy). Budget row:
  App logic. Docs: list her save under "Her saves" in docs/test-scenes.md (the orchestrator's job).

## Estimate and builder
- Similar: T-6077 (the same two files, 861 lines added) about 110 min over three runs; T-6104 (sweepKnots ordering) and
  T-6117 (lineBands plus tests) 11-30 min each. This is about 200-250 lines: **100-120 min, one landing**. A split would
  leave the invariant half true between landings (a shared middle still eased per line).
- **Builder: Claude Opus** (map drawing, vite-node tests; a plausible wrong answer here survives the eye).

## Missed by the diagnosis
- **W 4th St on her save is order churn, not the middle.** Her rule ("don't swap if they'd swap back very quickly"), now
  in T-6148, is what fixes it there. Better still, find why the ribbon's order flips for 250 m while every line carries
  on and the B/D track stays rightmost (likely the F track crossing the C/A track twice, within `COINCIDE_M`, changing
  the Copeland ranking). That is worth its own diagnosis task before T-6148 adds a hold that would hide it.
- **The diagnosis measured T-007, not her save.** Times Sq agrees with it; W 4th St does not.
- **The middle should be the lines' mean, not the tracks' midrange** (her note): least squares at every zoom, about 1 m
  closer at Times Sq, the same cost.

VERDICT: simplest
