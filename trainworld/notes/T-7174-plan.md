# T-7174 plan: every stroke on its own track, in ground order, at every zoom (8800 and dev builds)

Replaces the two-layout handover plan (its checks, notes/T-7174-check*.md, are about that plan; its landing 1 landed as
T-7179). Basis: notes/warsaw-bundling-2026-12-19.md. Anita said yes to this model (a-2026-12-19-70) and added: "i think the
pushing aside is just too sudden ... we have already solved this problem of like swapping back and forth too fast. so we
might need to make sure it also applies here." Written against master 16f8fde01. **Builds after T-7188** (T-7183 L2), which
adds each stroke's R38 `mid` to the place sum in `members`; the units below take their places as T-7188 leaves them.
Nothing was run. App paths are under `trainworld/app/src/map/`.

## Simplest model and invariant
**Invariant: with packing on, every stroke is a unit at its own place on the ground (its rails, its drawn offset, plus
T-7188's R38 pull); a line's units closer than `PAIR_COVER_M` (7 m, the sim's pair limit) are one. At each place the units
are sorted by ground position, network order breaking ties only between units at the same position, and `placeAt`'s
existing merge loop pushes them apart only as far as one band pitch needs, at every pitch. Along a line, the push is
continuous while a place's units stay the same; wherever they change (a neighbour joins or leaves, two units of a line
merge or part at 7 m, an order swap where tracks really cross) the place's walk key changes, and that change eases on
T-2058's S-curve, the one ease every ribbon change already uses. Nothing else moves a stroke.**
- Why it fixes both cases: no per-line mean, so no 40 m pull (case 1); the push loop's input is in ground order, so a
  contact is never negative and two lines never swap where their tracks don't cross (case 2).
- The sudden step (10 m in 6 m at [21.0708, 52.2566]) is the mean jumping inside one walk key: the line's set of rails
  changes while its line list doesn't, so `easeChain` treats it as a continuous pack move (`packMove`, straight between
  two sample centres 6 m apart). Under this model a changed set of units is a changed walk key (the key is the units'
  lines in ground order, `walks` in `members`), so every such change takes the S-curve. A pack move is then only what it
  claims to be: the same units with tracks moving, which is continuous.
- **The earlier fix reused:** T-2058's S-curve (`easeChain` + `sweepKnots`, ui-map "When a line joins or leaves ... the
  middle moves on the same S-curve as the slot"), and T-6163's rule that a pack move needs no ease of its own. Zoom is
  already continuous: a push is a hinge in pitch (`bendRun`), growing from 0 at contact. `steadyBeside`'s 70 m / 2 km hold
  (T-6181) stays as it is: it decides which tracks can push each other, so pushes don't flicker as tracks part.
- **Why nothing simpler works:** network order alone can't match the ground (her case 2); keeping the mean keeps the pull;
  a longer ease or a slope cap leaves the 20-40 m pull (old plan's finding); dropping the 7 m merge would draw a two-way
  line on one single track as two bands. This is one change of input to one loop, plus a key, plus one threshold the sim owns.
- **Rules:** track-rules R39 becomes her wording: "With packing on, each stroke draws on its own track, pushed aside only
  enough to leave one band width between neighbours, in their tracks' order on the ground." Rows added 0, removed 0.

## Places that change (one landing)
1. **Step 1, before coding** (stop and report if not so): on her Warsaw save at [21.0708, 52.2566] z14, print green's
   `members` entry and walk key on the samples either side of the step: the walk key is the same and the line's `on`
   list (tracks) differs.
2. `trackStrokes.ts#setDrawParams`: export `PAIR_COVER_M = p[5]` beside `HALF_GAP_M` (draw_params already sends it).
3. `ribbonSlots.ts#context#members` (pack on only; pack off stays exactly as today, one unit per line, network order):
   - one helper `placeOff(g, x, share)` (drawnOff for a drawn-offset stroke, else `railMean` of its tracks, plus T-7188's
     `mid`): a unit per covering stroke, at sign x placeOff in the shape frame (`s * tr.off[t] + ...`, as pools use now);
   - sort descending by that position, rounded to 1 cm; ties by the line's index in `read.ids`, then track index;
   - merge neighbouring units of one line under `PAIR_COVER_M` apart into one (mean, counts as today: a rail 1, a drawn
     offset 2); `mem` becomes one line id per unit, `ss` and recipes per unit; each unit lists its (piece, rails key)
     pairs, rails key = `x.tracks` joined, `o`-prefixed for a drawn-offset stroke;
   - the walk key (`walks`) stays `mem.join(",")`, now per unit in ground order.
4. `#placeAt`: the pools start one per unit (`sum` = its position); the merge loop, `snapshot`, contacts and bends
   unchanged. `Place` gains `unitOf(id, e, railsKey)`.
5. `#valAt`: `p.values[p.unitOf(id, e, railsKey(stroke))]`; subtracts the stroke's own raw rail as today.
6. Docs: R39 as above; ui-map.md "Tracks side by side" (:323-325, :344) rewritten to units in ground order; ribbonSlots.ts
   header (:1-2) and the members comment (:323-324).

## Readers, from a search (one owner each)
- `members` (owner `context`): ribbonSlots.ts:363 only. `placeAt`: :427 only. `valAt`: :492 only. `Place.mem/values`:
  :428 only. `railMean` / `drawnOff`: :335-336, :431 (fold into `placeOff`; valAt keeps the raw-rail form).
- Walk key (`Val.walk`, owner `members`): easeChain `same` :607, `pieceOf` :471, `sameWalk` :680; drives `packMove`
  :682 and the S-curve branch :716-721.
- Ribbon records (owner `ribOf`): `snapshot` :382; tableOf :213-250; trafficBands.ts `placesOf` :117-131 and `ribLinesOf`
  :66-75 read members by position, so a line listed twice is two slots (handled; no change there).
- `Val.K` (units at the place): pins :560-561, easeChain side/L0 :679, :716. `Val.n` -> width (`pairExtra`,
  rendererShaders.ts:320, drawnJoins.ts:75): unchanged readers.
- `read.ids` order (owner lineBands.ts `networkOrder` :1163): now ties only; untouched.
- `PAIR_COVER_M` (owner sim params.rs:59 via draw_params): new reader `members`.

## Deletes
- The per-line mean: `mem.includes` dedup (:326), the cross-track `at/count` sum in `placeAt` (:369-375).
- ui-map "Each occupied rail counts once in its line's mean, even when the two directions use separate pieces",
  "(a line on two of its tracks: their mean)", "lines keep their network order". The old R39 text.
- ribbonSlots.test.ts `checkAll`'s "a ribbon has a line twice" assert (:198-203): it is the old rule.

## Tests that change (her a-70 yes covers the rule; listed for question.py at launch)
- "Guro rail mean" (:985, pitch 3 m): every stroke on its own rail, m 0, v 0 (rails 4 m apart, no contact under 4 m).
- "platform move" (:989): m 0 at 3 m.
- Guro NE (:1007): the m assert reads the zoom-15 pool's middle, so it should hold; v becomes plus and minus half a
  share. Add beside it: at 8.8 m both strokes on their own rails; the change in pitch is continuous (`checkPair`'s jump test).
- Bastioni (:292): line 4 is on two tracks 10 m apart, so the ribbon is four bands, slots in {BAND_SHARE/2, 3/2 BAND_SHARE}.
- Times Sq north emulation (:729-757): units per (line, track), one line's under 7 m merged, sorted by position. Same numbers
  expected (lines 7/8's two pieces meet at one place).
- Expected to hold unchanged: Toompuiestee (4 m, merged), balloon (6 m), station piece, Kaupmehe (ground order equals
  its oneSide), Times Sq, W 4 St, fit 14/17, span cap, z15 fixture. If any fails: stop, report test, expected, got.
- **New** (pack on, built from the Toompuiestee and W 4th St blocks): (a) east throat: two lines each out on a single and
  back on a trunk 30 m away: every stroke on its own rail at 8.8, 21.4 and 36 m; (b) the zigzag: network order puts A left
  of B, the ground puts B left of A: B is left at every sample and pitch; (c) Onsu: three bands L1, L2, L1 at 36 m;
  (d) easing: a neighbour's stroke ends mid-track: the other line's shift changes no faster than 1.5 x push / 30 m.

## What the player will see
Nothing in published builds (packing off). On 8800 and dev builds:
- **What a push is:** each line sits on its own track. Only where two lines' bands would overlap on screen do they move
  apart, each by just enough that the bands touch. Two lines on one single track at zoom 15 (band 9 m wide in Warsaw)
  sit 4.5 m either side of it; two on tracks 4 m apart move 2.5 m out each; lines on tracks 30 m apart don't move.
- **Zoom sweep at her spot 1** ([21.0708, 52.2566], every 0.2 from 14 to 18): green and yellow on their own tracks
  throughout (diagnosis: 46-49 m off at z14-15 today); from about 16.5 up, unchanged.
- **Zoomed out (z11-13, spot 2 around [20.94, 52.21] and [20.99, 52.23]):** lines keep the order their tracks have on the
  ground, so no zigzag. Lines spread wider around stations as bands widen, but stay in order.
- **Easing:** where a push starts or ends along a line, the line moves over an S-curve: 250 m on straight track, 50 m more
  per line beyond two, up to 800 m; cut at a 15 degree turn, never under 30 m. Zooming: pushes grow and shrink smoothly
  from 0, so nothing jumps while zooming. Where tracks really cross (a flyover), lines cross there on the same S-curve.
- **The cost she accepted:** far out, a line on two separate tracks over 7 m apart is two bands. Seoul's Onsu stays three
  bands (L1, L2, L1) at every zoom. Traffic view the same: two bands, each as wide as the line's riders there, as it already
  is zoomed in.
- Goals: L1 ("A line's width depends only on how many lines run beside it") stays true if a line's second band counts
  as one beside it: every band of one ribbon has one width from its band count. L3 gets truer. No changelog item.

## Not asked for
- At a 15 degree turn the ease can be as short as 30 m, which is steep at z13 (a 35 m push). Lengthen it with zoom later?
- With no pull, the 70 m reach and 2 km hold only matter zoomed out: shrink them later for edit speed?
- Is packing ready for published builds (`PACK_LINES`)?

## Edit time and derived state
- Packing runs per edit (`ribbonSlots`, only lines in `redo`), never per frame; the shaders read the stored knots.
  Added per cross-section: one sort of up to about twice its lines and one pass, cached per walk as `members` is now.
  No new scan or cache. Bends: a unit gets at most one per merge; `bendWriter` throws past 127: a load that throws is a stop.
- **Derived state: none.** Units are worked out from strokes and rails on each call.

## Production files
- `app/src/map/ribbonSlots.ts#context#members#placeAt#valAt#placeOff`, `app/src/map/trackStrokes.ts#setDrawParams#PAIR_COVER_M`,
  `app/src/map/ribbonSlots.test.ts#checkAll#*`, `docs/track-rules.md` (R39), `docs/ui-map.md` ("Tracks side by side").
- Read only: lineBands.ts, corridors.ts, trafficBands.ts, bandConstants.ts. Overlap: T-7188 (same functions, lands first).

## Done command and checks
- `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts`, the same
  for `src/map/bandConstants.test.ts`, `src/map/strokeWidth.test.ts`, `src/map/drawnJoins.test.ts`, `src/map/strokePost.test.ts`;
  `node trainworld/checks/gates.mjs --change fix`.
- Game run, own Vite, `wait.final()` before each shot, master and tree beside each other, to
  `artifacts/trainworld/scratch/t7174/`: her save `C:\Users\anita\Downloads\trainsworld-trainsworld-warsaw-day-356-day-357.save`
  at spot 1 every 0.2 from z14 to z18, spot 2 at z11, 12, 13; Seoul `C:\Users\anita\Downloads\trainsworld-seoul-day-26.save`
  at Onsu (node 350) at 13 to 16. Rerun the diagnosis measure (artifacts/trainworld/scratch/diag-warsaw/): lines with no
  neighbour within a pitch within 0.5 m of their track; every pair in swaps.txt drawn in ground order.
- **Stop rules:** step 1 doesn't show a rails change inside one walk key; an "expected unchanged" test fails; a load throws on
  bends; any shot shows a sideways step, or two bands of one ribbon at different widths.

## Estimate and builder
- Similar: T-6495 L1 89 min (+249/-133), T-7156 102 min, T-6238 105 min. This: about +110/-50, **about 85 min**, one landing.
- **Builder: Astra** (app only).

VERDICT: simplest
