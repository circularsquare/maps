# T-7174 plan: lines on their own tracks in ground order, folding into one band far out (8800 and dev builds)

Replaces the two-layout handover plan (its checks are archived history; its landing 1 landed as T-7179, bends carry counts).
Basis: notes/warsaw-bundling-2026-12-19.md. Anita said yes to ground order (a-2026-12-19-70), then asked for two more things:
"i dont want it to be sudden ... we have already solved this problem of like swapping back and forth too fast", and "i'd
like the zoomed out version to look as it currently does. if theres one line it gets the width of one line." Neon's check
(notes/T-7174-check.md, PASS WITH FIXES) is folded in: its five gaps are marked [N1]-[N5]. Written against master
16f8fde01. **Builds after T-7188** (T-7183 L2), which adds each stroke's R38 `mid` to the place sum in `members`; units take
their places as T-7188 leaves them. Nothing was run. App paths are under `trainworld/app/src/map/`.

## Simplest model and invariant
**Invariant: with packing on, every stroke is a unit at its own ground place (a line's units under `PAIR_COVER_M`, 7 m, the
sim's pair limit, are one). At each place the units are sorted by ground position (network order only breaks exact ties)
and `placeAt`'s one merge loop pushes them apart only as far as one band pitch needs. When a merge puts two units of one
line into one pool, they fold: over the next doubling of pitch (about one zoom level) the line's units slide straight
into one slot, and the pool counts one band per line. Positions are continuous in pitch (hinge bends). Along a line the
place is continuous while the walk's units stay the same; every change of units changes the walk key and eases on T-2058's
S-curve, the one ease ribbon changes already use.**
- Case 1 (40 m pull): no per-line mean below the fold, so a line sits on its own tracks until its bands would touch.
- Case 2 (zigzag): the loop's input is in ground order and the folded pool ranks lines by the mean of their units, so
  contacts are never negative and two lines never swap unless their tracks cross.
- The 10 m step in 6 m: a line's rails change inside one walk key, which `easeChain` takes as a continuous pack move
  (`packMove`, straight over 6 m). With the key as the units in ground order, every such change takes the S-curve.
- **Reused, not added:** T-2058's S-curve (`easeChain`, `sweepKnots`); T-6163's rule that a pack move needs no ease of its
  own (now true: same units, moving tracks); `bendRun` hinges and T-7179's count bends for anything that depends on zoom;
  `steadyBeside`'s hold (T-6181), unchanged, so which tracks can push each other doesn't flicker.
- **Why nothing simpler:** no fold gives two bands far out (she said no); a fold at one fixed pitch jumps while zooming;
  folding in a second layout and blending is the old plan's two layouts. A fold that is one more merge kind in the same
  loop, written as two hinge bends, is the least that keeps zoom continuous.
- **R39 (30 words):** "With packing on, each stroke draws on its own track in ground order, moving aside only to keep neighbours
  one band apart; a line's touching strokes slide into one band." Rows added 0, removed 0.

## Landing 1: units in ground order, eased (about 85 min)
1. **Step 1, before coding** (stop and report if not so): on her Warsaw save at [21.0708, 52.2566] z14, print green's
   `members` entry and walk key on the samples either side of the step: same key, different `on` tracks.
2. `trackStrokes.ts`: `export let PAIR_COVER_M = 7;` and in `setDrawParams` `if (p.length >= 6) PAIR_COVER_M = p[5];` [N4].
3. `ribbonSlots.ts#context#members` (pack on only; pack off stays exactly today's, one unit per line, network order):
   - one helper `placeOff(g, x, share)`: drawnOff for a drawn-offset stroke, else `railMean` of its tracks, plus T-7188's `mid`;
   - a unit per covering stroke, its position relative to the walk's first track, `s * (tr.off[t] - tr.off[0]) +
     sign * placeOff`, so order and rounding are the same from whichever track asks [N2];
   - **per line first**, merge its units under `PAIR_COVER_M` apart (mean; a rail counts 1, a drawn offset 2) [N1]; then sort
     all units descending by position rounded to 1 cm, ties by the line's index in `read.ids`, then track index;
   - `mem` is one line id per unit, `ss` per unit; each unit lists its (piece, rails key) pairs, rails key = `x.tracks`
     joined, `o`-prefixed for a drawn-offset stroke; the walk key (`walks`) stays `mem.join(",")`, now per unit.
4. `#placeAt`: pools start one per unit, `sum` = its position plus `s * tr.off[0]` [N2]; loop, snapshot, contacts, bends
   unchanged. `Place` gains `unitOf(id, e, railsKey)`. `#valAt` reads `p.values[p.unitOf(...)]`, subtracts the raw own rail.
5. Docs: R39; ui-map.md "Tracks side by side" :323-325, :344 and :350-351 ("one slot per line ... in the ribbon's order")
   [N5]; ribbonSlots.ts header :1-2 and the members comment :323-324.
- Between landings (if L1 lands alone), 8800 shows a line on two tracks as two bands far out. Land both together.

## Landing 2: the fold (about 80 min)
1. `#placeAt` merge loop: at a merge at pitch p0, D = distinct lines in the merged pool, K = units. Each member's slope
   after the merge is its unit slot `slotShift(K, j)` as today. Where D < K (this merge brought a line's units together),
   each member j also gets its folded slot sD_j = `slotShift(D, rank)`, rank = its line's order by the mean of its units in
   the pool (ties network order), and two more bends: at p0 the slope turns to `2 sD_j - sK_j`, at 2 p0 to `sD_j`, so it
   reaches its folded place at 2 p0 with no jump. Count bends: n goes from K to D over the same two hinges.
2. Contacts after a fold use D for that pool's width. A contact inside a slide ends the slide there (p1 = that pitch, the
   slope `(sD p1 - sK p0)/(p1 - p0)`), so places stay continuous; bands may overlap slightly inside the slide (a lie a
   player can't see while zooming; DECISIONS.md line at landing).
3. The pool middle stays the mean of its units (continuous through the fold). Far out it can sit a little off today's
   per-line mean where a line uses more tracks than its neighbours (Kaupmehe: 2.67 m, not 2 m).
4. `snapshot` (the zoom-15 record, Traffic's ribbons): a pool folding at or before the fit pitch is recorded folded, one
   member per line with the union of its keys, as today; so `checkAll`'s "a ribbon has a line twice" assert stays.

## Readers, from a search (one owner each)
- `members` (owner `context`): ribbonSlots.ts:363 only. `placeAt`: :427 only. `valAt`: :492 only. `Place.mem/values`: :428.
  `railMean` / `drawnOff`: :335-336, :431 (fold into `placeOff`; valAt keeps the raw-rail form).
- Walk key (`Val.walk`, owner `members`): easeChain `same` :607, `pieceOf` :471, `sameWalk` :680, `packMove` :682, S-curve :716-721.
- Merge bends (owner `placeAt` :406-412): `profileWithBends`, `bendWriter`, `addHinge`, shader `bandEnd` (bandConstants.ts),
  read unchanged; counts per bend already exist (T-7179). `Val.n` -> width: rendererShaders.ts:320, drawnJoins.ts:75.
- Ribbon records (owner `ribOf`): snapshot :382; tableOf :213-250; trafficBands.ts :66-75, :117-131.
- `read.ids` order (owner lineBands.ts `networkOrder` :1163): ties only now; untouched. `PAIR_COVER_M` (owner sim params.rs:59).

## Deletes
- The per-line mean below the fold: `mem.includes` dedup (:326) and the cross-track `at/count` sum (:369-375).
- ui-map "Each occupied rail counts once in its line's mean, even when the two directions use separate pieces", "(a line
  on two of its tracks: their mean)", "lines keep their network order"; the old R39 text.

## Tests that change (her yeses cover the rule; listed for question.py at launch)
- "Guro rail mean" (:985) and "platform move" (:989), pitch 3 m: every stroke on its own rail, m 0, v 0.
- Guro NE (:1007): m -7 holds (middle 37 m); v is the fold's value at the fit pitch. New beside it: on own rails at 8.8 m.
- `ribbonSlots.z15.json` [N3]: Bastioni and Kaupmehe keep their band counts (3 and 2, folded at zoom 15); their metres move
  to the units' mean. Regenerated for those two entries only, listed with old and new values.
- Times Sq north emulation (:729-757): units per (line, track), merged per line under 7 m, sorted by position; same numbers.
- Unchanged and why: Bastioni :292 (folded at fit: a three-line ribbon), Toompuiestee and balloon (merged per line),
  station piece, Times Sq, W 4 St, fit 14 and 17, span cap. If one fails: stop, report test, expected, got.
- **New** (pack on): (a) east throat, two lines each out on a single and back on a trunk 30 m away: on their own rails at
  8.8 m, two bands at 36+ m; (b) zigzag: network order says A left of B, ground says B: B left at every sample and pitch;
  (c) Onsu: L1, L2, L1 at 8.8 m, two bands past twice the fold pitch, continuous in pitch (`checkPair`'s jump test);
  (d) easing: a neighbour's stroke ends mid-track: the other line's shift changes no faster than 1.5 x push / 30 m.

## What the player will see
Nothing in published builds (packing off). On 8800 and dev builds:
- **A push:** each line sits on its own track. Only where two lines' bands would overlap on screen do they move apart,
  each just enough that the bands touch. At zoom 15 in Warsaw a band is about 9 m wide: two lines on one single track sit
  4.5 m either side of it; two on tracks 4 m apart move 2.5 m out each; lines on tracks 30 m apart stay put.
- **The fold:** when a line's own bands on two tracks would touch, they slide together over about one zoom level into one
  band between its tracks, one line wide. Far out it looks like today: one band per line. Onsu: three bands close in, two
  far out. While zooming, a line folding over a line between its tracks passes across it once (Onsu's L1 over L2); that
  is the only crossing while zooming.
- **Her spots:** spot 1 ([21.0708, 52.2566], every 0.2 from z14 to z18): green and yellow on their own tracks to about z14,
  folding by about z13 (today 46-49 m off at z14-15). Spot 2 (around [20.94, 52.21] and [20.99, 52.23], z11-13): lines
  keep their ground order, no zigzag.
- **Easing along the track:** where a push or fold starts or ends, the line moves on an S-curve: 250 m on straight track,
  50 m more per line beyond two, up to 800 m, cut at a 15 degree turn but never under 30 m. Pushes and folds grow smoothly
  with zoom: nothing jumps while zooming. Where tracks really cross, lines cross there on the same S-curve.
- **Traffic view:** a line unfolded at zoom 15 shows two bands, each its riders' width, as it already does zoomed in.
- Goals: L1 true (a band's width follows its pool's line count, eased through a fold); L3 truer. No changelog item.

## Not asked for
- At a 15 degree turn the ease can be 30 m, steep at z13. Lengthen it with zoom later?
- With no pull, the 70 m reach and 2 km hold matter only far out: shrink them later for edit speed?

## Edit time and derived state
- Packing runs per edit (`ribbonSlots`, lines in `redo`), never per frame. Added per cross-section: a sort of up to about
  twice its lines, one pass, and up to two bends per member per fold, cached per walk as `members` is now. `bendWriter`
  throws past 127: a load that throws is a stop. **Derived state: none.**

## Production files
- L1: `app/src/map/ribbonSlots.ts#context#members#placeAt#valAt#placeOff`, `app/src/map/trackStrokes.ts#setDrawParams#PAIR_COVER_M`,
  `app/src/map/ribbonSlots.test.ts#*`, `app/src/map/ribbonSlots.z15.json`, `docs/track-rules.md` (R39), `docs/ui-map.md`.
- L2: `app/src/map/ribbonSlots.ts#placeAt`, `app/src/map/ribbonSlots.test.ts#*`, `app/src/map/ribbonSlots.z15.json`, DECISIONS.md.
- Read only: lineBands.ts, corridors.ts, trafficBands.ts, bandConstants.ts. Overlap: T-7188 (same functions, lands first).

## Done command and checks (each landing)
- `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts`, the same
  for `src/map/bandConstants.test.ts`, `src/map/strokeWidth.test.ts`, `src/map/drawnJoins.test.ts`, `src/map/strokePost.test.ts`;
  `node trainworld/checks/gates.mjs --change fix`.
- Game run (after L2), own Vite, `wait.final()` before each shot, master beside the tree, to `artifacts/trainworld/scratch/t7174/`:
  `C:\Users\anita\Downloads\trainsworld-trainsworld-warsaw-day-356-day-357.save` spot 1 every 0.2 from z14 to z18 and z13,
  spot 2 at z11-13; `C:\Users\anita\Downloads\trainsworld-seoul-day-26.save` at Onsu (node 350) at 13-16. Rerun the
  diagnosis measure (artifacts/trainworld/scratch/diag-warsaw/): a line with no neighbour within a pitch is within 0.5 m
  of its track; every pair in swaps.txt is drawn in ground order.
- **Stop rules:** step 1 shows no rails change inside one key; an unchanged test fails; a load throws on bends; a shot shows
  a sideways step, a jump between two 0.2 zooms, or two bands of one ribbon at different widths.

## Estimate and builder
- Similar: T-6495 L1 89 min, T-7156 102 min, T-6238 105 min. L1 about 85 min (+110/-50); L2 about 80 min (+90/-10).
  One tree, two builder runs, landed together. **Builder: Astra** for both (app only).

VERDICT: simplest
