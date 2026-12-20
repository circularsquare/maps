# T-7174 plan: lines on their own tracks in ground order, folding into one band far out (8800 and dev builds)

**Call made mid-build, 12-19 23:00 (orchestrator, answering t7174's question 1):** Yes to the listed fixture changes only (Guro rail mean/platform move to zero at 3 m, Times Sq north, Bastioni/Kaupmehe z15), as the approved ground order and R39 fold imply; any other expected result that moves, ask first. Screens: this changes how lines are drawn, so instead of 1 shot do the zoom sweep on her Warsaw save, every 0.2 zoom from 14 to 18, on one sheet (her 12-17 rule for drawing changes), plus the plan's step 1 and all its listed unit tests. No other measuring. Question: "T-7174 and T-7204 plan lists approval for question.py at launch. Approve changing only listed Guro rail mean/platform move from mean shifts to zero at 3m, Times Sq north emulation and Bastioni/Kaupmehe z15 fixtures per approved ground-order and folding R39? I recommend yes. Also brief limits to 1 screenshot and no added measuring vs plan sweeps and diagnosis. I propose 1 Warsaw shot plus mandatory step 1 and all listed unit tests unless you want sweeps."

**Call made mid-build, 12-19 23:04 (orchestrator, answering t7174's question 2):** Approved: change that five-line fixture to ground order (-1.6, -0.8, 0, 0.8, 1.6 for tracks at 0, 4, 8, 12, 29 m), same middle. It is exactly what the approved ground-order rule gives, and the old order was network order, which is the fault. Note it as a mid-build call in your report and resume. Same answer for any other fixture whose only change is network order becoming ground order with the same set of slots; anything else, ask. Question: "Unchanged test stop rule hit. fit, merged ribbon/1/0 at 0, zoom-15 slot expected -0.800000011920929 got -1.600000023841858. Tracks at 0,4,8,12,29 m have old slots -0.8,-1.6,0.8,0,1.6 (network order). Ground order requires -1.6,-0.8,0,0.8,1.6 with same middle. Should I stop and report left per plan or approve this five-line fixture change and resume? I recommend approving ground order."

**Call made mid-build, 12-19 23:37 (orchestrator, to t7174):** Reviews: artifacts/trainworld/review/t7174-review.md (Neon code: FIX restore her approved R39 wording in docs/track-rules.md, word for word from the plan top / a-2026-12-19-73) and artifacts/trainworld/review/t7174-visual.md (Opus visual: FIX green covered by yellow from z16.0 and gone from z16.4 in both corridors; red reads as a double-width band at z16.4-16.6). Check each against the code first. Her words: 'if theres one line it gets the width of one line', so a folding line must never draw wider than one line, mid-fold included; a line must not vanish under another. Fix the real ones, then re-shoot the sweep from z13 to 18 every 0.2 with a view that keeps green and the upper corridor in frame closer in, judge it yourself, rerun the unit tests and typecheck, and report. Ask before changing any expected result outside what the mid-build calls allow.

**Call made mid-build, 12-19 23:42 (orchestrator, to t7174):** Her 12-19 on your sweep: 'i like the warsaw drawing. the green has to be covered at some point right? since it runs on the same track as the yellow. so i dont think thats an issue. the red line drawing as double width and then single width elsewhere is weird.' So drop the green finding (shared track, covering is right). Keep the R39 wording fix and the red one: far out a line on two tracks is one band of one line's width, close in two separate strokes; the moment where its two strokes touch and read as one double-width band (z16.4-16.6) should not show. Make the fold reach one line's width before the strokes would touch, or otherwise never draw a line's own bands wider than one line, then re-shoot as asked.

**Call made mid-build, 12-19 23:47 (orchestrator, answering t7174's question 1):** Approved once you've confirmed it on the worker: open a gap as soon as the pair spreads (its first extra width goes to the gap, up to the band gap, then at least that gap until the natural gap is wider), so the red pair reads as two separate one-width strokes, never a double-width solid. Same scope as the rest of the plan (dev packed builds); a release decides when it reaches all builds. It makes R38's 'one width per view' true, so leave R38's wording unchanged and say so in your report. Then re-shoot z13-18 and report. Question: "Green left as requested. Code points to red being one sim pair widening through R38, not two R39 ribbon units: at z16.4 bandStrength is already zero and lineSpreadPx adds the spacing to a single stroke before a gap opens. Confirming against worker once cores free. If so I propose opening a gap as soon as the pair spreads, taking the first part of its extra width as a gap up to the existing band gap, then keeping at least that gap until the natural gap is wider. This preserves outer geometry and rail coverage and shows two thinner separate colours rather than a double-width solid. Approve chang"

**Call made mid-build, 12-19 23:48 (orchestrator, to t7174):** Before you build the red gap fix: she asks whether it adds complexity. First check the simpler model: instead of widening one stroke and then carving a gap, draw each track of the pair as its own one-width stroke at its true offset (R38's own wording), deleting the single-stroke widening in lineSpreadPx if that's what makes it. If that works, build that instead; if it can't, say why in two lines and build the gap. Either way, your report's complexity lines name exactly what was added and what was removed for this part.

**Call made mid-build, 12-19 23:49 (orchestrator, to t7174):** Change of plan, her 12-19: 'if we have like two lines that are genuinely just diverging, its fine for them to be drawn partly overlapping and thus kinda look 1.0-2.0x as thick as one line. thats fine and more consistent.' So drop the red change entirely (neither the gap nor the separate-strokes version); leave R38's drawing as it is on master and revert anything you started for it. Only the R39 wording restore is left: do that, rerun the unit tests and typecheck, re-shoot z13-18 (one sheet), and report.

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
- **R39 (30 words, her "ok" 12-19):** "With packing on, each stroke draws on its own track in ground order, moving aside only to keep neighbours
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

## Landing 2: the fold (about 85 min)
Neon's second check (notes/T-7174-check2.md) is folded in as [M1]-[M5]; each was checked against master's code.
1. **A pool counts bands, not units [M2].** Each pool keeps its middle M, its lines D and its members' line ranks. A
   unit starts as D = 1. Contacts use D: `2 (M_L - M_R) / (D_L + D_R)`. At a merge each left member's slope gains
   D_R / 2 and each right member's loses D_L / 2 (master's deltas with D for K), and the new middle is
   `(D_L M_L + D_R M_R) / (D_L + D_R)`, which is where those bends put it (master's sum / K is the same thing while D = K).
2. **The fold is a merge whose lines overlap:** D = lines of the union < D_L + D_R. After the merge's bends, each member j
   slides from its slot just after the merge, sK_j, to its folded slot sD_j = `slotShift(D, rank)` (rank: its line's order
   by the mean of its units in the pool, ties network order): two bends, at p0 the slope turns to `2 sD_j - sK_j`, at
   p1 = 2 p0 to `sD_j`. M does not move in a fold, then the pool's weight is D. A later contact inside a slide ends it
   there (p1 = that pitch, slope `(sD p1 - sK p0) / (p1 - p0)`); bands may overlap slightly inside a slide (DECISIONS.md
   line at landing: a player can't see it while zooming).
3. **Counts and contacts follow lines added [M1, M4].** A merge's count bend for member j is the lines its pool gains,
   D - D_own, at p0 (the step ramp `addHinge` and `bandEnd` already draw, master bandConstants.ts:197 and :320); the
   slide's two bends carry count 0. A member's contact is set at the first merge where its pool's D goes past 1, not on
   the first merge of a single unit (master :403-404). So a lone line folding its own copies (Guro NE) keeps
   `SOLO_CONTACT` and n = 1: one lone line's width far out. I take Neon's [M4] point (a count is a step, not a slope)
   but not its two-bend split (D_L + D_R during the slide, then D at p1): one count at p0 is simpler and needs no
   self-merge exception. The cost is that bands draw at the folded count's width during the slide, inside the overlap
   already allowed above.
4. **The zoom-15 tangent [M3].** Master's rule is that a merge below the fit pitch is in the tangent and its bend is
   negative. A fold whose p0 is below the fit pitch is the same: the tangent holds the folded state (m to M, v = sD,
   n = D, the folded ribbon record), and both slide bends are negative (at -p0 and -p1, active below them, which `bendRun`
   and the shader already handle for any |at|). With p0 at or above the fit pitch, both bends are positive. So Traffic,
   which reads the tangent at `FIXED_PITCH` (trafficBands.ts:160), always gets a pool's middle and record, never a
   point partway through a slide. I reject [M3]'s mid-slide tangent (m = +7 at Guro NE): it would put Traffic off the middle.
5. **The ribbon record** (`snapshot`) of a folded pool has one member per line with the union of its keys, as today. So
   `checkAll`'s "a ribbon has a line twice" assert stays.
6. The middle is the D-weighted mean of the units' places (continuous through every fold and merge). Far out it can sit
   a little off today's per-line mean where a line uses more tracks than its neighbours (Kaupmehe: 2.67 m, not 2 m).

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
- Guro NE (:1007): m -7 holds (middle 37 m, folded in the tangent since p0 = 14 m is below the fit pitch), v 0. New beside
  it: on own rails at 8.8 m, folded at 28 m and up, n 1 and `SOLO_CONTACT` at every pitch.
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
- **Far out: today's look.** One band per line, one line wide, around the middle of the tracks the lines use.
- **The change is zooming in:** where a line's two directions use separate tracks, it splits onto its own tracks once
  those tracks are farther apart on screen than a band is wide. It slides apart over about one zoom level, with no jump.
  Onsu: two bands far out, three close in. While it slides, a line between its two tracks is passed across once (Onsu's
  L1 over L2). That is the only time lines cross while zooming.
- **Lines on their own tracks then move aside only where bands would overlap**, each just enough that the bands touch.
  At zoom 15 in Warsaw a band is about 9 m wide: two lines on one single track sit 4.5 m either side of it; two on tracks
  4 m apart move 2.5 m out each; lines on tracks 30 m apart stay put.
- **Her spots:** spot 1 ([21.0708, 52.2566], every 0.2 from z14 to z18): green and yellow on their own tracks to about z14,
  folding by about z13 (today 46-49 m off at z14-15). Spot 2 (around [20.94, 52.21] and [20.99, 52.23], z11-13): lines
  keep their ground order, no zigzag.
- **Easing along the track:** where a push or fold starts or ends, the line moves on an S-curve: 250 m on straight track,
  50 m more per line beyond two, up to 800 m, cut at a 15 degree turn but never under 30 m. Pushes and folds grow smoothly
  with zoom: nothing jumps while zooming. Where tracks really cross, lines cross there on the same S-curve.
- **Traffic view:** a line unfolded at zoom 15 shows two bands, each its riders' width, as it already does zoomed in.
- Goals: L1 true (a band's width follows the lines beside it; a lone line folding its own copies stays one lone line's
  width, [M1]); L3 truer. No changelog item.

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
- **L1 alone [M5]:** three checks need the fold and pass only after L2: `checkAll`'s "a line twice" (:199-203), Bastioni
  :292, and the Bastioni and Kaupmehe entries of `ribbonSlots.z15.json`. L1's run reports them and doesn't stop on them.

## Estimate and builder
- Similar: T-6495 L1 89 min, T-7156 102 min, T-6238 105 min. L1 about 85 min (+110/-50); L2 about 85 min (+110/-15).
  One tree, two builder runs, landed together. **Builder: Astra** for both (app only).

VERDICT: simplest
