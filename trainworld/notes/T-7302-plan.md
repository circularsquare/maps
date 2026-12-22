# T-7302 plan: a line is thin only where it would overlap another line

Planner, 12-20, against master 9272e8668. Nothing here was run. Basis: notes/T-7302-diagnosis.md. App paths are under
`trainworld/app/src/map/`. "Packing" is the side by side layout of T-6163 (`localExtras()` in lineBands.ts): on in dev builds
and on 8800, off in every published build.

## For Anita first
- **Two of her wishes meet here.** "Lines should only be thin when they are bundled" and "I like the more gradual". A width
  can only change gradually by being partly thin just outside the overlap. This plan thins fully where full-width lines
  would overlap, then widens evenly over the next 250 m along the track (the length 0.5.0.4 uses). Beyond 250 m: full width.
- **The island step is held back (step 6), against the brief.** The brief calls the later widening past island platforms
  undone by her 12-14 decision. But on 12-19 (a-2026-12-19-29) she was told "at island stations (tracks 10-13 m apart) at
  middle zooms, the line widens to reach both platform tracks" and answered "r38: okay". Removing it reverses that, makes
  R38's "still covering its own track" false there, and makes goal Lines 3 less true ("Lines get as close to covering their
  own track as they can"). It only ever widens a line, so her 12-20 rule doesn't decide it. Nothing else waits on it.

## One landing, not two
Landing 1 (gradual only) is dropped. It can't reach players, and alone on 8800 it would still show her the green line thin
where it is alone. Its work, step 1, is kept whole by the rule, so it is the safe place to stop if the run gets long.

## Simplest model and invariant
**Invariant: at any zoom, how thin a line is at a place = the largest, over places on the same line within 250 m along its
track, of (how far full-width strokes would overlap there) x (1 - distance / 250 m). Nothing else thins a line.**
- One owner: a new `lineThinning` in ribbonSlots.ts. It reads local overlap from `placeAt` and writes each knot's thinning.
- Local overlap is already found by `placeAt`'s merge loop; today it is then overwritten by the whole walk's tightest place.
- **Gradual along the track, at every zoom:** full change takes 250 m, so 25 m of track changes at most a tenth of it.
- **No flicker (T-7258's complaint):** a wobbling gap (Budki: 14.2, 9.8, 19.3 m over 50 m) gives one shallow dip.
- **Joints:** strokes of a line meeting at a joint read the same places, so they meet at one width.
- **Why it was sudden:** the knot stores the *distance* at which lines touch, and easing runs that number from 5 m to a
  stand-in of 242 m, so the part that matters passes in 25 m. Easing the thinning itself removes the stand-in.
- **Why nothing simpler works.** Local overlap alone brings the wobble back. One touch distance per knot can't be right both
  where a loose neighbour is here and a tight one is 100 m on. Reading width from the count of lines (goal Lines 1 word for
  word) fits in less code, but a line leaving a bundle of five would stay thin for most of the ease and widen at the end.
- Track rules: 0 rows added, 0 removed, 0 reworded. The rule goes in docs/ui-map.md "Widths and double track".

## Changes, by file and function
0. **Before coding (read only):** her save, z15: print green's own merge distance (`placeAt`, before `runWidths`) at each
   sample of pieces 441-477. Expected: over 15.7 m on most of 441-472. If it is under 10.1 m there, stop and report.
1. **Thinning is carried by the zoom hinges** (bandConstants.ts). `Bend` becomes one of two kinds in the same four floats:
   a *move* (pitch, slope change) or a *thinning* (pitch where bands touch, pitch where full widths touch, weight for the
   second line, weight for the third). `bandAt`, `knotBand` and `bandEnd` add thinning up as they add the count today.
   - The stored width loss of a knot is its value at the zoom 15 fit, as with packing off. The first-contact field goes.
   - `curveShift` also returns thinning, so one-way chevrons (oneWayMarks.ts) read the same number as the stroke.
2. **`placeAt`** records per line where a second and a third line join its pool, each with two pitches: where bands touch
   (as now) and where full widths touch, from the real half-widths: a lone line's own (train 1.24, tram 0.93 of the base
   width), a pool of two or more its bands. `ribbonSlots` takes each line's lone width share from its caller.
3. **`lineThinning`** replaces `runWidths` and `widthOrder`. Per line, on its strokes and joints, before pins and chains:
   gather joins within `SMOOTH_M` along each stroke, carry them through joints with the distance travelled, and keep a
   join only if it is nearer than every tighter one. Pitches are compared in steps of a tenth of a zoom level, so an even
   corridor keeps one entry. Second and third lines are treated alike, so a pair's own width (T-6176) fades the same way.
4. **`easeChain`, `sweepKnots`, `sampleAt`:** with packing on they move lines only. Each knot takes its thinning from
   `lineThinning` at its place; places where it changes slope become knots. Order and position are untouched.
5. **`WIDTH_CHANGES`** (strokeWidth.ts): `parting` and `stationBox` stay; `plannedDouble` becomes `planned`, covering planned
   single and double. The width test then compares planned with built, which it never did.
6. **Held for Anita's answer:** `lineSpreadPx` and its shader twin lose the `g - W` floor (one term), back to T-7104.

## What happens to every item in the diagnosis
| Item | Outcome | Packing on | Packing off |
|---|---|---|---|
| 3.1 parting (double opens close in) | stays: it widens, and she OK'd it 12-19 ("genuinely just diverging ... 1.0-2.0x ... fine") | same | same |
| 3.1 island widening | step 6, held | changes if yes | changes if yes |
| 3.2 station box cap | stays by default | same | same |
| 3.3 planned double | stays, folded into `planned` | same | same |
| 3.4 planned thinner than built | stays by default, now listed and tested | same | same |
| 3.5 selection, 3.6 Traffic riders | stay, deliberate | same | same |
| 4.1 whole-walk tightest place | **deleted** (`runWidths`, `widthOrder`) | fixed | never ran |
| 4.2 hold and 70 m reach | stay for order and position; no longer read for width | fixed | still thins |
| 4.3 long ease, 242 m stand-in | ease moves lines only; stand-in **deleted** | fixed | S-curve, already gradual |
| 4.4 thinning starts early | **fixed** by real half-widths (step 2) | fixed | n/a |
| 4.5 fixed zoom 15 fit | goes with the old path (last section) | never ran | still thins at z15.1-16.2 |
| 4.6 anchor pins | stay for position; width comes from the shared joint | fixed | S-curve |
| 4.7 lone member loses the pair width | cause gone: no thinning without an overlap near | fixed | n/a |

- **Her rule should hold with packing on.** The old path decides bundles once, at zoom 15, so it can't hold there. Steps
  1-4 leave published drawing exactly as it is; the bands written with packing off must come out the same.
- **Flipping the two defaults.** Planned as wide as built: the blueprint width constants (`BP_NARROW`, `bpTrackPx`), the `bpLine`
  width in `strokeEnd`, and the `planned` entry. No box cap for lines: pass no cap for line strokes in `STROKE_VS`, and drop
  the `stationBox` entry. Each is one file plus its shader line.

## Readers, from a search (master)
| Thing | Owner | Readers |
|---|---|---|
| first contact (`contact`, `SOLO_CONTACT`) | `placeAt` ribbonSlots.ts:415, 488, 503 | ribbonSlots.ts:549, 578, 898, 912, 952, 1034, 1083, 1188; networkLines.ts:554; bandConstants.ts:249-254, 445-447 |
| `widthRamp`, `rampStart` | bandConstants.ts:58, 64 | bandConstants.ts:183, 196, 254, 302-319, 446; oneWayMarks.ts:455 |
| `widthLoss` | `bandAt`, `knotBand` | networkLines.ts:528, 554; drawnJoins.ts:79; pick.ts:242, 252; shader `band.z` rendererShaders.ts:301-325, 455 |
| bends table | `profileWithBends`, `bendWriter` | bandConstants.ts:170, 193, 211, 234, 430, 440; strokePost.ts:79-86, 233; lineAhead.ts:233-239; rendererTrains.ts:173-180 (all copy whole entries) |
| `curveRefs`, `curveShift`, `a_ramp` | bandConstants.ts:285, 328 | oneWayMarks.ts:414, 455, 472, 609-611; rendererTrains.ts:166; rendererShaders.ts:1594 (position only) |
| `runWidths`, `widthOrder` | ribbonSlots.ts:548, 563 | ribbonSlots.ts:725 |
| `WIDTH_CHANGES` | strokeWidth.ts:125 | strokeWidth.test.ts:825-831; docs/ui-map.md:122 |
| `lineSpreadPx` (step 6) | strokeWidth.ts:154, 159 | strokeWidth.ts:133; bandConstants.ts:484, 491; drawnJoins.ts:75; rendererShaders.ts:305 |

## Deletes
- `runWidths`, `widthOrder`, `SOLO_CONTACT`, the knot's first-contact field (`KNOT` 9 to 8), the constant `rampStart` share, the
  signed low/high encoding and its special cases in both `widthRamp`s, the count on a move, `a_ramp`'s two touch pairs.
- ui-map.md: "The tightest place on a stretch ... sets each line's width for the whole stretch". No old path is kept beside
  the new one with packing on. The packing-off path is deleted by the follow-up in the last section.

## What the player will see
Published builds: nothing. On 8800: a line on its own is full width, and stays so past tracks it doesn't touch. Coming up to
a place where lines would overlap at that zoom, it narrows evenly over 250 m (about 170 px at zoom 15), and widens the same
way after. Leaving a shared track is as gradual as in 0.5.0.4. Zooming in shortens the thin part, since fewer places overlap.
Her green line at Warszawa Zachodnia should be full width wherever it is over 250 m from a real overlap, with no sudden step.
A line leaving a big bundle reaches full width after 250 m while still sliding to its track (up to 800 m, as now).
No player text. No changelog item (packing is off for players).

## Not asked for
- None built.

## Edit time and derived state
- Runs per edited line, as `lineSlots` does now, over that line's own strokes: a 250 m window each way per 25 m sample.
  No scan over stops, pairs or other lines, no cache skipped, nothing per frame. The shader reads a few more hinges per
  end inside the fade; `bendWriter` throws past 127 per knot, and a load that throws is a stop.
- Derived state: none kept. The thinning is worked out with the line's slots and dropped with them.

## Order with other trees
- **Start after T-7295 and T-7254 land.** t7295 (not in the brief) rewrites the joints in `lineSlots`, which step 3 walks,
  and changes `ribbonSlots`' arguments. t7254 changes the stroke's corners in `STROKE_VS` `main`, strokeWidth.test.ts and
  ui-map.md; no shared function, but the same test file.
- t7061 (blueprint colours), t7057 (train capacity, `buildLines`), t7055 and t7059 touch the same files in other functions: rebase.

## Production files
- `trainworld/app/src/map/bandConstants.ts#Bend#widthRamp#bandAt#addHinge#visitBends#bendWriter#writeBandEnd#curveRefs#bandGLSL#profileWithBends#knotBends#knotBand#KNOT#SOLO_CONTACT#rampStart`
- `trainworld/app/src/map/ribbonSlots.ts#ribbonSlots#context#placeAt#valAt#runWidths#widthOrder#lineThinning#lineSlots#easeChain#turned#sampleAt#sweepKnots`
- `trainworld/app/src/map/oneWayMarks.ts` (the loop chevrons' vertex shader and its upload), `trainworld/app/src/map/networkLines.ts#bandPoints#buildLines`
- `trainworld/app/src/map/strokeWidth.ts#WIDTH_CHANGES#WidthCase`
- Tests: ribbonSlots.test.ts, bandConstants.test.ts, strokeWidth.test.ts, strokePost.test.ts. Docs: `trainworld/docs/ui-map.md`.
- DECISIONS.md at landing: thinning belongs to the overlap and fades over 250 m; it replaces T-7258's one width per walk.

## Tests and done command
- **ribbonSlots.test.ts, packing on.** New: (a) no overlap within 250 m at a pitch means no thinning, for a train and a tram;
  (b) thinning is full where bands touch, and changes by at most a tenth over 25 m at every pitch; (c) every stroke end at a
  three-way joint has the same thinning, also with a tight place 100 m up one branch; (d) a wobbling gap gives one dip;
  (e) forward and reversed strokes agree. Changed on purpose, for question.py at launch: `parting`, `touching`, `shared`, `tied`
  (T-7258's "one width across the walk") and the lone fold's `SOLO_CONTACT` assert become thinning asserts.
- **Packing off:** its cases and ribbonSlots.z15.json pass unedited, apart from the knot's field layout.
- bandConstants.test.ts and strokeWidth.test.ts: CPU and shader agree on thinning; planned is compared with built.
- `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/<each of the four>.test.ts`, plus drawnJoins.test.ts;
  `node trainworld/checks/gates.mjs --change fix`.
- One game run, own Vite, `C:\Users\anita\Downloads\trainsworld-trainsworld-warsaw-day-356-day-382.save`, `wait.final()`, master beside
  the tree, every 0.2 zoom from 14 to 18: Warszawa Zachodnia [20.9604, 52.2193], Budki [20.9317, 52.21162], Warsaw East
  [21.05795, 52.25264]. Look for: a lone line thin, a step in width, two widened lines covering each other, a return of the
  wobble or the order swaps. Print the most hinges at one knot and the `lines.slots` lap beside master's in the same run.
- **Stop rules:** step 0 fails; a packing-off case changes; a load throws; a new I5 banner; one of the four faults above.

## Estimate and builder
About 90 min, +60/-20, one run (guess from T-7174's two halves planned at 85 each and T-7183's 106). Builder: Astra, which
built T-7174, T-7188 and T-7258 in this code; the planner brief's default for track work is Neon.

## Replacing the old drawing in published builds (no build plan)
It needs Anita's word (DECISIONS 2026-12-11), best asked once she has seen this landing on 8800. Before the switch: measure
adding a stop and memory on a production build with packing on, since the only figures we have mix packing with the dev build
(T-6790: 546 ms in dev, 381 ms in production without packing), and goal Performance 2 has no slack for a slower edit. Also a
zoom sweep on three or four big saves and the held saves opened for drawn-gap banners. Then the deletion: the packing switch
and its option, `fitGroups`' fixed half, the published halves of `easeChain`, `sweepKnots`, `sampleAt` and `members`, and the
eased width loss and count that only that path uses. Traffic keeps its zoom 15 fit. Most of ribbonSlots.test.ts runs the old
path by default, so moving its scenes over is the bulk. Rough size: one landing of about 45 min for the switch and its
measuring, one of about 90 min for the deletion, about 150 fewer lines of app code (a guess, not counted).

VERDICT: simplest
