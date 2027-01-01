# Straight lines drawn all over the map: findings and plan

2027-01-01. Anita: "the line drawing bug where like straight lines are drawn all over the map seems to still be happening
... maybe have diagnostics catch this sort of thing and send it if a player experiences it?"

## Repair for live 0.6 (ready to build, apart from everything below)

**Base:** 4728fa1f8, branch `tw/rel06` (not in the tree rel06 itself). Master's `strokeSlots.ts` is the same file, so the same change lands there.

**The fault.** `strokeSlots.ts#planPatch` chooses where an edit's segments go in the graphics buffers. Where a spot is too full it
lays a stretch around it out again. It remembers only the last such stretch. When a third full spot's stretch grows left past the second,
it can stop halfway into the first. The two then overlap, and a segment of the later one starts inside the earlier one and ends past it.
`rendererStrokes.ts#staged` puts that in an array made for the earlier one: `RangeError: offset is out of bounds`, thrown inside
`setNetwork` after the edit is in the shared arrays and before the old simplified copies go. Straight lines follow (section 2).
It takes three full spots in one network, so many edits in one go, and buffers a long session has filled up. It also explains real
track missing with no error: where the overlap fits, the earlier stretch wipes or repeats segments.

**Invariant:** the stretches laid out again are always apart; one that reaches into another takes the whole of it.

**The change**, `planPatch` only: replace the pair holding the last stretch (`prevA`, `prevB`) by a list of all stretches, in order.
When a stretch grows left into the last on the list, it takes that one's start and removes it from the list, and looks again, until
it touches none. When it is settled it goes on the list. Nothing else changes; the plan it makes is the same whenever the old one was right.
The changed file: `artifacts/trainworld/scratch/stray-lines/strokeSlots.fixed.ts` (compare with the original; 4 places).

**No guard with it.** Catching a throw in `setNetwork` is landing 1: it is bigger than this and touches the order things are freed in.

**Test**, new `app/src/map/strokeSlots.test.ts`: random edits on a random layout, each plan written into a plain array as `staged` and the
holes do; every item lies inside its stretch, and the array then holds the new segments in order. Seed 7, 3,000 plans, sets of
200-3,200 segments, a sixteenth spare (what a simplified copy has): about 3.5 s. Model: `scratch/stray-lines/strokeSlots.test.model.ts`.

| Run (node, same seeds) | Before | After |
|---|---|---|
| seed 7, 3,000 plans, small sets, a sixteenth spare (the test) | 10 faults, first at plan 138 | 0 |
| seed 5, 14,079 plans, a quarter spare (the first find) | 8 | 0 |
| seed 5, 20,000 plans, a sixteenth spare | 40 | 0 |
| seed 21, 20,000 plans, a sixteenth spare | 54 | 0 |

**Since when:** 0.4.7 (2026-11-25), commit 55750cf6a (T-4262 stage 2). 0.4.7 (058b348af) has it. Every version since does.

**What the player will see:** no more straight lines from this. Changelog: one raw item, area as `docs/changelog-style.md` has for the map.
**Edit time:** the same work. **Track rules:** none. **Saves:** none touched, app code only.
**Done:** `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/map/strokeSlots.test.ts`, shown failing on
the old file first; `npm run test:ts --prefix trainworld/app src/map/strokeWidth.test.ts` (reads the same module's constants). One small
builder run (Sonnet).

Production files of the repair:
- trainworld/app/src/map/strokeSlots.ts#planPatch
- trainworld/app/src/map/strokeSlots.test.ts (new file)

## 1. The reports, newest first

None in the feedback inbox from 0.6 (published today 13:35). Discord after 12-28 09:48 is not saved here and was not read.

| When, where | Build, machine | Picture | Stays? | Kind |
|---|---|---|---|---|
| 12-29 inbox 1798583587-8ceaebc3 | 0.5.2.1, Android Chrome, Adreno 830, zoom 11.2, Level | track in broken fragments; no long lines; `picture 0x` | reload doesn't help | B |
| 12-27 Discord, Jakarta (bug-reports 1586714703806332948) | 0.5.2 or 0.5.2.1 by date, desktop, chip unknown | dozens of thin grey lines between unrelated stations, coloured lines right; "Calculating trips here" | gone after a refresh | A |
| 12-26 Discord, Lausanne (screenshots 1586294523187695706) | 0.5.1.x by date, desktop, chip unknown, Profit | about 35 straight lines on the track, real track missing at their ends | not said | A |
| 12-21 inbox 1797880459-4a815cdb | 0.5 beta, Adreno 650 | spike clouds cut at tile edges | with the view | B (T-7408) |
| 12-21 Discord prize_preference; 12-20 inbox 1797861353-76ff7d81 | 0.5 beta; phone; RX 6600 XT | spikes at balloon loops and widths | with the view | fixed, T-7254 |
| **12-19 inbox 1797726030-fce773d0, Manila** | 0.5.0.4 (mxuhvinv), Edge, AMD Radeon on D3D11, context never lost | long lines between unrelated places, on lines **and** track; other ones at each zoom; "disappear when I zoom in close" | stays over minutes | **A, with a page error** |
| 11-28 pugl, Poland; 11-27 T-4400 | 0.4.x, Firefox on Windows | as A | until reload | A, one cause fixed (T-4401) |
| 11-16 T-3481, 11-11 T-3150 | - | long lines, width NaN on the globe | - | fixed |

So two live faults. **A**: long straight lines between real, unrelated places, on desktops, zoomed out. **B**: fragments and
spikes on Adreno phones. Track not drawn at all (T-7650, T-8092) is a third and has no stray lines in it.
12-24 1798132095 (Hong Kong, two selected lines straight from stop to stop) is unsettled and may be by design.

## 2. Cause of A

**The mechanism (high confidence).** Each stroke the card draws carries both its ends, so stale or misplaced entries can lose
or repeat a piece but cannot join two far places. Only one step joins pieces: the simplified copy drawn when zoomed out
(`strokeLod.ts#simplifiedLater`, by `significance`). When the significance belongs to one network and the arrays to the next,
a piece's start is dropped and the merged segment runs to another piece's end. That gives exactly what the pictures show: real
ends, real track missing there, different lines at each zoom (a copy per zoom), none zoomed in (no copy), gone after reload.

**A real fault in the code.** `NetworkRenderer.setNetwork` first writes the edit into the arrays shared with the drawn network
(`netIn`), and only some 70 lines later carries or drops the copies made from the old contents (`carryLod`, `dropLodOf`).
Anything thrown between leaves the old significance over new arrays, and each zoom then makes a bad copy from it. Nothing
catches it (`main.ts` `client.onState`), nothing counts it. It heals only when a later edit happens to upload whole, or by reload.

**Did it happen to players?** The Manila report carries `page error: RangeError: offset is out of bounds (... StartLogo-*.js)`,
182 s before it was sent. That text is a typed array's `set`, and that file holds the map drawing code. Likely the same event,
not proven: the error names a minified function, the 0.5.0.4 bundle is not kept here, and which `set` overran is unknown. The
Jakarta and Lausanne reports came by Discord, with no diagnostics. Overall: about two in three that A is a throw in `setNetwork`; nearly sure that it is a bad copy.

**Tried here.** In node, with the game's own functions: an edit written in as `netIn` does, then nothing carried or dropped (as
after a throw), then the next zoom's copy made. 304 of 400 edits gave stray joins, 14 on average and at most 28, in networks of
200 pieces; none before the edit. In a browser it was **not** shown: one run (4 lines, NYC, copies forced, 3 zooms, no strays)
had its test edit refused, so nothing was thrown, and the repeat got no core within 15 minutes. What overran is not reproduced.

**Ruled out.** The carry itself: 40,300 random edits in node (`strokeRuns`, `StrokeSender.post`, `planStrokes`,
`patchSignificance`, `patchSimplified`), each compared with a copy made whole: 0 differ, 0 strays. By reading: a timer job
outliving an edit (guarded by `lodOf.get(s) !== st`), a staged network dropped or overtaken (serials differ, whole upload).

| Possible cause | Would it look like A? | The one measurement that tells |
|---|---|---|
| copy made from stale significance | yes | pieces' starts missing from the copy (`strayJoins`, below) |
| stale or half-written buffers, wrong index range | no: pieces missing or doubled | `checkStrokes` readback, already in the report |
| two drawings reading different contents (gathered buffer) | no: whole pieces only | same |
| lost context | no; A's report had none lost | lost/restored counts, already in the report |
| NaN or zero-length piece | single spikes or a vanished piece (T-3481) | NaN scan of `seg` |
| phone chip works the corner out twice, differently | B: cut at tile edges | spikes go with `invariant gl_Position` |
| too large numbers for the chip | wobble everywhere, not joins | - |

Reading corners back from the card (transform feedback) is not worth building: A is wrong before the card sees it, and B
appears only in the tile pass, which a readback doesn't run.

## 3. Landing 1: no copy joins two pieces, and a stopped network is taken again

**Invariant:** every place where a stroke set breaks (`runBreak`) starts a segment in each simplified copy of it.
Nothing simpler works: fixing the order in `setNetwork` alone closes the one path we know, and the trigger isn't proven.

- `strokeLod.ts`: new `strayJoins(s, first, from, to)`: how many breaks between `from` and `to` have no merged segment starting
  there. It reads `runBreak`, so the rule stays in one place.
- `rendererStrokes.ts#workBand`: a last phase runs it in the same 8 ms slices before the copy is kept. Strays: the copy is not kept.
- `rendererStrokes.ts#carryLod`: a carried copy is drawn at once, as now, and checked in slices from the next task (new
  `checkCarried`, guarded like `workLod`), so the edit's own frame gets nothing added.
- **Mending**, new `NetworkRenderer.mendStrokes(set, why)`: `setNetwork(this.net)`. Handed its own network, it already takes the
  whole-upload path and drops every copy. The second time in one page, `strokeCheck.wholeOnly = true` as well, the existing
  way of drawing without copies (slower zoomed out on big networks, right picture).
- `renderer.ts#setNetwork`: its body moves to `takeNetwork`. If that throws, `setNetwork` forgets both stroke sets and their
  copies (the lines `restore` has for this, shared as one helper `forgetStrokes`) and runs it once more, which is then a whole
  upload. A second throw goes on as today. `takeNetwork` keeps the name of the step it is in (`guard`, `marks`, `widths`,
  `track`, `lines`, `copies`, `tables`), so the count says where it stopped.
- `crashCount.ts`: one new signal `strokesMended`, sent like `demandRecovered`: at most one a page. Lines:
  `stray strokes in a track copy, made` / `..., carried`, and `network not drawn at widths: RangeError: offset is out of bounds`.
- `overlay.ts#report` (the "map" line of a problem report), one part more: `copies: track made, lines carried over 12 edits, 0
  stray joins; mended 1 (carried)`. The check is run there on the copies in view, so a report says at once if it was A.

**Cost.** Measured here on 600,000 segments (more than all-Japan's sets): about 20 ms a copy, in 8 ms slices outside
the frame, beside 103 ms to work out the significance. A typical game: under 2 ms. No memory. Nothing is added to a small game, which has no copies.

**What is sent by itself.** The build, one line with numbers and paths taken out, phone or computer: what the privacy page
already says for a failure, "also if the game then reopens by itself". No new promise. The graphics chip, the zoom or the
browser would go beyond it and need Anita's yes and a new sentence there. Not needed for A, which is not the chip's doing, and
for B the problem report has the chip. No pictures, no saves.

**What the player will see.** Wrong lines last a fraction of a second after an edit, then the map is right, with no reload. Made
copies are never shown wrong. No text, no button.

**Readers** (grep, 2027-01-01)
- `setNetwork`: main.ts:511, main.ts:1167, renderer.ts:1348 (`restore`), ui/StartLogo.tsx:45. All keep the name and get the retry.
- `lodOf`: renderer.ts:378, 804, 1319; rendererStrokes.ts; checks/t4509-zoom-edits.mjs:35, 44; checks/t7650-lost-strokes.mjs:36.
- `carryLod`, `dropLodOf`: renderer.ts:823, 825; rendererStrokes.ts:504, 512. `lodCarried`: renderer.ts:367, 821; rendererStrokes.ts.
- `wholeOnly`: strokeCheck.ts (owner), rendererStrokes.ts:510, overlay.ts:294, strokeCheck.test.ts, checks/t7650-lost-strokes.mjs.
- `runBreak`: strokeLod.ts, bandConstants.test.ts:4. `overlay.report`: ui/FeedbackPanel.tsx:84.

**Edit time.** No whole-world scan in a loop, no cache skipped, nothing per preview. One pass over the set per edit while zoomed
out, sliced, after the frame. `edit-work.mjs` must show no change in the edit's own work.
**Derived state.** One counter of edits a copy was carried through, on `StrokeLodState`, for the report; 0 when made, copied by `carryLod`.
**Track rules.** 0 rows added, 0 removed.

**Tests**
- New `strokeLod.test.ts`: a sound copy has 0 strays; the last network's significance over an edit's arrays has some; the sliced
  check agrees with the whole one. Model: `artifacts/trainworld/scratch/stray-lines/fuzz.test.ts` (a few seeds, under a second).
- `checks/t7650-lost-strokes.mjs`, which already forces copies on a small NYC game: two steps more. (1) `guard.setNetwork` throws
  once during an edit: afterwards 0 strays at two zooms, the edit is drawn, one count line with its step. (2) A carried copy's
  `first` loses an entry: mended within a second; a second time: `wholeOnly`. About 20 s more. Start from `artifacts/trainworld/scratch/stray-lines/throw.mjs` (its throw was never reached: the edit must be one the game accepts).
- `crashCount`'s existing test takes the new lines: numbers and paths gone.
- Stop if `npm run test:ts` or the smoke check differs from master, or `mendStrokes` runs in any check that doesn't force it: that is fault A
  caught in the act. Report the step and the edit.

**Done:** `npm run check --prefix trainworld/app`; the two test files by `npm run test:ts --prefix trainworld/app <file>`;
`node trainworld/checks/t7650-lost-strokes.mjs <own Vite>`; `edit-work.mjs <tree> --saves typical`, then `big`;
`node trainworld/checks/gates.mjs --change fix`. Changelog: one raw item. One builder run (Opus: the order inside `setNetwork` is delicate).

## Production files

- trainworld/app/src/map/strokeLod.ts#strayJoins (new function)
- trainworld/app/src/map/strokeLod.test.ts (new file)
- trainworld/app/src/map/rendererStrokes.ts#workBand#carryLod#checkCarried (`checkCarried` new)
- trainworld/app/src/map/rendererParts.ts#StrokeLodState
- trainworld/app/src/map/renderer.ts#setNetwork#takeNetwork#mendStrokes#forgetStrokes#restore (`takeNetwork`, `mendStrokes`, `forgetStrokes` new)
- trainworld/app/src/map/overlay.ts#report
- trainworld/app/src/game/crashCount.ts#strokesMended (new signal)
- trainworld/checks/t7650-lost-strokes.mjs
- trainworld/checks/INDEX.md
- trainworld/docs/architecture.md

## Deletes

Nothing is replaced. The lines of `restore` that forget strokes move into `forgetStrokes`.

## 4. Landing 2, a task of its own: phones (B)

`invariant gl_Position;` in `strokeShaders.ts#STROKE_VS`, the step T-7408 named for spikes that remain, and they did (Adreno 830, 0.5.2.1).
It makes the phone's two passes work a corner out the same way. Unproven, and can't be seen here; cost at most a few percent of a
stroke draw. The report's `picture 0x` also says that phone drew without the smoothed picture: read why in `StrokeCache` first.
File: `trainworld/app/src/map/strokeShaders.ts#STROKE_VS`. Test: the shader compiles and a NYC picture is the same before and after.

## 5. After landing 1

The counts name the step that throws. Then fix that `set` and keep the check. No counts and no reports in three weeks: close A.

## Not asked for

- A count of every uncaught page error, same form and limits, would have shown the Manila error on 12-19. Worth its own task.
- Keep each published bundle's source maps in `artifacts/trainworld/publish/`, so a page error in a report can be read.

VERDICT: build landing 1 now; landing 2 as its own small task.
