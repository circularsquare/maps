# Straight lines drawn all over the map: findings and plan

2027-01-01. Anita: "the line drawing bug where like straight lines are drawn all over the map seems to still be happening
... maybe have diagnostics catch this sort of thing and send it if a player experiences it?"

## Repair for live 0.6 (T-8752, being built; apart from everything below)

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

**What the player will see:** no more straight lines from this. Changelog: one raw item, area `track`, `fix`.
**Edit time:** the same work. **Track rules:** none. **Saves:** none touched, app code only.
**Done:** `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/map/strokeSlots.test.ts`, shown failing on
the old file first; `npm run test:ts --prefix trainworld/app src/map/strokeWidth.test.ts` (reads the same module's constants). One small
builder run (Sonnet).

Production files of the repair:
- trainworld/app/src/map/strokeSlots.ts#planPatch
- trainworld/app/src/map/strokeSlots.test.ts (new file)

## Seen in the game (2027-01-01)

ttcm's save in 0.6's code (dev server of tree `rel06`), paused, zoom 8.2, bursts of 4-11 stops added or removed on random lines.

| | 0.6 | with the changed file |
|---|---|---|
| Bursts, edits | threw at burst 11, after 80 edits | 60 bursts, 448 edits, nothing thrown |
| Wrong segments in the track's copies, zoom 8.2, 9.2, 7.2 | 4,456, 8,933, 13,371 | 0, 0, 0 |
| Picture (`artifacts/trainworld/scratch/stray-lines/`) | `proof-06-straight-lines.png`: New York to Boston, as in ttcm's | `proof-fixed-no-lines.png` |

The throw: `setNetwork` > `carryLod` > `strokes` > `slotted` > `staged`, `offset is out of bounds`. The full sets had a sixteenth spare in both
runs to get there sooner (live: a quarter); the copy that failed has a sixteenth in live too. The edits' timing differs between the runs, so
they are not the same edits one for one; the node runs are. Not run on the published, minified build.

## 1. The reports, newest first

Discord read to 01-01 17:50, its 248 pictures since 12-28 looked at too: no other A or B.

| When, where | Build, machine | Picture | Stays? | Kind |
|---|---|---|---|---|
| **01-01 14:40 Discord ttcm, New York** (general 1588643000316207265, save) | 0.6 by date | thick blue lines New York to Boston, grey strays; "too many edits at once to the route" | not said | A, seen here |
| **01-01 14:30 Discord, Tokyo** (bug-reports 1588640587639169215) | 0.6 by date, Profit | many long lines in profit colours, station dots right | not said | A |
| 12-29 inbox 1798583587-8ceaebc3 | 0.5.2.1, Android Chrome, Adreno 830, Level | broken fragments; no long lines; `picture 0x` | reload doesn't help | B |
| 12-27 Discord, Jakarta (bug-reports 1586714703806332948) | 0.5.2 or 0.5.2.1 by date, desktop | dozens of thin grey lines between unrelated stations | gone after a refresh | A |
| 12-26 Discord, Lausanne (screenshots 1586294523187695706) | 0.5.1.x by date, desktop, Profit | about 35 straight lines, real track missing at their ends | not said | A |
| 12-22 Discord, Toronto (bug-reports 1585072284429975733) | 0.5.0.x by date | "when I zoom out ... weird diagonal lines" | not said | A; `player-bugs-2026-12-23.md` thought T-7362 fixed it, which it did not |
| 12-21 inbox 1797880459-4a815cdb | 0.5 beta, Adreno 650 | spike clouds cut at tile edges | with the view | B (T-7408) |
| 12-21 Discord prize_preference; 12-20 inbox 1797861353-76ff7d81 | 0.5 beta; phone; RX 6600 XT | spikes at balloon loops and widths | with the view | fixed, T-7254 |
| **12-19 inbox 1797726030-fce773d0, Manila** | 0.5.0.4, Edge, Radeon | long lines on lines and track, other ones at each zoom; page error `offset is out of bounds` | over minutes | A, the same error |
| 11-28 pugl, Poland; 11-27 T-4400 | 0.4.x, Firefox | as A | until reload | A, T-4401's cause, fixed; this one was live by then too |
| 11-16 T-3481, 11-11 T-3150 | - | long lines, width NaN on the globe | - | fixed |

**A**: long straight lines between real, unrelated places, zoomed out. **B**: fragments and spikes on Adreno phones (T-8742).
12-24 inbox 1798132095 (Hong Kong, two selected lines straight from stop to stop) is unsettled and may be by design.

## 2. Cause of A

Zoomed out, a big network is drawn from **simplified copies** that join many short segments into one (`strokeLod.ts`, by `significance`).
`NetworkRenderer.setNetwork` first writes the edit into the arrays shared with the drawn network (`netIn`), and some 70 lines later
carries or drops the copies made from the old contents. A throw between leaves the old significance over new arrays: a piece's start is
dropped and its segment runs to another piece's end. Nothing catches it, nothing counts it. It stays until a later edit makes the copies
anew, or a reload. **What throws is `planPatch`'s overlap (the repair above).**

How sure: seen here for ttcm's save. Manila has the same error text. Tokyo, Jakarta, Lausanne and Toronto: the same picture, all on builds with
the fault, but no error line, so very likely, not proven.

**Ruled out.** The carry's own arithmetic: 40,300 random edits in node, each compared with a copy made whole, 0 differ.
**Every other typed-array `.set(` between the write and the copies**, by reading:

| Where | Can it overrun? |
|---|---|
| `rendererStrokes.ts#staged` | **yes, when two stretches overlap: the cause**, in the full sets and, with less spare room, the copies |
| `strokePost.ts` (inside `netIn`) | no: sizes checked in `planStrokes` before |
| `renderer.ts#fullValues` | no: the old length is checked, runs lie within the count |
| `slotted`'s `held.set`, `writeSegs`, `keepTexture` | no: bounded by the runs, the layout, offset 0 |
| `carryLod`: `patchSignificance`, `patchSimplified`, `bandFull` | no: covered by the 40,300 edits |
| `oneWayMarks.ts` (chevrons), `copyBands`, `chunkBoxesLater` | not settled by reading |

## 3. Landing 1 (T-8733): an edit that fails to draw is drawn again, and counted

**Is it still worth it?** With the cause fixed, a small part is. Kept: what costs nothing until something fails.

| Part of the first plan | Now | Why |
|---|---|---|
| Catch in `setNetwork`, draw once more from scratch | **keep** | any throw there ends in this same picture, whatever its cause; about 15 lines |
| One count line for it | **keep** | Anita's ask: we hear of it without a report. T-8743's `thrownLine` makes the line |
| `strayJoins`, run when a player sends a problem report | **keep** | a report then says by itself whether it was A; one small function, no cost in play |
| The same check after every copy made or carried, in slices | drop | work on every edit while zoomed out, for a cause nobody has seen since T-4401 |
| `mendStrokes`, second time `wholeOnly`, the count of carries | drop | only served that check |
| Names of the steps in `setNetwork` | drop | T-8743's function names say it |

**What this gives up:** wrong lines from an unknown cause that throws nothing are not noticed by themselves, only in a report.
If such a report comes (stray joins, and no page error), build the dropped check then.

**Invariant:** after `setNetwork`, no simplified copy is left from the network before it unless it was carried to this one, also when something threw.
Changing the order alone doesn't do it: `carryLod` needs the old copies until the end.

- `renderer.ts#setNetwork`: its body moves, unchanged, to `takeNetwork`. `setNetwork` keeps the two sets it had and calls it in a `try`.
  In the `catch`: for each of the two sets it had and the two it has now, `dropLodOf` and every `del()` of its `res` (deleting twice is harmless);
  `track` and `lines` to null; count it; call `takeNetwork` once more. `this.net` is the new network by then, so that is a whole upload.
  Old buffers go before new ones are made, so no double memory on a phone. A second throw goes on as today, and T-8743 counts it.
- **Not** `restore`'s lines: those forget without freeing, as its context is lost. Here the context lives.
- Callers need nothing: each goes on to its own next steps, which set the demand widths and fill again.
- Not mended: a throw inside `netIn` itself (it runs once per network). Its writes are bounded (table above), and it is counted.
- `crashCount.ts`: one signal `strokesMended` and its effect, like `demandRecovered`, at most one a page:
  `thrownLine("network not drawn", err)`. Within the privacy page as it stands; no chip, zoom, browser, picture or save.
- `strokeLod.ts`: new `strayJoins(s, first)`: how many breaks between pieces (`runBreak`, the one owner of that rule) have no merged segment starting there.
- `overlay.ts#report`: one part more, `copies: 0 stray joins (track), 0 (lines)`, of the copies in view; `copies: none` when drawn whole.

**Order:** after T-8752 and T-8743 (it needs `thrownLine`, and both change `crashCount.ts`).
**What the player sees:** an edit whose drawing fails comes out right a moment later. No text, no button. Changelog: none, or one raw item, area `track`.
**Edit time:** a `try` around the same work. **Derived state:** none new. **Track rules:** 0 added, 0 removed.
**Cost of `strayJoins`:** about 20 ms on 600,000 segments [measured], only when a report is made.

**Readers** (grep, 2027-01-01)
- `setNetwork`: main.ts:511, main.ts:1167, `renderer.ts#restore`, ui/StartLogo.tsx:45. All keep the name.
- `dropLodOf`: renderer.ts, rendererStrokes.ts. `runBreak`: strokeLod.ts, bandConstants.test.ts.
- `overlay.report`: ui/FeedbackPanel.tsx:84, and **checks/t7650-lost-strokes.mjs:155, whose pattern matches the line's exact tail: change it with the new part.**
- `lodOf`: checks/t4509-zoom-edits.mjs, checks/t7650-lost-strokes.mjs; unchanged.

**Tests**
- New `app/src/map/strokeLod.test.ts`: a sound copy has 0 stray joins; the last network's significance over an edit's arrays has some. Model:
  `artifacts/trainworld/scratch/stray-lines/thrown.test.ts`, a few seeds.
- `checks/t7650-lost-strokes.mjs`, on its small New York game with copies forced: an edit while `guard.setNetwork` throws once (before the sets are
  replaced), then one while `lodOf.get` throws once (after). Each time: the edit is drawn, 0 stray joins at two zooms, no WebGL error, one count line in
  all. Use an edit the game accepts: `toggleStop` on a line's last stop. About 20 s more.
- `crashCount`'s test takes the new line.

**Docs:** `docs/architecture.md`, "Patches" and "Drawing and picking". **Budget:** "App logic", by `edit-work.mjs`.
**Done:**
- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/map/strokeLod.test.ts`, and the same for crashCount's test
- `node trainworld/checks/t7650-lost-strokes.mjs <own Vite>`, and `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `big`.
  Master's results for both are not known here: run them on master first
- `node trainworld/checks/gates.mjs --change fix`

One builder run (Opus: what is freed, and when, is delicate).

## Production files

- trainworld/app/src/map/renderer.ts#setNetwork#takeNetwork (`takeNetwork` new)
- trainworld/app/src/map/strokeLod.ts#strayJoins (new function)
- trainworld/app/src/map/strokeLod.test.ts (new file)
- trainworld/app/src/map/overlay.ts#report
- trainworld/app/src/game/crashCount.ts#strokesMended (new signal)
- trainworld/checks/t7650-lost-strokes.mjs
- trainworld/checks/INDEX.md
- trainworld/docs/architecture.md

## Deletes

Nothing is replaced.

## 4. Phones (B), T-8742

Not helped by any of this. `invariant gl_Position;` in `strokeShaders.ts#STROKE_VS`, the step T-7408 named for spikes that remain: it makes a
phone's two passes work a corner out the same way. Unproven, and can't be seen here. The report's `picture 0x` also says that phone drew without
the smoothed picture: read why in `StrokeCache` first. Test: the shader compiles, and a New York picture is the same before and after.

## 5. Afterwards

No new report of A and no `network not drawn` count in three weeks after the repair is live: close A.

VERDICT: release T-8752; build landing 1 as cut down here, after T-8743; T-8742 on its own.
