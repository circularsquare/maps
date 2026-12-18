# T-6967 plan: a high speed line always shows its white centre, a third of its drawn width

**Call made mid-build, 12-18 10:14 (orchestrator, to t6967):** Anita clarified the model (12-18 ~10:20, now at the top of notes/T-6967-plan.md): 'my intentoin is that like we basically treat the line and its white center stroke as a unit and theyer just drawn as if theyre like one stroke'. So drop the separate post-colour white pass (u_white_pass, WHITE_ONLY, strokePasses/whiteLaneMode as a pass): each high speed stroke paints its white third inside its own fragment, in the same draw as its colour, at HSR_WHITE_SHARE (1/3) of that stroke's drawn colour width, with no fade and no floor, in every form (Line, Traffic, ribbons, station boxes, muted, selected, crowded, planned). Where another line's stroke is drawn on top, it covers that line's colour and white together; the white never shows over another line. Keep everything else you did: HSR_WHITE_SHARE as the one owner, trafficStripe, lineStripeFade and u_hsr.w deleted, FAST_CORE replaced, T-6968's bare track parity (grey middle half width in both views). Keep the invariant test, rewritten for the in-stroke white. Redo both zoom sweep sheets (Line and Traffic, 14 to 18 every 0.2, Leeds Swan St and Edward St, Berlin ribbon and planned line), and add one frame where two different lines overlap on a wide piece to show the top line covering the other's white. Then typecheck, the tests, shader-varyings, gates, and report.

**Call made mid-build, 12-18 10:26 (orchestrator, to t6967):** Opus visual review of your in-stroke build: artifacts/trainworld/claude-reviews/t6967-visual2.md (FIX - 6). Note the brief's line 15 ('the high speed line's white shows over the other line') is superseded by her rule at the top of the plan: a line on top covers both colour and white. Do: (a) finding 3, dotted white inside the Swan St box at Leeds Line z14.4-15.4: the white must read as a continuous stripe, never dotted; fix the cause. (b) finding 5: at Leeds Regent St z17.5 Traffic view the blue line shows a white middle about two thirds wide; say whether that line is high speed and whether the white is the stripe or the gap between two parted tracks; if it is white on a line that isn't high speed, or more than a third on one that is, fix it. (c) findings 2 and 4 (the ribbon's red line coming and going between frames 0.2 apart; Line view width dipping 8 to 5 px between z16.4 and z17.0): shoot the same frames on the build before your change (8800 serves it; a handful of screenshots only, no sweep there) and say for each whether it is new; fix only what your change caused, and report the rest as older. (d) finding 1: below about 2 px of drawn width the white third is sub-pixel; say what a player sees there (a lighter centre, or nothing) and leave it if it follows from the 1/3 rule. (e) new shots at z17 or higher: two different lines overlapping on a wide piece (show the top line covering the other's white), and bare track (no line) in Line and Traffic view for T-6968. Update both sheets in artifacts/trainworld/scratch/t6967/, add a before/after sheet for (c), rerun typecheck, tests, shader-varyings, gates, and report.

**Call made mid-build, 12-18 10:29 (orchestrator, to t6967):** Pause from the orchestrator: Anita wants to discuss the high speed look more before anything else changes. Finish only the step you are on, make no further changes, and report where the tree stands (what the current build draws, and the findings you have checked so far) with Fate: left: waiting on her decision about the high speed look.

**Call made mid-build, 12-18 10:31 (orchestrator, to t6967):** Anita: continue the high speed look, land it and put it on 8800 so we look at the same thing. Keep the in-stroke model. Fix finding 5 (parted double-track rails in Traffic view inside boxes each painting their own white on top of the box gap: no white on parted rails where the gap already shows between them; one white third per line, never three) and finding 3 (dotted white in thin ribbons inside boxes: make it read as a continuous stripe or, below the width where it can't, a steady lighter centre, never dots). Then shoot (e): a z17+ frame with two lines overlapping on a wide piece, and bare track alone in Line and Traffic view; and (c): the same frames for findings 2 and 4 on 8800 (a handful of shots, no sweep), saying for each whether it is new. Fix only what your change caused. Redo both sheets, rerun typecheck, tests, shader-varyings, gates, report with Fate: done.

**Her call, 12-18 ~10:20, overrides the white pass below:** "my intentoin is that like we basically treat the line and
its white center stroke as a unit and theyer just drawn as if theyre like one stroke". So each high speed stroke paints
its white third in the same draw as its colour (inside the stroke, as today's wire does), at 1/3 of that stroke's drawn
width, with no fade and no floor. Where another line's stroke is drawn on top, it covers colour and white together;
the white never shows over another line. No separate post-colour white pass.

Written 12-18 against master dd8390892 (8800 serves 34d2ef4fa, which has T-6900's 33dbd4463). Read only; nothing run.
Paths under `trainworld/app/src/` unless they say otherwise. T-6968 (bare track's grey middle in Traffic view) is folded
into this landing: notes/T-6968-plan.md.

Her words, 12-18: "why is it possible for it to look completely filled with no white line? the white line should just
be drawn as a constant fraction of the line width however it is displayed"; and on Traffic view: "i want the white
center to remain like 1/3 the width of the line as displayed always." Her pictures (Pictures/Screenshots 12-18 09:13-09:24):
the Swan St approach is one solid blue band with a faint dotted hairline (091839), and Traffic bands are solid.

## What draws the white today, and where it is missing
The white is painted inside each stroke's own colour (`STROKE_VS` wire block, `STROKE_FS` `wire`), 11% of the line's
one-track width (`WIRE_SHARE`), at least 0.7 px, faded to nothing below 3-5 px of width (`HSR_STRIPE_PX`). Gone or
near-invisible in:
- **Every Line view form:** 11% of 10.6 px is a 1.2 px line, which on screen reads as the dotted hairline in her picture.
- **Bands, station boxes, muted lines, far out:** the drawn width is under 5 px, so the fade takes the white away
  (a ribbon slot about 5 px; the box pass caps a line at 0.3 of the box's white, `TRACK_IN_BOX`).
- **Traffic view:** a different marking (`trafficStripe`, 36%), never on a ribbon band (`!shared`), never on crowded
  bands (`late`), never once the lanes part (modes 2 and 3 have none; mode 1 draws a line-coloured hairline).
- **Overdraw:** the white belongs to its stroke, so any later stroke of the same line over it hides it: a per-track row
  beside its neighbour on a four-track piece (Swan St), Traffic's tracks over their riders' band.

## Why the earlier fixes didn't hold
- T-1097 (10-23) drew the light centre only on strokes 3 px wide and up: the fade that still removes it in boxes and bands.
- T-6164 / T-6176 (12-11, 12-16) gave ribbon bands no stripe ("the gap between bands is the stripe"): bands lost it.
- T-6900 step 1 (5cfe45175) made Line and Traffic one 36% rule, but kept `!shared`, modes 0-1 only and the fade.
- T-6900 row C (33dbd4463) swapped Line view to the tram wire, 11% with a floor and the fade, inside each stroke; Traffic
  kept its own stripe. Each test checked one form's own formula, never "white present in every form".
Common cause: the white is worked out separately in each branch and painted inside strokes that others paint over.

## Simplest model and invariant
- **Invariant:** wherever a high speed line is drawn, in Line or Traffic view, at any zoom, alone, in a ribbon, through a
  station box, muted, selected or crowded, its white centre is `HSR_WHITE_SHARE` (1/3) of the drawn width of the stroke
  that spans the line there, centred on it, and nothing is painted over it. Where the see-through gap between a
  double's two tracks is wider, the gap is the white (T-6900's I-B, unchanged).
- **One owner:** `strokeWidth.ts` `HSR_WHITE_SHARE = 1/3`. The shader and the diagram read it.
- **Own pass, after the colour:** the white is drawn in a white pass right after each colour pass of the lines (the
  casing pass's pattern turned around: every casing before any colour, every colour before any white). The pass draws
  the one stroke that spans the line: lane mode 0, or mode 1 (the riders' band) where Traffic's lanes have parted.
  So no stroke, track or neighbouring row can cover it, and no form needs its own branch.
- **"Drawn width"** is the stroke's colour width in that pass, `cw` in `STROKE_VS` (casing and the smoothed edge left
  out), so a double's band before its tracks part is blue, white, blue in thirds; a ribbon slot, a box-capped line, a
  muted or selected line, a Traffic riders' band all take their own width.
- **No fade, no floor:** below a pixel the white is drawn a pixel wide and that much fainter, the rule every stroke
  already follows (ui-map "A stroke thinner than a device pixel"), so its share stays a third at every size.
- **Why nothing simpler works:** raising the share alone leaves the fade, the Traffic gaps and the overdraw; keeping
  the white inside each stroke means Traffic's tracks (drawn after their band) and neighbouring rows cover it, and any
  fix there is one more branch per form. A per-track wire (one white line on each track, the tram's way) was weighed:
  it puts two white lines on one band from about zoom 16.3 to 17.9 at Leeds, against her 12-17 "a wide thing with a
  white stroke on top".
- **Track rules:** 0 rows added, 0 removed (her 12-17: no rule rows for how a thing is drawn). R38 untouched.

## Changes
- **strokeWidth.ts:** `HSR_WHITE_SHARE` (1/3), comment: her 12-18 rule; header line says it owns the white too.
- **rendererShaders.ts `STROKE_VS`:** new `uniform int u_white_pass`. In the white pass: a stroke that is not a built
  high speed line (or is blueprint, placement, the ghost, casing, `full`) goes off screen, as hidden strokes do; so
  does any lane mode other than the spanning one. Otherwise half width `HSR_WHITE_SHARE / 2 * cw`, offset 0, colour
  `u_wire`, and a new `WHITE_ONLY` bit in `v_stroke_flags` (no new varying, T-6829). In the colour pass: high speed
  lines paint no white (drop `builtLine && hsr` from the wire condition; tram wires unchanged) and no stripe
  (`trafficStripe` and the `u_kind == 1` arm of `hs` go; the stripe branch keeps bare track, blueprint lines, the ghost).
  `late` bands now get the white (the pass sizes it from the band's colour width, not its red edges).
- **rendererShaders.ts `STROKE_FS`:** `WHITE_ONLY` paints only the white: colour `v_wire.rgb`, alpha its coverage times
  the stroke's alpha, the LINE_GAP clip and round caps as now (the T-4246 spur rule kept). Coverage: below a pixel of
  width, one pixel at that opacity; above, the antialiased band. No half-pixel floor at any width.
- **rendererParts.ts:** new pure `strokePasses(kind, cap, sel, fullPass)` returning today's pass list from
  `strokeDraws`' `stroke` plus a white pass after each colour pass when kind is 1 (box pass and selected pass included).
  Delete `lineStripeFade`. `HSR_STRIPE_PX` stays (bare track's stripe and tram wires).
- **rendererDraw.ts `strokeDraws` `stroke`:** passes from `strokePasses`; the white pass sets `u_white_pass`, draws in
  "all" and "over" phases (never "under", T-5198's order), and in band look draws mode 1 once lanes are apart, also
  through boxes. `strokeUniforms`: `u_white_pass` 0; `u_hsr` loses its fourth part.
- **renderer.ts:** `u_white_pass` in `strokeU`'s uniform list.
- **diagram/draw.ts:** `FAST_CORE` goes; the stripe reads `HSR_WHITE_SHARE` (0.34 to 1/3, same look).
- **docs/ui-map.md** "High-speed track": the rule in two sentences (a third of the drawn width, in its own pass after
  the colour, every view and form; the gap takes over once wider). **DECISIONS.md** Map: her 12-18 rule; reverses row C's
  11% wire and the 3-5 px fade for lines.
- **Changelog:** one item, area map, `--fix`: "High speed lines always show their white centre line, a third of the
  line's width, in Line and Traffic view, in bundles and through stations."

## Readers, from a search (owner in brackets)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| line white (wire) | rendererShaders.ts:604-617, :702-708; strokeWidth.test.ts:35-43, :156-157, :172-174, :194-206 | strokeWidth.ts `HSR_WHITE_SHARE` (new) |
| Traffic stripe | rendererShaders.ts:424-425, :590-592, :596-599 | deleted for lines; bare track keeps `STRIPE_SHARE` |
| `u_hsr` | rendererDraw.ts:204; rendererShaders.ts:229, :433, :591, :607; strokeWidth.test.ts:59, :77; bandConstants.test.ts:190 | rendererDraw.ts `strokeUniforms` |
| fade | rendererParts.ts:31, :87; rendererDraw.ts:24, :204; strokeWidth.test.ts:10, :77, :172, :194-205 | rendererParts.ts `HSR_STRIPE_PX` |
| diagram stripe | diagram/draw.ts:23-24, :778-782 | strokeWidth.ts |
| pass list | rendererDraw.ts:265-285; unchanged: ghostPass :441-447, pickBand :369-387 | rendererParts.ts `strokePasses` (new) |
| uniforms, flags | renderer.ts:427; rendererShaders.ts:149-150 | renderer.ts |
| tram wire colour | rendererDraw.ts:205; shadeTable.ts:74, :97, :112 | shadeTable.ts `tramWire` (white reuses it) |

## Deletes
- `trafficStripe`, the `u_kind == 1 ? trafficStripe` arm, and `builtLine && hsr` in the wire condition (`STROKE_VS`).
- `lineStripeFade` and `u_hsr.w`; diagram `FAST_CORE`.
- strokeWidth.test.ts's stripe-fade block (the `HSR_STRIPE_PX` width loop) and the 11% wire expectations.

## What the player will see
A high speed line has a white line down its middle a third of its width wherever it is drawn: in Line and Traffic
view, alone or bundled with other lines, through station boxes, when other lines are faded, and far out (where it
fades with the line itself, never on its own). On double track before the two tracks part the band reads blue, white,
blue in equal thirds; closer in the see-through gap between the tracks takes over as today. In Traffic view close in,
the white runs down the middle of the riders' band over the inner edges of the two tracks. The Line view white is
about three times as wide as since yesterday's update (3.5 px where it was 1.2 at zoom 16). Where two different lines
overlap on neighbouring tracks of a wide piece, one line's white now shows over the other line (it was covered).

## Not asked for (one question each)
- One line's white showing over a neighbouring line where their strokes overlap (wide pieces, before T-6592 narrows
  them): OK? I'd accept it; it marks the high speed track.
- A planned (blueprint) high speed line keeps blueprint's own stripe in the rail colour. Same white third there too?
- Idea: tram wires could move to the same white pass, so nothing covers them either (no look change).

## Edit time and derived state
- No edit-time work: render only. One more instanced draw of the line strokes per colour pass, only when the stroke
  cache redraws (camera or network change, T-1638); the vertex shader sends every non-high-speed stroke off screen first.
- Derived state: none. The white is a pure function of the stroke as drawn.

## Goals
None made less true. L1 unchanged (widths untouched). L2 and L4 unchanged.

## Production files
- trainworld/app/src/map/strokeWidth.ts#HSR_WHITE_SHARE
- trainworld/app/src/map/rendererShaders.ts#STROKE_VS#STROKE_FS
- trainworld/app/src/map/rendererParts.ts#strokePasses#lineStripeFade
- trainworld/app/src/map/rendererDraw.ts#strokeDraws#strokeUniforms
- trainworld/app/src/map/renderer.ts#strokeU (uniform list)
- trainworld/app/src/diagram/draw.ts#FAST_CORE
- trainworld/app/src/map/strokeWidth.test.ts#*; trainworld/app/src/map/bandConstants.test.ts (only if its `u_hsr` env breaks)
- trainworld/docs/ui-map.md; trainworld/DECISIONS.md
- T-6968's: rendererShaders.ts#STROKE_VS (same function), strokeWidth.test.ts.
- Overlap: T-6592 landing 2 and T-6909 edit `STROKE_VS` and strokeWidth.test.ts; T-6955 is sim only. Check
  `agent-tree.mjs list` at launch.

## Tests and done
- **strokeWidth.test.ts, the invariant loop** (the slice extended to the white pass, from the shader's own source):
  high speed line x view (Line; Traffic at the thinnest, a middle and the busiest riders) x shape (single, double at 1
  and 2.5 pitches) x alone or a 2- and 3-line ribbon slot x box cap 0 or small x muted or not x selected or not x
  crowded or not (Traffic) x every lane mode the renderer draws for that look x zoom 9-20 every 0.05. It must show:
  the white pass draws exactly one stroke there, the spanning one; its half width is exactly `HSR_WHITE_SHARE / 2` of
  that stroke's `cw`, offset 0; the colour pass paints no white and no stripe on a high speed line (no second
  marking); white plus see-through equals max(a third of `cw`, the see-through gap) (T-6900's centre check, new share).
- **Fragment coverage:** from `STROKE_FS`'s white expression, for half widths 0.05 to 6 px, the coverage summed across
  the stroke equals the white's width to 0.05 px, and is never drawn at a width of 0.
- **strokePasses:** kind 1 has a white pass after every colour pass, box and selected passes included; kinds 0 and 2 none.
- Expected values this plan changes (builder lists them): the wire expectations in the high speed middle loop and the
  island loop's "centre stripe", the stripe-fade block (deleted). Any other changed expectation: ask.
- `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/strokeWidth.test.ts
  src/map/bandConstants.test.ts`; `node trainworld/checks/shader-varyings.mjs`; gates `--change fix`.
- **Sheet (UI budget):** her Leeds save (artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save), master vs
  after, Line and Traffic view: the Swan St approach and the Edward St approach at zoom 14-18 every 0.2, Swan St with
  its station hovered (lines faded), one shot through a station box at 16.5 and 17.5; the t6900 Berlin save's ribbon
  at 15 and 16. Name any cell where a high speed line shows no white or a white not a third of its width.

## Estimate
- Similar: T-6900's first landing (+40/-38, shader) one Astra run, 15 min; T-6176b (+72/-35) 16 min; T-6900 row C's
  round with its sheet about 40 min.
- About 80 lines and the loop, plus the sheet: **about 75 min** with T-6968 folded in (alone, about 70). Builder Astra.
- **Order:** land first and alone (P1, app only, independent of T-6955's sim change). T-6592 landing 2 rebases on it:
  its spread changes `cw`, so the white follows without edits there; its loop should keep this one. Folding into
  T-6592 landing 2 would take that landing past 90 minutes.

VERDICT: simplest
