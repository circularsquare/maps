# T-6998 plan: Line and Traffic view share one width rule

**Call made mid-build, 12-18 (orchestrator, to p6998):** the pale riders band question is already settled (ask a-2026-12-17-72, her 12-17 "i dont know what a riders band is. ive never seen one.", settled as unchanged): keep the band, as an on-purpose `VIEW_DIFFERENCES` entry; landing 2 waits on nothing.

**Call made mid-build, 12-18 14:23 (orchestrator, to t6998):** Opus visual review: artifacts/trainworld/claude-reviews/t6998-visual.md (FIX - 1). Finding 1 is a real fault this landing adds: where a double enters a station box, the line outside is now single-track wide while inside the box it is still double width, so a solid wedge flares or the line pinches at the box edge (frames named in the review). Inside and outside the box should follow the same width rule, with no step at the edge. The Traffic z16.2-16.4 jump it names is on master too and is landing 2's. Fix it, reshoot those spots master beside after, rerun tests and report.

**Call made mid-build, 12-18 14:32 (orchestrator, answering t6998's question 1):** Orchestrator: option A. Accept the crossover / Y-split W vs W+G step at z15-16.4 for Landing 1 and say so in your report (where, which zooms, crop paths). The sim-side fix (polylines.rs stroke_groups pairing across crossover and Y-split windows) goes with T-7008, which already changes that pairing; I'm adding it to T-7008's Context, so don't touch polylines.rs here. Vicar Lane's grey wedge is already on master after T-7004: name it in your report as a master finding with the crop, don't fix it here. Then shoot the missing sweep (Berlin, muted, planned, Merrion St) against true master 50f29acb6 or newer, finish FIX-1's other parts if any, run your checks, and report. Question: "Opus Finding 1 is NOT caused by station boxes: plain doubles entering boxes with no crossover (Marcelo Bielsa Way, Kirkgate in nyroad-line-z16.0) are clean with no wedge or pinch. Zooming to z17.8 (scratch/t6998/debug-edward.png, debug-lady.png, debug-vicar.png) and 3x crops (crop-edward-16.0.png, crop-lady-15.4.png, crop-vicar-16.4.png) show the real causes: (1) Edward St (nyroad-line z15.6-16.4, swan-line z16.4 blue blob) has an X-crossover just outside the box, and Lady Lane (nyroad-line z15.2-15.4) has a Y-split just outside the box; on both, the sim emits two per-track strokes (lane=0, ea"

**Call made mid-build, 12-18 17:59 (orchestrator, to t6998):** Review findings: C:\Users\anita\projects\maps\artifacts\trainworld\claude-reviews\t6998-l2-review.md (PASS WITH FIXES). Mid-build call on its PLAN CHANGE (finding 2), orchestrator 17: take the smaller rule, linesApart = lanes.t > 0, the same in both views. Take findings 3 and 4 too: fold the duplicate 'traffic' lane look into 'line', and give the pale band one fade path. Her words today on this code: 'lets try to keep this drawing code simpel and reuse things where possible'. Then finding 5 and the nits. Re-shoot the Leeds sweeps with master and your tree at the same dpr, after trips finish calculating, plus one frame of bare track crossing a line at about z14-16. Run your tests and report what you reused and what you removed. As always: ask before you change a test's expected result, loosen a check or change a rule; fix everything else and carry on.

**Call made mid-build, 12-18 18:15 (orchestrator, to t6998):** Visual review: C:\Users\anita\projects\maps\artifacts\trainworld\claude-reviews\t6998-l2-visual2.md, FAIL: Line view differs from master at z14.8-16.2 (a red/orange band on the high-speed line, clearest at z15.4 and z15.6 in l2-sheet-swan-line.png). The cause is linesApart = lanes.t > 0, which I asked for in my last note. Mid-build call, orchestrator 17, reversing that one: restore master's linesApart in rendererDraw.ts exactly (the G >= narrowest Line-view term included), since the plan keeps Line view unchanged. Keep the other folds. Then re-shoot the Swan and New York Road Line rows against master at the same dpr for z14-18, plus the z16.40-16.70 fade strip and one real frame of bare track crossing a line next to master's. Run your tests and report. As always: ask before you change a test's expected result, loosen a check or change a rule.

Written 12-18 against master 4e9adaa37, planning around T-6967 plan 2 (tree t6967b, lands first). Read only; nothing
run. Paths under `trainworld/app/src/map/`. Her words 12-18: "i think it would be good to file and streamline all of
these but im not totally sure. we should also make sure that in the future we don't re-diverge these accidentally".
Survey: artifacts/trainworld/review/line-widths-line-vs-traffic.md. T-6592 landing 2 folds in as landing 1 here.

## 1. Each difference: accident or on purpose (from history)
| Survey row | Verdict | Commit, why |
|---|---|---|
| Lone line by zoom (riders) | on purpose | 2e68cb86a (T-3580, 11-17) on T-084: Traffic width is riders |
| Trams 60% vs riders | on purpose | 7af5d7aa1 (T-5464, 12-05): a Traffic tram fills its riders' slot |
| Ribbon widths | on purpose | T-1799 stage 2 (10-29): each band its riders' width |
| Two-line widening | on purpose | 978abde6e (T-6176, 12-16), plan: Traffic unchanged; its ribbon lines are never narrowed, so nothing to make up |
| Which lines form a ribbon | on purpose | f315026cd (T-6238, 12-13), plan: "riders' widths don't follow a line's pitch"; fitted once from riders |
| Ribbons unfolding close in | accident | 33dbd4463 (T-6900, 12-18): fold end tied to the narrowest line, selection and box cap in Line view only, because only Line lines parted by their own width; Traffic left for T-6909 |
| Double parting: track width | accident | Traffic `tk` = 1 since 2e68cb86a (meant: riders not scaled by track count); Line view's ease from W came with 33dbd4463 |
| Double parting: pale band | on purpose | d931dcf02 (10-19, her "tracks over the traffic width"); her 12-14 removal was Line view only (notes/line-width-changes-2026-12-14.md: "Traffic view stays as is: its band shows riders"); kept, a-2026-12-17-72 |
| Single track close in | on purpose (same band) | Line narrows since 33dbd4463; Traffic's band under one track is the riders band, kept |
| Single into double platform | accident | 33dbd4463 gave the per-end spacing (`lv`) to Line view only |
| Planned lines in Traffic | accident | 232ebc5d8 (T-6112, 12-10) put the blueprint ease after the older Traffic short-circuit in `tk` |
| Muted close in | accident | mute was only in the one-stroke width (T-2058, 11-03); 33dbd4463 brought it to Line's parted tracks only |
| Selected close in | accident | 33dbd4463 fades the extra in Line view only; Traffic's band adds it since d931dcf02 |
| Crowded stretches | on purpose | T-819, T-1284, T-2184 |

Summary: 7 on purpose (the pale band covers two rows), 6 accidents (5 rows plus the track-width half of "double
parting"), none open. The survey's accident 8 (ribbon fitted once) was a written choice in T-6238's plan: on purpose.
The five 33dbd4463 accidents share one cause: T-6900 moved Line view lines to one stroke that opens a see-through gap
(`LINE_GAP`) and kept Traffic on the older per-track lane modes until her T-6909 call.

## 2. Model
- **Invariant:** a built line stroke's every width (W, its ease to track size, mute, selection extra, box cap, spacing,
  the gap, ribbon slot, white) is one function of (W, 4 m on screen, zoom, flags), the same in both views. The view
  chooses only W (Line: kind scale; Traffic: riders) and adds the entries of one named list, `VIEW_DIFFERENCES`
  in strokeWidth.ts: riders width, riders ribbon (slots from riders, no narrowing, no T-6176 widening), ribbon fitted
  once (T-6238), crowded marks, one-way chevrons on Line strokes only (T-2991), and the pale riders band close in.
- **Owners:** strokeWidth.ts (line W and ease, spread, gap, white share, track), bandConstants.ts (slots, unchanged).
  STROKE_VS calls their GLSL twins once; the CPU per-view choices sit in one pure `viewStrokeSetup` (rendererParts.ts).
- **Parting is geometry:** a line's spread grows to the full spacing as 4 m on screen goes from 4/7 of the line's own
  eased width to all of it, so its two tracks part when 4 m is wider than the line, in both views. (Correction to
  T-6592's partAt: with the un-eased W, Line view would part at 4 m = 9.4 px, z17.1, not today's 8.3 px; and a 37 px
  Traffic line's rails would lie outside its stroke at 10 px.)
- **Ribbons:** spread is scaled by (1 - how far the stroke is in a ribbon), one form for both views, replacing
  T-6592's deleted `paired`/`ramping`/`shared ? bandOn` three forms; so a quiet Traffic line in a ribbon doesn't
  widen inside its slot. The fold ends at one view-blind point, `bandFold`'s default (4 m from 4/7 of a tram line's
  width to it, at most 7 px), which drawnJoins.ts already uses: the GPU and the join check agree again.
- **Why nothing simpler:** keeping per-view branches with a test is what drifted 6 times. Folding the fold end to the
  narrowest line in both views (the other way) makes Traffic's quiet lines (2.8 px) end ribbons at z15.35, and with a
  line selected z14.2: lines sharing a track would stack, hiding riders, 1.3-2.5 zoom levels earlier.
- **Track rules:** 0 rows added, 0 removed (R38 already says "one width per view, zoom and track kind").

## 3. Keeping them together
- **Numeric parity loop** (strokeWidth.test.ts, from the shader's own source like T-6968's bare track loop): kinds
  (rail, tram, high speed) x single, double at 1 and 2.5 pitches, single into double (lane 0 to 1) x alone, 2- and
  3-line ribbon x built, planned x muted x selected x box cap 0 and 4 x zoom 9 to 20 every 0.05 x both views, lane modes
  from `viewStrokeSetup`. Traffic's riders are set riders-neutral (`wmul` = the Line view's `lineK` there), so W is
  equal. `w`, `cw`, spread, `innerGap`, lane offset, the white's width and offset, and culling must match, except fields an
  entry of `VIEW_DIFFERENCES` names for a situation its predicate selects. Same for `viewStrokeSetup` (fold, pitch, modes)
  at line scales 0.5, 1, 2.
- **Source tag check** (same file): every line of STROKE_VS, rendererParts.ts and rendererDraw.ts that reads
  `trafficLine`, `u_band_traffic`, `tBand`, `trafficWidths` or `trafficBands` ends `// view: <key>` with a key in
  `VIEW_DIFFERENCES`; every key is used. The failure names the fix: "add an entry to VIEW_DIFFERENCES with its reason
  (a visible one goes to Anita first) and tag the line, or draw it through the shared width".
- A future view-only width therefore fails twice: the tag check on the flag, the loop on the pixels (even when it comes
  in through data such as `a_wmul` instead of a flag). Nothing passes without a named, reasoned entry.

## Landing 1 = T-6592 landing 2 (closes T-6592) {after: T-6967 plan 2}
- strokeWidth.ts: `lineGrowth`, `lineSpreadPx` and GLSL twin as T-6592's plan, partAt = the line's eased unbanded width
  in both views, the ribbon factor above.
- rendererShaders.ts `STROKE_VS`: `pairW` = the owner's spread from `lv` for every built line stroke (both views,
  boxes, bands); `paired`, `ramping`, the `lfm` choice go; `pairEdge`'s lone = W + spread.
- Tests: T-6592's invariant loop, with "in a ribbon vs alone" = alone x (1 - ribbon share); Traffic growth checked
  against the eased width, not `LANE_PART_PX`. Docs and changelog as T-6592's plan.

## Landing 2 = T-6998 {after: landing 1}
- strokeWidth.ts: `VIEW_DIFFERENCES` (key, reason, predicate, fields); `LINE_WIDTH_GLSL` twin of `lineWidthPx`
  (W x mute, extra faded by the parting, eased to track size, capped in boxes).
- rendererShaders.ts `STROKE_VS`: `builtLine` drops `!trafficLine` (Traffic gets `lv`, mute, the extra fade, the ease from
  its own W, `LINE_GAP`, the tram wire from `lineWidth`, T-6967's per-track whites); `tk` checks `bpShape` before the
  view; the pale band (lane mode 1) = max(un-eased W, eased width) + spread, muted, extra faded; tags.
- rendererParts.ts: `viewStrokeSetup(view, zoom, lanes, k, flags)` returns fold, pitch, look; `laneModes` gains
  the Traffic line look (band then stroke once apart); `bandFold`/`bandStrength` lose `narrowest`.
- rendererDraw.ts `strokeUniforms`, `strokeDraws`: read `viewStrokeSetup`; `narrowest`, `foldWidth` go; `linesApart`
  keys on `bareApart` (the earliest anything parts; the sweep shows the order change paints nothing new).
- Docs: ui-map.md "Widths and double track" (the 10-19 Traffic sentence) and the ribbon paragraph ("scales down with
  the narrowest line width"); DECISIONS.md Map: one rule, the list's home, her 12-18 words. Changelog `--fix`, map:
  "In the Traffic view, lines close in are drawn like in the Line view: muted lines stay thin, planned lines fit their
  track, and tracks part at the same zoom." Closes T-6909.

## Readers, from a search (owner in brackets)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| line W, ease | rendererShaders.ts:363, :371-375, :420-422, :441, :473, :607; strokeWidth.ts:32-36; rendererDraw.ts:174 | strokeWidth.ts |
| view flags | rendererShaders.ts:366, :371, :374, :383-384, :389, :396, :398, :406, :439, :456, :510, :622; rendererDraw.ts:174-176, :182, :186, :269, :399; renderer.ts:357, :578 | `VIEW_DIFFERENCES` |
| spread | rendererShaders.ts:356, :396-400, :435-436, :441, :458, :473, :610 | strokeWidth.ts (new) |
| fold | rendererParts.ts:87-95; rendererDraw.ts:174-181, :229, :321; drawnJoins.ts:18, :26 | rendererParts.ts |
| lane modes | rendererParts.ts:112-116; rendererDraw.ts:269-271, :443; strokeWidth.test.ts:225, :263-264, :282, :293, :306-307, :456 | rendererParts.ts |
| mute | rendererShaders.ts:391-393, :420-421; rendererDraw.ts:151-153 | strokeWidth.ts |
| pitch | rendererDraw.ts:182-183, :400, :1052; pick.ts:200, :493; bandConstants.ts:292 | rendererParts.ts `viewStrokeSetup` |
| white (after T-6967) | rendererShaders.ts:601-605 block; strokeWidth.ts:21 | unchanged, reads `lineWidth`, `innerGap` |
Unchanged: trains (real rails, her yes), picking (reaches from rails), trafficBands.ts (riders slots), main.ts `setFull`.

## Deletes
- L1: `paired`, `ramping`, `shared ? bandOn : 0`, the `lfm` choice in `pairW`.
- L2: `!trafficLine` in `builtLine` and in `tk`; Traffic lines' lane modes 2 and 3 and their `core`/`wl` widths;
  `narrowest`, `foldWidth`, `bandFold`'s `narrowest` parameter; the "band" look for built Traffic lines; the ui-map
  sentences above; strokeWidth.test.ts checks that pinned Traffic's per-track strokes (each named in the report).

## What the player will see
Line view: a line on double track is as wide as on single track until its tracks come apart (z15-16: 10.6 px where it
was 13.4-17.6), parting at the same zoom as today. With a line selected or station boxes in view, lines sharing track
stay side by side until z15.7-16.5, as with nothing selected (was z14.9-15.7). Nothing else changes.
Traffic view, by situation: riders widths, trams, ribbons, crowded marks and which lines bundle: unchanged. Double
track far out: riders width alone until the tracks grow apart (was riders + 4 m at every zoom). Close in, a line is
drawn as in Line view at its riders' width: its two tracks start at the line's width and narrow to track size, a
see-through gap between, each high speed track with its own white third; quiet lines part from about z15.3, busy ones
by about z17.2 (was all at z16.7, tracks jumping to 1.0 x base). Muted lines stay 45% wide close in (were full). A
selected line's extra fades as its tracks part, band too. Single track into a double platform: the spacing eases in
along the split. Planned lines fit the blueprint's middle (were 1.4 x it far out, over its rails). Single track close
in: the line narrows to track size. The pale band stays behind each line close in, riders wide, also under single
track (as today).

## Not asked for (one question each)
- Muted lines in a ribbon may show their two tracks up to about 1.5 px off their rails for part of z16-16.7, from
  ending the fold at one point for every view. OK? I'd accept it.
- Idea: fit Traffic ribbons at the zoom in view like Line view, so lines on separate tracks stop bundling at z13-16
  (needs contact distances in riders widths; its own task).
- Idea: one-way chevrons in Traffic too (Line only since T-2991).

## Edit time, derived state, goals
Render only: a few shader operations per vertex, no new pass, buffer or per-edit work. Derived state: none.
Goals: L1 helped (one width rule in both views). None made less true; L4 trains stay on real rails.

## Production files
- L1: trainworld/app/src/map/strokeWidth.ts#lineGrowth#lineSpreadPx#LINE_SPREAD_GLSL;
  trainworld/app/src/map/rendererShaders.ts#STROKE_VS; trainworld/app/src/map/strokeWidth.test.ts#*;
  trainworld/docs/ui-map.md; trainworld/DECISIONS.md
- L2: trainworld/app/src/map/strokeWidth.ts#VIEW_DIFFERENCES#LINE_WIDTH_GLSL#lineWidthPx;
  trainworld/app/src/map/rendererShaders.ts#STROKE_VS; trainworld/app/src/map/rendererParts.ts#viewStrokeSetup#laneModes#bandFold#bandStrength;
  trainworld/app/src/map/rendererDraw.ts#strokeUniforms#strokeDraws; trainworld/app/src/map/strokeWidth.test.ts#*;
  trainworld/app/src/map/bandConstants.test.ts#* (only if its Traffic env needs the new names); trainworld/docs/ui-map.md;
  trainworld/DECISIONS.md
- Overlap: T-6967 plan 2 edits STROKE_VS and strokeWidth.test.ts: both landings start after it lands.

## Tests and done
- Fixture: strokeWidth.test.ts `env`/`drawnOf` harness; the T-6968 loop and T-6967's `trafficCases` as templates.
- L1: T-6592's tests as amended above. L2: the parity loop and tag check above; the T-6967 white loop still passes with
  Traffic strokes now `LINE_GAP`. Expected values L2 changes: the Traffic per-track checks in the centre and island
  loops, and laneModes' Traffic order; any other changed expectation: ask.
- Both: `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/strokeWidth.test.ts
  src/map/bandConstants.test.ts`; `node trainworld/checks/shader-varyings.mjs`; `node trainworld/checks/gates.mjs --change fix`.
- **Zoom sweep (UI budget, deciding check):** every 0.2 from z14 to z18, Line and Traffic, master vs after, on
  artifacts/trainworld/scratch/t6900/comparison.save (Berlin, Traffic has riders) and her Leeds save
  (artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save): single, double, high speed double, a two-line
  ribbon on a double, a muted line (another selected), a selected line, a planned line, single into a double platform
  (Merrion St), a station box. Name any jump between neighbouring zooms, and any frame where the views differ beyond
  the list.

## Estimate
- Similar: T-6900's last landing (+206/-138, about 100 min over four runs); T-6967 landing 1 70 min; T-6176b 16 min.
- L1 about 85 min (T-6592's 80 plus the partAt and ribbon-factor changes). L2 about 90 min (about +90/-70 lines, the
  parity loop, tag check and sweep). About 175 min in all. Builder: Neon (resume t6967's: it holds STROKE_VS and the
  sweep scripts in artifacts/trainworld/scratch/t6967/).

VERDICT: simplest
