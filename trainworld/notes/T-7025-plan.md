# T-7025 plan: a double's crossovers and splits stay inside its outline

**Call made mid-build, 12-19 02:11 (orchestrator, to t7025):** Orchestrator 0: review findings: artifacts/trainworld/claude-reviews/t7025-code.md (FAIL). Fix all five: (1) the shared field holds ribbon metres and double metres and the shader can't tell them apart when bands fold or are off: give the outside-ribbon term its own source so it never reads ribbon metres; (2) trains on ribbon lines must not move against master; (3) Traffic view hover and click must stay on ribbon lines; (4) picking and chevrons use the shader's exact width rule; (5) keep the 30 m fade points out of Rail::chainages (it feeds chords, crossings and gaps): a sampling-only helper for sample_into and mid_chainages. No width changes. Then rerun your checks, redo the zoom sheet, and report. If a fix would change a rule the plan sets, stop and ask with question.py instead.

**Call made mid-build, 12-19 02:43 (orchestrator, to t7025):** Orchestrator 0: re-review FAIL, two findings (artifacts/trainworld/claude-reviews/t7025-code2.md): (1) the one-way arrows' width misses LINE_K, so arrows drift off their singles at mid zoom: take the width from the same helper the shader uses; (2) the double shift picks its blend weight by testing midPx !== 0, a new special case: use the band's own line count instead. Fix both at the root, rerun checks and the zoom sheet (include a one-way single), and report.

## Design round d7025, 12-19 (Opus planner; replaces the 12-18 re-plan below)
Read only. Master e45406ac9 (code), her split shot on the 8800 build 9943e350e served from my own port 6157. Her words:
23:41 (a-2026-12-18-50, "i want it to be fixed ... why did shifting the endpoint of the single tracks not work? ...
fade the solid in the middle in the first 25% of the fade"), 23:55 ("can we unite 'everything that reads where a track
is'? ... we definitely draw lines differently when they're drawn side by side. why can't we use the same method here?"),
00:05 ("im pretty sure its not a zigzag! ... i'd like to see a diagram").
Pictures: artifacts/trainworld/review/T-7025/split-diagram.png (today, the earlier pull, this plan);
artifacts/trainworld/scratch/d7025/sheet-master-vs-fade.png (sweep), strip-merge-zoom.png (z16.0-16.8 close up).
Plan check notes/T-7025-check2.md (pass with fixes): all five gaps checked against the code and folded in, none
rejected (third high speed `t` use, the test assert, rows outside ribbons (train samples: left as is, trains stay on their track), the station split branch,
the metres sign, `bandOn` applied once, `RIBBON_PULL_GLSL` and `bandShiftAt` readers, fixtures, done command).

### For Anita, in plain words
**Her call, corrected 12-19 00:10:** widths stay exactly as today; the singles shift. Her 12-18 "i dont think a pull is the
right approach here" was about a crossover drawn between a double's tracks and sticking out past its outline, never
about splits. The earlier version of this block said the pull was dropped on her word; that was wrong and is struck.

**Why shifting the endpoint didn't work.**
- It was built (tree tdraw, 12-18 evening) but never reached 8800, so you never saw it. No screenshot of a fault exists.
  The only "gap" in the record is the T-7025 close check, which says plainly "This comes from reading the code. I did
  not run it." (review/close-check-T-7025-2026-12-18.md). The orchestrator's "zigzag" was a paraphrase.
- What the close check found: each piece of track decided for itself whether to send a shift. After two review rounds
  narrowed it (calls 20:40 and 22:15 in the retired plan below), a double's one-track line sent its shift but a single
  never sent the offset it was drawn with. So where a one-way line runs off one track of a double onto a single drawn
  from that track, the first is moved in and the second is not: a 2.9 px sideways step at z16.2 (middle panel of the
  diagram). The two strokes are the same width, just side by side at an offset.
- **Your split would not have changed at all.** In your save its two singles (pieces 118 and 120) are drawn from the
  double's tracks and sit 2 m off their own centre line right up to the node (offsets -2 and +2 there, read from the
  save). That is exactly the offset the last version never sent. So it shifted the wrong things.
- It was then deleted from tdraw before landing, on a misreading of your crossover remark.

**The fix: the shift, done at the node.** The double is drawn narrower than its two tracks at mid zoom. Each single
leaving it is shifted in by exactly what the double narrows by at that zoom, so it starts where the double's own track
is drawn, and eases out to its true track over the next 30 m (the length ribbon lines ease over). The double's width
and the singles' shift come from one formula, so they can't disagree. The amount is stored once per point, in the
number ribbon lines already use for "how far my track is from the middle I'm drawn toward", and every reader (the
line, the one-way arrows, picking, the join check) goes through the one function ribbons already use. Trains stay on
their true track near a split (her 00:13 "do whatever is simpler"): that needs no change to how trains are placed.

**Why this one meets at every join.** At the node, both strokes hold the same stored number (their track's distance
from the double's middle) and go through the same function with the same zoom, so they are drawn at the same place.
The earlier version chose the number by what kind of piece it was; this one only asks where the point is.

**What you see, Leeds numbers (a line is 10.6 px).** Widths are as today at every zoom.
- Far out (to about z16.1): a double's line is one line wide, as today. Its singles start from its middle, the same
  point as each other, and fan out to their tracks over 30 m (about 40 px at z16, 20 px at z15).
- Mid zoom (z16.1-16.55): the double widens to its two tracks as today; the singles' start points move outward with the
  double's edges, always flush (right panel of the diagram).
- The merge zoom (z16.3-16.8): Task 1, high speed's middle turns solid by z16.45.
- Close in (from z16.6): every line on its own track, as today.
- Station approaches meet the station's double the same way. A lone crossover (nothing of its line beside it) gets the
  double's middle at both ends, so far out it lies along the middle instead of poking out.

**What I meant by "a second stored number and a second zoom curve" (I was wrong).** I said keeping today's widths would
need a second number and a second zoom curve. The curve: the double already narrows by one curve, which sets its
width today; the shift uses that same curve, so nothing new. The number: I thought a stroke could need two distances
at once where a ribbon ends, one to the ribbon's middle and one to the double's. It never needs both: inside a ribbon
it is drawn toward the ribbon's middle, outside toward the double's, and the hand-over already eases along the ribbon's
end, the same way the double's width already blends there. So the ribbon's one number holds whichever middle applies.

### Simplest model
**Invariant:** a line stroke end is drawn at its true rail plus one shift, `lineShiftPx`, read from its band block's
metres (its rail's distance to the middle it shares). In a ribbon that shift is the ribbon's, as today. Outside a ribbon
it is what the double narrows by: a rail `m` from the middle is drawn at `lineSpreadPx(2m, growth, W) / 2` from it,
`growth` and `W` the very ones the double's own width uses. The two blend by the ribbon's width share, as `pairW` does.
- Widths: unchanged. `lineGrowth`, `lineSpreadPx` and the pair's spread stay exactly as on master.
- The stored number: the sim sends one more number per line point, metres from the rail toward the middle it shares:
  `-off_at` (`off_at` is positive left of the centre line) on a two-track piece (0 on a pair row); on a one-track piece,
  `-off_at` faded to 0 over 30 m from each end that meets a two-track piece; 0 on three or more. The app turns it to the
  stroke's own left when `reverse`, as ribbon metres are; the sign test pins it. This is the earlier pull's sim side
  with one change: the offset a single was drawn with is sent too, faded by distance, so the rule is about the node.
- The app writes it into the band block's existing metres field; a ribbon's own metres win inside a ribbon. No new
  vertex attribute, `BAND_STRIDE` stays 20. Today a row outside a ribbon gets no band at all: `linePoints` returns null
  when there is no profile, so `addAlong` never calls `bandPoints`; that path also runs when a row carries a non-zero
  shared middle. The station split branch in `rowStrokes` (single track split at a station, which passes `ec`) carries
  `q`'s numbers too.
- **Trains stay on their true rail** (her 00:13, the simpler choice). On a line with no ribbon, `makeSamples` and
  `alikeSamples` build no train bands (only when `c.slots`), so its trains read no shift: unchanged, no code. On a
  ribbon line, train samples are read off the stroke's band and could pick up the double's metres outside the ribbon,
  so the train readers pass `growth` 1 to `lineShiftPx`, which makes the outside-ribbon term 0: one argument, and
  trains move with ribbons exactly as on master.
- **One owner for where a stroke end is drawn** (her 23:55): `lineShiftPx` / `LINE_SHIFT_GLSL` gain the outside-ribbon
  term (taking `growth` and `W`). pick.ts (calls `ribbonPull`), networkEval.ts `pointAt` (calls `bandShiftAt`) and
  `TRAIN_VS` (calls `ribbonPull`) are folded onto it; `ribbonPull` (an identity function), `RIBBON_PULL_GLSL` and
  `bandShiftAt` are deleted. pick.ts and `TRAIN_VS` already multiply `bandOn` into their slot and metres scales
  (`slot`, `mPx`; `u_bands`, `u_bands_m`): they pass 1 for `bandOn`, or unscaled widths with `bandOn`, never both.
  Picking and the arrows take `growth` from `lineGrowth(G, W)` for their line's width, as drawnJoins.ts already does.
- **Why this is the simplest shift:** a separate shift number (the earlier pull's 15th attribute) is what made each
  reader learn it one by one; the ribbon's number is already read by all of them. Nothing in the plan can't be done.

### Goals and rules
- L1 kept (no width changes). L2 kept (both ends of a join read one number). L3 as her a-31: the shift is at most what
  the double narrows by, and `lineSpreadPx`'s floor keeps each track under its line.
- L4 kept: trains stay on their true track near a split (her 00:13 answers a-2026-12-19-2); ribbons as on master.
- R38: 0 added, 0 removed, 0 rewritten. It already reads "a line on or off a double stays inside the pair's stroke";
  "(target: T-7025)" goes and its code column gains bandConstants.ts `lineShiftPx`.

### Readers of the drawn shift (grep, master e45406ac9; owner bandConstants.ts `lineShiftPx`)
| Reader | Where | Change |
|---|---|---|
| line stroke | rendererShaders.ts:355 `strokeEnd` (`lineShiftPx`), :306 `loneSpread`, :476 `growth` | passes `growth`, `loneW` |
| one-way arrows | oneWayMarks.ts:468; :11, :420 import and paste `RIBBON_PULL_GLSL` | passes `growth`; drop the import |
| join check I5 | drawnJoins.ts:73 (`lineGrowth` already), :76 (`lineShiftPx`) | passes the growth it has |
| picking | pick.ts:204-205 `topSeg` (`ribbonPull`) | call `lineShiftPx` |
| trains, CPU | networkEval.ts:375 `pointAt` (`bandShiftAt`) | call `lineShiftPx`, `growth` 1 (no double shift) |
| trains, GPU | rendererShaders.ts:1535 `TRAIN_VS` (`ribbonPull`) | call `LINE_SHIFT_GLSL`, `growth` 1 |
| standing check | checks/t4153-net.mjs:64 (imports `bandShiftAt`), :222, :225 | call `lineShiftPx`, `growth` 1 |
| train samples | networkLines.ts:780 `makeSamples`, :1334 `alikeSamples` (band only when `c.slots`) | unchanged |
| rows outside ribbons | networkLines.ts:557 `linePoints` (null with no profile), :1141 `addAlong`, :1226 station split (`ec`) | band written; `q`'s numbers carried |
| band metres writers | trackStrokes.ts:137-140 `StrokeBuilder` (`writeBandEnd`); networkLines.ts:455 `bandPoints`; trafficBands.ts:160-161 | `bandPoints` adds the row's metres outside ribbons |
| line point stride | polylines.rs:21, :44-56 `sample_into`, :80-95 `sample_mid`; railPolylines.ts:12, :22, :105, :132, :142; polylines_tests.rs, mend_tests.rs, clockQueries.ts read the constant | 6 to 7; only the two writers and `lineRailsOf` change |
rendererShaders.ts line numbers moved by 2-3 while I read (main tree edited); re-grep at build. T-7084 (a box only thins
strokes) touches `loneW` in `STROKE_VS`: build after it lands.

### Deletes
- bandConstants.ts `ribbonPull`, `RIBBON_PULL_GLSL`, `bandShiftAt`; oneWayMarks.ts's `RIBBON_PULL_GLSL` import and
  paste; t4153-net.mjs's `bandShiftAt` import. Nothing in strokeWidth.ts.

### Edit time, derived state
One number per line point from `Rail::off_at`, already worked out in `Rail::point`; no scan, loop or cache added.
Memory: 8 bytes a line point in the sim's buffer, nothing per stroke segment (band block unchanged). Derived state: none.

### Landings (builder Gemini Neon; similar: retired L2 about 90 min, T-7004 45 min)
Two tasks (check2's split). Neither adds a mode, setting, refusal or price (check2 item 5, confirmed: drawing only).

**Task 1 (new id): High speed's middle turns solid early in the parting** (~20 min, app only; can start now)
- Context: Her 23:41 on 8800 at a Leeds split: at the zoom where a high speed double's two thin tracks merge into one,
  the white middles of the double and its singles fade over the whole parting, so the split reads as a tangle of thin
  lines ("fade the solid in the middle in the first 25% of the fade").
- Goal: A high speed line's white middle turns solid on single track and pale on double within the first quarter of
  the parting, before the tracks have thinned much.
- Files: strokeWidth.ts#HSR_SOLID_BY#HSR_WHITE_SHARE (comment); rendererShaders.ts#STROKE_VS (`hsrK`, `v_wire`,
  `v_stripe.w`); strokeWidth.test.ts#* (the assert "single high speed white is a third of cw times (1 - t)" becomes
  times `1 - min(1, t / HSR_SOLID_BY)`; a case at t 0.25: single white 0, double middle fully pale, centre line full);
  docs/ui-map.md "High-speed track". Changelog `--fix` map item.
- Proof: copy scratch/d7025/sweep.js on her Leeds save at node [-1.54807, 53.79117], z16.0-17.0 every 0.1, master
  beside after (the mock in scratch/d7025/fade/ is the expected look). Done: `npm run check`; `npm run test:ts -- 
  src/map/strokeWidth.test.ts`; `node trainworld/checks/shader-varyings.mjs`; `gates.mjs --change fix`. Budget: UI.

**Task 2 = T-7025 (rewritten): Singles and approaches leaving a double start where the double is drawn** (~100 min,
sim and app; waits only on T-7084)
- Context: Where a double splits into two singles (her Leeds pictures 12-18 and 12-19), or tracks leave a station, the
  singles stick out of the double's line at z15.5-16.5, because the double is drawn narrower than its tracks there.
- Goal: Lines leaving a double start exactly where the double's own tracks are drawn and ease out to their tracks over
  30 m, through one shift every reader uses, with no width changes, so strokes meeting at a node line up at every zoom.
- Tests: Rust `t7025_rows_send_shared_middle`: oneleg_tests.rs `pair_track` (her shape: a double, two one-way legs
  drawn from picked tracks, a double; copy it): each leg's points send minus its track's offset at both nodes and 0 past
  30 m; scenes.rs `single_off_double(None)` (the end ramp case): the leg sends its ramp's offset at the joint;
  scenes.rs `double_line` with lines.rs `one_way_stop`: one-track rows send -+2, pair rows 0; scenes.rs `four_track`: 0.
  strokeWidth.test (zoom 9-20 every 0.05, rail, tram, high speed, muted and selected, alone and in a two-line ribbon):
  two one-track strokes at +-g/2 shifted by `lineShiftPx` cover the pair stroke's outline exactly, and the pair's width
  equals master's (`lineSpreadPx` unchanged); `LINE_SHIFT_GLSL` matches the CPU one. Sign: a one-track row at +2 m
  added to a `StrokeBuilder` forward and reversed is shifted toward the piece's middle. bandConstants.test: pick,
  `pointAt` and `TRAIN_VS` shifts equal `lineShiftPx` with `bandOn` applied once; a ribbon's shift is as on master;
  a train sample carrying a double's metres outside a ribbon is not shifted (`growth` 1).
- Stop rule: any sweep frame where a stroke end leaves the outline of the stroke it meets, or any width differing from
  master in the same run: report, don't patch.
- Proof: the sweep on her Leeds save (artifacts/trainworld/scratch/t7082/fetched/trainsworld-leeds-day-26.save), Line
  and Traffic, z14-18 every 0.2, master beside after, at node [-1.54807, 53.79117] and her 12-18 pictures 1-10 spots;
  her North America save: 0 I5 breaks. Done: `npm run check --prefix trainworld/app`; `npm run test:ts --prefix
  trainworld/app -- src/map/strokeWidth.test.ts src/map/bandConstants.test.ts src/map/drawnJoins.test.ts
  src/map/lineAhead.test.ts src/map/crossoverPick.test.ts src/map/strokePost.test.ts src/map/ribbonSlots.test.ts`;
  `node trainworld/checks/t4153-net.mjs` (its `bandShiftAt` call moves); `node trainworld/checks/shader-varyings.mjs`;
  `agent_cargo.py test`, `agent_cargo.py wasm`; `node trainworld/checks/track-rules.mjs`; `gates.mjs --change fix`.

### Production files
Task 1: trainworld/app/src/map/strokeWidth.ts#HSR_SOLID_BY#HSR_WHITE_SHARE, trainworld/app/src/map/rendererShaders.ts#STROKE_VS,
trainworld/app/src/map/strokeWidth.test.ts#*, trainworld/docs/ui-map.md. Task 2, all below:
- trainworld/app/src/map/bandConstants.ts#lineShiftPx#LINE_SHIFT_GLSL#ribbonPull#RIBBON_PULL_GLSL#bandShiftAt
- trainworld/app/src/map/rendererShaders.ts#STROKE_VS#strokeEnd#TRAIN_VS
- trainworld/app/src/map/oneWayMarks.ts (its `lineShiftPx` call, the `RIBBON_PULL_GLSL` import and paste); trainworld/checks/t4153-net.mjs
- trainworld/app/src/map/pick.ts#topSeg; trainworld/app/src/map/networkEval.ts#pointAt; trainworld/app/src/map/drawnJoins.ts#*
- trainworld/app/src/map/networkLines.ts#linePoints#addAlong#bandPoints#windowPoints#rowStrokes
- trainworld/app/src/map/trackStrokes.ts#StrokeBuilder
- trainworld/app/src/workers/railPolylines.ts#LINE_PT_STRIDE#lineRailsOf; trainworld/app/src/workers/protocolState.ts#DrawnLineRow
- trainworld/sim/src/track/drawn.rs#Rail (a shared-middle offset beside `off_at`)
- trainworld/sim/src/track/wasm/polylines.rs#LINE_PT_STRIDE#sample_into#sample_mid#line_polylines
- trainworld/sim/src/track/wasm/polylines_tests.rs#t7025_rows_send_shared_middle
- trainworld/app/src/map/strokeWidth.test.ts#*; trainworld/app/src/map/bandConstants.test.ts#*
- trainworld/docs/track-rules.md (R38 target and code column), trainworld/docs/ui-map.md (double track), trainworld/DECISIONS.md
  (map look: lines leaving a double start where it is drawn; the shift rides in the ribbon's metres)
- Reference for the builder: the retired pull's sim and row plumbing, artifacts/trainworld/claude-reviews/diff-tdraw-20261218-202111.patch

### Not asked for
None.

Her answers: a-2026-12-19-1 by her 00:10 (no width changes), a-2026-12-19-2 by her 00:13 (trains: whatever is
simpler, so they stay on their true track). Nothing waits on her.

VERDICT: simplest (one stored number in the ribbon's own field, the double's own narrowing curve, one shift function for
every reader; widths untouched)

## Re-plan 12-18 (Opus planner, after her ~22:55 call; replaces everything below "Retired plan")
Read only, nothing run. Written against master 2acbc500a and tree tdraw (HEAD ce94bd64b plus its uncommitted diff, which
was still being edited while I read). Her call is quoted verbatim just below this block.

**Headline: her rule is already true on master for every crossover it can be true for, so this landing changes no
drawing.** T-7021 (94f0edc84, landed 12-18 19:23, two hours after her ten pictures) draws a crossover that runs beside
its line's other track inside that pair's one stroke at every zoom, zoomed out and close in. The crossovers left drawn as
diagonals have nothing of their line beside them. Hiding those opens a gap, and drawing them straight along the bundle
needs the per-point offset the pull used. The landing deletes nothing (the pull is gone already, see Deletes) and brings
two rule rows up to date.

### What "crossovers between tracks in a bundle" are in the code
- **Crossover singles:** one-track pieces marked crossover (`Tracks::is_crossover`), lying between two nodes of a host
  double (`Network::crossover` gives a `HostRun`; `HostRun::spans` when the host is several pieces). A line's row on one
  is read in its host's frame (polylines.rs `crossover_spans`, `row_frame`).
- **Single-lead links** (drawn.rs `Lead`, rail kind `RAIL_LEAD`): the 40 m diagonal from a single's joined track to the
  double's other track. Bare track draws them only once `bareApart` (rendererDraw.ts `rnd.turnback`). This is the one
  place "not drawn when zoomed out" already exists. A line that takes one gets a lead-moved end on its row (LINE_STRIDE
  flag bits 0-1), so its end starts on the joined track and ramps across.
- **How a line on one is drawn today, zoomed out:**
  - Its other run is on the host track over that stretch: the X at Edward St, the Y at Lady Lane, a one-way crossover
    into a one-platform terminus (her 3-4). `stroke_groups` puts the crossover row into the host pair: absorbed by
    `crossover_between`, or paired host plus crossover by `can_pair`. The result is one LINE_PAIR stroke on the bundle's
    middle, W + `lineSpreadPx` wide, with no diagonal at any zoom. A lead inside a double pairs the same way (E19), as a
    taper from 0 to 4 m. Unpaired crossover stretches went Leeds 4 to 0, NYC 216 to 0 and Tallinn 1 to 0, and
    mend_tests `t6592_real_saves_two_track_strokes` asserts 0. T-7021's Leeds sweep shows the bulges in her 1-4 gone
    at z14-16.4.
  - Nothing else of the line is on the host there (a one-way line crossing from A to B): the row draws itself as a W
    stroke along the diagonal, between its own one-track strokes on A and B. Zoomed out that is a jog of 4 m on screen
    (at most about 6 px) inside the bundle's two rails. No pair of that line is beside it, so it sticks out of nothing.

### Why no zoom gate
- **Hiding a lone crossover opens a gap the length of the crossover.** That is 58 m in Leeds, about 80 px at z16, which
  breaks goal L2 ("A line's drawn path has no gaps at joins"). Drawing it straight along the bundle instead means moving
  its points off their rail by a per-point offset: the stride 7 plumbing just deleted, with the same joins (a centred
  stretch meeting true-rail strokes on A and B, a step of up to 3 px each end) and the jog swapped for two steps.
- **If a gate is ever wanted, use STROKE_VS's own `lineGrowth(G, loneW) = 1`.** That is where 4 m on screen reaches the
  line's eased width and a double's line stroke reaches its full spacing, W + 4 m: about z16.5 for rail and z16.4 for
  trams at Leeds, z16.9 for rail in New York. At that point the pair covers both rails, so anything on them is inside it.
  `bareApart` (bare tracks part, about z15.1 New York) is too early, because a rail line's double is still narrower
  than its rails there. `linesApart` (rendererDraw.ts, the narrowest line) is too early for rail lines: still 2.8 px out.

### Her cases, honestly
- **1, crossovers (pictures 1-4):** covered, by T-7021. Two-way and one-way, X and Y.
- **2, split into two singles (5-7): not covered.** Not a crossover: each leg's own rail starts on its double's track
  (T-3955 end ramp) and is a full W there, beside a pair stroke narrower than W + 4 m. What a player sees, as today:
  for the first 80 m each leg's outer edge sits outside the double's stroke by up to 2/7 of a line width, about 3 CSS px
  for rail at z16.1 in Leeds. The bulge shows from about z15.5 to z16.5 and is gone once the double has parted.
- **5, station approaches (9-10): not covered.** Tracks fanning out of a station are separate pieces drawn at their
  true rails, so they part at 1 W apart while the box's pair parts later. What a player sees, as today: the approaches
  separate a little before the platform tracks as you zoom in, over the same zoom window.
- **One-way lines on one track of a double beside their own pair** (rare, at a junction on a crossover): same bulge as 2.
- **3 and 4** are T-7028 and T-7027, landing in tdraw.
- **No simple fix for 2 and 5 keeps both rules.** With tracks at their true place (R38, her 12-11) and a line's width
  fixed by its neighbours (L1), a one-track stroke beside a narrower pair either moves (the pull, failed at joins) or
  narrows (rejected, L1). Pairing a split's two legs T-7021 style only moves the step to where the pairing ends, where
  the gap is wider.

### Track rule rows (0 added, 0 removed, 2 rewritten)
- **E19** (true since T-7021, which left the text alone; the only reading of what the code now does), 25 words to 30:
  - Old: "Where a line runs on two neighbouring tracks of a built piece, that stretch is drawn as one wide stroke down
    their middle, following the tracks."
  - New: "Where a line runs on two neighbouring tracks of a built piece, or one and a crossover beside it, that stretch
    is drawn as one wide stroke down their middle."
  - Code column gains `compile.rs` `HostRun`; polylines.rs `crossover_between`.
- **R38** depends on her answer (Ask Anita below):
  - Old: "Each track draws at its true offset, one width per view, zoom and kind; a line on or off a double stays inside
    the pair's stroke (target: T-7025)."
  - If she accepts the look (14 words): "Each track draws at its true offset, one width per view, zoom and kind."
  - If she wants splits and approaches fixed: keep the row and change "(target: T-7025)" to the new task's id. The gap
    stays named, not written as a rule.

### What the player will see
Nothing changes from master. Next to her 12-18 pictures: the crossovers in 1-4 already draw as one stroke (T-7021). Lines
sit on their tracks at every zoom, with no trace of the pull. The high speed middle and the stepped island approach are
fixed in tdraw's landing (T-7028, T-7027). Splits (5-7) and station approaches (9-10) still bulge slightly between about
z15.5 and z16.5.

### Not asked for
- Idea, I'm not sure it's worth it: a one-way line crossing a double could be drawn on the crossover only once the double
  has parted and on its arrival track before that, jumping at the far node. That swaps the smooth jog for a step, so I
  would not build it.

### Deletes
- None left to make. A search of master and of tdraw's working tree for `linePullPx`, `pullPx`, `a_rail_off`,
  `writeRailOff`, `RAIL_OFF_RANGE_M`, `lineOffPx`, `pull_off_at`, `end_meets_double` and `t7025_` finds nothing in app/,
  sim/, checks/ or docs/.
- `LINE_PT_STRIDE` is 6 (polylines.rs:21, both trees). tdraw's `lineShiftPx` / `LINE_SHIFT_GLSL` take 6 arguments
  (bandConstants.ts:457, :459) with no pull argument, and the T-7025 asserts in strokeWidth.test and bandConstants.test
  are gone.
- The builder greps again after tdraw lands, since tdraw was still changing while I read. A hit is deleted with its
  readers. The only T-7025 text left is R38's "(target: T-7025)" at track-rules.md:175.

### Readers (nothing moves; what the rows above point at)
| Thing | Where (file:line) | Owner |
|---|---|---|
| crossover row in a pair | polylines.rs:355 `crossover_spans`, :369 `row_frame`, :528 `crossover_between`, :713 `stroke_groups`; networkLines.ts:1163-1188 (`xoPairs`, `drawnOff`) | polylines.rs `stroke_groups` |
| the pin | mend_tests.rs:730 `t6592_real_saves_two_track_strokes` (`xo_unpaired`) | mend_tests.rs |
| zoom thresholds named | strokeWidth.ts:119 `lineGrowth`; rendererDraw.ts:225 `bareApart`, :235 `linesApart`, :403 lead strokes | strokeWidth.ts, rendererDraw.ts |
| rows | track-rules.md:174 E19, :175 R38 | docs/track-rules.md |

### Edit time, derived state, goals
No code, so no edit-time or memory change and no derived state. Goals: none made less true. L2 is why the literal gate is
turned down; L1 and L3 are as on master.

### Production files
- trainworld/docs/track-rules.md (E19; R38 per her answer)
- trainworld/DECISIONS.md (map look: no zoom gate on crossovers. T-7021's pairing is the rule; a hidden lone crossover
  would gap; the gate, if ever wanted, is `lineGrowth = 1`, not `bareApart`)

### Proof and done
- After tdraw lands, on master's build at the builder's Vite. Visual proof: her Leeds save
  (artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save), Line view, z14 to z18 every 0.2. Spots: her pictures
  1-10 and the four T-7021 crossover spots in notes/T-7021.md, copying artifacts/trainworld/scratch/t7021's sweep. Name
  any frame where a crossover stroke leaves its line's outline (expected: none). Give the frames at z16.0 of pictures 5
  and 9 as the picture of what stays.
- Her North America save (C:\Users\anita\Downloads\trainsworld-north-america-day-856.save): 0 "drawn gap" I5 breaks from
  play.mjs `knownInvariants` after the opening sweep. Skip this if tdraw's landing already reported 0 on the same master.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test -- --ignored t6592_real_saves_two_track_strokes`
  (0 unpaired crossover stretches, 0 I5, on NYC, Tallinn and Leeds); `node trainworld/checks/track-rules.mjs`;
  `node trainworld/checks/gates.mjs --change docs`. Budget row: UI (no code; one sweep stands in for the screenshot).

### Estimate
About 35 min. Docs 10 min, plus Leeds opening (about 2 min) and the sweep script copied from t7021 (about 20 min), plus
the North America opening (2.5 min) if needed. Similar: T-7021's sweep step. Builder: Gemini Neon, per the brief. Any
builder could run it, since no code changes.

Ask Anita: crossovers are already fixed (T-7021). Splits into two singles and tracks leaving a station still poke out
of the double by up to about 3 px between z15.5 and z16.5. Do you accept that look and close T-7025, or should I file a
task for splits and approaches (no simple fix known: it means moving or narrowing those strokes)?

VERDICT: simplest (no drawing change; T-7021 already makes her rule true wherever it can be without a gap)

## Retired plan (the pull, and its calls), kept for history

**Her call 12-18 ~22:55 (her 12-19 00:10: this was about crossovers drawn past a double's outline only, never splits; reading it as "replace the pull" was a mistake, and d7025 above brings the shift back):** "ok yeah i dont think a pull is the right approach here. could we just stop drawing crossovers between track in a bundle when zoomed out? i think that should cover basically all the cases." Re-plan: below a zoom, crossovers between tracks of one bundle aren't drawn; the switched-off pull and its plumbing (LINE_PT_STRIDE 7, a_rail_off, end_meets_double, pull_off_at) are deleted.

**Mid-build call (orchestrator 19, 12-18 22:15), from T-7025's close check (artifacts/trainworld/review/close-check-T-7025-2026-12-18.md, goal L3):** a 1-track line sits on its track's drawn centreline. The only pull is the one that keeps a one-track line inside a 2-track pair, so a 1-track piece is pulled only at an end that meets a double (`Rail::end_meets_double` in `Rail::pull_off_at`); a lone single, eased or not, is never pulled. This is the 12-18 20:40 call (2-track pieces plus end ramps) made exact, not a new case.

**Mid-build call (orchestrator 19, 12-18 20:40), from the Code written review (artifacts/trainworld/claude-reviews/tdraw-code-written.md finding 3):** send `off` only on 2-track pieces, plus the end ramps from lead-moved ends. A single track is in no pair, so it has no pair outline to stay inside and is never pulled. This replaces the plan's "1-2 track pieces".

Call, 12-18 18:10 (orchestrator 17, for T-7027, T-7028 and T-7025): her words "lets try to keep this drawing code simpel and
reuse things where possible". Each builder reuses the existing width chain, spread helper and band block rather than adding
a parallel path, and its report says what it reused and what it added.
Call, 12-18 18:25 (orchestrator 17, for T-7025 L2): T-7029 makes the I5 drawn-join check place ends through one function
shared with STROKE_VS (notes/na-i5-gaps-2026-12-18.md). L2's pull goes through that same function, so the check sees it;
if T-7029 has not landed when L2 starts, L2 rebases onto it first.

Written 12-18 against master 3d63b269f; L2 revised 12-18 against 105a0a529 after notes/T-7025-check.md. T-7025 is now
landing 2 only; landings 1 and 3 are T-7027 and T-7028 and keep their sections here. Read only; nothing run. Her words
and ten pictures: notes/T-7025.md, artifacts/trainworld/review/t7025-her/1.png to 10.png. Her clarification 12-18:
"where one drawn line branches into multiple, i'd like the three branches to alll have the same endpoint if the strokes
are the same width". Paths under `trainworld/app/src/map/` unless they say otherwise.

**Goal L3, answered.** Her 12-18 (a-2026-12-18-31): "R38/L3 yes this is fine". GOALS.md L3 now reads "Lines get as close
to covering their own track as they can, spreading out only where they would overlap." L2 makes that true as worded: a
one-track line keeps its track under its stroke (the pull is at most half a line width) and stops sticking out of its
pair. R38 already reads as L2 needs. Nothing here waits for her.

## Causes, one per complaint
1. **Crossovers stick out** (1-4): a line row on one track (a crossover single, or one track of a double drawn track by
   track) comes from the sim at its true rail (`polylines.rs` `line_polylines_by`, `Rail::sample_into`) and `STROKE_VS`
   draws it a full line width W there, while the pair stroke beside it is W + `lineSpreadPx` (strokeWidth.ts), which is
   under W + 4 m until the tracks part (T-6998 L1). The one-track stroke reaches past the pair's edge by (4 m - spread) / 2.
2. **Split to two singles bulges** (5-7): the same. Each single leg starts on its double's track (`Rail::off_at`'s end
   ramp, T-3955) and is drawn full width there, so at the node two W strokes 4 m apart meet one W stroke.
3. **High speed's middle widens** (7): `STROKE_FS` `MIDDLE` branch: the middle is `max(v_wire_hw, v_stripe.x)` and its
   centre line a third of that; `v_stripe.x` is `innerGap` (`STROKE_VS`), the real gap, which grows along an island spread.
4. **Jittery island approach** (8): `STROKE_VS` builds each segment's quad with round-cap overhangs of half its width at
   each end and hands every per-end value (half width `v_cap.w`, gap `v_stripe.xy`, wire offset `v_wire.w`, the quad's
   edge) to the corners at the overhang, so the value at the segment's own end is off by (w1 - w0) x overhang / quad length.
   Along a spread the 8 m segments (`MIN_SEG_M`) each taper, and neighbours disagree at every joint: a step per segment.
   (From the code; landing 1 confirms the steps sit on joints before changing anything.)
5. **Station tracks fold early** (9-10): inside the box the line is a pair stroke whose gap opens once spread > W, that is
   rails about 2W apart (`lineSpreadPx`'s floor g - W); outside, the approach is two one-track rows at their true rails,
   whose gap opens at 1W apart. Same cause as 1 and 2.

## Simplest model
- **Invariant (1, 2, 5):** a line stroke on one track of a double is drawn at half the pair's spread from the pair's
  middle: a rail o px off its piece's centre line is drawn at `sign(o) x lineSpreadPx(2|o|, growth, W) / 2`, the same W and
  growth the pair stroke uses. Two one-track strokes then cover exactly the pair stroke's outline at every zoom, and every
  stroke meeting at a split ends at one point while the widths are equal (her clarification). Once the tracks have parted
  it is the true rail, so close in nothing moves. Tracks and trains keep their true offsets (her 12-11 "i really never
  want a track's spot to change position in world space" is about track, and is kept).
- **Why it is one function:** the pull depends only on the rail's offset, the zoom and the line's own W, so the shader does
  it from one stored number per segment end; no per-zoom walk, no repair. A pair row and a 3+ piece send 0, so the pull is
  0 there with no branch. In a ribbon it fades with `bandShare`, as `pairW` does.
- **Where the number lives (L2, revised):** in the band block, as one more start/end pair after the across axes and
  counts. `BAND_STRIDE` (bandConstants.ts) is already the one owner of that block's size: every copier (`copyBands`,
  `joinBand`/`copyAcross`, strokeLod, strokeGather, strokePost, lineAhead, rendererStrokes) moves whole blocks by it, and
  `bindBands` binds every `BAND_ATTRS` entry by name. An all-zero block means "no offset", which every default fill
  already writes. The offset sits beside the across axis it is measured along.
- **Why not widen `Strokes.lane`:** 2 to 4 bytes touches 11 files that hardcode stride 2 (the check's 10 plus
  strokePost.ts `WIDTH` and fill), and every `.fill(LANE_ONE)` would need a 0-m byte of 128 beside it. A named lane stride
  constant still edits all of them. A separate `off` array per segment is a new field every copier must learn, the same
  problem. Overloading the lane byte (lane and offset never both set) is a second meaning on one number.
- **Its costs:** one more vertex attribute (`a_rail_off`, 15 of WebGL2's guaranteed 16 on `STROKE_VS`), and 4 bytes a
  segment on every banded stroke, track included (the block 40 to 44 bytes), CPU copy and GPU buffer.
- **Why nothing simpler works:** narrowing one-track strokes to W + spread - 4 m keeps positions but thins a line to 3/7
  of its width at mid zoom (breaks L1, and her words reject it). Pairing every shape in the sim (T-7021's route) can't
  cover a split into two pieces going different ways, or a line on a crossover with no row on the other host track. Going
  back to W + 4 m doubles undoes T-6998 L1 (L1).
- **The model leaves 3 and 4:** they are separate faults. 3: a high speed stroke's centre line (white far out, thin line
  close in) is a constant width along the line, a third of a plain double's middle. 4: every value that differs between a
  segment's two ends is exact at those ends.
- **T-7021 as landed:** where it pairs a crossover with its host (one pair stroke at every zoom, both host tracks
  coloured close in), there is no one-track stroke left to pull, so this draws it the same. The pull covers what it leaves
  one-track: a line on a crossover with no row on the other host track, one-way crossovers whose other run is elsewhere,
  splits into separate pieces. Those draw on the crossover's true diagonal close in, where their trains ride.

## Landings, in order (each after T-6998 L2 and T-7024, which edit STROKE_VS)
**L1. Tapered segments are exact at their own ends** (fixes 4; now T-7027)
- Context: Her dark green tram at an island steps at every segment: each segment's per-end values are spread over its
  round-cap overhang, so neighbours disagree at joints.
- Goal: A stroke's width, gap, wires and shift change smoothly along its length, with no step at any joint.
- Files: rendererShaders.ts#STROKE_VS (the width chain into one function of the end, called for both ends; each corner gets
  its end's value extrapolated over the overhang); rendererShaders.ts#STROKE_FS only if `v_wire_hw` (flat) needs the same;
  strokeWidth.test.ts#*.
- Player sees: line edges, gaps and tram wires along island approaches run smooth instead of stair-stepped.
- First: one frame of her save at the spot of picture 8, z17, master; if the steps don't sit on segment joints, stop and report.

**L2. Lines on one track of a double stay inside its outline** (fixes 1, 2, 5; T-7025) {after: T-7021, T-7027}
- Context: One-track line strokes (crossovers, split legs, station approaches) are drawn a full line width at their true
  rail, so at mid zoom they stick out of the pair stroke beside them, which is narrower until its tracks part.
- Goal: Crossovers, splits and station approaches stay inside the pair's outline at every zoom, meeting at one endpoint.
- Order: after T-7027 so its per-end function takes the pull as one more end value; if T-7027 slips, L2 may go first and
  T-7027 then covers the pull too.
- Sim: `LINE_PT_STRIDE` 6 to 7. `Rail::sample_into` (line stride) adds `off_at(s)`, ground m left looking a to b, the
  lead-moved end included, on pieces of 1-2 tracks, 0 on 3+; `sample_mid` adds 0. The `line_polylines` doc gets the
  7-number point. Every other reader goes through the constant (readers table).
- App, the row: `lineRailsOf` reads it into an `off` array beside `across`; `DrawnLineRow` and `LanePoints` gain `off`;
  `bandPoints` (scratch, `push` interpolates it linearly, return), `windowPoints` (`put`, return), `addAlong` and
  `rowStrokes` carry it exactly where they carry `across`. Track pieces, the station-split branch (`ec`) and the line
  tool's path preview pass none.
- App, the stroke: `StrokeBuilder.add` takes `off` and writes each segment's two ends with `writeRailOff`, negated when
  `reverse`, so it is left of the stroke's own travel, the side `acrossAt` turns the axis to. bandConstants.ts: the block
  gains the pair (`BAND_STRIDE` 20 to 22), a `BAND_ATTRS` entry `a_rail_off` (normalized, 2 wide), `writeRailOff`, and
  `RAIL_OFF_RANGE_M` 16 (Int16: 0.5 mm steps; an island double's tracks lie up to 13 m off its middle).
- The pull: strokeWidth.ts `lineOffPx` and its GLSL twin in `LINE_SPREAD_GLSL` (CPU and GLSL of the invariant's
  formula). `STROKE_VS`, line strokes in lane mode 0 only (where the pair stroke uses the spread; in modes 2-3 the pair's
  tracks are at their true places, and so is the one-track stroke): `off` moves along `axis` by `lineOffPx(o) - o` times
  `1 - bandShare`, o from `a_rail_off` at the vertex's end, in px by G / 4 m as lanes are; W, growth and cap are
  `loneSpread`'s. Blueprint lines draw their pair at true spacing (`pairW`'s `bpLine` branch), so their pull is 0: one
  helper gives both `pairW` and the pull the spread, so they can't drift.
- Precision: the shift is 0 once parted, so rounding never shows close in.
- Player sees: at z15-16.5 crossovers, one-way crossovers and the start of single legs leaving a double sit inside the
  line's outline; where a double splits, the branches start from one point and fan out to their tracks as you zoom in;
  station tracks and their approaches fold and part at the same zoom.

**L3. High speed's centre line keeps one width** (fixes 3; now T-7028)
- Context: Near an island the middle of a high speed double, and its thin centre line, widen with the gap between tracks.
- Goal: The white middle far out and the thin centre line close in are each one width along the whole line.
- Files: rendererShaders.ts#STROKE_VS (`v_wire_hw` = the plain double's middle, the stroke's width chain at one track pitch
  from L1's function); rendererShaders.ts#STROKE_FS (middle colour inside that width as T-7004, pale beyond it out to the
  real gap, centre line a third of the plain middle); strokeWidth.ts#HSR_WHITE_SHARE (comment); strokeWidth.test.ts#*;
  docs/ui-map.md "High-speed track".
- Her 12-18 (a-31) changes the extra room: white far out, pale only close in ("pale only happens when ur zoomed in").
- Player sees: on a plain high speed double nothing changes; approaching an island the white (far out) or thin centre
  line (close in) stays its plain-track width. Builder: resume t7004's.

## Readers for L2, from a search at 105a0a529 (owner in brackets)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| line point stride | polylines.rs:21, :44-56 `sample_into`, :80-95 `sample_mid`, :817-832, :1026-1028, :1049 (doc); polylines_tests.rs:68, :146-147; mend_tests.rs:731, :782, :929; railPolylines.ts:12, :22 (sim stride check), :105, :132, :142, :164-178, :202-204, :230-231; clockQueries.ts:22-23. All read the constant: only the two writers and `lineRailsOf` change | polylines.rs `LINE_PT_STRIDE` |
| row `across` (`off` follows it) | railPolylines.ts:165, :173, :179; protocolState.ts:493; trackStrokes.ts:90, :95, :132-135 `add`, :429 `LanePoints`; networkLines.ts:445, :455, :495, :510, :554 `bandPoints`, :567-590 `windowPoints`, :630 `joinLineAxes` (end axes only: unchanged), :1137-1139 `addAlong`, :1220 `rowStrokes`; unchanged, no `off`: networkEdges.ts:232-236, :632 (track), lineToolAhead.ts:79-81 (track-coloured preview), drawnJoins.ts:31-49 | railPolylines.ts `lineRailsOf` |
| band block (carries `off`) | bandConstants.ts:70-81, :96-105, :142-143, :150-154, :262, :331-336, :352-359; bandConstants.test.ts:51 (layout pin 20 to 22), :72; trackStrokes.ts:81, :95, :189, :207, :220, :229; strokeLod.ts:240, :263, :307; strokeGather.ts:8-21 `bindBands`, :107-108, :146, :155, :157; strokePost.ts:26; rendererStrokes.ts:215, :252, :259-260, :387, :398, :843; lineAhead.ts:74, :84, :210, :220, :228; renderer.ts:414. All by `BAND_STRIDE` or `BAND_ATTRS`: none change | bandConstants.ts `BAND_STRIDE`, `BAND_ATTRS` |
| `Strokes.lane`, 2 bytes (stays) | trackStrokes.ts:46, :79, :129-130, :187, :207, :221, :230; rendererStrokes.ts:209, :214, :245-250, :259-260, :387, :398, :842; strokeGather.ts:31, :57, :83, :104, :143, :149; strokeLod.ts:240, :259-261, :275, :306; strokePost.ts:26, :73; lineAhead.ts:74, :83, :96, :157, :210, :219, :228, :249, :365; lineAhead.test.ts:21, :31; drawnJoins.ts:41; pick.ts:163, :189, :200-201; crossoverPick.test.ts:20-21, :30, :99; strokeWidth.test.ts:89; renderer.ts:414; rendererShaders.ts:242, :352-354. None change | trackStrokes.ts `StrokeBuilder` |
| `lineSpreadPx`, `lineGrowth` | strokeWidth.ts:47-58; rendererShaders.ts:416-417; strokeWidth.test.ts:56-64, :170, :190, :527, :696, :703-704, :720 | strokeWidth.ts |
| a line stroke's place | rendererShaders.ts:498-513 (`off`, `axis`, lane and band shifts) | `STROKE_VS` |
Unchanged and why: trains (`run_samples`, true rails); picking (pick.ts reaches from the true rail, which the pull keeps
inside the drawn stroke: it moves at most W/2); drawnJoins.ts (models every stroke at its true rail, pair and one-track
alike, so it stays consistent); bare and blueprint track (true offsets, R38).

## Deletes
- L1: the per-vertex width chain written inline (now one function). L3: the middle's growth with `innerGap` for the white
  and the centre line. L2: ui-map's "Every track, line, train and pick point sits at the track's true place" (lines out).

## Track rule rows
L2: 0 added, 0 removed, 0 rewritten. R38 already reads "a line on or off a double stays inside the pair's stroke"; at
landing its "(target: T-7025)" goes and its code column gains strokeWidth.ts `lineOffPx`.

## What the player will see
Line view (Traffic too once T-6998 L2 has landed, with no extra code): at mid zoom a crossover, a one-way crossover, a split
into two singles and a station's approach all stay inside the line's outline, and where a line branches the branches start
at one point while they are as wide as the trunk, drifting to their own tracks as you zoom in. A lone line on one track of
a double sits up to half a line width toward the middle at z15-16.5, its track still under it (her 12-18 yes). Station
tracks and the tracks leading to them part at the same zoom. Close in nothing moves: lines are on their tracks as today.

## Not asked for
- Idea: trains on a pulled stroke could follow it so they sit centred in the line at mid zoom. It would break L4 (trains on
  their track), so not proposed for building.
- Refactor idea, no question: `a_lane` could move into the band block too, freeing an attribute and one buffer per set.

## Edit time, derived state, goals
- Edit time: one more number per line point, from `Rail::off_at`, already worked out inside `Rail::point`; no scan, cache
  or loop added. Memory: 4 bytes a stroke segment, track and line (band block 40 to 44 bytes), CPU and GPU.
- Derived state: none; the offset is sent with the points on every read and copied with the band block.
- Goals: L3 true as now worded. L1 kept (no width changes), L2 kept (branches share an end), L4 kept (trains on true
  rails, inside their line's stroke as on pair strokes today). Track goals untouched (drawing only).

## L2 production files
- trainworld/sim/src/track/wasm/polylines.rs#LINE_PT_STRIDE#sample_into#sample_mid#line_polylines
- trainworld/sim/src/track/wasm/polylines_tests.rs#t7025_one_track_rows_send_their_offset
- trainworld/app/src/workers/railPolylines.ts#LINE_PT_STRIDE#lineRailsOf
- trainworld/app/src/workers/protocolState.ts#DrawnLineRow
- trainworld/app/src/map/trackStrokes.ts#LanePoints#StrokeBuilder
- trainworld/app/src/map/networkLines.ts#bandPoints#windowPoints#addAlong#rowStrokes
- trainworld/app/src/map/bandConstants.ts#BAND_STRIDE#BAND_ATTRS#writeRailOff#RAIL_OFF_RANGE_M#bandDiffers#TRACK_TANGENT_GLSL
  (check fixes: `bandDiffers` compares the RAIL_OFF pair as it does COUNTS, so LOD never stretches a ramp's pull over a
  whole piece; TRACK_TANGENT_GLSL emits each attribute at its own size)
- trainworld/app/src/map/bandConstants.test.ts#* (the stride pin; index COUNTS + 1 by name, not `b.length - 1`; a
  `bandDiffers` case for rail_off)
- trainworld/app/src/map/trackStrokes.ts#StrokeBuilder also allocates `band` when only `off` is set (check fix)
- trainworld/app/src/map/strokeWidth.ts#lineOffPx#LINE_SPREAD_GLSL
- trainworld/app/src/map/rendererShaders.ts#STROKE_VS
- trainworld/app/src/map/strokeWidth.test.ts#*
- trainworld/docs/ui-map.md ("Double track as its two tracks"), trainworld/DECISIONS.md (offset in the band block, the
  pull), trainworld/notes/T-5473-s5a.md (the line point layout)

## Tests and done
- L2, strokeWidth.test.ts (copy the T-6592/T-6998 spread loop): for lane 1 and 2.5, mute 1 and `MUTE`, cap 0 and 4, rail,
  tram, high speed, alone and in a 2-line ribbon, zoom 9-20 every 0.05: two one-track strokes at +o and -o, pulled by
  `lineOffPx`, cover exactly the pair stroke's outline in lane mode 0; the GLSL `lineOffPx` read from STROKE_VS matches the
  CPU one; the pull is 0 wherever `lineGrowth` is 1. STROKE_VS holds the pull line verbatim (as `LANE_SHIFT` is checked).
- L2, the sign: a one-track row at +2 m added to a `StrokeBuilder` forward and reversed: the stored offset times the
  `acrossAt` axis takes each segment end from its rail back to the piece's centre line (1e-6).
- L2, Rust `t7025_one_track_rows_send_their_offset`: `single_off_double(None)` (scenes.rs scene 6): the single leg's points
  send the end ramp's `off_at`; `double_line` with `one_way_stop` (as t7008): its one-track rows send ±2 m and its pair rows
  0; `four_track` sends 0. `check_strokes` and `check_i5` hold in each.
- Done: `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/strokeWidth.test.ts
  src/map/bandConstants.test.ts src/map/lineAhead.test.ts src/map/crossoverPick.test.ts src/map/ribbonSlots.test.ts
  src/map/strokePost.test.ts`;
  `node trainworld/checks/shader-varyings.mjs`; `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`;
  `agent_cargo.py wasm`; `node trainworld/checks/track-rules.mjs`; `node trainworld/checks/gates.mjs --change fix`.
- Sweep (deciding check, UI budget): her Leeds save (artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save),
  z14-18 every 0.2, Line view, master beside after, at the spots of her pictures 1-10 (copy
  artifacts/trainworld/scratch/t6998/sweep.js). Name any frame where a one-track stroke leaves the pair's outline, branches
  don't share an end, or neighbouring zooms jump.

## Estimate
L2 about 200 changed lines (sim 20, its test 40, row plumbing 25, band block 15, pull and shader 25, TS tests 60, docs
15): one landing. Similar: T-7008 (+154/-7, sim and test, about 61 min), T-7004 (+68/-24, shader, about 45 min). L2 about
90 min with the WASM build and sweep, under the 120 cap. Builder: Gemini Neon (sim and app).

VERDICT: simplest (the offset rides in the band block, whose one stride owner every copier already uses; one stored
number per end makes 1, 2 and 5 a single shader rule)
