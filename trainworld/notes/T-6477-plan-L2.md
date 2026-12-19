# T-6477 plan L2: a stopped train's whole length lies on its track

**Call made mid-build, 12-19 08:24 (orchestrator, to t6477):** From the orchestrator: agent_cargo.py test t6477 has failed 3 times in a row. Stop retrying. Report now with Fate: left: the failing test names, what each expected and got, what you changed between the runs, and your read of the cause. A diagnosis on another model comes next.

**Call made mid-build, 12-19 08:34 (orchestrator, to t6477):** Review: artifacts/trainworld/claude-reviews/t6477-code.md. Orchestrator call on its PLAN CHANGE (accepted, simpler: one owner): the overhang endClear allows at a through end is the length of the walk the sim sent for that run, end and place (0 where none was sent), read from runRows.walks in terminalEnds and the bay codes, replacing node.platform / 2 and endCount, so no car can pass the end of the track the sim sent and the clamp fallback is never reached. The rest of the landing stays. Fix the other findings, and set up t6477_mirrored_line_run1_walk_on_run1_track the way the review says (no spacing tuning). Then agent_cargo.py test --full, wasm, the Tallinn t4075-on-track.mjs run, typecheck, the TS tests, gates, and report. Ask before changing any existing test's expected result.

**Call made mid-build, 12-19 08:42 (orchestrator, to t6477):** From the orchestrator: agent_cargo.py test t6477 has now failed 6 times in a row and the cap refuses it. Stop now and report with Fate: left: each failing test, what it expected and got, what you changed between runs, and your read of the cause. A diagnosis on another model comes next; do not run the tests again.

**Call made mid-build, 12-19 08:55 (orchestrator, to t6477):** Diagnosis d6477 (trainworld/notes/T-6477-diagnosis.md in your tree): no player action makes a mirrored line whose two runs use different rails at an end (only v0.4 turning did), and conns_old=true is a load-time flag, not how the game lays track; don't use it. Orchestrator call: rewrite t6477_mirrored_line_run1_walk_on_run1_track on scenes::single_loop() with no auto or conns_old changes; assert MIRROR with an empty back; check run 1's walks at both ends (half the platform, on the station rail within 0.1 m, joined to run 1's sampler at s = 0 and at its run length, end 0 running from -walk to 0); drop the distinct-y check and the v0.4 comment. Update the plan's L2 and done lines as the note says. Then the rest of your list: agent_cargo.py test --full, wasm, Tallinn t4075-on-track.mjs, docs/ui-map.md, changelog item, gates.mjs. Any other failing test: fix your own code and carry on; ask before changing another test's expected result, loosening a check or changing a rule.

**Call made mid-build, 12-19 09:12 (orchestrator, answering t6477's question 1):** Option 1: leave checkPrecision untouched and report Fate: done, naming the ferry line 9 precision failure as not yours, with one sentence on why your change can't move it (a ferry's points don't go through the walks or the terminal code you changed). The orchestrator files the ferry precision as its own task. Carry on with the rest of your list. Question: "Tallinn t4075-on-track.mjs passes all rail/alt/past checks (rail 45149 max 0.243 m, alt 3317 max 0.013 m, past 15811 max 0.226 m, maxSideM 0.00068 m), and fails only checkPrecision shortMaxM 0.433 m / longResidualM 0.125 m on line 9, a 4622 km ferry at x=-9256827 local units from the Tallinn anchor (float32 ULP ~0.5 m, way=false, bay=[-1,0,-1,0]). Options: (1) leave checkPrecision/verify untouched and report Fate: done noting the pre-existing ferry float32 ULP, or (2) skip far-from-anchor ferries in checkPrecision. I would pick (1) so we do not loosen a check outside T-6477."

**Call made mid-build, 12-19 09:15 (orchestrator, answering t6477's question 2):** Option 1: clamp the trip distance to [0, runLen] where it is made, in both the CPU path and the GPU shader (PROBE_VS trainDist and profileS) so the two stay identical, and revert trainRowAt to the plan's exact bounds with no margins. Rerun the tests that cover trainRowAt and the Tallinn check once, then carry on. Question: "Close check flagged the 1 cm stop margin and 2 cm partner-way margin in trainRowAt (added because float32 braking in PROBE_VS trainDist overshot runLen by ~1e-4 m on standing profile 9605, causing GPU/CPU sideM 2 m mismatch). Options: (1) clamp s to [0, runLen] in trainDist and profileS (physically exact: a trip distance is in [0, runLen]) and revert trainRowAt to exact plan bounds (s < 0 || s > runLen, s >= s0 && s <= s1), or (2) keep the 1 cm / 2 cm margins in trainRowAt. I would pick (1) because it fixes the root float32 overshoot with zero magic constants and matches the plan verbatim."

**Call made mid-build, 12-19 09:17 (orchestrator, to t6477):** Visual review could not judge suurekivi-poik.png: no train, platform or track end in it, and city data was still loading (8%). Take two screenshots with play.mjs on your own Vite after the city finishes loading: a train standing at a terminus where the old code stuck out past the platform (Tallinn), zoomed so the platform end and the track past it show, and one at a curved terminus. Save them in artifacts/trainworld/scratch/t6477/ and name them in your report. No code changes.

**Call made mid-build, 12-19 09:20 (orchestrator, to t6477):** Close check (artifacts/trainworld/review/close-check-T-6477-2026-12-19.md) found one unplanned change: terminalEnds now sets a through end's p to node.platform (was node.platform / 2), and assignBays reads end.p at terminalBays.ts:409 for how long a Terminal platform stays taken, so a spreading Terminal's place is held half a platform longer. The 08:34 call changed only the overhang endClear allows. Put p back to node.platform / 2 at through ends and keep the overhang from the walks, unless p must change for the walks to work; then say why in your report. Rerun the TS tests that cover terminalBays once. Also say in your report whether v0.4 turning (a turnback with no crossover) can still happen in the current build at all, since L4's remaining gap depends on it. Then the two screenshots as asked.

Written 12-19 against master c8ec0f96c (T-7086 landed). Replaces notes/T-6477-plan.md (12-14), which planned for code
that has since changed. Read only, nothing was run. Sim paths are under `trainworld/sim/src/track/`, app paths under
`trainworld/app/src/`.

**Differs from the 12-14 plan:** that plan stretched every row's samples 200 m past both ends ("leads"), which moves the
meaning of `lineTable`'s first/count for some 15 readers and took two builders. T-7086 has since put sim-sent ways in
`lineTail`, keyed by run and end. This plan uses that same slot format for the track past each stop, so rows and samples
do not change. What the player sees is what the task asked for. No goal is made less true (L4 is made true for
overhangs). No refusal or undo is added.

## What is left today
At a through end a train stands with its middle at the stop, so up to half the platform of it lies past its run's end
(`endClear`, `TerminalEnd.p` = half the platform). Past that end the map makes up the track in three ways:
1. `rowTails` (lineTails.ts): a 160 m tail along the piece "most nearly straight on" (`continuingEdge` in `buildLines`),
   on the piece's centre line, not the run's rail, with the row end's sideways shift held.
2. Past the tail, or with no tail, `lineAtX` (networkEval.ts and the shader) runs straight on.
3. `wayAt` runs straight on past both ends of a partner way, so a train on the other platform overhangs its stop straight.
The sim already walks that very track for the stroke: `line_polylines_by` step (b) "Terminal rows" walks the platform's
track half a platform past the stop (`platform_walk_from`).

## Invariant
**Every point of a train lies on track the sim sent: its row, its partner way, or the walk past the stop of the platform
it stands at. The app never extends track.**
- One walk per run end per platform: `(run, end, place)`, place own or other. It is the platform's own rail from the
  stop out to half the platform, exactly the overhang `endClear` allows. It is sampled like the partner ways
  (`sample_path_points`, `ALT_STEP_M`), so the run's s maps 1:1 onto it: `[len, len + walk]` at end 1, `[-walk, 0]` at end 0.
- Keyed by run, not row, so a mirrored run 1 (no back slot) gets its walks at both ends.
- No walk where trains carry on into the other run (`runs_on`: the other row is real track and stays), nor past a dead
  end (the walk is empty and `endClear` keeps the train inside).

**Why nothing simpler works:** keeping tails but filling them from the sim still needs a second store per row and a
straight-on past 160 m. Appending the alt platform's walk to the partner way would stretch it with the way's own
timetable stretch (DECISIONS Map, T-7086), so the stop would not land on the stop; a walk slot of its own keeps 1:1.
Stretching the rows themselves is the 12-14 plan: more readers, two builders.

**Track rules:** adds 0 rows, removes 0. R37 ("The map draws trains, lines and track only along the sim's per-track
paths") already says this; its code cell gains `wasm/polylines.rs` `end_walk` and loses nothing. R40 unchanged.

## Changes, sim (Neon)
- **wasm/polylines.rs**: step (b)'s walk (anchor or node station, the end window, the hops) moves into one helper
  `end_walk(net, entry, window, stop)` giving the walk's path entries and windows outward from a run's end entry. Step (b)
  turns them into its Terminal rows as now (same condition: open line, trains turn back). Strokes do not change.
- **wasm/runrows.rs `line_run_rows`**: after the ways, a list of walks `(run, end, place, s0, s1, n, pts)`:
  - own, end 1: `end_walk` from the run's last entry, where `runs_on(r)` is false and the stop has a platform;
  - own, end 0: `end_walk` from the reverse of its first entry, where the run arriving there does not carry on into it;
  - other: from `alt.way_in`'s last entry (end 1) and the reverse of `alt.way_out`'s first (end 0), where that way was sent.
  - Its doc comment names the new list. No flag changes.
- **Freshness:** nothing new. A line is read again when its end station is touched (`lines_touched` on `t.stations`) or a
  piece under its end platform moves (`lines_ending_over(anchors_covering)`), the same as its Terminal rows and ways.

## Changes, app (same builder)
- **map/runRows.ts**: `AltWayPts` becomes `WayPts` with `place`; `RunRows.walks`; `runRowsOf` reads the new list.
- **workers/clockMain.ts `lineWayWorld`**: converts walks too (one map per line, ways then walks).
- **workers/clockPatchLines.ts `applyLinePatch`**: drops run 1's walks where it drops run 1's ways.
- **map/lineTails.ts**: the per-row tails go (see Deletes). The line header holds the throats and 12 slots
  (way, own walk, other walk, by run and end). `wayHeader(line)` loses the row count. `rowWays` writes all three kinds with
  today's reference point (the row end sample). `wayAt` and `waysGlsl` clamp at the polyline's ends instead of running on.
- **map/terminalBays.ts `trainRowAt` and `TRAIN_ROW_GLSL`**, in this order: runs-on other row (unchanged); past the run's
  end (s < 0 or s > runLen), the walk of the place the trip has at that end (`BAY_OTHER`: other walk, else own walk); inside
  a partner way's window (now bounded at both ends), the way; else the row by `lineAt`. One `evalRow` argument (`lineAt`)
  instead of two. Where no walk was sent (a dead end), the row clamps: no train is there, by `endClear`.
- **map/networkEval.ts `pointAt`**: its tangent comes from `trainRowAt` at d ± 5 m, as the shader's chord does, so a car on a
  walk turns with it and the band shift matches the GPU. `lineAtX` goes; its callers use `lineAt`.
- **map/rendererShaders.ts**: `lineAtX` and the tail include go; `trainRowAt` calls `lineAt`. **rendererDraw.ts
  `bindTrainTextures`**: the uniform says how many lines the header is laid out for. **trainGuard.ts `holdForPlaces`**:
  `throatAt` without the row count. **networkLines.ts `buildLines`**: sizes `lineTail` for headers and way plus walk points,
  no tails.
- **Docs**: ui-map.md "Places at a line's end": a train past its stop lies on the sim's walk of that platform's track
  (`runRows.walks`). track-rules.md R37's code cell as above.

## Readers, from a search
```
lineAtX       networkEval.ts:271-286 359   rendererShaders.ts:1483-1496   terminalBays.ts:515 516 546   curvedTerminus.test.ts:7 77 90 94 98 152
tailAt/Glsl   lineTails.ts:49-65   networkEval.ts:7 279   rendererShaders.ts:17 1482 1492   curvedTerminus.test.ts
rowTails      lineTails.ts:117-153   networkLines.ts:47 1184 1487 1491   curvedTerminus.test.ts:63 64 188 196
continuingEdge, edgeHeadingOut   networkLines.ts:1151-1184 (only tailLook reads them)
TAIL_N/TAIL_ROW/tailBase   lineTails.ts:9-20   networkLines.ts:1056 1057   rendererShaders.ts:1491   terminalBays.ts:523   networkEval.ts:277
wayHeader/WAY_HDR   lineTails.ts:15 20 25 170   terminalBays.ts:479 523   networkLines.ts:1056 1057
throatAt      trainGuard.ts:37 1191   lineTails.ts:23
u_tail, u_tail_rows   rendererShaders.ts:1407 1408 1492   terminalBays.ts:518 523   rendererDraw.ts:1364 1365   renderer.ts:446 785   rendererTrains.ts:405
lineTail      network.ts:372   networkTypes.ts:308-310   networkLines.ts:997 998 1056 1508   clockPost.ts:148   networkEval.ts:361
runRows.alt   runRows.ts:12-62   lineTails.ts:6 166   networkLines.ts:1055 1494   clockMain.ts:1016-1038   clockPatchLines.ts:101
              protocolState.ts:625   repeatTrack.test.ts:7   clockPatchLines.test.ts:136 268
trainRowAt    networkEval.ts:361   rendererShaders.ts:1618 1642 1643 1848   curvedTerminus.test.ts:157-174
line_run_rows runrows.rs:162-259   runrows_tests.rs:17-60 (sent)   crossover_tests.rs:215-218   stateRowsParts.ts:671
              clockMain.ts:230   clockPatchLines.ts:66   wasm/track/sim.d.ts:1428 (generated)
step (b)      polylines.rs:938-1016
```
Owners after this: `end_walk` for the track past a stop (stroke and train both), `line_run_rows` for what is sent,
`trainRowAt` for where every car is (GPU and CPU twins).

## Deletes
- lineTails.ts: `TAIL_N`, `TAIL_STEP_M`, `TAIL_ROW`, `tailBase`, `tailAt`, `tailGlsl`, `wayFrom`, `TAIL_MAX_HOPS`,
  `wayLen`, `putTail`, `TailLook`, `rowTails`
- networkLines.ts: `edgeHeadingOut`, `continuingEdge`, `tailLook`, both `rowTails` calls
- networkEval.ts and rendererShaders.ts: `lineAtX` and its straight-on past a row end
- terminalBays.ts: `trainRowAt`'s second eval argument; `wayAt`'s straight-on past a way's ends
- curvedTerminus.test.ts: the tail and straight-on cases (lines 17-127, 178-196). Its curve, mid-piece cut and split-piece
  cases move to Rust; its way cases stay, rewritten for walks.

## What the player will see
Trains standing at a through station at the end of a line lie along the platform's track from front to back, curved where
the platform curves, also on the other platform at a Terminal. Before, the part past the stop ran straight on or along a
guessed track. Clicks and following hit the train where it is drawn. No new text. Changelog (map, fix): "Trains at the
end of a line no longer stick out straight past the platform".

**Not asked for**
- A balloon line's stub end: its stroke stops at the station (step (b) skips loop lines), while its train will lie on the
  platform track past it. Should the stroke carry on there too, as at other line ends?

## Edit time, load and memory
- **Edit time:** per rebuilt line, up to six short platform walks, the ones its stroke already walks. No whole-world scan,
  no loop over pairs. `rowTails` went over every line on every network build; it goes.
- **Memory:** about 50 points per walk (half a 400 m platform at 4 m). Most ends are dead ends with no walk. Out go 34
  texels per row (NYC: 110 to 220 rows).
- **Frame:** one tail lookup per car point fewer; the walk lookup replaces it.

**Derived state:** none new. Walks are read with the rest of `line_run_rows` and kept with it.

## Done
- **Rust** (in runrows_tests.rs; copy `scenes::single_curve`, `scenes::joint_station`, `scenes::straight`, and
  `t5462_terminal_overlapping_x_scissors`'s scissors):
  - a through terminus on a curve: the own walk's points lie on the run's rail, and it is half the platform long;
  - the same with the stop mid-piece and with the platform across a joint;
  - a mirrored line (`single_loop`): run 1's walks are sent at both ends, on the stop's rail;
  - the scissors Terminal: an other walk at the alt stop, on the alt track, half the platform long;
  - a runs-on end and a dead end send no walk; step (b)'s Terminal rows are unchanged (`polylines_tests.rs` passes).
- **App:** curvedTerminus.test.ts shows `trainRowAt` past each end on the right walk for each place, continuous across the
  stop, clamped past a walk's end, and the GLSL `wayAt` matches the TS one.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, `npm run check --prefix trainworld/app`,
  `npx vite-node src/map/curvedTerminus.test.ts`
- **Game run:** `checks/t4075-on-track.mjs` on Tallinn: its "past" group is measured against the network's own rails
  (`rail_polylines`) and becomes a must-pass at 0.5 m, as the rail group is. Plus one screenshot of Suurekivi poik standing.
- **Stop rule:** any Rust test outside the new ones changes its result: stop and report (nothing in the service changes).
- `node trainworld/checks/gates.mjs --change fix`
- Budget row "Trip figures, sim": Rust tests, no figure diff needed (no route, time or capacity moves).

## Production files
```
trainworld/sim/src/track/wasm/polylines.rs#line_polylines_by#end_walk
trainworld/sim/src/track/wasm/runrows.rs#line_run_rows
trainworld/sim/src/track/wasm/runrows_tests.rs#sent
trainworld/app/src/map/runRows.ts#AltWayPts#RunRows#runRowsOf
trainworld/app/src/map/lineTails.ts#*
trainworld/app/src/map/terminalBays.ts#trainRowAt#TRAIN_ROW_GLSL
trainworld/app/src/map/networkEval.ts#lineAtX#pointAt
trainworld/app/src/map/rendererShaders.ts#POS_GLSL
trainworld/app/src/map/rendererDraw.ts#bindTrainTextures
trainworld/app/src/map/rendererTrains.ts#probe
trainworld/app/src/map/networkLines.ts#buildLines
trainworld/app/src/map/trainGuard.ts#holdForPlaces
trainworld/app/src/workers/clockMain.ts#lineWayWorld
trainworld/app/src/workers/clockPatchLines.ts#applyLinePatch
trainworld/app/src/workers/protocolState.ts#ClockState
trainworld/app/src/map/curvedTerminus.test.ts#*
trainworld/checks/t4075-on-track.mjs
trainworld/docs/ui-map.md
trainworld/docs/track-rules.md
```

## Overlap
No other agent holds these files (t7104 holds only strokeWidth.ts). T-7055 (to be rewritten to what T-7086 left) and the
v0.4 turning step across (no task) are separate: this plan does not touch the handover between platforms.

## Estimate and builder
About 75 minutes, one Neon worker (it touches sim/), one landing. Similar: T-7086 (sim plus the same app files, 353 lines
added, 175 removed) took Neon about 60 minutes; this one adds a list where T-7086 added one, and deletes more.

VERDICT: simplest
