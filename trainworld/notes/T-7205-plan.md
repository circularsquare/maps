# T-7205 plan: track reach tool (eyedropper in the track bar)

**Call made mid-build, 12-20 05:35 (orchestrator, answering t7205's question 1):** Orchestrator: proceed on that basis. turns_from is the authority, so the reach tool paints only moves the game really permits and never invents cross-track ones; test double_line against those. Correct cut_from's comment to match what the code does (same-track reversal at an interior station), and name the plan's wrong sentence in your report. Tooling budget is right; keep the one screenshot your brief asks for. Question: "T-7205: compile.rs cut_from actually permits only same-track reversal at an interior station, despite its comment and the plan saying other tracks too. I would keep turns_from authoritative and test double_line against real permitted turns only, never invent cross-track moves. OK to proceed on that basis or stop for plan revision? Also following Tooling budget over plan timing and game runs."

**Call made mid-build, 12-20 05:36 (orchestrator, answering t7205's question 2):** Orchestrator: no objection to the window seeding (bound the cached start by the nearest branch or station either side, seed every permitted window covering it with its extra metres to exit; keep the two searches and the row format). Budget change: my brief named the wrong row. This adds a tool to the toolbar, so your row is 'App logic': typecheck plus one game run, on your own Vite at port 6316 (start it yourself; play.mjs how-to at its top), with the one Warsaw screenshot saved into artifacts/trainworld/scratch/t7205/. Judge the screenshot yourself before reporting. Question: "No game is open and Tooling explicitly forbids game runs, so I will leave Warsaw screenshot for landing unless you supply a game and changed budget. Blueprint hosts have overlapping DEntry windows. I plan to bound the cached start by nearest branch or station either side and seed every permitted window covering that interval with its extra metres to exit, preserving the settled two searches and row format. Any objection?"

**Call made mid-build, 12-20 06:01 (orchestrator, to t7205):** Diagnosis (Neon): notes/T-7205-diagnosis.md in your tree. reach_from is right; the test's 3,400 m premise on double_line() is wrong, because its double-track pieces are one-way and only same-track reversal is permitted. Orchestrator's call: rewrite reach_double_line to assert only what moves_from and turns_from allow on that fixture, as the diagnosis lays out (this is your own new test, so changing its expectation is approved). Then add the three new tests to the Check column of the track-rules rows they test (gates failed on that), and finish: agent_cargo.py test, agent_cargo.py wasm, npm run check, i18n.mjs, one game run on your own Vite (port 6316) with the Warsaw screenshot in artifacts/trainworld/scratch/t7205/, gates.mjs --change feature, and report. As always: ask before changing any other test's expected result, loosening a check or changing a rule.

**Call made mid-build, 12-20 06:12 (orchestrator, answering t7205's question 1):** Orchestrator: yes, one more run, waiting until city data has loaded, keeping one screenshot. The I5 banner on Warsaw line 4 (piece 449, 3.60 px at z12) was there before your tool was used, so it's not yours: name it in your report with those numbers (I'll check it against open tasks); don't chase it. Then finish your checks and report. Question: "Warsaw probe showed red I5 drawn gap since opening before pin, line 4 Line 1, pieces 449 -> 449 banded z12 3.60 px. Reach showed 0 then 110 m, escaped and cross/button OK, no GL or page errors. Screenshot shows red westbound-neighbor and purple eastern rails but Loading city data obscures middle. I propose one more game run, waiting for loading to finish and checking for an existing task covering the I5 banner before proceeding. Please authorize the run and tell me how to handle the unrelated banner or whether to stop and report left."

**Call made mid-build, 12-20 06:28 (orchestrator, to t7205):** Code review passed (artifacts/trainworld/review/t7205-code-review.md). Two things before landing. 1) Text pass (artifacts/trainworld/gemini/t7205-text.md): toolBar.reachTip -> 'Color track by distance from a point'; toolNotes.reachHint -> 'Click track to pin a point' and touch 'Tap track to pin a point'; changelog t7205-1 -> 'added an eyedropper to color track by how far trains can go from a point'. The other strings stay. 2) The visual review failed on the screenshot only (artifacts/trainworld/review/t7205-visual.md): it shows no colour ramp, pin or readout, and the track colours can't be told from line colours. Retake on Warsaw with the line view set to None so only the reach colours show, pinned on a point, zoomed out enough (about z12-13) that the ramp runs through several colours over many km, with grey unreachable track and the readout visible. Save as artifacts/trainworld/scratch/t7205/reach-ramp.png and judge it yourself first: if the ramp does not show as planned, say so and fix it in this change. Then typecheck, gates, report as before.

**Call made mid-build, 12-20 06:29 (orchestrator, answering t7205's question 1):** OK: while reach paints, show no track display button lit, leave the saved setting untouched, use demand and stations None for the shot. No pin mark (the plan defers it); the colour change plus the distance readout show the origin. The point of the shot is the ramp: if reach already suppresses line strokes, the red/purple/grey in the first shot were reach colours, so check the ramp really runs white-pink, yellow, orange, red, dark red, purple, blue, green with distance as planned, and pick a pin where several of those colours show at once. Question: "There is no None track display option in DemandSelector.tsx. Reach already suppresses all line strokes while the underlying display button stays lit. I propose showing no selected track display button while reach is painting, keeping the saved setting untouched, and using the demand and stations None buttons. The plan explicitly defers a pin mark, so I would show the pinned origin by the color change and a separate distance readout. OK or prefer folding the track selector for the shot only or adding a pin mark?"

**Call made mid-build, 12-20 06:34 (orchestrator, answering t7205's question 2):** Yes to both: one more game run, with candidate views in that same run, to verify the correction and pick the clearest shot; and hide the station hover tooltip while reach mode is on if it covers the origin. Say in your report what the purple overlap was (draw order, width or ramp) and what you changed. Question: "Warsaw M2 retake shows purple overlapping much of the yellow-orange rail at z12.85 and an unrelated tooltip covering the origin. May I run another game with candidate views in the same run to verify a correction and pick the clearest shot, and suppress the unrelated tooltip during reach if it interferes? I recommend both for readability."

**Call made mid-build, 12-20 06:36 (orchestrator, answering t7205's question 3):** OK to both, kept inside reach mode: the depth test only during the reach colour passes (nothing changes for normal drawing when reach is off; check one normal frame looks as before), and the ramp linear to 300 m then logarithmic, with her colour stops in her order (white-pink, yellow, orange, red, dark red, purple, blue, green), which fits her 'roughly exponential'. Note both in your report and in the task notes. Question: "Separate strokes for parallel rails can overlap at low zoom, so the later stroke hides the earlier one. I recommend using existing depth buffer only during reach track colour passes so the closest rail centre wins each pixel (also applies at crossings), preserving all widths and routing. Alternative is leave draw order and only pick an easier example. OK for depth? Also recommend linear interpolation only from 0 to 300m then logarithmic thereafter to make pale pink visible at z13; keep all stops. OK?"

**Her calls, 12-19 ~21:50 (these replace the plan's strings and pin rules below where they differ):**
- Distance readout on hover once a point is pinned: yes ("track reach tool: yeah sure").
- Eyedropper hover: "Paint track by distance from a point". While working: "Calculating". Hint line: "Click track to pin" (touch twin "Tap track to pin"). No hint once pinned.
- Clicking (or tapping) track pins the point; clicking off track leaves the mode, on desktop and touch alike ("clicking off track shoudl exit this mode. clicking on track pins."). The "follow the pointer again" and "clear the point" hints go. Esc still leaves the mode.

Her words: notes/T-7205.md. Written against master cbfb97162. Paths are under `trainworld/` (sim paths under
`sim/src/track/`). Nothing here was run.

## Simplest model and invariant
- **One shortest-distance search from the picked point over the sim's own track graph**, the graph trains route on:
  directed track parts (`DEntry`, one track's part between cuts, one way). A train goes on through a node only by
  `moves_from` (compile.rs:1049), which already holds one-way track (each end's `arrive`/`leave`, compile.rs:721) and
  the stored joins (R9); it reverses only where `turn_point` holds (validate.rs:712) and onto what `turns_from` gives
  (compile.rs:1182). Cost is metres (`entry_len`, derived.rs:490). Nothing is stored: no derived state to repair.
- **Invariant:** a track part is coloured at distance d iff a train could run from the point to it in d metres by
  those same moves and turns; every other part is grey. The tool can't disagree with routing, since it asks the
  same tables.
- **What "travel" means** (track-rules R9, R27, R12):
  - **From the point** both ways on two-way track, its way only on one-way. **A crossover or branch** is ordinary
    track, crossed where the node's moves allow, in its own way.
  - **Reverses at any platform** on the track it arrives on, as if it stopped there (any station could be a stop);
    at a station inside a piece also onto the piece's other tracks running back (`cut_from`, compile.rs:1219).
    **And at a track end** (`turn_end`). A reversal adds no metres.
  - **Not** partway past a branch (shunts, R27's last case) nor by stub turns: both run a short way against one-way
    track (R73, shunt.rs, cycle.rs:788-812), which she asked the tool to obey. Track lines reach only that way shows
    grey; DECISIONS.md says so.
  - Blueprint counts (lines route over it). Tram or rail: the start piece's kind, through `edge_barred` (shunt.rs:47).

## Two landings
- **L1 "Track reach search in the sim"** (Astra): the search, its WASM export, tests. About 40-50 min.
- **L2 "Track reach tool in the track bar"** (Astra), {after: L1}: button, mode, pick, paint. About 85-90 min.

## L1: the search (sim)
- New `wasm/reach.rs`: `Network::reach_from(start: PathEntry part, tram) -> Vec<[f64; 4]>` and
  `TrackApi::track_reach(edge, slot, at) -> Vec<f32>`.
  - Resolve (edge, slot, at) as `put_line_via` does (wasm/vias.rs:51, :67): slot to key, `at` share to metres s,
    then the part holding s. Empty answer for a piece or slot not there.
  - **Two seeds, so hover along a part needs no new search:** seed B is a train leaving the start part's end s1
    running a to b, cost 0; seed A leaving its end s0 running b to a, cost 0. Each only where the track's way allows.
    One Dijkstra per seed (binary heap over `DEntry` slots, `d_slots`, derived.rs:387).
  - Answer: header `[s0, s1]`, then one row per reached part, stride 8:
    `piece, slot, w0, w1, ab_B, ba_B, ab_A, ba_A` (w0, w1 the part's window in m; `ab_x` metres from seed x to where
    a train running a to b enters the part at w0, `ba_x` entering at w1 running b to a; NaN unreached).
  - A loop back onto the start part is an ordinary row (so the track behind the point on a ring is not grey).
- `wasm.rs` mod line; code-map.md line for `wasm/reach.rs`.
- **Tests** (new `wasm/reach_tests.rs`, scenes from docs/test-scenes.md):
  - `double_line()`: from the eastbound track at 1000 m, eastbound east of it is reached at about (x - 1000) m;
    the westbound only after a turn at East (more than 2 x 1700 m); eastbound west of 1000 m only after a second
    turn at West; seed A is empty (one-way).
  - `straight(1, 2000, ..)` plus a single drawn on from open ground 10 m past its end, not joined: the second piece
    has no row.
  - `single_loop()`: two-way single reached both ways; the passing loop's tracks reached; nothing grey.
  - Ignored test `t7205_reach_time_real_saves` printing native search time and rows on `T-007-real-nyc.save` and
    `artifacts/trainworld/perfbench/saves/asianita-day568.save`. A reporting note only, not a gate (a new search
    has no baseline): over 150 ms native on Asia, say so in the report, don't tune.

## L2: the tool (app)
- **State, one owner:** new `map/trackReach.ts`: `reachOn` signal (not remembered), the pin, the last answer
  (keyed by world snapshot, piece, slot, part), the ask.
- **The button:** `ui/ToolBar.tsx#TrackBar`, first row after keep placing: `Icon.eyedropper` (new, `ui/widgets.tsx`),
  `on` while `reachOn`. Shown with every type, Busway too. Phone bar the same button.
- **Mode, a part of the track tool** (no new `Tool` value, so no new click mode colour and none of `Tool`'s readers move):
  - `map/tools.ts#move`, `#clickNow`, `#tapNow`: with `reachOn` and tool "track", hand the pointer to
    `trackReach.ts` and do nothing else (no ghost, snap or preview). Entering resets a started run (`reset`).
  - `#key` and `#exit` (the tool notes' cross calls `exit`, tools.ts:700): with `reachOn`, both leave the mode and
    stay on Placing track. Leaving the track tool turns it off.
  - The pick: the body of `viaTrack` (lineTool.ts:118) moved into one shared track-point pick, `{edge, slot, at}`,
    without its `hasLine()` guard (which returns null outside stop editing); `viaTrack` keeps the guard and calls it.
    Busways answer empty in `track_reach`.
- **Asking:** a clock query `trackReach` (`workers/protocolEdits.ts` union, `workers/clockQueries.ts#QUERY_HANDLERS`)
  calls `track_reach`. One ask in flight; a newer pick replaces the waiting one. Hovering within the cached start part
  asks nothing. After an edit (new world snapshot) the same (edge, slot, at) is asked again; the old colours stay up
  until it lands.
- **Paint mode 5 "reach"**, the Profit view's path (a per-edge texture read in the stroke shader, renderer.ts:472):
  - `map/renderer.ts#setReach(rows)` packs, per edge id, its slots' parts (window scaled to drawn local units as
    `setProfit` does, and the four distances) into an r32f texture on unit 12, shared with Profit (never on together:
    `setTrackPaint` binds the one the mode reads; every unit below 16 is taken).
  - Uniforms per hover: start (edge, slot, part), `offB = s1 - s`, `offA = s - s0`. So hover along a part is uniforms
    and a redraw only.
  - **Shader, per fragment** (the varyings are at Firefox's 32 components, rendererShaders.ts:248, so no new one):
    the vertex shader sets `v_profit` (edge id) and `v_profit_at` (along the piece) for every track stroke in mode 5,
    as Profit does for parted pieces (:582-589), and the rail field into free bits of `v_stroke_flags` (bits 0-8 used).
    `STROKE_FS` then works out, for its rail, `ab = min(ab_B + offB, ab_A + offA)` (same for ba) and
    `d = min(ab + t*len, ba + (1-t)*len)` at its place t on the part; on the start part, from the point outward
    (|x - s| where its way allows) and the loop values; colour by `rampBlend` over `REACH_STOPS` on log10(d), no
    finite d plain track grey (`u_track`, as Speed and Profit). Per fragment keeps the white-pink at the pointer on a
    long straight, the peak where two ways meet, and the jump at a station cut.
  - **Which rail a stroke draws:** a rail field in `a_flags` (0 the whole piece, k + 1 rail slot k), set in
    `map/networkEdges.ts` `flagsOf(t)` from `order` (:622-629), with `RAIL_MASK`, one TS packer and its GLSL reader
    beside `lookFlags` / `PAIR_LOOK_GLSL` (networkTypes.ts:53-59). Free bits: 4, 8, 2048, 22, 23 (networkTypes.ts:26-53,
    strokeSlots.ts:8; check first). A double drawn as one stroke splits lengthwise as Direction does (rails 0, 1, by
    `v_cap.z`); 3+ drawn as one takes the nearest of its rails. No extra bytes per stroke.
  - **Edit time:** networkEdges.ts:595's cache check masks `~(LOOK_MASK | RAIL_MASK)`. A piece drawn rail by rail
    puts a nonzero field in rail 0's `f0`, so without the mask every such piece is rebuilt on every edit.
  - `main.ts:350`: `paint` is "reach" while `reachOn` and an answer is in; the Track display choice is untouched and
    comes back on leaving. No line strokes in a paint mode already (rendererDraw.ts:169).
- **Colour stops** (`REACH_STOPS`, both themes): 0 m #fbe4ec (white-pink), 300 m #f2d03b (yellow), 1 km #f08c2a
  (orange), 3 km #d9352b (red), 10 km #8c1d2a (dark red), 30 km #7d3fa6 (purple), 100 km #2f6dc8 (blue), 300 km and
  over #3a9e57 (green). Each step about 3.2x, so 50 m and 250 m differ as clearly as 50 km and 250 km.

## Readers of what L2 touches (sim: nothing moves; L1 only adds a read-only export)
- **Paint mode** (`0|1|2|3|4` grows a 5): rendererDraw.ts:101, :102 (stroke cache key: add the reach texture version
  and uniforms), :117 (buses plain grey, as Direction), :154-166, :169, :176, :232, :307, :444 (boxes pass binds
  textures), :473; rendererShaders.ts:115-140; rendererParts.ts:163 (`TrackPaint` union gains "reach");
  busLayer.ts:494 and :1225 (`"direction"` test matches "reach" too, `fill(-2)`, else buses fall to Profit's branch);
  oneWayMarks.ts:436-492 (chevrons as in Line view).
- **`a_flags`:** strokeLod.ts:147, :184 compare whole flags (rails are separate strokes already, nothing merges less);
  networkEdges.ts:595 (mask above).

## What the player will see
1. The track tool's bar has a new eyedropper button after keep placing. Hover: **"Show how far trains can go from a point"**.
2. Click it: the button lights. The tool notes read **"Checking how far trains can go"** with the cross ("Stop (Esc)",
   reused), and under it **"Click a track to keep this point."** (touch: **"Tap a track to keep this point."**).
   The button's name for screen readers: "Track reach".
   Line strokes go, as in the other track colour views; trains stay.
3. Hover track: every track is coloured by how far a train could go from the point nearest the pointer, white-pink
   there through yellow, orange, red, dark red, purple, blue to green; track no train can reach from there is grey.
   A gap shows as grey, or as a colour jump where trains must go a long way around.
4. Click track: the point stays there while she pans and hovers. The hint becomes **"Click off the track to follow
   the pointer again."** (touch, which has no hover: **"Tap off the track to clear the point."**). Another click on
   track moves it.
5. Esc, the cross or the button again: back to Placing track, Track display as before. Any other tool leaves it too.
   No legend, hover readout or mark at the point (below).

New strings: the four bold lines and two touch twins ("toolNotes.simple" gains the descriptor). L2 changelog: one raw
item, area build ("an eyedropper in the track bar colours track by how far trains can go from a point").

## Not asked for (out of the build until she says yes)
- **A hover readout** when pinned ("4.2 km", "No train can get here"); ui-panels.md "Every drawn quantity has a
  tooltip" argues for it, and I'd add it.
- **A legend** of the stops (the other track views have none, T-1499); **a mark at the pinned point**; **shunts and
  stub turns** as reversals (a switch, since they break "obey one-way"); a keyboard key.

## Edit time, hover cost, derived state
- **Edit time ok:** nothing runs on an edit with the mode off; with it on, one search after each edit lands.
- **Hover:** her Asia save (8,746 pieces, 9,215 nodes, 2,698 stations) is about 20k parts, 40k directed states, two
  searches: guess 30-100 ms in WASM, a few ms on NYC. Along one part: uniforms only. Onto another track: one ask in
  flight, latest wins, old colours stay. Pinned: no asks. Per answer a JS texture build and ~0.6 MB upload, as Profit.
- **Derived state:** none in the sim; the app's cached answer is keyed by world snapshot.

## Done commands, tests, screenshot (no standing check: no bug to guard)
- **L1:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, the ignored timing test (`-- --ignored
  --nocapture`), `node trainworld/checks/gates.mjs --change feature`. Budget "Trip figures, sim", no `--full`, no figure diff.
- **L2:** `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `node trainworld/checks/boot-smoke.mjs --city nyc`,
  `gates.mjs --change feature`. Budget "App logic": one game run, the screenshot.
- **Screenshot (L2):** `play.mjs` on `C:\Users\anita\Downloads\trainsworld-trainsworld-warsaw-day-356-day-378.save`,
  search Legionowo, track tool, eyedropper, pin on Line 3's track a few km before Legionowo heading in. Expected: the
  western platforms coloured, the eastern ones grey or far along the ramp. To `../artifacts/trainworld/T-7205/legionowo.png`;
  the save goes in docs/test-scenes.md "Her saves".

## Production files
- **L1:** sim/src/track/wasm/reach.rs (new: `Network::reach_from`, `TrackApi::track_reach`),
  sim/src/track/wasm/reach_tests.rs (new), sim/src/track/wasm.rs (mod lines), docs/code-map.md.
  Read only: compile.rs#moves_from, #turns_from, #cut_from; net/validate.rs#turn_point; wasm/vias.rs#put_line_via.
- **L2:** app/src/map/trackReach.ts (new), app/src/map/tools.ts#move, #clickNow, #tapNow, #key, #exit,
  app/src/map/lineTool.ts#viaTrack, app/src/map/rendererParts.ts (`TrackPaint`), app/src/ui/ToolBar.tsx#TrackBar, app/src/ui/widgets.tsx#Icon, app/src/ui/ToolNotes.tsx (hint, descriptor),
  app/src/main.ts (paint), app/src/map/renderer.ts#setReach, app/src/map/rendererDraw.ts#frameCtx, #strokeUniforms,
  app/src/map/rendererShaders.ts (TrackPaint, STROKE_VS, STROKE_FS, `REACH_STOPS`), app/src/map/networkTypes.ts
  (rail field), app/src/map/networkEdges.ts (`flagsOf`), app/src/map/busLayer.ts, app/src/map/oneWayMarks.ts,
  app/src/workers/protocolEdits.ts, app/src/workers/clockQueries.ts#QUERY_HANDLERS, app/src/i18n/messages/en.json,
  app/src/i18n/context.json, docs/ui-building.md "The track and station bars", DECISIONS.md, docs/code-map.md.
- Overlap: the launch's `overlap.mjs` check; rendererShaders.ts and networkEdges.ts are busy files.

## Goals check (GOALS.md)
- Serves T3 ("Trains run only on the track you can see, and turn back only where that track lets them"): it shows
  where they can (`--serves T3`). None less true: no edit cost with the mode off (P1); strokes gain no bytes and the
  texture lives only in the mode (P2). A big design (a new control): an ack for her.

## Estimate and builder
- L1 about 140 lines (search 70, export 20, tests 50): 40-50 min. L2 about 300 lines: 85-90 min (T-5852's 190-line
  landing was planned at 80-90). Astra for both.

## Neon's check (notes/T-7205-check.md), finding by finding
All checked against the code and taken: the networkEdges.ts:595 mask; per-fragment shading through `v_profit` and
`v_profit_at` (the 32-component varying cap is real, :248-262); `viaTrack`'s `hasLine()` guard (lineTool.ts:120);
the `TrackPaint` union, busLayer.ts:1225 and the cross's `exit` (tools.ts:707 goes to Select); a texture unit below 16
(shared unit 12 over a new one); the 150 ms note marked as reporting only; its text pass (periods and "a track", as
the other tool hints; the touch pinned hint, since touch has no pointer to follow). None rejected.

VERDICT: simplest
