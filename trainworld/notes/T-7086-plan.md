# T-7086 plan: trains on the other platform follow the real track (landing 2 of T-7082-plan.md)

**Call made mid-build, 12-19 06:22 (orchestrator, answering t7086's question 1):** (A). Fix the fault in runrows.rs: MIRROR only when the two runs are on different tracks of the piece, add the Rust test, run agent_cargo.py test --full and agent_cargo.py wasm, then rerun t4075-on-track.mjs on Leeds. Check every other reader of MIRROR (grep) still gets the right side, and name them in your report. Question: "On Leeds save, t4075-on-track.mjs passes alt (1239 other-platform points, max 0.075 m) and GPU/CPU (max 0.005 m), but fails rail.max = 4.06 m on line 1 run 1. Cause: pre-existing bug in sim/src/track/wasm/runrows.rs:177 where MIRROR is set when run 0 and run 1 share the same track (path_key(a) == path_key(b)) on a 2-track piece (not drawn_by_track), so the app negates sampleSide (-2 m -> +2 m) and puts run 1 on the wrong track. Previously changesTrack + acrossAt + result.slide masked it at the end of line 1. Options: (A) fix runrows.rs:177 so a 2-track non-drawn_by_track piece requires path_ke"

**Call made mid-build, 12-19 07:11 (orchestrator, to t7086):** Review findings: artifacts/trainworld/claude-reviews/t7086-code.md (FAIL, no plan problem). Orchestrator calls: (1) keep the MIRROR fix, it is the right rule; count how many lines stop being MIRROR on the Leeds save and on NYC (one read each in your game runs), and take one Leeds Terminal-end screenshot master beside tree at z16 and z17.8 into artifacts/trainworld/review/t7086-terminal-ends.png so the stroke change can go to Anita; I'll run the perf_bench myself. (2) Fix t2980-terminus.mjs to use at.gr === 0 ? at.s : L - at.s as t4153-net.mjs does. (3) Drop railPos: put side back into shiftAt(lb, side, pxm) as the review describes, so trains on their own track cost what they did. (4) Pass the meta length into terminalBays.ts's s = rowLen - d / L.z - d as acrossAt did. Then typecheck, the TS tests, agent_cargo.py test --full, wasm, the Leeds on-track and terminus checks, gates, and report. Ask before you change an existing test's expected result.

Opus planner, 12-19, read only, nothing run. Written against master d2a7e8f00 plus T-7082 as it stands in tree t7082
(uncommitted there). Paths are under `trainworld/` unless they start otherwise.

**Differs from what was asked or planned (9c), for her to know:**
- At a **v0.4 turning end** (no crossover fits, so the departing row starts on the other track), a train now **steps
  across as it leaves** instead of sliding over a made-up 50 m diagonal (ui-map's "leaves over the diagonal behind it
  instead of jumping across" reverses). It is the same `acrossAt` slide her 12-18 "yes please get rid of it" covers, and
  the sim itself switches track there; no track exists to draw a slide on.
- Landing 2 of T-7082-plan.md planned new `altWays` / `endThroat` buffers and a `u_alt` texture. This plan carries
  both inside `lineTail` instead: TRAIN_VS already samples 15 textures, and WebGL2 only promises 16 to a vertex shader.

## What it assumes from T-7082 (check on rebase)
- `RunRows.throat[r]`: metres from run r's last stop back to the outermost node where any path of that end leaves or
  joins the arriving run; 0 where the run doesn't turn.
- `RunRows.alt`: per spreading end, way in as `(run r, end 1, s0 = join, s1 = run length)` and way out as `(run after r,
  end 0, s0 = 0, s1 = join)`, `pts` in plane metres (as `run_samples`), evenly spaced over the way, ordered by rising s;
  each way's join point lies within 0.5 m of its run's own rail (`t7082_real_saves_partner_ways`: 0 failures).
- An end spreads only when both ways join (her 12-19 call), and at a spreading end the departing row starts on the
  arrival track (T-7000), so its trains keep their place code from arrival to departure.
- `clockPatchLines.ts applyLinePatch` drops run 1's ways when only `back` is patched (T-7082 already does this).

## Simplest model and invariant
- **Invariant (R37, an existing row): a train's point at distance s along its run is the sim's track there: inside a
  partner way's window when its place at that end is the other platform, else its run's row.** No train point is made
  up from an offset across the row.
- **Store once.** The sim fixes the ways once per service build (`EndAlt.way_in`, `way_out`) and sends them with the
  run rows. The clock worker turns their points into world units once per `RunRows` object (a WeakMap, so an edit
  converts only lines whose rows changed) and the network build writes them into `lineTail` each build, beside the tails, as offsets from the row's
  own end point (the sample at d = 0 or the row length), which is how tails already survive anchor moves without
  `localNetwork`. Each line gets a small header there: its two throats and four way slots (run x end: window s0, s1,
  first point, count).
- **One owner of where a train point comes from:** terminalBays.ts `trainRowAt` (TS) with its GLSL exported beside it,
  as lineTails.ts does with `tailAt` / `tailGlsl`. From a trip's bay codes, run and s it picks: the other run's row past a
  runs-on end (today's `rowAt`), a way slot, or its own row. `bayP` and `endClear` move into the same GLSL export (T-7055's
  bay maths). TRAIN_VS, PROBE_VS and networkEval `tripAt` all call it. On a slot the point is the way's (side 0), and
  lane, band and level are read from the row at the same distance, so the join with the row is seamless. Past a way's
  stop end at a through Terminal it runs straight on from the way's last segment, as `lineAtX` does past a row with no tail.
- **One frame for place codes.** `BAY_OWN` names the arrival platform track and `BAY_OTHER` its partner, for a trip's
  end and its next trip's start alike. `changesTrack` and `TerminalEnd.cross` go (since T-7000 `cross` is false at every
  spreading end, and it only fed the slide), and the guard's `leftFrom` stops flipping codes. Seen while planning: that
  flip marks the other platform as taken while a train leaves, so today an arriving train is not held for a leaver on
  its own platform. Confirm in code before changing it; if any spreading end can still have `cross` true, stop and report.
- **Throat replaces the 50 m.** The guard holds an arriving train short of `max(platform, throat)` plus `GUARD_GAP_M`,
  read from the line's header; `assignBays` frees a place once the next trip is `max(p, throat)` plus 200 m out
  (`TerminalEnd.throat` from `runRows.throat`, mixed into clockBays `endLook`).
- **Why nothing simpler:** a sideways shift of the row can't reach Middleton's real tracks (the row is on crossover 172,
  the partner train on 170 t0). A new texture would take WebGL2's last guaranteed vertex unit. Converting in the sim
  isn't possible: world units depend on the app's frame.

## Track rules (0 added, 0 removed, 0 rewritten)
- R37 is the rule enforced; its code column gains `app/map/terminalBays.ts` `trainRowAt` and `app/map/lineTails.ts`
  `rowWays`. R38's `bandConstants.ts acrossAt` is a different function and stays. E30 unchanged (sim side).
- Goals: serves L4. No refusal, rollback or undo added; no goal made less true. L4 stays untrue where the sim itself
  jumps (v0.4 turning) and past a row or way end with no tail (T-6477 holds it).

## Changes (one landing; split line at the end)
- **map/runRows.ts:** `AltWayPts` documents plane metres (unchanged data).
- **workers/clockMain.ts `stateSteps`** (where `ns` is built): `ns.wayWorld`, each line's way points in world units
  (`worldXY`), cached per `RunRows` object; the same pattern as `buildingLL` beside it (a `ClockState` field,
  protocolState.ts). **map/networkLines.ts `buildLines`:** for each rail line, `rowWays` beside `rowTails`.
- **map/lineTails.ts:** after the rows' tail texels, per line a header (throats, four slots) then the slot points;
  `rowWays` (writer, from `wayWorld`), `wayAt` and `throatAt` (TS readers), `waysGlsl` (GLSL reader). The row
  count it is laid out by is passed in, not read off the array length.
- **map/terminalBays.ts:** `trainRowAt` and `TRAIN_ROW_GLSL` (with `bayP`, `endClear`); `TerminalEnd.throat`;
  `terminalEnds` fills it; `assignBays` start = arrival code, free distance from the throat; `BAY_OWN` doc; delete the rest
  (Deletes).
- **map/rendererShaders.ts `TRAIN_VS`:** `rowAt`, `acrossAt`, the local `bayP` / `endClear` go for `TRAIN_ROW_GLSL`;
  `shiftAt` loses its `across` argument. **`PROBE_VS`:** returns `trainRowAt`'s point and side, so the existing GPU/CPU
  check covers ends; it gains `a_bay`, `u_tail`, `u_tail_rows`.
- **map/rendererTrains.ts `probe`:** `a_bay` in its VAO; `u_tail`, `u_tail_rows` in `probeU`. **map/rendererDraw.ts:**
  `u_tail` binding moves from `trainsPass` into `bindTrainTextures`; `u_tail_rows` is the line table's row count.
- **map/networkEval.ts `tripAt`, `pointAt`:** `trainRowAt` for every point; `across` leaves the result; `point(x)` says
  whether it is on a slot. **map/cameraFollow.ts `whereIs`:** passes the trips' bays, as pick.ts does.
- **main.ts `checkPrecision`:** passes each hour's `bays` to `setTrips` and to `tripAt`.
- **map/trainGuard.ts:** hold point from `throatAt`; `leftFrom` becomes "the start code's place"; `TURNBACK_M` import goes.
- **workers/clockBays.ts `endLook`:** `throat` in, `cross` out.
- **checks/t4075-on-track.mjs `onTrack`:** the `slide` group goes; a car on a slot is measured against both runs' rows
  plus the line's `LINE_ALT` rows, so every car, the other platform's included, must sit within 0.5 m of a rail.
- **Docs:** ui-map "Places at a line's end" (drawn along the partner ways; v0.4 ends step across; holds short of the
  throat); DECISIONS.md (the lie: a trip keeps its run's timetable spread over its way, a few metres over 100-300 m;
  v0.4 ends step); track-rules R37 code column. One changelog item (map, `--fix`).
- **If T-7025 task 2 lands first:** it edits the band term in `shiftAt` and `pointAt` (`lineShiftPx`); this removes the
  `across` term beside it. Keep both.

## Readers, from a search (master; T-7082's own are in its diff)
| What | Readers | Owner |
|---|---|---|
| `acrossAt` (bays) | terminalBays.ts:458-473; networkEval.ts:12, :321, :333, :335; rendererShaders.ts:1566-1583, :1673-1674; `at.across` in checks: t4075-on-track.mjs:107, t2980-terminus.mjs:100 (column read at :123, two trains on one platform), t4153-net.mjs:298 (side times `across`) | deleted; `trainRowAt` (checks read `point(x)`'s slot instead) |
| `TURNBACK_M` | terminalBays.ts:14, :217, :466, :470; rendererShaders.ts:16, :1576, :1580; trainGuard.ts:37, :1190 | deleted; `runRows.throat` |
| `CLEAR_M` | terminalBays.ts:217, :415 | terminalBays.ts `assignBays` |
| `rowAt` (runs on) | rendererShaders.ts:1559-1564, :1632, :1657-1658; TS twin networkEval.ts:325-332 | `trainRowAt` |
| `bayP`, `endClear` | terminalBays.ts:206, :209; GLSL copies rendererShaders.ts:1539-1542, :1575, :1579, :1616-1617; networkEval.ts:12, :324; trainGuard.ts:37, :1160, :1190 | terminalBays.ts (TS and GLSL) |
| `cross`, `changesTrack` | terminalBays.ts:233, :243-252, :288, :295, :299, :440; workers/clockBays.ts:38; workers/clockBays.test.ts:12 | deleted |
| `leftFrom` | trainGuard.ts:41, :1175, :1178, :1218 | trainGuard.ts |
| TRAIN_VS text and `u_tail` binding pinned by a test | curvedTerminus.test.ts:125 (`lineAtX(Rc, rc, dc)`, `Rb`, `Rf`), :148-151 (`uniform1i(rnd.trainU.u_tail, n)` and its `activeTexture` in rendererDraw.ts) | the test follows `trainRowAt` and `bindTrainTextures` |
| `lineTail` | networkLines.ts:948, :1002, :1397, :1401, :1415; network.ts:372; networkTypes.ts:308; renderer.ts:783; rendererDraw.ts:1071-1073; networkEval.ts:277-278; rendererShaders.ts:1493-1494, :1554; workers/clockPost.ts:148 (`SAME_FIELDS`, unchanged); curvedTerminus.test.ts:61-68 | lineTails.ts |
| train position from `tripAt` | pick.ts:496 (bays); cameraFollow.ts:35 (no bays); main.ts:1109 (no bays); checks/t4075-on-track.mjs:98 (bays); checks/t1965-follow.mjs:163 (no bays, against `probe` at :160); `s` only, unchanged: networkTips.ts:77, TrainInspector.tsx:34 | networkEval.ts `tripAt` |
| `PROBE_VS` / `probe` | rendererTrains.ts:404-416; networkEval.test.ts:29; main.ts:1107; checks: smoke.mjs:277, t1965-follow.mjs:160, t2194-ferry-tool.mjs:125, t2899-loops.mjs:56, :161, t2981-oneway.mjs:41, t2987-top-speed.mjs:34, t4075-on-track.mjs:116 | rendererShaders.ts |
| `ns` (network build input) | clockMain.ts:966-970, :997; `buildingLL` precedent protocolState.ts:624, networkStations.ts:770, :782 | clockMain.ts `stateSteps` |

## Deletes
- terminalBays.ts `acrossAt`, `TURNBACK_M`, `CLEAR_M` (a named 200 m stays), `smooth`, `changesTrack`, `TerminalEnd.cross`.
- TRAIN_VS `acrossAt`, `rowAt`, its own `bayP` / `endClear`, `shiftAt`'s `across` argument; the `TURNBACK_M` import.
- networkEval.ts `across` and the inline runs-on row switch in `tripAt`.
- trainGuard.ts `leftFrom`'s flip; t4075-on-track.mjs's `slide` group.
- ui-map's "over the 50 m past the platform" and "instead of jumping across" sentences.

## What the player will see
At a Terminal where trains use both platforms, a train on the other platform runs on the real track: leaving, it goes
straight out along its own track and takes only the crossovers that are there; arriving, it takes the real crossover
in. No swerve past the platform end. Clicking a train and following it with the camera use the same track. A train
waiting for a busy Terminal stops short of where its tracks really part, so a little further back or closer in than
the old 50 m, and it now also waits while the train leaving its platform is still on it. Where no crossover fits
(v0.4 turning), a train that came in on one track steps across to the other as it leaves.

## Not asked for (out of the build until she says yes)
- Idea: at a v0.4 turning end, a faint dashed mark between the two platforms, so it's clear trains turn there with no
  crossover? I'd lean no until someone asks.
- Idea: the train panel could say "waiting for a platform" while the guard holds a train short of a busy Terminal?

## Edit time
No whole-world scan in a loop over stops, pairs or lines. Ways are written in the per-build pass `rowTails` already
makes, only for spreading lines (a few hundred points each); their world conversion is cached per `RunRows` object.
The shader reads a slot only for trips whose start or end code is the other platform. No cache skipped.

## Derived state
The ways and throats are the sim's, carried in `RunRows` and rewritten into `lineTail` whole each build, as tails are.
The one new derived thing is the WeakMap of converted points, keyed by the `RunRows` object it came from, so it can't go
stale. `TerminalEnd.throat` is rebuilt with `terminalEnds`; clockBays' signature includes it.

## Production files
- trainworld/app/src/map/lineTails.ts#TAIL_ROW#tailBase#rowWays#wayAt#throatAt#waysGlsl
- trainworld/app/src/map/terminalBays.ts#TURNBACK_M#CLEAR_M#BAY_OWN#bayP#endClear#TerminalEnd#changesTrack#terminalEnds#assignBays#smooth#acrossAt#trainRowAt#TRAIN_ROW_GLSL
- trainworld/app/src/map/rendererShaders.ts#TRAIN_VS#PROBE_VS
- trainworld/app/src/map/rendererTrains.ts#probe; trainworld/app/src/map/rendererDraw.ts#trainsPass#bindTrainTextures
- trainworld/app/src/map/networkEval.ts#tripAt#pointAt; trainworld/app/src/map/cameraFollow.ts#whereIs; trainworld/app/src/main.ts#checkPrecision
- trainworld/app/src/map/networkLines.ts#buildLines; trainworld/app/src/workers/clockMain.ts#stateSteps; trainworld/app/src/workers/protocolState.ts#ClockState; trainworld/app/src/map/runRows.ts#AltWayPts
- trainworld/app/src/map/trainGuard.ts#leftFrom#*; trainworld/app/src/workers/clockBays.ts#endLook
- trainworld/app/src/map/curvedTerminus.test.ts#*; trainworld/app/src/map/networkEval.test.ts#*; trainworld/app/src/workers/clockBays.test.ts#*
- trainworld/checks/t4075-on-track.mjs#onTrack; trainworld/checks/t2980-terminus.mjs (the `at.across` column at :100 becomes whether the middle is on a way slot, read at :123); trainworld/checks/t4153-net.mjs (drop `* at.across(de)` at :298: a slot's side is 0); trainworld/checks/t1965-follow.mjs (pass `r.tripBays` to `tripAt` beside `probe`); trainworld/docs/ui-map.md; trainworld/DECISIONS.md; trainworld/docs/track-rules.md (R37 code column)

## Tests and done
- curvedTerminus.test.ts (copy its hand-built `lineTail`): a line with a way slot; `trainRowAt` gives the way point
  inside the window for an other-platform end and start, its own row outside, the row where no way was sent, straight on
  past the way's stop end; a way point read back from its offset equals its world point. Its TRAIN_VS text pins (:125)
  and `u_tail` unit pins (:148-151) move to `trainRowAt` and `bindTrainTextures`, still asserting a unit below 16.
- networkEval.test.ts: TRAIN_VS and PROBE_VS each contain `TRAIN_ROW_GLSL` once and no other `endClear` or `bayP`.
- clockBays.test.ts: fixture without `cross`; a changed throat changes the line's signature.
- Game run (the deciding check): `agent_cargo.py wasm`, then `SAVE=artifacts/trainworld/scratch/t7082/fetched/trainsworld-leeds-day-26.save
  node trainworld/checks/t4075-on-track.mjs http://localhost:<port>/` passes its own `verify` (every car within 0.5 m of
  a rail; GPU and CPU within 0.05 m), and the report names how many other-platform cars it measured (expect more than 0;
  0 means the ways never reached the train, stop). One screenshot at Middleton z17.8 (copy
  artifacts/trainworld/scratch/d7082/p3.js and middleton-z178.png): the leaving train goes straight out on the top
  track, the arriving one takes leg 176.
- Done: `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/curvedTerminus.test.ts
  src/map/networkEval.test.ts src/workers/clockBays.test.ts`; `node trainworld/checks/shader-varyings.mjs`; the game run;
  `node trainworld/checks/track-rules.mjs`; `node trainworld/checks/gates.mjs --change fix`. Budget: App logic.

## Estimate and builder
About +260/-200 lines across 16 files, near T-6201 (TRAIN_VS sides, +273/-404, 37 min of Astra plus reruns) with a
wasm build and one Playwright run on top: **about 95 min, Gemini Neon**. If it runs long, the split line is: drawing
(lineTails ways, `trainRowAt`, shaders, networkEval, follow, t4075) first; the guard part (throats in the header, the
hold point, `CLEAR_M`, the `cross` / `leftFrom` fold, clockBays) as a second task. `TURNBACK_M` then goes with the second.

VERDICT: simplest
