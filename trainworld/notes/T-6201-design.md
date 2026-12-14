**Summary (for Anita)**
- The track you see and the line's stroke come from one place: the game engine's exact path for each rail.
- Trains use a second, rougher copy. The engine sends the middle of the whole bundle of tracks every 50 m, and the map then works out how far sideways the train's own track is and blends that between points.
- Past the end of a run the engine sends nothing, so the map guesses where the rest of the train lies. Three different guesses exist, each added after an earlier report.
- At Suurekivi põik the tram turns back just past the platform. The sideways blend runs across that turn, so the front cars slide from the bottom track to the middle of the four tracks.
- General fix: the engine sends the train's own rail, for the whole length of the train, and the map stops working out sideways positions or paths past an end.
- The existing "trains are on their track" check leaves out the sideways shift and the last 30 m at each end, the two places this keeps happening.

**1. Every place that decides where a car is drawn**

Sim:
- `sim/src/track/service/build.rs` `build_run`: a run is its path entries, with a turnback past a platform as two entries (out, back). It starts and ends at a stop node, which is mid-platform at a through station, so nothing exists past either end.
- `net/paths.rs` `start_stand`, `arrive_stand` (R40): the side and platform of a stand, not a path.
- `service.rs:1171` `Service::position`: run offset to a point on the piece's centre line (`geom::pos_at(net.edge_pieces(e), d)`), not the track's rail.
- `wasm/service.rs:184-220` `run_polyline`, `run_bends`: that point every 50 m, plus bend points.
- `wasm/runrows.rs` `line_run_rows`: per run the piece, track, window and direction, plus the MIRROR, RUNS_ON and SPREADS flags.
- `drawn.rs` `Rail`, `track_pos_at`; `wasm/polylines.rs` `rail_polylines`, `line_polylines`: the real rails and strokes. Trains never read these.

Worker:
- `workers/clockMain.ts` `drawnLine`, `drawnBack`: one sample row for run 0; run 1 gets its own only when it is not a mirror.
- `map/networkLines.ts:770-792` `makeSamples`: per sample, `lane` (how far a pair's tracks are apart) and `track` (the run's track offset from the centre, from `networkEdges.ts` `railOffAt`), signed by travel direction.
- `map/lineTails.ts` `rowTails`: 160 m past each row end along piece centre lines, the piece picked by straightest angle (`continuingEdge`).
- `map/terminalBays.ts` `terminalEnds`, `assignBays`, cached in `workers/clockBays.ts`: per trip, own or other platform, the overhang distance, `BAY_RUNS_ON`.

Shader (`map/rendererShaders.ts` `TRAIN_VS`):
- `trainDist` (1300): time to distance, and which row.
- `endClear` clamp (1505): the train's middle may sit at the stop, so half of it is past the row's end.
- `rowAt` (1449): past the end, the other run's row when `BAY_RUNS_ON`.
- `lineAtX` (1436): past the end, the tail, else straight on.
- `trackAt`, `laneAt`, `shiftAt` (1397-1426): sideways is a straight blend of the two neighbouring samples' offsets, applied along the car's chord normal.
- `acrossAt` (1459): an invented 50 m ease to "the other track".

CPU twins: `map/networkEval.ts` `tripAt`, `pointAt`, `lineAtX`, `trainCarAt`, and `map/trainGuard.ts`. They have no `rowAt`.

What each case assumes for the part of the train away from its reference point:
- **Line's end, through station:** tail or straight on, with the sideways offset frozen at the end's value.
- **Dead end:** the train is clamped inside the row.
- **Turnback at the platform:** as a line's end.
- **Turnback past the platform:** the row folds back on itself and cars ahead of the middle follow the fold. The offset's sign flips at the fold. RUNS_ON is also set, because the last entry and the next run's first are not a turn (`runrows.rs:92-101`), so `rowAt` applies too.
- **Crossover:** a crossover piece is in the path, sampled as centre plus offset at 50 m. A Terminal's other platform is the invented ease, not the scissors' rails.
- **Between two runs:** two separate trips; only `BAY_RUNS_ON` bridges them.

**2. The fact worked out twice**

"Where is this run's track": the rail a run is on, and what track lies under the rest of the train.
- **Copy A:** sim `Rail`, read by rails and line strokes (R37), exact to 5 cm.
- **Copy B:** trains. Centre line at 50 m, plus offsets the app works out again in `makeSamples`, plus the shader's blend, plus three app-made continuations (tail, other run's row, straight on).
- The CPU and GPU versions of B also differ, since the CPU has no `rowAt`.

The screenshot case:
- **Read from the picture:** the rear cars are on the bottom track. The front car leaves it at a steady angle of about 26 degrees, and the cab sits on the middle track, which is the centre line of the four tracks.
- **Read from the 12-11 diagnosis note (an earlier save of this station):** run 1 ends "986 dir 0, 986 dir 1", a turn just past the platform, and that end is marked RUNS_ON.
- **Inferred, not run:** the samples either side of the turn hold +offset and -offset, because the sign follows travel direction. The shader blends them through zero, which is the piece's middle. Two offsets of about 13 m over a 50 m gap give about 0.5 m sideways per metre, which matches the angle.
- **Where the old diagnosis falls short:** it blames `rowAt` alone, but that picks a stretch along the track and does not explain a sideways move.
- **To settle it:** one probe of that trip's row samples and `a_bay` on her day-121 save.

**3. Why each earlier fix didn't prevent this**
- **T-2980 (11-10):** invented the ease to the other platform.
- **T-3053 (11-10):** put the train's middle at the stop. That created the half train past the row's end, and filled it with a straight line.
- **T-3250 (11-12):** gave run 1 its own row, still centre line.
- **T-4034 (11-22):** added the per-sample track offsets. This is the copy at fault here.
- **T-4075 (11-24):** fixed the centre line between samples. Its check says "its own track's side shift left out" and skips 30 m at each end (`checks/t4075-on-track.mjs:4-5, 64-65`).
- **T-4811 (11-29):** added the RUNS_ON flags.
- **T-4816 (12-01):** one end shape, keyed on RUNS_ON, GPU only. A turn past a platform also sets that flag.
- **T-5459 (12-04):** tails for one more end shape. They follow centre lines picked by angle, not the rail or the sim's moves.
- **T-5639 (12-07):** closed without code.
- **T-6088 (12-10 to 12-14):** fixed timing and the chord at a held jump, not the path.
- **T-6201:** open; proposes one more condition on the flag.

**4. Simplest model**

Invariant: every car is drawn at a point the sim returned from `track_pos_at`, for a track on its train's body path. The app only measures distance along that path. It never moves a car sideways and never extends a path.

- **Owner:** the sim's `Run`.
- **What it returns:** the same `run_polyline` and `run_bends`, but sampled on the run's own rail, and extended at both ends by the track the standing train covers. That is the platform's own track (R40, R41), or the next run's first metres where the train carries on. One extra number per row says how long the lead-in is.
- **Readers:** `lineAt` in the shader and its CPU twin, nothing else.
- **Deleted:**
  - the train `track` samples, `TrackRun`, `trackAt` and the track texture
  - `lineTails.ts`, the tail texture and `lineAtX`
  - `rowAt`, `BAY_RUNS_ON` and the `runsOn` branches in `terminalBays.ts` and `clockBays.ts`
  - the straight-on fallback
- **Kept for now:** the fixed 2 m on a plain double. The line stroke uses the same rule there (E19).
- **On the edge:** `acrossAt` for a Terminal's other platform is the same kind of guess and would need the sim's alternate rows. I'd leave it out of this work.

Smaller fix: T-6201's change (RUNS_ON only where nothing reverses after the last stop) is a few lines and may clear this station. It does not explain the sideways move and leaves the fault class in place. The smallest step that removes the class is landing 1 below, a one-function change in `Service::position`.

**5. Cost**
- **Landing 1:** rail samples, track samples deleted, the standing check added. About 80-100 minutes of one agent. T-4075 took 80 (Opus) in the same files; T-4811 took 96 (Sonnet).
- **Landing 2:** body leads from the sim, deletions, CPU twin. About 80-100 minutes.
- **Reviews:** 10-20 minutes each, as T-6088's rounds were. `notes/landings.jsonl` holds no minutes; these figures are from `notes/agent-tokens.jsonl`.
- **Memory:** about 1.4 MB less per copy on NYC (16 bytes for each of 90k samples), a few more bend points at station throats, and a few samples per row for the leads in place of 272 bytes of tail. Close to nil overall.
- **Upload per train:** unchanged.
- **Per edit:** `position` is called about 36 times per 50 m interval for bends. The rail must be built once per entry, not per call. I did not read the cost of `rail()`, so this needs one `edit_bench` and one `perf_bench` on NYC.
- **Per frame:** fewer texture reads.
- **Could look worse, reversal:** a train spanning a reversal draws doubled back on its own track until landing 2.
- **Could look worse, bundles:** a train's slot in a bundle zoomed out is read relative to its samples (T-6238, landed 12-13). It must be re-based on the rail, or trains sit beside their stroke at mid zoom.

**6. What a player sees**

Trains at end stations lie along their platform's track. Through spread stations and throats, cars follow the rail's curve. A tram turning back past a platform stays on that track.

Not asked for:
- Picking, follow and train sound use the CPU place, which already differs from the drawn one at carry-on ends.
- The other-platform ease is multiplied by `lane`, which is 0 on spread pieces, so it probably does nothing at most stations now (inferred).
- `splitsAt` still draws a single-track station as two tracks in the app.
- Why line 61 turns past the platform and not in it is still unread.

**7. Standing check**

Rewrite `t4075-on-track.mjs` to run on her Tallinn day-121 save, Amsterdam and NYC:
- For every trip over ten game minutes, each car's middle and both ends (`trainCarAt`) must lie within 0.5 m of a sim rail (`rail_polylines`) of a piece in that run's rows.
- Include the side shift and skip nothing at the ends.
- Keep the existing GPU-equals-CPU step.
- It should fail today on Tallinn.

No plan file written: this session is read-only.

Current train drawing against "never drawn off track": FAIL. The path is derived in the app and repaired case by case.

VERDICT: simplest
