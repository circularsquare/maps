# T-6088 plan: a train standing at a turnback draws on one track, steady

**Folded at launch (orchestrator 16):** notes/T-6088-check.md (PASS WITH FIXES) gaps 1-4 are part of this plan: read them there and do each (the drawn pill's `ends` from its own half-length, the three extra readers, the test through `TRAIN_VS`/`PROBE_VS`, the comment arithmetic). If step 1 names the guard rule that holds a shunting train 20-30 min, say which in your report; don't fix it here (it becomes its own task).

Written 12-10 against master 226fa8387. Paths are under `trainworld/app/src/map/` unless they start otherwise. Nothing
here was run; the diagnosis is artifacts/trainworld/review/turnback-flicker-diagnosis-2026-12-10.md.

## The diagnosis, checked against the code
- **Right:** TRAIN_VS reads its heading from a chord `lineAtX(carD -+ h)` and shifts each end by the lane and band
  there (T-2182); T-6076's per-sample band and `off` are signed by the sample's own travel, so across a fold in the
  row the two ends get opposite band shifts along one `nrm`. There is no CPU copy of the chord.
- **Not right: "the turnaround is stood at that point".** A shunt past a run's last stop is that run end's own turn
  (validate.rs `end_turns_on`). The timetable stands **0 s** there (service/build.rs `with_ends`: `ends[e].3`), and
  the train's middle is never at the fold: it brakes to `at - d` and the zero stand is pushed at `at + d`
  (profile.rs `run_planned`, `leave(i + 1)`), with d = half the train + 20 m (build.rs, `BARE_END_CLEAR_M`). So:
  - the real-length chord never reaches the fold; only a pill drawn longer than its train (the minimum pill length,
    zoomed out) folds, and then the chord is 2d long and points the right way: a **steady** tilt, not a flicker;
  - a 20-30 minute stand there is **the train guard's lag**, not the timetable. Every guard hold turns a place into a
    time through `trainGuard.ts#timeAt` (or `#singleSpan`'s stand scan). For any place inside the jump
    (between `at - d` and `at + d`) `timeAt` returns the jump instant T itself, and a zero stand right after it
    gives `singleSpan` x = T too. The guard then pins the trip time at T every frame.
  - The shader works the trip time out in float32 (`u_time - a_trip.y - a_lag`, `POS_GLSL#trainDist`), about
    1e-3 s of noise, so held at T it picks the braking phase (at `at - d`, on the way out) one frame and the stand
    phase (at `at + d`, on the way back) the next. The two are the same place on the ground, but each is drawn on
    the right-hand track of its own direction: **flickering between the two tracks, for as long as the hold lasts.**
    This is older than T-6076 (the lane side alone flips).
- So the flicker is most likely the held time, and the chord fold is a steady cousin zoomed out. Step 1 confirms this
  in a few minutes before any edit.

## Simplest model and invariant
- **Invariant: a drawn train is on one leg of its run, the one its timetable puts it on. No read the renderer makes
  for it falls across a reversal: not its time (a time held at a jump belongs to the phase after it) and not its
  chord (the chord spans the train's real body, which the timetable keeps on one leg).**
- **Time:** one rule in the one place that turns a trip time into a phase: a time within `PHASE_EPS_S` of a phase's
  start is in that phase. It goes in `networkEval.ts#phaseAt` and `POS_GLSL#trainDist`'s search, which are twins
  ("the shader's arithmetic in float64"), from one exported constant.
  - `PHASE_EPS_S` = 1/32 s. Basis: tau's float32 error is at most about 2.5 float32 steps of its largest operand;
    below 2^15 s (9 h) a step is 2^-8 s, so under 0.01 s. 1/32 s is three times that. A moving train changes phase
    1/32 s early, which nobody can see.
  - A held train then always resolves to the stand after the jump. That is where an unheld train is drawn for a
    turnaround too ("drawn jumping once as it stops", track-and-service.md "Reversing partway").
- **Chord:** `h` in TRAIN_VS `main` is half the train's real length (a pill: `totalM`; a car: its own length), never
  the minimum-size pill's. The bogies sit at the real ends (T-047's own reason), and the timetable keeps the real
  body off the fold (d >= half the train).
- **Why nothing simpler:**
  - Fixing the guard instead means three hold paths (`timeAt`, `singleSpan`, the free-again branch at
    `update`) learning where jumps are, and still a margin against float32. `phaseAt`/`trainDist` own the time-to-phase
    step for everyone: the guard, picking, the probe and the shader.
  - Storing each row's fold points (a new per-row table the shader searches) would bound the chord exactly, but the
    timetable already keeps the real body off the fold, so the real-length chord needs no new state.
  - The diagnosis's fix (detect a chord under half the pill, then read the centre) is a detect-and-repair branch. It
    misses the held-time flicker, and its centre reads `carD -+ 1 m` would straddle a fold the centre sat on.
- **Not covered, on purpose:** lane and band values are mixed linearly within the 50 m sample interval holding a
  fold (uniform samples), so a short train's middle standing inside it can sit a little off its track, steady. Not
  worth a task unless step 4's screenshot shows it.

## Steps
1. **Probe (about 10 min, own Vite).** The diagnosis's scene, built by the player's path with `play.mjs`: double
   track 0-3000 m, stations at 800 and 1800, a crossover about 300 m past the east one, no Terminal, line A-B. Run
   until a train turns back east of 1800. Read through `play.mjs sim '<page expression>'`: that trip's `guard.lag`,
   its trip time, the profile's phase times around the reversal, and which guard rule holds it (`singleWait`,
   `waitRes`, `gapped`). Then screenshot two frames at z16.
   - **Stop rule:** if the held time is not within 0.01 s of a phase start where s jumps, and the chord is not
     folded, stop and report what you read. Neither fix below would then be shown to cover her case.
   - Record which guard rule holds it and for how long, for the orchestrator (see the question at the end).
2. **Time:** export `PHASE_EPS_S` from networkEval.ts with the basis above as its comment. Use it in `phaseAt`'s
   comparison and in `POS_GLSL#trainDist`'s binary search (interpolated, as `TEX_W` is). `tt` stays `max(tau - p.x, 0)`.
3. **Chord:** TRAIN_VS `main`, the `h` line: half of `totalM` for a pill, of `pitchM` for a car, at least 1 m. Keep
   the three `lineAtX(...)` call strings that curvedTerminus.test.ts:121 looks for.
4. **One game run** in the same scene: z16 two frames during the hold (one track, the same in both), and one frame
   zoomed out (z13) of a train at the turnback, not turned across the track. One more frame of an ordinary train on a
   curve zoomed out, against master's shot in the same run, to show the heading still follows the track.
5. Docs, changelog, gates.

## Readers, from a search (each with its one owner)
- **`phaseAt`** (owner networkEval.ts): networkEval.ts:178 `profileS`, :189 `profileV`.
  - `profileS` readers: networkEval.ts:314; pick.ts:286; stationLife.ts:227; trainCull.ts:318; trainGuard.ts:740,
    :895, :970, :1185, :1247, :1295, :1375, :1395, :1448, :1450; checks/t1071-train-count.mjs:154;
    checks/t3264-overlaps.mjs:136. All read the phase the same way the shader does, now with the same tolerance.
- **`POS_GLSL#trainDist`** (owner rendererShaders.ts): the search at :1203-1207; POS_GLSL is in TRAIN_VS (:1268)
  and PROBE_VS (:1631, rendererTrains.ts:344 compiles it). Both get the rule.
- **`h`** (owner: TRAIN_VS `main`, local): read at :1433-1434 (chord ends), :1450 (`acrossAt(carD -+ h)`, end shifts).
  curvedTerminus.test.ts:121 asserts the call strings `lineAtX(Rb, rb, db)` and `lineAtX(Rf, rf, df)`.
- **`PHASE_EPS_S`** (new, owner networkEval.ts): `phaseAt` and POS_GLSL only.
- logoNetwork.ts:173 builds its own phase tables for POS_GLSL (no jumps that a guard holds): unaffected.

## Deletes
- Nothing. (No fold detection, no per-row fold table, no change to the guard's hold paths.)

## What the player will see
A train that turns back by running past the last station and reversing on a crossover now stands on one track
while it waits there, steady, instead of flickering between the two tracks. Zoomed out, a train standing at any turn
back is no longer drawn turned across its track. How long the train waits there is unchanged by this task. No
new text, no new control.

## Edit time
- Nothing per edit or preview. Per frame: one add in the shader's phase search and in `phaseAt`; `h` is one
  expression. No scan, no cache skipped.

## Derived state
- None. The constant is read by both twins; nothing is stored.

## Production files
Code:
- `trainworld/app/src/map/networkEval.ts#phaseAt#PHASE_EPS_S`
- `trainworld/app/src/map/rendererShaders.ts#POS_GLSL#TRAIN_VS`
- `trainworld/app/src/map/networkEval.test.ts#*` (new)

Docs:
- `trainworld/docs/ui-map.md` "Trains", **Shape**: a pill is turned along the chord between its train's real ends;
  **On its own track**: a train held where it reverses is drawn at its stand after the turn.

## Done command and tests
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- **New `networkEval.test.ts`** (the orchestrator runs it: from `trainworld/app`, `npx vite-node src/map/networkEval.test.ts`):
  - on a hand-made phase table with a jump (braking to s = 100 at t = 50, a zero stand at s = 180 from t = 50,
    then accelerating), `profileS` at t = 50 - PHASE_EPS_S / 2 and at t = 50 is 180, and at t = 49 is short of 100;
  - POS_GLSL's search compares `tau + ${PHASE_EPS_S}` (the string, as curvedTerminus.test.ts checks TRAIN_VS).
  - Fixture: build `NetworkBuffers`' `phases`/`meta` the way logoNetwork.ts `runPhases` lays them out
    (t, s, v, a per phase).
- Orchestrator also runs `npx vite-node src/map/curvedTerminus.test.ts` (TRAIN_VS strings).
- The game run of step 4. Budget row: App logic (typecheck + 1 game run), no benchmarks.
- Changelog: `--area map --fix`: "A train turning back past the last station no longer flickers between the two
  tracks while it waits there." Note: older than T-6076 if step 1 confirms the held time.

## Overlap with T-6077 (tree t6077)
- None in files or functions. T-6077 edits networkLines.ts, lineBands.ts, ribbonSlots.ts (new), trackStrokes.ts,
  networkTypes.ts, strokePost.ts, trafficBands.ts, demandLayers.ts and workers/clockPost.ts. T-6088 edits
  networkEval.ts#phaseAt and rendererShaders.ts#POS_GLSL#TRAIN_VS. Neither reads the other's changes.
- T-6077 changes the band values the train samples carry, which `shiftAt` adds at the chord ends. T-6088's chord
  change makes those ends read the train's real body, so the two compose. Launch in parallel.

## Estimate and builder
- Similar shader-and-twin fixes: T-6066 28 min (+60 lines), T-5836 30 min, T-6076 30 min, T-6085 26 min (launch to
  landing, launches.jsonl and landings.jsonl). Plus the step 1 probe: **about 45-55 min**, about 60 lines.
- **Builder: Claude Opus** (map look; its test needs `npx vite-node`, which the orchestrator runs).

## For the orchestrator
- Step 1 will say which guard rule holds a shunting train for 20-30 minutes where its timetable stands 0 s. That
  wait is a fault of its own (the train looks stuck, then may be dropped at the 20-minute `LAG_MAX`). One candidate
  from reading: `holdOnSingles` has no self-skip (`holdAtConflicts` skips itself with `grants[g] === c`), so a
  train using one stretch both ways could wait for itself. Whether to file it as its own task depends on what
  step 1 reads; I think it is worth one if confirmed.
- The chord change touches every zoomed-out pill's heading slightly; no rule a player reasons about, so no ack.

VERDICT: simplest
