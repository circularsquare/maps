# T-6350 plan: trains never show and hide, or jump back

From notes/flicker-2026-12-12.md (cause, evidence) and Neon's check notes/T-6350-check.md (PASS WITH FIXES). All six gaps are taken:
1. **Full-VAO frames:** `steady()` scans every trip of the buffer (`0..nTrips`) each frame with the shader's own rule. It never reads the gather list, so gathered and full-VAO frames are treated the same.
2. **Lag-fall clamp:** lag falls by at most `LAG_DECAY * dt` (tau then advances at 1.3x), not `LAG_DECAY * dt + dt`. A bigger fall that leaves the drawn place where it was is allowed; this covers trainGuard.ts:893's stand-shortening and anything like it.
3. **Counts:** a new `count` trace message goes to the recorder, aggregated to at most one post a second. `session.counts` takes `n` without a time, and diag_report prints counts without "slowest".
4. **All hold sites:** one minimum-tau clamp at the end of `update` covers every hold site: holdForPlaces, holdAtConflicts, holdOnSingles, T-3264 carry-over and the T-5801 platform cap. It covers both of the shader's boundaries. The shader's upper test takes the cull's slack.
5. **remap:** each trip's last drawn tau and when it was last shown are carried by key. The `was` filter also takes trips with a valid last drawn tau, so trips on unguarded lines survive a remap.
6. **Done command and fixture:** both are below.

## The rule (invariant)
A trip drawn on one frame is drawn on the next, and its drawn tau never goes back. That holds unless:
- its timetable is done (`tau > trip s` and `u_time > end`, with the slack);
- it is dropped (LAG_DROPPED);
- it has left the buffer;
- or the clock jumped (the guard's JUMP_S rule).

Drawn tau may run ahead of time by at most 30% (LAG_DECAY), except where the drawn place stays put.

## Design
- **One slack, one copy.** Export `TRAIN_TIME_EPS_S = 0.01` from trainGuard.ts. Today TIME_EPS_S is 1e-3, which is about 1 f32 ulp at u_time 8,192 (an overdue epoch), so it is too thin. trainCull.ts imports the new constant, and POS_GLSL interpolates it into both of `trainDist`'s tests: `tau < -EPS` and `(tau > M.z + EPS && u_time > a_end + EPS)`. `MIN_TAU_S = 2 * EPS`.
- **Root clamp** (`TrainGuard.update`, last step, after the T-3264 carry-over and before `dropTrain`):
  - Applies to every trip with `0 < lag < LAG_DROPPED` whose drawn tau lies within MIN_TAU_S of the start, or of `M.z` while `u > end`.
  - The trip is moved to the side it was drawn on last frame: start side `tau = +MIN_TAU_S`, end side `tau = M.z - MIN_TAU_S`. With no last frame, it goes to the drawn side.
  - Her case, trip 94 held at sNew -124.9 behind row 3's standing train, then stands drawn half out of Palam Village for the 910 s hold instead of blinking.
- **`TrainGuard.steady(f, wallNow)`**, new, called from `guardTrainsOn` right after `update` (only when `rnd.follow`, since lag is all 0 otherwise). Its return value is ORed into `changed`, so `lagBufStale` is set and full-VAO frames flush. Per trip i of the buffer, with `drawn(i)` the shader's rule on the current lag:
  - **Hide pin.** Condition: drawn last frame (`lastTau[i]` valid and `shownAt[i]` is last frame's), not drawn now, and none of the exceptions applies (done, dropped, carried). Action: set lag so `tau = lastTau[i]`, and keep it while `wallNow - firstPin[i] < 300 ms`; each new flip renews the hold. "Carried" means the guard raised its lag in the T-3264 carry-over this frame (`carried` flag set at trainGuard.ts:905): its train is drawn on its earlier trip, so pinning it would draw that train twice. Count: `hide`.
  - **Back clamp.** If drawn now and last frame, the lag rise is capped at `dt`, so the train stands. Count: `back`.
  - **Jump clamp.** If drawn now and last frame, the lag fall is capped at `LAG_DECAY * dt`. A bigger fall is allowed when `profileS` at the old and new tau differ by under 1 m. That is the stand being shortened, and it is the only `profileS` call, made only on big falls. Count: `jump`.
  - **Bookkeeping.** Write `lastTau[i]` and `shownAt[i]` (Float64Array; a tau of up to 40,000 s needs more than f32). Clear both on a clock jump, with the existing reset at trainGuard.ts:687-693.
- **remap.** Carry `lastTau`, `shownAt` and `firstPin` with lag. Use a numeric key, `prof * 2**32 + Math.round((dep + epoch) * 100)`, rather than today's string: `was` now holds every drawn trip, thousands of them, and remaps come up to 2 a second while trips calculate.
- **Counters.**
  - `guard.steadyCounts {hide, back, jump}` per session, summed by kind.
  - `trace("count", {key: "trains:steady:<kind>", n})` posts the delta at most once a second, from `guardTrainsOn`.
  - The first 20 catches per session are traced as `train-steady {line, profile, dep, kind, tau, lag}` and recorded as events.
  - freezeTrace.worker.ts `receive`: on `count`, do `session.counts[key].n += n`, leaving maxMs untouched.
  - diag_report.mjs prints `key xN` when the key has no time (`trains:` prefix or maxMs 0) and `(slowest .. ms)` otherwise.
  - Perf HUD line (dev only, i18n-ignore): `Steady N hidden, N back, N jumps`.
- **Cost.** One pass over the trip buffer per frame, a few float operations each: 0.05-0.2 ms for 5,000-20,000 trips. The guard's own loop at :707 already does the same scan. `profileS` runs only on big lag falls. Memory: 3 Float64Arrays and 1 Uint8Array per buffer.

## What the player will see
- Trains no longer blink in and out.
- A train held at a platform behind another train stands still and stays drawn. Today it sits half out of the platform, flickering.
- A train that would have snapped forward catches up at up to 30% faster than its timetable.
- A train that would have slid backwards stands still instead.
- Nothing else changes: no new control and no player-facing text. Changelog: one `--fix` item (map-look), "Trains no longer flicker in and out at busy platforms."

## Files
- trainworld/app/src/map/trainGuard.ts:
  - `#TRAIN_TIME_EPS_S` and `#TrainGuard.steady`: new
  - `#TrainGuard.update`: the root clamp, and the `carried` flag at the carry-over
  - `#TrainGuard.remap`: new arrays, numeric key
- trainworld/app/src/map/rendererDraw.ts#guardTrainsOn (call `steady`, post counts)
- trainworld/app/src/map/rendererShaders.ts#POS_GLSL (both slacks)
- trainworld/app/src/map/trainCull.ts#TIME_EPS_S (replaced by the import)
- trainworld/app/src/game/freezeTrace.ts#trace (used as is; no change needed)
- trainworld/app/src/workers/freezeTrace.worker.ts#receive (the `count` event)
- trainworld/tools/diag_report.mjs (the counts line)
- trainworld/app/src/main.ts (perf HUD `perfText`)

## Fixture and done
- **Fixture:**
  - Command: `node trainworld/tools/diag_report.mjs artifacts/trainworld/scratch/flicker1212/fetched/diagnostics-27.json --extract-save artifacts/trainworld/scratch/flicker1212/fetched/her27.save`
  - Scene: Palam Village `[77.0718, 28.5889]` at zoom 16; `clock.set(21391200 + 1310)` at 60x.
  - Trip under test: profile 2363, dep 21392523.7, held at its start about 910 game s.
- **Done when:**
  - `npm run check --prefix trainworld/app` passes, and `node trainworld/checks/gates.mjs --change fix` passes.
  - One game run on the fixture: that trip is drawn on every frame from its departure through the hold. Check both a CPU replica of the shader rule and 40 screenshots of the platform: 0 frames without it (before the fix: 459 flips in 1,180 frames). `trains:steady` shows in `diag_report` with 0 `hide`, since the root clamp removes the flip.
  - At landing, the orchestrator's call: `node trainworld/checks/t1965-follow.mjs` and `node trainworld/checks/t3264-overlaps.mjs <url> both`, held against their baselines.
- **Out of scope:** the 15 min hold itself, a new line's first train standing behind another line's train at a shared platform (flicker note, "a display lie"). It is open for Anita's call.

## Plan check
- Neon, notes/T-6350-check.md: PASS WITH FIXES (simplest; edit time ok; visible: as asked; limits ok). All six gaps are folded in above.
- Not yet re-checked after the folds.
