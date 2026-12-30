# T-8450 plan: a bus leaves a rail line from the side it runs on

**Call made mid-build, 12-30 11:05 (orchestrator, to t8450):** Neon's review: one fault. In a closed loop with 3 spans (or reduced to 3 by an earlier splice) join(p, q) puts both remaining spans on one point, moved.length < 4 returns undefined and the whole bus loop snaps back onto the rail. Stop the pass there: closed needs more than 3 spans. A case for it in thin.test.ts if the existing scenes allow it in a few lines. The app config of master is broken since f0a7ff819 (import.meta.glob); a fix is landing now. Write the code, then wait with wait.mjs or report 'Code written'; I rebase and resume you for thin.test.ts and the cached comparison.

**Call made mid-build, 12-30 11:14 (orchestrator, to t8450):** Master's app config is mended (9b4020b6b) and your tree is on it. Run thin.test.ts and the cached comparison (recheck.mjs copied to scratch/t8450, its output there), name each bus whose jog was dropped, and report. Fate: done if both pass.

**Worth building?** Only just. It mends a short break in the line where a bus turns away, for about 15 lines in one function. I have confirmed one place, Hong Kong; step 3 counts the rest. If it needs more than the one pass below, drop it.

**What happens now** (`besideRail` in `diagram/thin.ts`, T-8433's tree). The task's context has the cause slightly wrong: the join already goes to where the shifted run meets the next one (`meet`). The trouble is what that next run is. In pitches, from `scratch/t8433/after-hongkong-tram-bus-day3.save-0.json`:
- Bus 1 runs southeast on the tram's axis and is shifted 0.89 to the northeast.
- Next is a 0.40 jog due south, not shifted, then 9.4 due east.
- The jog starts on the bus's side and ends past the tram's axis. The run east then crosses back, so the bus goes under the tram twice.

**Rule.** A short jog must not take a bus across the rail and back. Drop an unshifted run between two others and join its neighbours at `meet` when all of these hold:
1. Its fitted length is at most one pitch, the limit `besideRail` already uses for a short jog.
2. A neighbour is shifted, the jog turns to the far side of it, and the other neighbour lies on its near side. With p before, j the jog, q after: `p.shift * turn(p→q) > 0 && p.shift * turn(p→j) < 0`, or `q.shift * turn(p→q) > 0 && q.shift * turn(j→q) < 0`.
3. `meet(p.last, q.first)` exists and neither neighbour folds when it ends there (`folds`).

Otherwise the drawing stays as it is today. In Hong Kong the diagonal then meets the run east at (186.41, 294.70), clear of the tram.

**Cases**
- **Both ends:** the two halves of condition 2 are the same test for leaving and joining. A loop wraps round.
- **Several buses side by side:** each is fitted alone, so buses with the same fit get the same answer. They can still cover each other, as now.
- **Sharp corners:** 90 and 135 degrees go through `meet` and `folds`. Parallel neighbours and U-turns have no meeting point, so the jog stays.
- **Very short next run:** if q is too short to reach the meeting point (Hong Kong needs 1.67 pitches), it would fold, so the small dip stays. No chord is drawn instead.
- **Stops and waypoints:** both only shape the route, so neither needs its own rule. The first and last runs are never dropped. A stop on a dropped jog gets its dot on the drawn line, through the existing pill test.
- **Not covered:** a bus that really changes sides still crosses once. Bus 1 does so at Jackson Rd, where the south side is the smaller move.

**Steps**
1. Start once T-8433 is on master. In `besideRail`, add one pass over `kept` after the block that joins across folded runs and before the loop that adds points. For a match, set `p.to = q.from = at` and splice the jog out. Going in order, each fold test sees ends already moved. Choice of side, shifts and `spans` don't change. A span can hold several runs: drop it only when `j.first === j.last && !j.r.shift && j.r.length <= pitch`, and read p's shift and turn from `p.last`, q's from `q.first`, as `meet` does (T-8450-check.md).
2. In `docs/ui-diagram.md` "Buses beside rail", add after the folded-run sentences: "A jog of up to one pitch that would take the bus under the rail and back is skipped the same way."
3. Copy `scratch/t8433/recheck.mjs` to `scratch/t8450/`, change its output path, and run it once on one core over T-8433's cached layouts.

**What it replaces:** nothing. It reuses `meet`, `turn` and `folds`. Dropping every short jog before the shift looks simpler, but it would move buses where nothing is wrong and wouldn't replace the fold handling, which also covers first and last runs.

**Check that no bus crosses itself or runs back:** no standing check does this. `recheck.mjs` does, comparing HEAD with the working file for the 27 buses on the sharp and the rounded path. Pass: no new entry in `crossings` or `back`, and no new fold or chord. The rise in `removed` is the number of jogs dropped; name each bus in the report.

**One test:** in `thin.test.ts`, on the existing `hongKong` drawing, every ribbon point with x > 160 has `(x + y - tram[0] - tram[1]) / Math.SQRT2 > lane - 1e-9`. It fails today at the jog. No existing expectation should change; if one does, stop and ask.

**Proof:** typecheck, `thin.test.ts`, the count, and one picture of the place in `b-hk-after.png`. Strings: none. Changelog: none.

## Production files

- `trainworld/app/src/diagram/thin.ts`
- `trainworld/docs/ui-diagram.md`
