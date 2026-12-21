1. Simpler model: **simpler exists**. The plan sizes the hit area from the wrong width. `share * gap` is the width of a **line** on parted track. Bare rails are drawn about a third as wide: `rendererDraw.ts:264` sets `u_width.z = share*G*width/wLine`, and `rendererShaders.ts:336, 456, 489` draw each parted bare rail `wl = lt` (+ casing) wide. With `TRACK_PX` 3 and `LINE_PX` 6.6×1.3 (`strokeWidth.ts:11-17`), that is 0.35 × 48 ≈ 17 px at zoom 20.5, so the half-width is about 8.4 px, not 24. The fixed 8 px tolerance (`TRACK_EDGE_PX`) already roughly matches the drawn rail. The six t3162 "failures" click about 13 px past the drawn edge, onto open ground. The check's model is the mistake: `t3162-branch-hit.mjs:64` uses `half = share*gap/2`, and T-7346.md:18 copies that 24 px figure without measuring it on screen.
   The simplest model is one exported helper for the drawn rail half-width, the same formula the shader uses (`0.5*(mix(core, lt, t) + cas)` from `strokeWidth.ts`). Picking uses `max(TRACK_EDGE_PX, thatHalf)`. t3162 reads the same helper for its `half`, which fixes the check's expectation. `lineSlop2` (`pick.ts:38`) can keep its line-width fold (`laneReachPx - halfPitchPx` = `0.5*share*gap`, which is correct for lines).
   Step 1's stop rule repeats this mistake: the run will "reproduce", but it reproduces a wrong expectation.
2. **edit time ok**: one `Math.max` per pointer move, no scans.
3. **derived state: none** beyond another per-draw field beside `laneOffPx`/`laneReachPx` (`rendererDraw.ts:229-235`), which is fine.
4. **visible: needs her yes**: at zoom 20.5 the plan's version makes clicks up to 24 px from a rail centre start on that rail. That includes the open ground 9-24 px beside each rail and inside the 4 m gap, which she never asked for.
5. **limits: ok as written, but wrong figure**: no fixed speed or memory number, no rule or penalty removed. 0 rows, and R37/R38 are cited correctly. The "past the pair" `outer + 8` reasoning (plan line 19) rests on the wrong 24 px half-width.
6. **gaps:**
   - Changing t3162 isn't in the plan, but the check's expected result is what's wrong. Under CLAUDE.md "A failing test", changing an expected result needs an ask before the worker edits it.
   - Readers: `trackHover.ts:229` and `pick.ts:338, 469` use `laneReachPx` for hover and pick. The plan leaves them alone, so hover and click would disagree about which rail is under the pointer at high zoom. `HELD_NEAR_PX`/`HELD_START_PX` (`toolParts.ts:25`) are derived from `TRACK_NODE_PX` but stay fixed. That's fine if it's intended, and the plan should say so.
   - I couldn't run `tools/worker_allowlist.py` in this read-only pass, so none of the plan's commands are verified as allowed for the worker.
   - Budget row "App logic" fits (typecheck + 1 game run). Fixture: t3162 exists (`checks/t3162-branch-hit.mjs`), but its expectations are wrong (see 1).
   - The `railHit.test.ts` cases in step 7 would assert the wrong width.

## Goals
- **goal T5** ("Drawing or extending track starts and ends on the track you actually clicked"): **still untrue after this plan**, and **further away**. With a 24 px hit half-width, clicks on open ground beside a rail attach to it. The real gap shows only at zooms where the drawn rail outgrows 8 px. Held by T-7390 once it's re-planned on the drawn width.
- **goals: T5 further away** as written. No other goal affected: no new refusal or rollback, so T4 and T9 are untouched.

VERDICT: FAIL - redo simpler: one drawn-rail half-width helper taken from the shader's own width formula (`lt` + casing via `strokeWidth.ts`), read by picking and by t3162, with picking at `max(TRACK_EDGE_PX, half)`. Not `0.5*share*gap`, which is a line's width.

simpler exists: hit width from the shader's bare-rail width, not the line share; t3162's `half` is the fault

CHECK: FAIL
