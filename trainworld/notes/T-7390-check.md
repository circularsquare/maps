1. Simpler model: **simplest**. The first plan's fault is settled. I confirmed the blueprint claim: the check's `op: 'route'` builds blueprint track ("Draw a route as blueprint", `sim/src/track/wasm/draw.rs:643`). Blueprint track is drawn `u_lanes.w = share*G` wide (`rendererDraw.ts:237`, `rendererShaders.ts:456`), with no casing added (`rendererShaders.ts:336, 488`), so its half-width at zoom 20.5 is 24 px. My earlier "open ground" reading of the six misses was wrong: they land on drawn blueprint rail. My 9.6 px figure holds for built bare rail. Two widths, one per draw path the shader already has, with one owner in `strokeWidth.ts`. Nothing is repaired after edits.
2. **edit time ok**: one `Math.max` per candidate rail or end; the query radius grows only to the widest drawn rail.
3. **derived state: none new in kind**. `builtRailHalfPx` and `bpRailHalfPx` are set on each draw, beside `laneOffPx` and `laneReachPx` (`rendererDraw.ts:229-235`), and are read the same way.
4. **visible: as asked**. Clicks on a drawn rail pick it, and open ground beside built rail stays open ground.
5. **limits: ok**. No fixed speed or memory number, no track-rules rows added or removed, and no expected result changes in t3162 (its `half` stays 24 px on blueprint).
6. **gaps: two small fixes, the rest settled**:
   - `railHalfPx` takes no `dpr`. `casing`, `G` and `lt` are device px in `rendererDraw.ts:67-70, 230`. The cached values must be CSS px, and the parity test in plan step 7 runs at dpr 1, so it can't catch a missing `/dpr`. Fix: add one `strokeWidth.test.ts` case at dpr 2.
   - The `k` in `railHalfPx(zoom, k, ...)` is `opt.lineScale` (`rendererDraw.ts:65`), not `laneState`'s `kAtY(0)` (`rendererParts.ts:100`). Fix: name the parameter `lineScale` so the worker doesn't pass the latitude `k`.
   - A one-stroke hit (`r.same`) has no `r.slot`, so plan step 4's per-slot built-or-blueprint lookup has nothing to read. Use the edge's widest half there, as the station tool already does.
   - Settled from the first check: the readers of `laneReachPx`, `trackHover.ts:229` and `pick.ts:338, 469`, are explained (they pick a whole piece, `crossoverPick.test.ts:85`). `HELD_NEAR_PX` and `HELD_START_PX` are stated as staying fixed. `lineSlop2` stays as it is. The t3162 expected results no longer change.
   - Still unverified: I can't run `tools/worker_allowlist.py` in a read-only check, so "all matched" (plan line 82) rests on the plan's word. Budget row "App logic" fits.

## Goals
- **goal T5 true after this plan** for clicks on rails and loose ends: the hit area now follows each rail's drawn width, blueprint or built, at every zoom.
- **goals: none further away**. No new refusal or rollback, and no open ground starts picking a rail.

VERDICT: simplest

CHECK: PASS WITH FIXES
