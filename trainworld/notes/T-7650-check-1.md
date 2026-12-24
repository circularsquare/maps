1.
VERDICT: simplest
`StrokeCache` ([strokeCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeCache.ts#L24-L153)) is already the single owner of the offscreen buffers, and both fallbacks (0-sample cache and direct draw when `cache` is `null` in [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L97-L121)) already exist. No second model or old-path copy is added.
rule: Track and lines are always drawn, plainer if your graphics card is short of memory; exceptions: none.

2. edit time ok
Nothing in steps 1–4 runs per edit or scans the network; `fits()` is three integer comparisons on steady frames, and `Overlay.report()` / `readPixels` runs only when the player sends feedback.

3. derived state: none
`StrokeCache` only keeps its own last-asked size/layers, success flag, and allocated sample count, all owned by `StrokeCache` and dropped with `mainCache`/`snapCache` in `renderer.init()` ([renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L402)). The `gl.ts` error helper is append-only diagnostics.

4. visible: as asked
No UI, string, or changelog item is added; when nothing fails the map looks the same, and when buffer allocation fails track and lines stay drawn instead of vanishing. (Step 4's report line is non-visible but privacy-gated on T-7632; see gaps.)

5. limits: ok
No fixed speed or memory stop rules (`mainCache.redraws` is compared against master on the same 20 camera moves); no penalties, track rules, or test limits are removed or loosened.

6. gaps:
- **Step 4 privacy gate conflict:** [T-7650-plan-1.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7650-plan-1.md#L54) includes Step 4 (`FeedbackPanel.tsx` sending `ctx.map`) in T-7650, while [T-7650-plan-1.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7650-plan-1.md#L96) and [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L504) require it to ship only after T-7632 (still open, ask `a-2026-12-24-4` unanswered). Either hold Step 4 out as a patch/follow-up `{after:T-7632}` (like T-7649) or gate landing on T-7632. Note `FeedbackPanel.tsx` can reach `Overlay` via existing `live.overlay?.report()` ([main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L380)), handling `null` on the start menu/failure screen.
- **Step 2 (`drawFrame`) incomplete cleanup on throw:** If a pass throws between `cache.begin()` ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L111), [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L455)) and `cache.end()` ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L453), [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L459)), calling only `cache.clear()` leaves `drawFb` bound (the next frame's `overlay.ts:215` `gl.clear` would clear `drawFb`, not the canvas), `rnd.quiet = true`, and `rnd.timer` un-ended. Add `gl.bindFramebuffer(gl.FRAMEBUFFER, null)`, `rnd.quiet = false`, and `rnd.timer.end()` in `catch`/`finally`.
- **Step 1 (`fits`, `free`, `getError`) edge cases:**
  - `gl.getError()` pops one error per call; drain it in a bounded loop (stopping on `NO_ERROR` or `isContextLost()`).
  - Return `false` early when `w <= 0 || h <= 0` so a 0-size viewport doesn't record a spurious `INVALID_VALUE` (1281).
  - Skip the 0-sample retry when the canvas's `samples <= 1` (phones / `dpr >= 3` / `graphicsRefusedBefore`).
  - Store the *requested* `(reqW, reqH, reqLayers, ok)` separately from `this.w`/`this.h` (which `free()` zeroes at [strokeCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeCache.ts#L116)) so a failed size doesn't retry every frame, while public `free()` from `setSnapshot(null)` ([overlay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L196)) also resets `key` and the remembered request so reopening a complex station reallocates cleanly.
- **Scratch path & 1-run budget:** [T-7650-plan-1.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7650-plan-1.md#L130) writes scripts to `artifacts/trainworld/scratch/t7650plan/`; workers may only write their own `artifacts/trainworld/scratch/<tree>/` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L387)). Also clarify the "before" picture and master comparison in [T-7650-plan-1.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7650-plan-1.md#L148-L150) against the 1-game-run App logic budget (all other commands match `worker_allowlist.py`; `StrokeCache` has only two call sites at [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L97) and zero readers in `checks/` or `tools/`).

## Goals
No goal tag on T-7650 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L503)).
goals: none further away

## Specific checks requested
- **Browsers (Chrome, Firefox incl. resistFingerprinting, Safari/iOS WebKit):** Core WebGL2 (`checkFramebufferStatus`, `getError`, `renderbufferStorage`, `blitFramebuffer`) is supported on all of them; `allocSamples` (not canvas `samples`) must gate `blitFramebuffer` in `end()` ([strokeCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeCache.ts#L133)) so 0-sample fallback never blits a framebuffer onto itself. Step 2 needs the framebuffer unbind noted above.
- **Look or speed when nothing fails:** Look is pixel-identical (same formats, sample count, blit, and `texelFetch`). Steady-state speed is unchanged; the only speed difference when nothing fails is the one-time reallocation + sync `checkFramebufferStatus`/`getError` round-trip when first crossing zoom 14 per window size.
- **Lazy 2nd layer at zoom 14 — flash or stall?** No flash: `allocate` empties `this.key`, so `stale()` returns `true` and both layers draw in the same frame ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L104), [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L452-L462), [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L991)). Yes to a possible brief one-time stall/hitch on the first frame crossing zoom 14 (and after any resize), since it frees layer 0, allocates 56 B/px (~53–83 MB on reported canvases, ~200 MB on 4K/Retina), and runs synchronous GL status/error checks mid-zoom.
- **Step 1 alone on `tw/r051`:** Applies cleanly. [strokeCache.ts](file:///C:/Users/anita/projects/maps/.tw-trees/r051/trainworld/app/src/map/strokeCache.ts#L1-L153), [gl.ts](file:///C:/Users/anita/projects/maps/.tw-trees/r051/trainworld/app/src/map/gl.ts#L1-L35) (and its end [gl.ts](file:///C:/Users/anita/projects/maps/.tw-trees/r051/trainworld/app/src/map/gl.ts#L310-L339)), and [rendererDraw.ts](file:///C:/Users/anita/projects/maps/.tw-trees/r051/trainworld/app/src/map/rendererDraw.ts#L85-L115) are identical between `master` and `.tw-trees/r051`.

CHECK: PASS WITH FIXES
