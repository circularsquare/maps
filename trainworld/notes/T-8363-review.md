### Simplicity check
This is the simplest model that works. Reusing the existing `sigCache` `WeakMap` to hold `{ out, at, writes }` with a single monotonic counter (`strokeWrites` in [strokePost.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/map/strokePost.ts#L210)) avoids per-buffer tracking, copying, or a second incremental-signature path that could drift from a whole pass. Splitting `workLod`'s first tick with `if (st.speed === undefined) ... else ...` in [rendererStrokes.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/map/rendererStrokes.ts#L798-L802) adds no new state or repair logic.

---

### Review findings by check

**(1) Network changing under a sliced pass (second edit, undo, save opened, planned move / staged state / anchor move, lost graphics context, shared-array overwrite)**
- **Second edit / undo / save opened / anchor move / staged state (`warmLater` & `signatures`):**
  - `warmLater` ([pending.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/game/pending.ts#L388-L407)) checks `if (last !== l || netNow() !== n) return;` before every slice. A second edit replaces `last` (`noteEdit`, [pending.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/game/pending.ts#L427)); an undo clears `last = null` (`undoGuess`, [pending.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/game/pending.ts#L416)); opening a save or new game calls `pendingClear()` (`last = null`, [pending.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/game/pending.ts#L542)); a draw-anchor move installs a new `NetworkBuffers` via `renderer.setNetwork` so `netNow() !== n` stops the loop; a staged state (`effectiveAt`, [main.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/main.ts#L482-L484)) delays both `pendingTaken` and `setNetwork` together.
  - A move plan (`setMovePlan`, [renderer.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/map/renderer.ts#L1280)) uses its own VAO and does not touch `track`/`lines` or `netNow()`.
- **Shared arrays overwritten (`planStrokes` `write`):**
  - Every in-place patch write goes through `planStrokes`'s `write()` ([strokePost.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/map/strokePost.ts#L260-L263)), which increments `strokeWrites`.
  - In `signatures` ([lineAhead.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/map/lineAhead.ts#L393-L397)), finished passes (`pass?.at === s.count`) are returned as-is (they were completed while the drawing's buffers were intact), while any unfinished pass sees `pass.writes !== strokeWrites` and restarts from `at = 0`. It cannot finish with a mix of pre-write and post-write segments.
- **Lost graphics context (`webglcontextlost` / `restore()`):**
  - `workLod` ([rendererStrokes.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/map/rendererStrokes.ts#L792-L811)) is pure CPU work and checks `if (rnd.lodOf.get(s) !== st) return;` on every tick. `renderer.restore()` ([renderer.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/map/renderer.ts#L1314)) clears `this.lodOf`, cancelling any in-flight `workLod` (including between the speeds tick and the first `significance` tick), and `carryLod` ([rendererStrokes.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/map/rendererStrokes.ts#L868)) refuses to carry while `st.working` is true so `dropLodOf` cancels it on any track/lines change.
  - During `restore()`, `this.net` stays the same `n` and `n.unwritten` is already `undefined` ([networkEval.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/map/networkEval.ts#L72)), so `warmLater` continues cleanly without false invalidation.
- **Termination:**
  - `advance` ([lineAhead.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/map/lineAhead.ts#L371)) guards the clock check with `i !== at`, so each slice advances by at least 1 (up to 4,096) segments and always reaches `s.count`. `strokeWrites` only increments inside `netIn` during `setNetwork`, which also changes `netNow()` and ends the prior `warmLater`.

**(2) Undo pressed before the pass is through**
- Clicking Undo calls `undoGuess` ([pending.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/game/pending.ts#L414-L419)), which clears `last = null` (stopping `warmLater` on its next callback) and calls `undoAhead(l.was, now)` ([lineAhead.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/map/lineAhead.ts#L425-L427)).
- `undoAhead` calls `signatures` without `until`, which resumes from `pass.at` (if `pass.writes === strokeWrites`) or restarts from `0` (if invalidated), runs to `s.count`, and never returns an unfinished map. Because `advance` writes the carried hash `h` to `out` on exit ([lineAhead.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/map/lineAhead.ts#L385)) and reads it back on resume ([lineAhead.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/map/lineAhead.ts#L376)), keys straddling a 4,096-segment boundary produce the exact same signature as a whole pass.

**(3) `?patch=check` comparison**
- When `signatures` completes a pass (`pass.at === s.count`), `checkPatches()` ([lineAhead.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/map/lineAhead.ts#L400-L405)) recomputes a fresh whole pass from `0` and logs `console.error("Undo stroke signature differs for key", ...)` on any mismatch.
- Already-finished passes return early at [lineAhead.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/map/lineAhead.ts#L393), avoiding false errors when `undoAhead` later reads `was` after a subsequent `netIn` has overwritten `was`'s shared buffers.
- Existing `?patch=check` checks in `networkEval.ts`, `renderer.ts`, and `rendererStrokes.ts` are untouched.

**(4) T-7874's known fault**
- Not worse than before. Previously, `warmLater` warmed `l.was` first and `netNow()` second, each behind a 3 s idle timeout. Now `warmLater` warms the intact current drawing `n` first ([pending.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/game/pending.ts#L392-L398)) with a 200 ms timeout and 4–8 ms slices, so `n` finishes sooner before a second edit can overwrite its buffers. If a second edit still arrives mid-pass, `strokeWrites` resets the unfinished pass to match the same fallback behavior as before T-8363 without producing corrupted hybrid hashes.

**(5) Tests**
- The new assertions in [lineAhead.test.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8363/trainworld/app/src/map/lineAhead.test.ts#L49-L79) fail without the change: `warmUndo(was, -1)` requires 10 slices (`5` track + `5` lines, failing if unsliced or void); keys straddle index `4096` (`Math.floor(4095/3) === Math.floor(4096/3)` and `Math.floor(4095/5) === Math.floor(4096/5)`); early `undoAhead` mid-pass is compared against a whole pass; and `mergeStrokes` overwriting `partial.track.seg[0]` mid-pass fails without `strokeWrites` invalidation.

No defects found.

VERDICT: PASS
