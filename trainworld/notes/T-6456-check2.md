The plan is sound and the simplest fold of these two duplicates. It needs four small fixes before building.

**What I checked against master** (`stationCull.ts`, `trainCull.ts`, `gl.ts`, `rendererDraw.ts`, `renderer.ts`):
- **Buffer layouts match the specs exactly.** Floats per instance, with attribute offsets in brackets:
  - station static 10 (0, 3, 5, 9), sel 1, crowd 6 (0, 2)
  - platform static 13 (0, 3, 5, 9), sel 1
  - bridge static 5 (0, 4), flag 2
  - train 14 (0, 2, 3, 5, 9, 10)
  - All are float attributes with divisor 1. All four classes now share minimum capacity 64, except trains at 256.
- **Grow rule matches.** `Math.max(minCap, cap)` is doubled until it reaches n, then new staging arrays and `DYNAMIC_DRAW` buffers are made. `ensure(0)` with cap 0 does nothing, same as master.
- **StationGather.** `grew || lastNet !== n || lastKey !== key` covers what master's `grow()` did by resetting lastKey, lastSelV and lastCrowdV (`stationCull.ts:484-486`). It also re-uploads when key happens to be -1, so it can only upload more, never less.
- **PlatGather and BridgeGather.** `ensure` inside `if (setChanged)` behaves the same as master (`stationCull.ts:661`, `:788`). Master's `lastSelV` reset was already redundant there, because `setChanged` forces the sel upload anyway.
- **TrainGather.selVao.** `minCap = 1` plus `ensure(1)` gives a 56-byte buffer and a 14-float staging array, the same as master (`trainCull.ts:403`, `:410`). `upload(0, 1)` sends 14 floats, the same as `bufferSubData(..., selStaging)` (`trainCull.ts:463`). Making the VAO before the buffer has data is fine, since a VAO records which buffer, not its contents.
- **CameraKey.** It compares the same 40 camera floats plus the scalars. Trains get one constant 0 slot (45 floats where master has 44), which is harmless. Both `syncNetwork` resets carry over (`stationCull.ts:106`, `trainCull.ts:180`). A search for `.globe[i]`, `.plane[i]` and `.at[i]` finds only these two copies.
- **Callers.**
  - All 10 constructions (8 in `rendererDraw.ts` plus `new StationIndex`/`new TrainIndex` at `renderer.ts:330`, `:336`) and every read of `.vao`, `.selVao`, `.count`, `.annexes` and `.hasCrowd` keep the same public surface.
  - That includes `rendererDraw.ts:573-596` and the selected-overlay gathers at `:863-882`.
  - It also covers trains at `:977-987`, `:1063` and `:1070`.

**Fixes to fold into the build**
1. **Keep the skip for missing attributes.** Each attribute needs `if (l < 0) continue` in `InstanceGather`, with the offset still moving on. The plan says it "binds all" attributes. Master skips any attribute the shader compiler dropped (`stationCull.ts:452`, `:594`, `:729`; `trainCull.ts:422`). Without the skip, a dropped attribute raises a WebGL INVALID_VALUE error on the station or bridge programs.
2. **Delete dispose instead of moving it.** Nothing calls `dispose()` on any of the four gather classes. `renderer.ts:379-384` (`init`) and `:1279-1284` (`restore`, after the graphics context is lost) only set the fields to null. The only `.dispose()` calls in the renderer are for StrokeGather (`rendererStrokes.ts:675`, `:720`). Delete the four `dispose` methods and give `InstanceGather` no `dispose`. That removes a dead path in lines the landing already touches and saves lines.
3. **Build TrainGather's two gathers in the constructor.** `private g = new InstanceGather(gl, prog, ...)` cannot be a field initializer: `prog` is a plain constructor argument, not a stored field, so the initializer can't see it. Typecheck would catch this. Also use `readonly vao` and `readonly selVao` fields assigned in the constructor, not getters. The plan offers both; pick one.
4. **Name the done check.** "0 pixel diff vs master (run by orchestrator)" names no script. Trains move, so the clock must be paused. It also never exercises:
   - station selection and bridge flags
   - the selected-train halo pass that draws from `selVao`
   - the crowd buffer
   - the grow path

   Use one `play.mjs` run on `T-007-real-nyc.save`, which fits the App logic budget row:
   - Pause the clock and zoom to 15.5 on a station with platforms and a bridge.
   - Select a station and then a train.
   - Take a screenshot and compare it with master, with `gl.getError() === 0`.
   - Zoom out to about 13 so the station gather has to grow, and take a second screenshot.

One minor point for the build: read `staging(i)` after `ensure()` and don't keep it across calls, because `ensure` reallocates the array. The plan's ordering already does this.

1. VERDICT: simplest. A shared helper for binding only would leave four copies of grow, upload and dispose. Folding StrokeGather in as well would need mixed types. One class for float instanced buffers, plus one key object for the camera compare, is the smallest model that covers both findings. Nothing in it is derived and then repaired.
2. edit time ok. Nothing is allocated or wrapped in a closure per frame: `same`, `ensure`, `staging` and `upload` are plain method calls with numbers or arrays the class already holds, and uploads still happen only when something changed. It removes one closure, the old local `bind`, but only at construction.
3. derived state: none
4. visible: as asked. Byte counts, layouts, divisors, instance order and camera cache hits stay the same.
4b. limits: ok. The landing touches three files (`gl.ts`, `stationCull.ts`, `trainCull.ts`). Production lines shrink by roughly 100: about 70 lines are added against the 3 bind helpers, `makeVao`, 4 grow methods, 2 camera blocks, the byte-stride constants and the fields.
5. gaps: the attribute-location skip is not stated (fix 1); the four dispose methods are dead code being moved instead of deleted (fix 2); the done check is unnamed and misses selection, crowd and grow paths (fix 4). Everything else on the list matches master: every caller of the four gather classes and the two camera caches, buffer sizes, attribute layout, divisors, grow rule and selVao minCap.

VERDICT: PASS WITH FIXES: keep `if (l < 0) continue` in InstanceGather's attribute binding; delete the four uncalled gather `dispose()` methods instead of adding InstanceGather.dispose; build TrainGather's `g`/`sel` in the constructor body with `readonly vao`/`selVao` fields; name the done check as one paused play.mjs run on the real NYC save at zoom 15.5 with a station and a train selected, compared with master with zero WebGL errors, plus a zoom-out to about 13 to exercise growth.
