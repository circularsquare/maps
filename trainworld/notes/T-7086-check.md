VERDICT: simplest
- Partner ways and throats are computed once in the sim (T-7082, [runRows.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7082/trainworld/app/src/map/runRows.ts#L12-L38)), converted to world units once per `RunRows` object, and packed into `lineTail` as offsets from the row's own end point—surviving `localNetwork` anchor moves without a 16th vertex texture or line-table growth.
- One owner (`trainRowAt` + `TRAIN_ROW_GLSL` in [terminalBays.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/terminalBays.ts)) replaces `acrossAt`, `TURNBACK_M`, `rowAt`, `changesTrack`, `TerminalEnd.cross`, and `leftFrom`'s flip ([trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L41)).

2. edit time ok
- World conversion is cached per `RunRows` object (`WeakMap`, same pattern as `ownPaths`/`backPaths` in [runRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/runRows.ts#L37-L38)); `rowWays` runs only for spreading lines alongside `rowTails` in [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1417-L1422); `TRAIN_VS` reads a way slot only for `BAY_OTHER` trips; [clockBays.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockBays.ts#L34-L39) keeps its per-line cache with `throat` in `endLook`.

3. derived state: none
- The `WeakMap<RunRows, ...>` is keyed by the immutable `RunRows` object so it cannot go stale; `lineTail` is rebuilt whole each `buildLines` pass; `TerminalEnd.throat` is rebuilt with `terminalEnds` and hashed in `endLook`.

4. visible: as asked
- Other-platform trains follow the real track instead of the made-up 50 m swerve; waiting trains stop short of the real throat and wait for a train leaving their own platform; v0.4 turning ends step across instead of sliding over a fake 50 m diagonal (already flagged at the top of [T-7086-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7086-plan.md#L7-L10)).

4b. limits: ok
- No fixed speed/memory stop rule; removes `TURNBACK_M` (replaced by real `throat`) and tightens [t4075-on-track.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4075-on-track.mjs#L107) by removing the `slide` exemption; 0 track rule rows added/removed/rewritten (only R37's code column in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L173)).

5. gaps: two missed `at.across` readers in `checks/` will throw when `tripAt` drops `across`, plus two minor test/check updates to call out
- [t2980-terminus.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t2980-terminus.mjs#L100) calls `at.across(d + at.ex)` (read at [t2980-terminus.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t2980-terminus.mjs#L123) to check whether two standing trains share a platform) and [t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L298) multiplies by `at.across(de)`; add both to the readers table and update them (e.g. bay code in `t2980-terminus.mjs`, drop `* at.across(de)` in `t4153-net.mjs` since a way slot's side is 0).
- [curvedTerminus.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/curvedTerminus.test.ts#L125) asserts `TRAIN_VS.includes("lineAtX(Rc, rc, dc)")` (and `Rb`/`Rf`), and [curvedTerminus.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/curvedTerminus.test.ts#L149-L151) regex-matches `uniform1i(rnd.trainU.u_tail, ...)` and `activeTexture(gl.TEXTURE...)`, which will fail once `u_tail` moves into `bindTrainTextures` ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L1346-L1364)); the file is already in Production files, just update those assertions to match the new binding and `trainRowAt`.
- [t1965-follow.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t1965-follow.mjs#L160-L166) calls `r.probe(t)` (which will now read `a_bay`) against `tw.tripAt(...)` without `r.tripBays`; pass `r.tripBays` there too if a spreading terminal ever appears in that scene.

6. goal L4 still untrue: v0.4 turning ends step across where no crossover exists (held by nobody) and cars overhanging a row or way end with no tail run straight on (held by T-6477)
goals: none further away

CHECK: PASS WITH FIXES
