VERDICT: simplest
`add_track_plan` already builds `reasons: Vec<Option<Issue>>` per segment ([crossings.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L124-L226)); keeping `segs` and `reasons` on `AddPlan` and reading `done()`, `total()`, `why()`, and `skipped()` from it removes the duplicated `done` counter and guarantees the hover count, reason, and red pieces agree. Reusing `renderer.setRefused` ([blueprintBox.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/blueprintBox.ts#L329-L336), [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L377)) adds no new layer or shader.

2. edit time ok
No new trial, scan, or whole-save work: `skipped()` is one pass over the pick's segments, the answer grows only by skipped piece ids when `done < total`, and `refreshHighlight` reads `n.edgePts.get(e)` per skipped piece ([blueprintBox.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/blueprintBox.ts#L332-L335)), same as `rebuildQuote.red`.

3. derived state: `addTrackRed` ([blueprintPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts)), one writer (`BlueprintBar`'s effect in [Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L248-L314)), one reader (`BlueprintBox.refreshHighlight` and its constructor effect in [blueprintBox.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/blueprintBox.ts#L130-L138), [L329-L336](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/blueprintBox.ts#L329-L336))
On the sim side, derived state decreases (`AddPlan.done` and `AddPlan.why` are removed in favour of methods over `reasons`).

4. visible: as asked
Matches Anita's 12-18 ask ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L939-L941)): hovering the enabled Add a track button outlines skipped segments in red on the map and clears on pointer leave, with no new text or extra controls.

4b. limits: ok
No fixed speed or memory stop rule, no removed penalty/rule/test limit, and no track-rule rows added or rewritten.

5. gaps: one small UI state fix in `BlueprintBar` ([Blueprint.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L248-L256), [L310-L314](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Blueprint.tsx#L310-L314)): because `BlueprintBar` returns `null` on empty pick or tool change (or omits the button when narrowed) without unmounting itself, `onPointerLeave` will not fire if the button disappears while hovered; reset the local `hovered` state to `false` whenever the button is not shown (as `levels` is reset on line 252) so a later pick does not immediately show red without hovering.
All readers verified by `git grep` match the plan (`preview_add_track`, `AddPlan`/`add_track_plan`, `addTrackAnswer`/`addTrack`, `useAddTrack`, `setRefused`, `rebuildQuote.red`); `checks/t3166-quad.mjs:86` keeps `q.length === 3` on full fits; `t4024_side_and_refusals` ([addtrack_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/addtrack_tests.rs#L185-L216)) already has the 16-track `xm` + 2-track `wx` fixture; done command matches [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L183); no off-by-default setting or extra edit pricing step is added.

6. goals: none further away
No goal tag on `T-6969` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L939)); display-only hover highlight introduces no new refusal, rollback, undo, or regression against any goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md).

CHECK: PASS WITH FIXES
