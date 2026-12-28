VERDICT: simplest

1. Simpler model: reuses existing [rendererStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererStrokes.ts#L420-L443) (`checkStrokes`), adds ~4 lines in [overlay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L268-L287) (`report`), and 2 rows in [T-7665.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7665.md#L9-L20); no new files, state, switch, or second draw path.
   rule: When you send a feedback report while the map is drawing track from the network's own buffers, the report notes whether the graphics card's track buffers match the game's copy; exceptions: skip when the graphics context is lost (keep — a lost context reads back zeros and already reports `graphics lost`).

2. edit time ok
   [overlay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L268) (`report`) is called only on feedback submission in [FeedbackPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/FeedbackPanel.tsx#L85), never during start, frame draws, or edits. The three existing `checkStrokes` callers ([renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L809-L810), [rendererStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererStrokes.ts#L924)) only run under `checkPatch`.

3. derived state: none
   `checkStrokes` reads back `r.track` on demand inside `report()` and compares against `r.net.track`; nothing is cached or kept in sync.

4. visible: as asked
   Diagnostic-only in the feedback `map` line; no player-visible strings or UI change. [privacy.html](file:///C:/Users/anita/projects/maps/trainworld/app/public/privacy.html#L115-L116) already covers "what the map was showing, recent errors".

5. limits: [T-8092-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8092-plan.md#L47) ("the comparison takes over a second on the big save") uses a fixed time threshold instead of comparing with master in the same run, and `Checks` ([T-8092-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8092-plan.md#L38)) only runs on a small new game, never the big save. Fix: drop the fixed-second stop rule (or compare `report()` against master if a big-save check is added).

6. gaps:
   - **Lost context order ([overlay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L279-L281)):** the `strokes` line runs before `gl.isContextLost()`. If the context is lost while `mapStrokesFrom.track === "whole"`, `checkStrokes` will read back zeros, falsely report `buffers differ`, and call `console.error`. Guard the `checkStrokes` call with `!gl.isContextLost()`, and have `checkStrokes` return `null` (not `[]`) when `!v?.attribs || !s.count` ([rendererStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererStrokes.ts#L421)) so `report()` omits the suffix rather than printing `buffers right`.
   - **Verified claims:** `checkStrokes` has exactly the 3 callers named ([renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L809-L810), [rendererStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererStrokes.ts#L924)), all ignoring its return value. `OneWayChevrons` uses its own WebGL program ([oneWayMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/oneWayMarks.ts#L568-L586)) and draws into the same `cache` pass after `trackStrokes()` ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L471-L481)). Budget row "App logic" (typecheck + 1 game run) matches [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118). Note that in the console, `strokeCheck` is reached via `tw.renderer.strokeCheck.wholeOnly = true` ([reads.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/reads.mjs#L338)).

## Brief questions
- **Tells causes apart?** Yes (once `!gl.isContextLost()` is guarded): every vertex attribute that can discard a track stroke in `STROKE_VS` (`a_seg`, `a_flags`, `a_edge`, `a_level`, [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L391-L445)) is in `STROKE_ATTRIBS` ([rendererParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererParts.ts#L273)) and checked by `checkStrokes`, cleanly separating lost/corrupted GPU track buffers (cause 1) from the stroke program failing to paint (cause 2).
- **Cost on a normal start?** Zero — `report()` runs only when the player submits feedback ([FeedbackPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/FeedbackPanel.tsx#L85)).
- **Do nothing until T-7302's update?** Taking the ~6 lines now is the better bet: zero normal-play cost, tiny diff, and if T-7302 does not fix this card/browser, the very next report separates the two causes instead of losing another release cycle.

## Goals
- No `{goal:...}` tag on T-8092 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L359-L361) (note: T-8092's own task goal — showing track — stays unmet; this only adds diagnostics).
- goals: none further away

CHECK: PASS WITH FIXES
