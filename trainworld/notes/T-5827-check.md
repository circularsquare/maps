VERDICT: simplest
Fixes the float32 origin bug at its one source ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1153-L1167) passes `0, 0` to `platformWayLine`, quantizing ~`-8.2e6` m Mercator coords to ~0.5–1 m in `Float32Array`) and draws the sim's `way` at `pickAt` without centre-line fallback or way transplant.
On the edge: drawing the last answer at `pickAt` makes the ghost trail the pointer by a frame or two rather than keeping a page-side copy.

edit time ok
Nothing added per edit; per pointer move `checkGhost` / `known()` makes the same worker calls as today, and `platformWayLocal` only shifts by an f64 centre before `platformWayLine`.

derived state: none
Removes the `keepWas` way transplant ([stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L921)); `tk.tried` is unchanged and already cleared on scope/world version change ([stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L876-L877)).

visible: on a refused stretch the red preview box steps up to 16 px instead of gliding, and while sliding the ghost trails the pointer by a frame or two (pending Anita's ask in the plan).
On a piece with no answer yet, the ghost box is hidden instead of flashing a centre-line box.

gaps: 3 gaps in the plan before launch (all `platformWayLocal`/`platformWayLine`/`shapeFromPoints` callers verified via `git grep`; no height/layer picking touched):
- `LAYOUT_ISSUES` flicker: [stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L958-L959) calls `tried.delete(id(s))` on layout-only refusals (`PlatformCrossing`, `PlatformStation`, etc.); deleting `keepWas`'s `way` leaves `guessFor` with no `way` between replies, hiding the red box on every move.
- Stale snap ring & missed `pickAt` reader: [toolMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolMarks.ts#L270-L273) sets `tk.ring.style.display = ""` before `stationGhost` (and reads `v.pickAt` at line 272); if `stationGhost` returns early without calling `boxGhost` ([stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L812)), `tk.ring` stays visible.
- Done command & screenshot path: `npm run check --prefix app` is wrong from the tree root and refused by Gemini's allowlist ([gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L126) requires `--prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix` is allowed for both), and `artifacts/trainworld/` is a protected junction ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L86)) so screenshots must go to `artifacts/trainworld/scratch/<tree>/`.
