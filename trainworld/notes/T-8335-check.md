VERDICT: simplest

1. Fixing [overlay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L425-L430) `Overlay.screenToLocal` directly (about 15 lines, 0 new state) fixes the single owner for all 20+ callers across 11 files, works across both `t = 1` and the `0 < t < 1` globe blend in [gl.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/gl.ts#L177-L197) where no closed-form inverse exists, and avoids deferring `cameraMoved` to `afterMapFrame` (which would leave other `screenToLocal` callers broken between `move` and `render` and lag the ghost a frame, per [T-6892-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6892-plan.md#L28-L30)).
rule: A screen point on the globe is mapped to the map with the last drawn camera, and "off the globe" means off the globe rather than that the camera moved; exceptions: none.

2. edit time ok
Eliminates the full-network scan (`w.nodes.values()` and `n.edgePts`) in [trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L69-L73) and [trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L193) during globe drags, replacing it with at most 4 O(1) Newton steps (0 steps when the camera is still). Nothing added per edit, trial, or preview.

3. derived state: none
No new state, cache, or table; `screenToLocal` calls `this.toScreenInto` ([overlay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L407-L413)), which already projects with `this.cam`.

4. visible: as asked
Only removes the globe-drag stutter with the track and station tools; no new UI, text, or unasked behavior.

5. limits: ok
The stop rule in [T-8335-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8335-plan.md#L51-L53) counts work (0 full scans in `snap`, compared against master's scan on almost every camera step), not a fixed time or memory number. No penalty, refusal, test limit, or track rule row is changed.

6. gaps: two minor plan omissions
- Readers and master claims check out: `Overlay.screenToLocal` keeps its signature and owner ([overlay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/overlay.ts#L425-L430)); all callers (`main.ts`, `blueprintBox.ts`, `buildingFloors.ts`, `busLayer.ts`, `directionClicks.ts`, `pick.ts`, `toolDelete.ts`, `toolPoint.ts`, `trackHover.ts`) and mocks ([crossoverPick.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/crossoverPick.test.ts#L65), [picking-stacking.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/picking-stacking.mjs#L63)) are unaffected. `cameraMoved` ([trackDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackDraw.ts#L608)), `pointerLocal` ([pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L52-L73)), `snap` ([trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L45-L73)), and the deferred scans (`doubleEnds` L117, `offEdges` L181, `incomingSingleFlow` L701) all match master. Running `npm run test:ts --prefix trainworld/app src/map/overlay.test.ts` is allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L207-L210), and the test plan fits the App logic budget row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119).
- Fix 1 (docs heading for new non-track test): [T-8335-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8335-plan.md#L47) does not name the docs heading `overlay.test.ts` will cite in its top comment; add `docs/ui-map.md` `## Globe` ([ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L1300-L1317)).
- Fix 2 (save fixture / reproduction stop rule): [T-8335-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8335-plan.md#L48) and [L53](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8335-plan.md#L53) say "on her save" without naming the save path (or `checks/player-saves.json` entry) or adding "if it doesn't reproduce in 2 runs, stop and report the shape you need".

## Goals

No goal tags on T-8335 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L467-L469).
goals: none further away

CHECK: PASS WITH FIXES
