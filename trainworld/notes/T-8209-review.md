Simplicity: simplest model—splits `wholeStop` out of `hit` into `stopHit` and moves `exactPlatHint` above `if (row)`; no derived state or repair.

`aimAt` ([lineTool.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8209/trainworld/app/src/map/lineTool.ts#L56-L93), master vs `.tw-trees/t8209`; touch forces `shift=false`):
| Row | Shift | Exact | Target | Refused | Master | Tree | Diff? |
|---|---|---|---|---|---|---|---|
| waypoint | any | any | platform circle | no | `trackPoint` via | `platformTrack(hit)??trackPoint` | **Yes (wanted, Row 3)** |
| waypoint | any | any | marker/station/dot/xo/track/none | any | `trackPoint` or hint | same | No |
| stop | any | yes | beside circles (`hasPlats`) | no | `stopBy` (disarms) | `exactPlatHint` (row stays) | **Yes (wanted, Row 1)** |
| stop | any | no / `!hasPlats` | beside circles / marker / circle | no | `stopBy` | same | No |
| stop | any | any | any station/circle | yes | `refused` | same | No |
| stop | any | any | dot/xo/track/none | — | `addStopHint` | same | No |
| none | yes (no touch) | yes | platform circle | no | `trackPoint` via | `platformTrack(hit)??trackPoint` | **Yes (wanted, Row 3)** |
| none | yes (no touch) | yes | marker/station/dot/xo/track/none | any | `trackPoint` or hint | same | No |
| none | no / touch | any | circle (lit non-exact / other) | no | `toggleStop` / `circleOp` | same (`stopHit` folds lit) | No |
| none | yes (no touch) | no | circle / marker / station | no | `oneWayStop` | same | No |
| none | no / touch | any | marker / beside (`!exact` or `!hasPlats`) | no | `toggleStop` | same | No |
| none | no / touch | yes | beside circles (`hasPlats`) | no | `exactPlatHint` | same | No |
| none | any | any | station/marker (no circles) | yes | `refused` | same | No |
| none | any | no / `!shift` | dot / xo (`!shift`) / bare track / none | — | `via` / `xo` / (`shift`?via:null) | same | No |

Callers:
- `stops.hit`: only `StopMarkers.pick` ([stopMarkers.ts:1188-1190](file:///C:/Users/anita/projects/maps/.tw-trees/t8209/trainworld/app/src/map/stopMarkers.ts#L1188-L1190), reads `.id` only) and `viaTrack` ([lineTool.ts:152](file:///C:/Users/anita/projects/maps/.tw-trees/t8209/trainworld/app/src/map/lineTool.ts#L152), wants raw circle); none relied on `wholeStop` folding.
- `viaTrack`: `aimAt` ([lineTool.ts:67](file:///C:/Users/anita/projects/maps/.tw-trees/t8209/trainworld/app/src/map/lineTool.ts#L67)), `viaTap` ([lineTool.ts:103](file:///C:/Users/anita/projects/maps/.tw-trees/t8209/trainworld/app/src/map/lineTool.ts#L103)), touch long-press ([stopMarkers.ts:1628-1631](file:///C:/Users/anita/projects/maps/.tw-trees/t8209/trainworld/app/src/map/stopMarkers.ts#L1628-L1631), only when `pick` is null), waypoint drag ([stopMarkers.ts:1657](file:///C:/Users/anita/projects/maps/.tw-trees/t8209/trainworld/app/src/map/stopMarkers.ts#L1657)). All use raw `hit`.

`platformTrack` ([stopMarkers.ts:1223-1230](file:///C:/Users/anita/projects/maps/.tw-trees/t8209/trainworld/app/src/map/stopMarkers.ts#L1223-L1230)):
- **Anchor / piece end:** `anchor` gives `anchorM / edge.lengthM`; piece end (`slotsOn`, `anchorM === undefined`) gives `edge.a === node.id ? 0 : 1`; missing `placeSlots` (e.g. `255` or unjoined beside track) falls back to `trackPoint`.
- **Planned / moved:** blueprints live in `world.peek()`; committed moves refresh `edgesOf` via `place()` in the `world` effect ([stopMarkers.ts:460](file:///C:/Users/anita/projects/maps/.tw-trees/t8209/trainworld/app/src/map/stopMarkers.ts#L460)); `movePlan` stations still draw circles and route on `world.peek()`.
- **Bus stop / cable car:** bus lines clear `this.line` ([stopMarkers.ts:398](file:///C:/Users/anita/projects/maps/.tw-trees/t8209/trainworld/app/src/map/stopMarkers.ts#L398)) and BRT is `noTrack` (no circles); cable cars use `anchor`/`slotsOn` + `placeSlots` or fall back to `trackPoint`.
VERDICT: PASS
