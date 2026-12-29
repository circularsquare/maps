# T-4248 landing 3: Opus's second look, at 81025f0a9 (12-29)

## What to do (orchestrator)

All of the first review is met. Mend 1 to 4 as Opus says. Point 1 matters most: nothing may change for a player away from 180, however far they zoom out. A wide view turns round only when it really is over 180, and the change from one round anchor to another waits for the end of the drag.

I read the diff, the branch's source at 81025f0a9 and the task notes, and ran nothing. App line numbers are the branch's. Points 1 to 3 need fixing before landing; 4 is a small one-line fix.

**First review's points:** 1 to 6 are all met. The network is drawn once and picked once. `stationAt` and `queryPoint` need no change, `ClosestStations` is fixed, and names are placed in full when the anchor changes.

1. **Zoomed far out, the whole network is posted again and again, even away from 180** (`geo.ts:170-174`, called on every move from `main.ts`).
   - **Cause, zooming:** the 20 degrees of look-ahead also applies to wide views. On a 1920 px map, New York turns round below about zoom 3, Tokyo below about zoom 5, and even London below about zoom 2.1. At a world wide (zoom 1.9) it turns back.
   - **Cause, panning:** a round anchor stops "holding" once the pan passes 180 minus half the width. With a view 340 degrees wide that is every 10 degrees, about 55 px of dragging, and it posts while the drag is still going. At that width every place on earth counts as near 180.
   - **Player:** zooming out from New York to the world and back rebuilds and re-uploads the network and bubbles about three times. Panning there queues one rebuild after another. On a big save each can freeze the page with the "drawing" tag up. Master posts nothing in these cases, because its `ANCHOR_REACH_PX` is never reached at those zooms.
   - **Fix:** look ahead only for narrow views (say under 40 degrees). A wider view turns round only when it really is over 180. Move from one round anchor to another only when the drag ends. Add New York, London and a 340 degree pan to the `anchorWanted` tests.

2. **A pencil stroke across 180 becomes a line right round the world, and is saved that way** (`pencilTool.ts:103-106`, `mapView.ts` `followOver180`).
   - **Cause:** `unproject` now folds to -180 to 180, so the stroke's points go 179.99, then -179.99. MapLibre draws that the long way. On master the points ran on to 180.01 and drew correctly.
   - **Player:** drawing over 180 leaves a stripe across the whole map, also after a reload.
   - **Fix:** keep each stored point on the previous point's side with `lonNear`. This isn't in the notes' known limits.

3. **With a round anchor, hovering allocates for every projected point** (`overlay.ts:411`, `gl.ts:184`).
   - **Cause:** `toScreenInto` calls `heldWorlds`, which solves for the view's middle and makes a new array each time. T-180 removed exactly this kind of cost from hover.
   - **Player:** heavier mouse moves on a big network near 180, and in the wide views of point 1.
   - **Fix:** store the view's middle once on the camera in `cameraFrom`, and read it in `heldWorlds`.

4. **Folding a box's two sides separately can turn it inside out** (`geo.ts` `toLngLat`, used by `trackZones.ts` `boxOf` and `restIn`).
   - **Cause:** with a round anchor, a group of track from Japan to the US gets west 140, east -75. `aloneIn` and `cellsSayInside` can then pass it without looking at a single cell.
   - **Player:** rare. It needs track in both places within one zone's narrow band of latitude, worked out while the anchor is round. The US track is then counted in the Japanese zone, and its own zone isn't opened by it.
   - **Fix:** add 360 to the east side when it is below the west.

5. **The switch itself is safe; nothing to fix.**
   - **Drag and hover:** the network, `anchor()` and the conversions change together when the worker's post arrives. Until then a fast pan over 180 shows the far side empty, as the notes say.
   - **Late answers:** previews are moved by `anchorShift`, and a patch from another anchor is refused by `canLayPatch`.
   - **Undo:** it falls back to waiting for the worker when the anchor has moved.
   - **Loading a save by 180:** the save opens on a plain anchor, even if its version number matches one the page asked for. `onAnchor` then asks for the round one, so the network is posted twice there. First load elsewhere is unchanged, unless the view is one of point 1's.

6. **Otherwise it is the simplest form.**
   - **Left from the copies:** I found no code that only they needed. `Camera.over`, `worldsEast` and `followOver180` still serve labels and marks. Only the name `worldCopies.test.ts` is out of date.
   - **Away from 180 on a plain anchor:** positions and drawing order are the same. The added cost is a few corner lookups per camera move. Real-network regions load nearest first in metres instead of degrees, as noted last time.

VERDICT: FIX 1, 2, 3, 4

## Third look (Neon, 12-29 07:45), at f692d0316

All four points met. Landings 1 to 3 are reviewed; they go in after T-8179, from claude/t-4248-l3. Landing 4 needs Anita's answer (a-2026-12-29-22).
