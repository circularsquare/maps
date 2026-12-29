# Moving the map with the track or station tool out, on the globe

T-8335, 12-29.

## Cause (measured, then read in the code)

Her save on the version she played, same moves, zoom 9.4, 4 cores. "Snap" is `snap` in map/trackSnap.ts, called while the camera moves.

| Tool out | Globe: 95th frame, snap | Flat map: 95th frame, snap |
|---|---|---|
| Track, dragging | 83 ms, 101 long snaps, mean 53 ms | 17 ms, none |
| Station, dragging | 200 ms, 159 long snaps, mean 56 ms | 17 ms, none |
| Delete, dragging | 17 ms | 17 ms |
| Track, pointer only | 17 ms | 17 ms |

1. MapLibre fires `move` before it draws. `cameraMoved` (map/trackDraw.ts) then looks for what lies under the still pointer.
2. `snap` asks `pointerLocal` (map/pick.ts) where the pointer is. On the globe that asks `Overlay.screenToLocal` (map/overlay.ts).
3. `screenToLocal` finds the place with the camera of the frame to come, and checks it with the camera of the last frame (`this.cam`). When the map moved 2 px or more it answers "off the globe": null.
4. On null, `snap` goes through every node and every track piece in the network.

The flat map never gets there: `pointerLocal` uses the last frame's camera alone. Steps 3 and 4 are read in the code; that the full scan runs only on camera moves on the globe is measured. Master has the same code.

**Inferred: she plays on the globe.** The recorder doesn't store it. Her frames fit: with these two tools the map frame's script takes 80-99 ms at the middle half while moving (643 frames), 10-20 with the others (210), and the pointer alone is cheap.

## What a player notices

On a big save on the globe, dragging the map with track or station out goes from about 10-12 pictures a second to about 60. In her recording: 480 slow frames below zoom 12, about 47 s of the 234 s (20%) if each falls to the 15 ms the others take. That is an estimate from her frames, an upper one.

## Rule

A place under the pointer is worked out with one camera, the one last drawn with. "Off the globe" means off the globe, never "the camera moved".

## Change

`Overlay.screenToLocal`: start from MapLibre's `unproject`, then correct the place with `toScreenInto` (the last frame's camera): measure the miss in px, step by the local slope, at most 4 times, stop under 0.1 px. Still 2 px or more off, or NaN: null, as now. About 15 lines, no new state. On a still map the first check passes, so nothing changes there.
`pointerLocal` and its callers stay as they are.

Not here: the other scans in `snap` that Neon found (`offEdges`, `doubleEnds`, `incomingSingleFlow`). They did not show in this run, where nothing was hidden and single track was off. They go with T-8333.

## What could break, as a player would see it

- A click near the globe's edge picks track that isn't under the pointer, if the steps settle on a wrong place. The test covers the edge.
- The dot under the pointer could sit a frame behind while dragging. The flat map does that already.

## Tests

- New `trainworld/app/src/map/overlay.test.ts`: a globe camera; `unproject` from a camera moved by 1, 30 and 300 px; the answer projects back within 0.1 px through the last frame's camera. A point off the globe gives null.
- One game run on the globe with the track tool, then the station tool: drag the map and count full scans in `snap` (0; master has one for almost each camera step). Same snap as on master once the map is still, at ten spots.
- typecheck: `npm run check --prefix trainworld/app`; the test: `npm run test:ts --prefix trainworld/app src/map/overlay.test.ts`, its top comment cites docs/ui-map.md "Globe".
- Her save: `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8267/play.save`. If the scans do not show on master in 2 runs, stop and report.

## Done when

Full scans in `snap` while dragging on the globe are 0 with both tools, on her save.

## Production files

- `trainworld/app/src/map/overlay.ts`
- `trainworld/app/src/map/overlay.test.ts` (new)
