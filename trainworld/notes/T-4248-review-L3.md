# T-4248 landing 3: Opus's review, at 3371c3192 (12-29)

## What to do (orchestrator), on claude/t-4248-l3

- **Point 2 the simpler way, first:** near 180 every place the page draws is held the short way round from the anchor, so both sides are one precise piece: one draw, one hit test, no second copy close in. Then point 1 (`stationAt`, `queryPoint`), the fold in `pointerLocal` and point 8's repost should fall away. Take out what this makes unnecessary; the landing should end smaller than it is now. It also ends the 4 m limit the report left to landing 5.
- **Points 3 and 4:** a view a world wide or more draws one copy, exactly as on master. Copies stay only for a zoomed-out view with 180 inside it that is narrower than the world; if the anchor rule makes even those unnecessary, no copies at all.
- **Points 5 and 6** as Opus says.
- `worldCopies.test.ts` covers `stationAt` and close zooms (18, 20) too.
- If the anchor rule turns out to need the sim's coordinates changed, stop and say where.

I read the diff, the plan and master's source, and ran nothing. Line numbers marked "diff" are in `t4248-l3.diff`; the others are master's files.

1. **Stations across 180 from the anchor can't be hovered or clicked.**
   - **Cause:** `stationAt` (`rendererSelect.ts:120-138`) measures the camera at the anchor's own place. It then puts every station at `ox + a*x + b*y`, with no choice of copy. `queryPoint` (`stationCull.ts:355-359`) does the same. The diff changes neither file.
   - **Effect:** with the anchor at 180, a station at -179.99 is drawn and named, but tested a whole world away.
   - **Player:** clicking a station on the far side of 180 selects the track under it or nothing. The line tool (`lineTool.ts:61`), delete (`toolDelete.ts:75`), hover and the blueprint tool all miss it too, so stations on the two sides can't be linked.
   - **Fix:** take `ox`, `oy` from the copy the pointer is in, and add `stationAt` to `worldCopies.test.ts`, which only tests `pointerLocal`.

2. **Close in, the far side is drawn in steps and off its place.**
   - **Cause:** positions there are about 40,075,000 units from the anchor, where float32 steps are 4 units (`worldToLocal`, `geo.ts:94`). That is about 3 px at zoom 16, 13 px at zoom 18 and 54 px at zoom 20. The shader's float32 matrix adds an error of similar size. The new test allows 1 px, but only at zoom 13 (diff 2879).
   - **Player:** track and platforms beyond 180 look jagged and shift as you pan. The drawing also comes apart from the hover, which is worked out in float64.
   - **Fix:** when the anchor is near 180, store each piece's local x the short way round from the anchor, so both sides are one precise piece.
   - **On the edge of "redo simpler":** that would also make the second close-in draw, the fold in `pointerLocal` and point 1's fault go away. Zoomed-out views still need copies.

3. **Zoomed far out, the network is drawn two or three times, and the extra draws aren't kept.**
   - **Cause:** `copiesIn` (diff 786) adds every copy in view, and `createMap` sets no minimum zoom. A 1920 px window is wider than the world below about zoom 1.9. Fully zoomed out on Greenwich it holds three copies.
   - **Cost:** only the first copy uses the stroke cache (diff 2005). The others redraw strokes and buses every frame, at least once a second while the clock runs (`renderer.ts:1431`), and on every hover redraw. Master draws once and reuses the picture.
   - **Player:** panning a big network zoomed out does two to three times the drawing work. This happens anywhere, not only near 180.
   - **Fix:** use `ONE_COPY` when the view is a world wide or more.

4. **In those wide views the repeated network doesn't answer the pointer.**
   - **Cause:** `pointerLocal` folds the pointer to its home place (diff 1460), then `topSeg` projects the segment to the copy nearest the middle, a world away from the pointer (`pick.ts:231`).
   - **Player:** the same line appears twice, and only one of them can be hovered or clicked. Master drew only the one that works.
   - **Fix:** the same as point 3.

5. **A reader of longitude was missed: `ClosestStations.tsx:29`.** `getBounds().contains` gets a longitude of -180 to 180, while the bounds run past 180.
   - **Player:** clicking a nearby station that is already on screen, across 180, makes the map jump to it.
   - **Fix:** `boxHolds(viewBox(map), st.lng, st.lat)`.

6. **Station names can blink out once while dragging away from 180.**
   - **Cause:** between full placements, `stationLabels.ts:398-403` moves all names by how far the anchor moved on screen. When 180 leaves the view, `copyOf` goes from "nearest" to 0. If the anchor is still on the other side, it moves a whole world.
   - **Player:** all names vanish for up to 100 ms (`MOVING_PLACE_MS`). The same can happen when 180 comes into view.
   - **Fix:** place in full when the anchor's copy changes.

7. **Away from 180, with one copy in view, I found no change to drawing, picking or labels.**
   - **Drawing:** each layer is drawn once, and the matrices and `mercToCss` only add 0.
   - **`project` and `unproject`:** they return the same numbers. The added cost is one rounding check per call and four unprojects per camera move.
   - **Globe:** full globe gets no copies, and picking there is the same.
   - **One small difference:** real-network regions now load in order of metres, not degrees, so the order can differ at high latitudes.

8. **The anchor's change of side is otherwise sound.** The network and `anchor()` switch together, and each bubble set keeps its own anchor. MapLibre wraps the centre during a drag, and the copies follow without a jump. Each pan that ends on the other side does repost the whole network, which point 2's fix could avoid.

VERDICT: FIX 1, 2, 3, 4, 5, 6
