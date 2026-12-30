Read-only review from the code; I ran nothing. Px and degree figures assume a 1920 px wide window.

1. **Wide views far from 180 now repost the whole network on small pans.**
   - Steps: New York save, flat map, zoom out to 2 (337° wide) and stop. The view counts as "over 180", so the anchor goes round. Then drag about 65 px (12°) and let go, and repeat.
   - Result: `holds` fails past 11° (`map/geo.ts:171-174`), so every such drag posts the whole network again (`clockMain.ts:1041`). On master the 2^20 px reach never triggers at that zoom.
   - In one 60° drag east, track, trains and bubbles from 106E to 155E stay blank until release, because `moving && a.round` returns null (`geo.ts:174`). Master draws them throughout.
   - Fix: go round only for views under 180° wide. That still covers the plan's zoom 4 check. `worldCopies.test.ts:96,102-103` expects round anchors on wider views, so those lines change too.

2. **A rail line is held whole by its first point, but its track, stations and trains are held one by one** (`strokePost.ts:67`, no `each`).
   - Steps: a line laid from Beijing (116E) to Moscow. View New York at zoom 2 and stop (anchor 74W, opposite side 106E).
   - Result: the whole line shifts a world west. Moscow to 94E, which master draws at the right edge, loses its line colour and can't be clicked, while its track and stations stay.
   - Fix: pass `each` = 4 there, so each segment is held by itself. Rail never crosses 180, so nothing tears in view.

3. **A line right across the world in the trip view.** `tripView.ts:122-125,169-175` sends each point through `map.project`, which now picks a world copy per point (`mapView.ts:90-93`). The straight "no route" line does the same (`tripView.ts:201`).
   - Steps: open a London to Paris trip, then move the flat map to 180 at about 50N, zoom 4. London goes to the right copy and Paris to the left, so the route is drawn across the whole view. Master draws nothing there.
   - `busStops.ts:298-303` has the same fault in picking: a selected route over the opposite meridian can be hit along that false segment.
   - Fix: choose the copy once per polyline, from its first point, and step the short way after that.

4. **The anchor can switch during a node drag.**
   - Steps: near Suva (plain anchor 178, view centre 178.6), hold a node and wheel out until the view is wider than its distance to 180. `follow(true)` (`main.ts:526`) asks for a round anchor at 179.
   - Result: `nodeDrag.ts:265,277` still uses `d.lx` and `pv.verts` in the old units, so the ring and curve labels jump about 100 km until the pointer moves. The edit itself is safe, since it is sent in world metres.
   - Fix: when only `round` changes and the old anchor is still in reach, keep its lng and lat.

5. **Docs:** `docs/world.md:171` has an unfinished sentence ("A pack's frame looks over 180 up to 45 degrees"). It comes from the L2 text the plan leaves out. Delete the sentence.

No list is missing from `localNetwork`'s groups, and none of the plan's forbidden names appear in the diff.

VERDICT: FIX 5
