# T-6442 plan: platform arrows show at one fixed zoom, in two columns of pairs stepping down half a bubble

Written 12-13 against master 768f90983 by planner6442 (read-only; nothing here was run). Revised twice the same evening for her answers (below). Paths are under `trainworld/app/src/` unless they start with `trainworld/`. Builder: Astra (`codex_agent.py`), kind UI.

## Her answers (12-13, verbatim)
1. On a one-row-per-track ladder: "actually i think a stack would maybe not look that good. i do want one layout type, not several to maintain. but yeah i'd like to use some of the horizontal space. i like how currently, 2 track stations have 4 bubbles sorta in a row (when zoomed out, anyways). could we have a sort of compact alternating ladder of lie 2 bubbles 2 bubbles so that we have 4 bubbles of width horizontally? so it can be sort of like an offset ladder of 7 rows rather than one big ladder of 14." Her picture of today's 2-track station: artifacts/trainworld/review/T-6442-her-2track.png.
2. On level rows of four with rows alternating along: "i think having a row of four is a little not ideal culd we have them shifted like bricks as well? so just lie shifted by half a bubble always so it's clear whats on top and whats on bottom."

**Reading of (2):** inside each row of four, the second track's pair sits half a bubble further across the station (toward the higher track numbers) than the first track's pair, always, a 2-track station included. The rows' own along-the-platform alternation from the previous draft is dropped: with the in-row step it makes every other pair of rows collide unless the row gaps alternate between about 0.9 and 1.4 bubbles (uneven, and taller overall). Without it, the step inside each row already gives the brick look, and every track sits half a bubble below the one before. The other reading would be "keep each row level but make the stagger between rows bigger"; her "a row of four is not ideal" and "what's on top and what's on bottom" point to the step inside the row.

## Why big stations need so much zoom (the cause)
- The platform buttons (exact stops, or Pick platforms) are placed by `StopMarkers.place` (map/stopMarkers.ts). A station shows them only when `platsFit` (map/stopCircleLayout.ts) says they fit; otherwise its single (numbered) station marker.
- `platsFit` asks whether a row of all n buttons laid along the platform fits its drawn length: `n * (d + 4) <= lengthPx + d + 4`. Exact stops give 2 buttons per track, so a 200 m 2-track station shows them from about **z14.5** in Niigata and her 14-track bundle from about **z17.8**, as one row of 28.
- The yellow extend arrows (`slotTargetsAt`, map/trackSnap.ts) have no zoom gate: each sits on its drawn track end, and where tracks are too close `spreadApart` pushes them apart across the bundle, in order, as little as it can (20 px apart).

## Simplest model and invariant
- **Invariant: a station's platform buttons show from one fixed zoom whatever its platform count. When shown, each track's buttons form a pair along the platform; the pairs alternate between two columns (first track left, second right, third left, ...), and each track sits at least half a step further across the station than the track before it, pushed apart by the same `spreadApart` the yellow arrows use, as little as that needs.**
- **Gate:** `platsFit` becomes "at most the free count (1 button on exact stops, 2 with Pick platforms), or map zoom at least `PLAT_BUTTON_ZOOM`". `PLAT_BUTTON_ZOOM = 14.5`: master's rule `3 * (sizeAt(z) + 4) <= 200 / mPerPx` for a 200 m two-track exact station gives z14.43 in New York and z14.50 in Niigata.
- **Layout (one, for every station, `stationCircles`),** with `step = d + GAP_PX`:
  1. Group buttons by track in today's order (across the station, then side 1 before side 0, so a pair points outward `< >`).
  2. Along: track number t (0, 1, 2, ... in that order) has its pair centred at `-step` for even t and `+step` for odd t; a pair's two buttons sit half a step either side of its centre (one button: at the centre). With a single track the block is centred on the station (centre 0).
  3. Across: each track starts at its drawn position (its anchor, as today) and the list goes through `spreadApart(positions, step / 2)`: one uniform gap, the same call shape as the yellow arrows.
- **Why this never overlaps:** neighbouring tracks are in different columns, so their buttons are at least a step apart along. Tracks two apart share a column and are at least `2 * step / 2 = step` apart across. Nothing else is closer.
- **The shared piece:** `spreadApart` moves unchanged out of trackSnap.ts into map/trackButtonRow.ts. Both callers pass one gap: the arrows their 20 px, the platforms half a step. The yellow arrows come out identical.
- **Why the yellow arrows don't take the columns:** one arrow per track at a track's end, whose click picks that end; moving them into columns along the piece changes their look and what a click lands near. They share the across spread only; their `LANE_PART_PX` rule (stay on the rails once rails are 7 px apart, T-5408) stays theirs.
- **Why nothing simpler:** a gate change alone leaves 28 in a row. One row per track she turned down; level rows of four she turned down. Level rows alternating along plus the in-row step needs uneven row gaps (above). This is one gap value and one left/right rule.

## Changes, by file and function
- **map/trackButtonRow.ts (new):** `spreadApart(proj, gap)` moved verbatim from trackSnap.ts (T-5231 comment kept), exported. Header: one across placement for per-track buttons across a bundle, used by the track tool's extend arrows and the line tool's platform buttons.
- **map/trackSnap.ts:** delete the local `spreadApart`; `slotTargetsAt` imports it. Nothing else.
- **map/stopCircleLayout.ts:**
  - `PLAT_BUTTON_ZOOM` (new const, one-line why).
  - `platsFit(count, exact, zoom)`: the gate; its geometry parameters go.
  - `distinctTracksClear`: deleted.
  - `stationCircles`: the layout above, replacing both of today's branches; `limit` for `resolveOverlaps` is `max(halfLen, 1.5 * step)`. Header comment rewritten (cite T-6442).
- **map/stopMarkers.ts `place`:** call `platsFit(all.length, this.exact, this.map.getZoom())` before `refDeg`, `axisRad` and `platAnchors`, so stations that fail the gate skip that work.
- **trainworld/docs/ui-building.md:** two sentences.
  - Exact stops ("Circles are anchored ... merge into a numbered station circle when zoomed out past `n * (d + 2) ...`"): each track's pair of circles alternates between two columns along the platform, each track at least half a circle step further across than the one before, spread apart like the track tool's extend arrows; shown from zoom 14.5 whatever the platform count (a one-circle station always), else the numbered station circle.
  - Pick platforms ("They show where the row fits the platform on screen (n x (d + 2) ...; two always), else the plain marker"): shown from zoom 14.5 (two buttons always), laid out the same way.
- **Changelog** (one item, line tool area): "Platform buttons on stations with many tracks show from the same zoom as on a two-track station, in two staggered columns." No in-game strings change.

## Readers, from a search (each with its one owner)
- `platsFit` (owner stopCircleLayout.ts): def stopCircleLayout.ts:79; import stopMarkers.ts:47; call stopMarkers.ts:766. Only caller.
- `distinctTracksClear` (owner stopCircleLayout.ts): def :51; calls :97, :157. Both go.
- `stationCircles` (owner stopCircleLayout.ts): def :105; import stopMarkers.ts:47; call stopMarkers.ts:770. Only caller.
- `spreadApart` (owner becomes trackButtonRow.ts): def trackSnap.ts:757; call trackSnap.ts:726; comments trackSnap.ts:657, :720.
- `GAP_PX` (stopCircleLayout.ts:9): :92, :124, :211 (`resolveOverlaps`, unchanged).
- Circle positions are read back only through `platMarks` x/y/d (hit test, stopMarkers.ts `pick` near :1031) and `hasPlats` (stopMarkers.ts:972, read by map/lineTool.ts:105); both read where the circle is drawn.
- `resolveOverlaps` (stopMarkers.ts:832): pushes circles of different stations apart along their axes; unchanged.
- Docs: docs/ui-building.md:1251-1254 and :1323-1325.

## Deletes
- `distinctTracksClear`; both branches of today's `stationCircles`; `platsFit`'s fit formula and its six geometry parameters; the local `spreadApart` in trackSnap.ts (moved).

## What the player will see
Exact stops (her case), Niigata, zoom 14.5: bubbles 21 px; "a step" is 25 px (a bubble plus 4 px); the map is about 2.7 m a pixel, so tracks 4 m apart are drawn about 1.5 px apart. "Top" means track 1's side of the station, "left" the end of the platform where today's first pair sits (the builder confirms which compass end in the screenshot and writes it in the doc).
- **Any multi-track station below 14.5:** its single numbered station circle, as now.
- **2 tracks:** four bubbles in a row, as in her picture, but stepped: track 1's pair `< >` on the left (centres 37.5 and 12.5 px left of the station's middle), track 2's pair on the right (12.5 and 37.5 px right), 12.5 px lower (toward track 2's side). About 96 px wide, 34 px tall.
- **3 tracks:** track 1's pair left, track 2's pair right and 12.5 px lower, track 3's pair left again and 12.5 px lower still, so directly under track 1's pair, 25 px below it. About 96 px wide, 46 px tall.
- **4 tracks:** left, right, left, right, each pair 12.5 px below the one before: two rows of four, the right half of each row half a bubble lower than its left half, rows 25 px apart. About 96 px wide, 59 px tall.
- **14 tracks:** 7 such rows (tracks 1-2, 3-4, ... 13-14), each stepped the same way, rows 25 px apart: a strip about 96 px along and 184 px across, centred on the bundle (about 80 px out each side of a station drawn about 25 px wide). Reading down the left column gives tracks 1, 3, 5 ... 13; the right column 2, 4 ... 14; every pair is half a bubble lower than the one before. 13 tracks: the last row has only its left pair.
- **Zooming in:** bubbles grow to 24 px from zoom 16 (step 28 px, so the stagger is 14 px). The block keeps its shape until the tracks are drawn further apart than the stagger: once 4 m is more than about 14 px (about z17.7 in Niigata), nothing is pushed and every pair sits on its own track, still alternating left and right along the platform. A 2-track station there: track 1's pair on track 1 at the left, track 2's pair on track 2 at the right (today they sit level, each in the middle of its own track).
- **Which bubble is which track:** going down the station, each pair is the next track: lower down = higher track number; within a pair, the arrow shows the way it runs. Hovering any bubble names it ("Track 9, Southbound, Level 0"), as now.
- **Pick platforms (not exact):** same zoom and columns; usually one button per track, centred in its column. A station with two buttons still shows them at every zoom, now 50 px apart along and 12.5 px apart across.
- **Stations of other lengths:** a 120 m two-track station gets its buttons earlier than today (14.5 instead of about 15.2), a 400 m one a little later (14.5 instead of about 13.6): the fixed threshold she asked for.
- **The yellow extend arrows:** unchanged.

## Not asked for
- Idea, not built: the strip (about 184 px across on 14 tracks) can cover a neighbouring station's marker or track; `resolveOverlaps` could also push other stations' circles across. Ask only if she sees it.

## Edit time
- `place` runs each camera frame. The gate becomes a constant comparison and runs before the anchor work; the layout is linear in a station's buttons. No whole-world scan, no cache skipped, no work per edit or preview.
- More stations pass the gate at z14.5 (every multi-track one), so more circle divs and more items for `resolveOverlaps` (pairwise over circles on screen, up to 8 passes). Two-track stations already did at this zoom. No benchmark in the budget.

## Derived state
None; positions are worked out each frame from the drawn tracks.

## Production files
- trainworld/app/src/map/trackButtonRow.ts#spreadApart (new)
- trainworld/app/src/map/trackSnap.ts#spreadApart#slotTargetsAt
- trainworld/app/src/map/stopCircleLayout.ts#PLAT_BUTTON_ZOOM#platsFit#distinctTracksClear#stationCircles
- trainworld/app/src/map/stopMarkers.ts#place
- trainworld/docs/ui-building.md

## Done command, check, budget
- Budget row: **UI, text, CSS**: typecheck + 1 screenshot. No unit test file, no benchmark; the claims below are read in the same game run.
- `npm run check --prefix trainworld/app`, then `node trainworld/checks/gates.mjs --change feature`.
- **The screenshot:** her Niigata save `artifacts/trainworld/scratch/orchestrator/fetched/niigata-day-26.save` (the 14-track bundle beside a 2-platform station, T-6438's scene) via `node trainworld/checks/play.mjs`. Edit the stops of the exact line that stops at the 14-track station, centre on it at zoom 14.5 with the 2-platform station in frame, save `artifacts/trainworld/t6442/niigata-z14.5.png`.
- **Stop rule, in that run** (from a read of the shown `.plat-btn` elements, not by eye): the 14-track station shows 28 circles in two columns with 14 distinct across positions, each pair at least 12 px across from the one before; no two circles of one station closer than d + 4 px; the 2-platform station shows 4 circles, its second pair about 12.5 px across from its first. If any fails, stop and report what is drawn.
- Report: the screenshot path for her, which compass end "left" is (for the doc), the changelog item.

## Overlap
- T-6438 (slow exact stop move on the same station) is being planned; if it touches stopMarkers.ts it will be other functions (`askPlatReach`). Check at launch. Running trees t6305 and t6431 don't touch these files.

## Estimate
- About 70-90 lines changed, many of them deletions and the moved helper (unchanged, so no new maths in it). Similar: T-6417 (Astra, app logic, 36 added lines, 30 min, agent-tokens.jsonl:2513). **About 35-45 min**, Astra.

VERDICT: simplest
edit time ok
derived state: none
visible: platform buttons on any multi-track station appear at zoom 14.5, each track's pair alternating left and right and half a bubble below the track before (14 tracks = 7 stepped rows of four)
