# T-6442 plan: platform arrows show at one fixed zoom, spread apart like the yellow extend arrows

Written 12-13 against master 768f90983 by planner6442 (read-only; nothing here was run). Paths are under `trainworld/app/src/` unless they start with `trainworld/`. Builder: Astra (`codex_agent.py`), kind UI.

## Why big stations need so much zoom (the cause)
- The platform buttons (exact stops, or Pick platforms) are drawn by `StopMarkers.place` (map/stopMarkers.ts). A station shows them only when `platsFit` (map/stopCircleLayout.ts) says they fit; otherwise it gets its single (numbered) station marker.
- `platsFit` asks: does a **row of all n buttons laid along the platform** fit inside the platform's drawn length? `n * (d + 4) <= lengthPx + d + 4`, where d is the button size. Only when the tracks are already drawn a full button apart across (`distinctTracksClear`, about z18.5) does it count just the 1-2 buttons per track.
- So the zoom needed grows with the number of buttons. Exact stops give 2 buttons per track (one each way), so a 2-track station has 4 and her 14-track bundle has 28:
  - 2-track, 200 m long: shows from about **z14.5** in Niigata (3 x 25 px <= 75 px).
  - 14-track, 200 m long: shows from about **z17.8** (27 x 28 px <= 756 px), and then as one long row of 28 along the platform with nothing tying a button to its track.
- The yellow extend arrows (`slotTargetsAt`, map/trackSnap.ts) have no zoom gate at all: each sits on its drawn track end, and where tracks are too close, `spreadApart` pushes them apart **across** the bundle, keeping their order and staying as close to the real track positions as it can (least squares), 20 px apart.

## Simplest model and invariant
- **Invariant: a station's platform buttons are shown or hidden by one fixed zoom, whatever its platform count; when shown, each track's buttons sit on that track's line across the bundle, and the tracks' lines are spread apart across the bundle (never along it) by the one helper the yellow arrows use, as little as keeps them a button plus 4 px apart.**
- Two parts, both small:
  1. **Gate:** `platsFit` becomes "the station has at most the free count (1 exact, 2 Pick platforms), or the map zoom is at least `PLAT_BUTTON_ZOOM`". `PLAT_BUTTON_ZOOM = 14.5` is where master shows a 200 m two-track exact station's buttons: solving master's rule `3 * (sizeAt(z) + 4) <= 200 / mPerPx` gives z14.43 in New York and z14.50 in Niigata. A map zoom, as her words say ("the same zoom level"), not metres per pixel.
  2. **Layout:** `stationCircles` keeps only its "tracks clear" branch (each track's 1-2 buttons placed along its own track, side 1 before side 0, `< >`), with each distinct track's across position taken from `spreadApart(positions, d + GAP_PX)` instead of the raw drawn position. When tracks are already clear, `spreadApart` returns them unchanged, so the high-zoom look is today's. The "one long row along the platform" branch goes.
- `spreadApart` moves verbatim (same left-first order, same maths) out of trackSnap.ts into a small shared module, so both rows of per-track buttons use one placement. stopCircleLayout passes its across positions in that module's order (negate to go left-first, or sort to match; say which in the helper's comment).
- **Why nothing simpler:** only changing the gate (keep the along row) would put 28 buttons in a row along a 75 px platform: unreadable and untied to tracks. Only changing the layout keeps the count-dependent gate she asked to drop. Keeping both layouts (row along when it fits, spread across otherwise) is two rules for one thing.
- **What the yellow arrows keep:** their `LANE_PART_PX` rule (stay exactly on the rails once rails are 7 px apart, T-5408) stays in `slotTargetsAt`. It is a click-safety rule for track ends, which are themselves click targets; platform buttons are bigger than 7 px, so they need the plain gap rule. `SLOT_MIN_GAP_PX` (20 = the 16 px arrow + 4) stays theirs.

## Changes, by file and function
- **map/trackButtonRow.ts (new):** `spreadApart(proj, gap)`, moved verbatim from trackSnap.ts with its comment (T-5231), exported. Header comment: "one placement for a row of per-track buttons across a bundle: the track-tool's extend arrows and the line tool's platform buttons".
- **map/trackSnap.ts:** delete the local `spreadApart`; `slotTargetsAt` imports it. No other change; the arrows must come out identical.
- **map/stopCircleLayout.ts:**
  - `PLAT_BUTTON_ZOOM` (new const, with a one-line why: master's 200 m two-track threshold).
  - `platsFit(count, exact, zoom)`: the gate above. Its anchor, axis, length and mPerPx parameters go.
  - `distinctTracksClear`: deleted (nothing reads it after the two above).
  - `stationCircles`: group the sorted items by `across` as the tracks-clear branch does now; take each group's across offset (from the anchor, else the `TRACK_PITCH_M` fallback), spread the groups' offsets with `spreadApart(..., d + GAP_PX)`, move each item across by (spread - raw) along the station normal, then lay each group's 1-2 buttons along the axis as now (`effLimit`). The else branch goes. Update its header comment and the `platsFit` comment (cite T-6442, drop the formula).
- **map/stopMarkers.ts `place`:** call `platsFit(all.length, this.exact, this.map.getZoom())`. `platAnchors` is still needed for `stationCircles`; it is now worked out only for stations that pass the gate (it is today, too, before the fit test: move the call after the gate, a small saving).
- **trainworld/docs/ui-building.md:** two sentences change.
  - Exact stops paragraph: "Circles are anchored on their tracks, pushed apart along the platform within its length ... and merge into a numbered station circle when zoomed out past `n * (d + 2) <= ...`" becomes: anchored on their tracks, each track's pair along it, the tracks spread apart across the station like the track tool's extend arrows where they lie closer than a circle; shown from zoom 14.5 whatever the platform count (a one-button station always), else merged into the numbered station circle.
  - Pick platforms paragraph: "They show where the row fits the platform on screen (n x (d + 2) ... two always), else the plain marker" becomes: shown from zoom 14.5 (a station with two buttons always), spread across as above, else the plain marker.
- **Changelog** (one item, area of the line tool, `tools/changelog.py add`): "Platform buttons on stations with many tracks show from the same zoom as on a two-track station, spread apart across the station when the tracks are close." No new or changed in-game strings.

## Readers, from a search (each with its one owner)
- `platsFit` (owner stopCircleLayout.ts): def stopCircleLayout.ts:79; import stopMarkers.ts:47; call stopMarkers.ts:766. Only caller.
- `distinctTracksClear` (owner stopCircleLayout.ts): def :51; calls :97 (platsFit), :157 (stationCircles). Both go.
- `stationCircles` (owner stopCircleLayout.ts): def :105; import stopMarkers.ts:47; call stopMarkers.ts:770. Only caller.
- `spreadApart` (owner becomes trackButtonRow.ts): def trackSnap.ts:757; call trackSnap.ts:726; named in comments trackSnap.ts:657, :720.
- `GAP_PX` (stopCircleLayout.ts:9): :92, :124, :211 (resolveOverlaps, unchanged).
- Circle positions are read back by hit tests only through `platMarks` x/y/d (stopMarkers.ts pick around :1031) and `hasPlats` (stopMarkers.ts:972, read by map/lineTool.ts:105). Both read where the circle is drawn, so spread circles stay clickable where they are seen.
- `resolveOverlaps` (stopMarkers.ts:832) pushes circles of different stations apart along their own axes; unchanged.
- Docs: docs/ui-building.md:1251-1254 and :1323-1325. Old notes (T-3981, T-5140, T-5189) describe history and stay.

## Deletes
- `distinctTracksClear` (stopCircleLayout.ts).
- The "all buttons in one row along the platform" branch of `stationCircles`.
- `platsFit`'s count-times-size fit formula and its six geometry parameters.
- The local copy of `spreadApart` in trackSnap.ts (moved, not copied).

## What the player will see
Exact stops on (her case), Niigata, map zoom 14.5: buttons are 21 px, 25 px apart; the map is about 2.7 m per pixel, so tracks 4 m apart are drawn about 1.5 px apart.
- **Below zoom 14.5:** every multi-track station shows its single numbered station circle, as now (a 2-track station of 200 m already did this below about 14.5).
- **2-platform station at 14.5:** its 4 buttons appear, as now. Today they sit in one row of 4 along the platform. After: a 2 x 2 square centred on the station, about 50 x 50 px: one row per track (the two rows 25 px apart across the station, track 1 on the north or west side), and in each row that track's two buttons, arrows pointing outward `< >`, 25 px apart along it.
- **14-platform station at 14.5:** today one numbered circle (buttons only from about z17.8). After: all 28 buttons appear at once as a ladder across the station: 14 rows, one per track, in track order, 25 px apart, so about 325 px from the first row to the last, centred on the bundle (about 160 px out on each side of a station drawn about 25 px wide), each row 2 buttons wide along the platform. Hovering a button still names its track ("Track 9, Southbound, Level 0").
- **Zooming in further:** the rows stay a button apart until the tracks themselves are drawn further apart than that (about z18.6 in Niigata); from there each pair sits right on its own track, today's high-zoom look.
- **Pick platforms (not exact):** same zoom rule; a station with two buttons still shows them at every zoom, now side by side across the station (each on its own side) instead of one behind the other along it.
- **Stations of other lengths:** a short two-track station (120 m) gets its buttons earlier than today (14.5 instead of about 15.2); a 400 m one a little later (14.5 instead of about 13.6). That is the fixed threshold she asked for.
- **The yellow extend arrows:** unchanged.

## Not asked for (out of the build unless noted)
- The 2-platform station's look changes (a row of 4 along the platform becomes a 2 x 2 square; Pick platforms' two buttons go side by side across). This is the same one layout applied everywhere, which counts as consistency, so the plan builds it. Question for her: "On a 2-track station the four buttons become a square, one row per track, instead of a row of four along the platform. OK, or keep the row for small stations?" Keeping the row is a second layout branch.
- Idea: a ladder on a very wide bundle sticks out about 160 px each side at zoom 14.5 and can cover a neighbouring station's marker or track. `resolveOverlaps` could also push other stations' circles across, not only along. Not built; ask only if she sees it.
- Idea: for 10 or more tracks, two buttons per row could become a track-number label plus one button per way on hover. Not built.

## Edit time
- `place` runs each camera frame. The gate becomes a constant comparison (cheaper than today's per-station sort in `distinctTracksClear`); `spreadApart` is linear in a station's tracks. No whole-world scan, no cache skipped, no work per edit or preview.
- More stations now pass the gate at z14.5 (every multi-track one), so more circle divs are placed and `resolveOverlaps` (pairwise over circles on screen, up to 8 passes) sees more items. Two-track stations already did at this zoom; the added count is the extra buttons of 3+ track stations on screen. Fine for a UI change; no benchmark in the budget.

## Derived state
None. Positions are worked out each frame from the drawn tracks, as now.

## Production files
- trainworld/app/src/map/trackButtonRow.ts#spreadApart (new)
- trainworld/app/src/map/trackSnap.ts#spreadApart#slotTargetsAt
- trainworld/app/src/map/stopCircleLayout.ts#PLAT_BUTTON_ZOOM#platsFit#distinctTracksClear#stationCircles
- trainworld/app/src/map/stopMarkers.ts#place
- trainworld/docs/ui-building.md

## Done command, check, budget
- Budget row: **UI, text, CSS**: typecheck + 1 screenshot. No unit test (nothing here is likely to break quietly again), no benchmark.
- `npm run check --prefix trainworld/app`, then `node trainworld/checks/gates.mjs --change feature`.
- **The screenshot:** her Niigata save `artifacts/trainworld/scratch/orchestrator/fetched/niigata-day-26.save` (the 14-track bundle beside a 2-platform station, T-6438's scene) through `node trainworld/checks/play.mjs`. Edit the stops of the exact line that stops at the 14-track station (the line whose stop she moved from the northernmost to the southernmost platform), centre on that station, zoom 14.5, so the 2-platform station beside it is in frame too. Save to `artifacts/trainworld/t6442/niigata-z14.5.png`.
- **Stop rule:** in that one shot, the 14-track station shows 28 separate circles in 14 rows across it and the 2-platform station shows 4 in a 2 x 2. If the 14-track station still shows one merged circle, or the circles overlap each other, stop and report what is drawn. Read the counts from `.plat-btn` elements shown (play.mjs read), not by eye.
- Report: the screenshot path for the orchestrator to send her, the changelog item, and the one question under "Not asked for".

## Overlap
- T-6438 (slow exact stop move on the same station) is being planned; if its plan touches stopMarkers.ts (`askPlatReach`, `platformReach`), the two edits sit in different functions. Check at launch.
- Running trees t6305 and t6431 don't touch these files.

## Estimate
- About 60-80 lines changed, most of them deletions and the moved helper. Similar: T-6417 (Astra, app logic, 36 added lines, 30 min, agent-tokens.jsonl:2513). **About 35-45 min**, Astra.

VERDICT: simplest
edit time ok
derived state: none
visible: platform buttons on any multi-track station appear at zoom 14.5 and spread across the station like the yellow extend arrows; a 2-track station's four become a 2 x 2 square (asked as a check)
