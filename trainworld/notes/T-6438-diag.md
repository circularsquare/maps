# T-6438 diagnosis: why the Niigata baseline probe collected nothing

Read-only, 12-13, master 2623bbc7f. Sources: the worker's log (artifacts/trainworld/codex/agents/t6438-20261213-192145/codex.jsonl), its T-6438.md, stopMarkers.ts, stopCircleLayout.ts, checks/play.mjs. The probe file itself was deleted and its text isn't in the log.

**Premise the probe assumed:** with Line 4 (line 5) in Edit stops on exact stops and the camera on station 455 at zoom 17.6, the station draws its 28 platform circles.

**Why the circles didn't appear (from code, not run):**
- Circles need: stops editing on, the line's `linePlatforms` answered (it was: 28 rows at 455), the station on screen and not in a no-click tier (455 is a stop, so fine), and `platsFit` true (stopMarkers.ts `place`, stopCircleLayout.ts `platsFit`). The station doesn't need to be selected or hovered.
- `platsFit` is what fails at zoom 17.6. In exact mode a circle is 24 px wide (28 px with its gap), and at Niigata's latitude 17.6 is about 0.31 m per px. That puts a 4 m track pitch at about 13 px, under 28, so the tracks don't count as clear of each other and all 28 circles must fit in one row along the platform: 28 x 28 = 784 px, which needs a platform of at least about 235 m. If it doesn't fit, the station draws its plain marker. Hovering that marker sends a dry `hoverStop`, not `platformReach`, so (a) and (c) couldn't have been measured at that zoom anyway.
- Tracks count as clear at 0.143 m per px or less, about zoom 18.7. At zoom 19 (0.118 m/px, 34 px per track) each track gets its own pair of circles and the station fits.
- The I5 banner didn't stop the probe. play.mjs (lines 343-348) checks invariants after each `do`, then turns `ok` to false and adds `invariants`, but keeps `result`: the probe's own result came back (its 30 s wait timing out, the panel list). Only `start` refuses a save that shows a banner at load (line 444), so this save has to be opened with `reload`.

**What changes for the worker (one `do --file` from the scratchpad, never checks/):**
1. `play.mjs reload <niigata save> --timeout 170`. The 60 s default timed out last time.
2. Select line 5, Edit stops, then `act.camera(<455 lngLat>, 19)`. Wait at most 20 s until 28 `tw.tools.stops.platMarks` entries with `id === "455"` and `shown`. If that times out, return `plats.get("455")?.length`, `marks.get("455")?.shown`, `map.getZoom()` and the station's `n.stationLength` so the next miss names the failing condition. Same steps at 439 for line 4 (4 buttons).
3. (a): time `tw.client.query({what:"platformReach", line:5, station:455})` 3 times. (b): send a direct `platformStop` 0/0 -> 0/13 and back, splitting the times as edit_bench does. (c): take the target circle's `pm.x`/`pm.y`, convert with `tw.map.unproject` to a lngLat, then `act.hover` it and `act.press` it at once.
4. Reading results: use `--full` and read `result`. `ok:false` that only lists the two load-time I5 lines (Line 4, pieces 366/367, 1.78 m) is a pass. Count a probe as failed only if `result.error` is set or new invariants show up.

**I5 on these saves:** this is not one check fault. Asahikawa day-212 (T-6305) is a false alarm: 0.00 m apart with the slot's sign flipped on a row that turns back on one piece (`drawnJoins.ts` `drawnEnd` flips the sign with direction). Boblovespi day-511 (T-6405, now T-6431) and this Niigata 1.78 m (slots 0 -> 0, pieces 366 -> 367) are measured gaps that may be real drawing breaks, which is T-6431's area. What the three share is the harness cost, and that is worth its own small task: play.mjs should take banners already showing at load or reload as a baseline and fail a call only on new ones, plus a one-line sign fix for the turnback case.
