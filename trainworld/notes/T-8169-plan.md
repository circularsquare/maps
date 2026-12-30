# T-8169 plan: show and pick each line's platforms without a switch

**Track lead, 12-29 night: build it as written, circles at the stops partway too.** Anita said yes to that (a-2026-12-28-40). My line of 12-29 that kept them to the ends is withdrawn: its reason was that one click would leave a stop served one way, and step 3 of landing 1 removes that. The count behind it was of picks made while the button was hidden.
- **(a) A click on a lit circle partway takes the whole stop off:** right, and better than the two clicks she was told about. Shift click there does what it does on the marker today (one way, then both).
- **(b) A stop with nothing to choose keeps its marker:** right.
- **(c) Exact stops' turn back signs lose the arrow, the graying and the note:** right, trains there use the platform both ways.
- **(d) Partway circles on normal lines get the graying and the note:** right, the same signs mean the same thing on every line.
- **For the picture in landing 1's report:** a normal line at zoom 14.5 with three stops in view, one with a choice and two without. If the change from marker to circles is confusing there, tell me before it lands.


Read on master (15dda7a96, landings 3 to 5 of T-7911 in) on 12-29; nothing was run. **Worth doing.** Two landings.

**Checked twice, 12-29 (`T-8169-check.md`, `T-8169-check-2.md`): pass with fixes, all read in the code by the track lead and worked in below.** Not checked again after that.

**Design and landing 4 disagree on one thing: stops partway along a normal line.** Anita's yes (a-2026-12-28-40, point 1) was to platforms at every station the line stops at. On 12-29 the track
lead wrote into the design that a normal line has circles only where it turns back, and landing 4 built that; no ask on it is in the log. The reason: one click on a lit circle would leave a stop served one way.
The count behind it (1 line in 690) is of picks made while the button was hidden, so it doesn't show that players don't want it. **This plan follows her yes and removes the reason (step 3).** If the lead keeps his call, steps 3
and 4 go, the task's Goal must change, and she has to be told.
Her "ok yeah i love it" (a-43) was for rule wording and hovers. The symbols, hint and picture come from a-40, which she liked without naming them.
**The rule afterwards:** in Edit stops, zoomed in, a stop with platforms to choose from shows them, with the lines that use each, on every rail line. A click picks one.
Done by landings 4 and 5: the button, its setting and A are gone; platforms where a line turns back, their sign, clicks and hovers; free platforms by default. **Left:** symbols, stops partway, the hint, the picture.
## What the player sees and does (normal line)
1. Edit stops, zoomed out: one marker per station, as now. A click adds or removes the stop.
2. From zoom 14.5, a stop where trains arriving one way have two or more platforms shows circles, the line's own lit. Two plain tracks, one platform each way: nothing to choose, so the marker stays.
3. Under each circle, gray symbols of the other lines there: three, then "+4". Lines that pass without stopping count, as with Exact stops.
4. Click an unlit circle: the stop moves there (R67). Click a lit one partway: the whole stop goes, as on its marker today. Where the line turns back, clicks stay as landing 4 made them (R93).
5. Stations the line doesn't stop at keep one marker, so adding is one click.
- **Many platforms:** as Exact stops draws them. **Planned stations:** same, in blueprint tint, hidden with blueprints. **Trams:** same code. **Buses, ferries:** no platforms, no change. **Phones:** a tap does what a click does, a hold still loops.
- **Exact stops** stays, with its circles everywhere; only its turn back signs change (list below).
- **Waypoints:** no change. A waypoint sits on a track and has no platform to pick. While one or a row's stop is being added, a normal line shows markers, as now.
## Landing 1, the map: about 75 min, Astra
1. `line_platform_users`: drop `!d.exact`. For a normal line, look only at the stations it stops at (from its runs, `runs_places(net.line_runs(line))`, turning ends included; not `line_plats`, which leaves out every side with one platform and so each end of a plain double track) and the lines over their pieces: `rail_lines_at_both_ways` takes a list of stations (its one caller,
   `place_users`, passes one). Check the station before working out a platform. Exact lines still ask for every station. Also count each other line's `lit` list at its ends, as `place_users` does: today only the platform its route takes counts.
2. `stopMarkers.ts`: `askPlats` always asks for users. One helper gives a circle's users to the drawing and to `circleWords` (now worked out twice). At a turn back sign it joins both directions, as trains there use the platform
   both ways: no arrow after the symbols, no graying, no "Used in the opposite direction". Other circles follow Exact stops' rules.
3. `buttonsFor`, normal line, no sign at the station: if the line stops there and a side with a lit platform has another one, return the circles of the sides it stops on; else null. "Stops there" goes by the marker's `tier`, so the circles go at once when a click takes the stop off (`guessClick`).
   These circles show only from `PLAT_BUTTON_ZOOM`: `platsFit` lets two or fewer show at any zoom, which would give a stop served one way its circles when zoomed out. Turn back signs keep today's limit. `hit` returns such a lit circle as its station
   (`side: null`), except one standing in for another station. Hover, ghost, click and tap then all take the marker's path, with no new edit. All the station's circles light up on hover: `nextSt` is taken from `nextPlat` today, which is null where `side` is, so it must also hold for `this.platStations.has(h.id)`.
   The symbols' `hintKey` gets whether the arrow shows, or a circle that becomes a turn back sign keeps the old drawing.
4. The hint (strings below).
**Work per edit:** the edits don't change. With Edit stops open, one read after each edit walks the routes of lines sharing a station with this one, once each; an exact line's read walks every line today. `line_platforms`, asked at the
same moment, already goes over every station. Panning, zooming and hovering ask nothing new.
## Landing 2, the station panel: about 60 min, Astra
Today a station joined to others shows the picture only if all of them share one (`twins`); else a click on its row opens it alone, with the picture. So this gains less: do it second.
- `ComplexStations`: under each name its `PlatformPicture`, once for stations sharing one (`pic.stations`). The `twins` heading and picture above the list go. The picture stops its clicks from reaching the row, which opens the station (as the Terminal button there does). Ports and busways get no picture.
- `stationPicture.ts` holds one open picture. It becomes a map by station. `clockClient.ts` asks `pictureRequest()` without a station and drops an answer for any other: a query asks `pictureRequest(q.node)`; `edit` keeps the call without one. An edit's own answer still brings one, for the picture the pointer was last in; the others are read again after the edit, so no edit gets slower. The picture lists running lines only, the map symbols also lines not running yet: leave it.
## Strings
| Key | Old | New |
|---|---|---|
| `toolNotes.lineHint`, `tools.lineHelp` | Click a circle to add or remove a stop. Right click one to loop back there. Press Enter when done. | Click a circle to add or remove a stop. Zoom in to pick its platform. Right click one to loop back there. Press Enter when done. |
| `toolNotes.lineHint`, touch | Tap a circle to add or remove a stop. Hold one to loop back there. | Tap a circle to add or remove a stop. Zoom in to pick its platform. Hold one to loop back there. |

Both new texts were in ask a-40. All others stay, "Platforms" and `stopMarkers.*` included.
**Seen by a player, not in the design (for the lead):** (a) a lit circle partway takes the whole stop off; a-40 said one direction, two clicks. Its hover says "Click to remove the stop" and drops the track name. (b) Stops with nothing to
choose keep the marker. (c) Exact stops' turn back signs lose the arrow, graying and opposite note. (d) Partway circles on normal lines get that graying and note.
## Proof, docs, order
- Must stay the same: an exact line's answer, apart from added `lit` platforms (`exact_tests.rs` `assert_a_circle_lists_only_where_its_trains_stop`; extend it to ask before `set_line_exact(other)` too, no new test. There `other` stops only at `st_b` and `st_c`, so ask about those: at `st_a` a normal line rightly gets nothing); `plats_tests.rs`; zoom limits (`stopCircleLayout.test.ts`).
- Landing 1: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test exact_tests` and `... test plats_tests` (no route changes, so no full run), `npm run check --prefix trainworld/app`, `node trainworld/checks/i18n.mjs`, then `agent_cargo.py wasm` and one game run (`checks/play.mjs`) on `four_track()` from `docs/test-scenes.md`: move a stop partway, click it off, and look at a plain double track's end for the other line's symbols. If the scene doesn't show it in 2 runs, stop and say which shape is needed. Landing 2: the check and one screenshot.
- Docs: `ui-building.md` (Platforms at a line's end; the Exact stops symbols), `track-and-service.md` (T-5140), `ui-inspectors.md` (the picture), the partway line in the design. No track rule changes. Lines: about +40 and +35; `stopMarkers.ts` is at 1,666 of 2,000.
- Changelog, area track: "while editing stops, platforms show which other lines use them", "zoom in while editing stops to pick a stop's platform"; landing 2: "joined stations show each station's platforms".
- Landing 1 waits for T-7911 landing 6 (it changes `platforms.rs` too, and makes trains use every lit platform). Landing 2 waits for nothing.
- **T-8209 still fits, smaller:** its row 2 and change 2 can go, as a normal line shows no circles while a stop is being added. Changes 1 and 3 stand (a dragged waypoint can still meet a circle), 4 is untouched.

## Production files
- `trainworld/sim/src/track/wasm/platforms.rs#line_platform_users`
- `trainworld/sim/src/track/passing.rs#rail_lines_at_both_ways`
- `trainworld/sim/src/track/platgoal.rs#place_users`
- `trainworld/app/src/map/stopMarkers.ts#StopMarkers`
- `trainworld/app/src/map/stopCircleLayout.ts#platsFit`
- `trainworld/app/src/i18n/messages/en.json#toolNotes.lineHint`
- `trainworld/app/src/ui/inspector/StationInspector.tsx#ComplexStations`
- `trainworld/app/src/ui/inspector/PlatformPicture.tsx#usePicture`
- `trainworld/app/src/game/stationPicture.ts#useStationPicture`
- `trainworld/app/src/workers/clockClient.ts` (`pictureRequest` in the query)
