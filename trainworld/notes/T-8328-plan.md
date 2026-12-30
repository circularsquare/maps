# T-8328: hiding blueprints hides everything drawn for them

**Call made mid-build, 12-29 14:14 (orchestrator, to t8328):** Neon's review found four points, C:/Users/anita/projects/maps/artifacts/trainworld/review/t8328-T-8328-final-20261229140808629560-neon.md: your plan's rule is that with blueprints hidden nothing of a planned piece is drawn, hovered or clicked. Fix all four where the setting is already read: the unit test for the ghost exemption; planned auto crossovers in Edit stops; hidden planned station labels that still reserve room; Edit stops' markers on planned stations. A line's own planned stop may stay reachable in the stop list of its panel. If one needs a file another landing holds, leave that one and name it. Typecheck, unit tests, gates, one screenshot, report in 10 lines.

**Call made mid-build, 12-29 14:45 (orchestrator, answering t8328's question 1):** No restart: the computer is full. Our checker takes the picture with the others. Report now, with the save, the steps and what should be missing from the picture when blueprints are hidden. Question: "T-8328 code, gates, arrow unit tests and typecheck passed. Hosted NYC :6168 failed permanently with no core from the ledger after 30 minutes. play.mjs refuses reload in failed state. Could you restart the hosted game for the requested Edit stops screenshot, or approve an alternate check? I prefer a restart on :6168 with fewer cores."

**Call made mid-build, 12-29 15:45 (orchestrator, to t8328):** One thing from the landing: app/src/map/placeTexture.test.ts fails in your tree ('addEventListener is not defined'), since stopMarkers.ts now imports slotHidden from trackSnap.ts, which loads toolParts.ts, and that adds a click listener on loading. Move slotHidden out of trackSnap.ts, into visibility.ts beside edgeOff if it fits there (both only read hidden and the edge). Then all app tests once, typecheck, gates. Nothing else; report in 4 lines, Fate: done.

With "Show blueprints" off (`blueprintsOff`, app/src/main.ts:586, which also covers a viewed community network), a planned track's direction arrow stays on the map.

1. First read every layer that draws something for a planned piece or station (arrows, level and grade marks, crossovers, station plates, pick and hover) and note which obey `blueprintsOff`. The rule: with blueprints hidden, nothing of a planned piece is drawn, and it can't be hovered or clicked. A piece being drawn right now with a tool still shows.
2. Fix each place that breaks it at the one value the others already read; no second flag. For the arrows, the sample already carries `bpCode` (map/oneWayMarks.ts): skip them where they are drawn, not by sampling all arrows again on the switch.
3. If a place needs one of these files, leave it and name it in the report (another landing holds them): rendererDraw.ts, renderer.ts, trackPick.ts, networkStations.ts, blueprintBox.ts, stationGeometry.ts, rendererShaders.ts, trackHover.ts, pick.ts.
4. Typecheck, gates, one screenshot with blueprints shown and hidden beside a planned one-way track. Budget row: UI. No strings. Changelog: "hiding blueprints also hides their direction arrows" (name what else you fixed).

## Production files

- `trainworld/app/src/map/oneWayMarks.ts`
- `trainworld/app/src/main.ts`
