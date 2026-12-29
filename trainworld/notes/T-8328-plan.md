# T-8328: hiding blueprints hides everything drawn for them

With "Show blueprints" off (`blueprintsOff`, app/src/main.ts:586, which also covers a viewed community network), a planned track's direction arrow stays on the map.

1. First read every layer that draws something for a planned piece or station (arrows, level and grade marks, crossovers, station plates, pick and hover) and note which obey `blueprintsOff`. The rule: with blueprints hidden, nothing of a planned piece is drawn, and it can't be hovered or clicked. A piece being drawn right now with a tool still shows.
2. Fix each place that breaks it at the one value the others already read; no second flag. For the arrows, the sample already carries `bpCode` (map/oneWayMarks.ts): skip them where they are drawn, not by sampling all arrows again on the switch.
3. If a place needs one of these files, leave it and name it in the report (another landing holds them): rendererDraw.ts, renderer.ts, trackPick.ts, networkStations.ts, blueprintBox.ts, stationGeometry.ts, rendererShaders.ts, trackHover.ts, pick.ts.
4. Typecheck, gates, one screenshot with blueprints shown and hidden beside a planned one-way track. Budget row: UI. No strings. Changelog: "hiding blueprints also hides their direction arrows" (name what else you fixed).

## Production files

- `trainworld/app/src/map/oneWayMarks.ts`
- `trainworld/app/src/main.ts`
