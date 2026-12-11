# T-6168 plan: zoomed out, the delete tool picks the station first

Written 12-11 against master 917cc6953. Paths under `trainworld/app/src/`. Nothing here was run.

## What the code does
- The delete tool does not use `pick` (map/pick.ts); it has its own order, `deletePick` (map/toolDelete.ts:40), for hover
  (:402) and click (:515) alike. So T-6167's change (`badgeAt` in `pickHere`, read from tree t6167's diff) does not
  touch it, and the two don't overlap in code. T-6168 can launch now.
- In One track mode, `deletePick` returns the drawn track under the pointer before it asks for a station (:63, then
  `stationAt` :64). That is T-5430's rule ("the track under the pointer is its pick even at a station",
  docs/ui-building.md:883), written for station boxes. Zoomed out, a station is a dot over its track, so the track
  always wins: her report.
- Boxes are drawn from `STATION_BOX_ZOOM` = 14 (map/stationGeometry.ts:23), set per frame as `stationStyle.boxes`
  (map/rendererDraw.ts:66); below 9 no station is drawn or picked (`STATIONS_ZOOM`).
- With dots, All tracks mode can also lose the station: the box rules in the station branch (:66-76: a siding under
  the box, T-3629; a 3+ track piece's track without a platform, `onPlatform` T-4988) still run, though a dot has no
  inside to tell those apart.

## Simplest model and invariant
- **Invariant:** where stations are drawn as dots (`stationStyle.boxes` false), a station dot under the pointer is the
  delete tool's pick before any track, in both modes. Where boxes are drawn, today's rules stay (T-5430, T-3629, T-4988).
- One boolean decides it, the renderer's own `stationStyle.boxes` (what is drawn), never a second zoom compare.

## Changes
- **map/toolDelete.ts** `deletePick`: ask `stationAt` first (move :64 above :63). If it hits a station with a platform
  and boxes are not drawn, return the station (its middle, as :74-75). Then the One track early return (:63) as now,
  then the box-only station branch (:66-76) unchanged. The comment at :35-39 says the dot rule.
- **docs/ui-building.md** :883: "even at a station" gets "where station boxes are drawn; zoomed out, a station dot
  is the pick in both modes [T-6168]". :988 "(never deleting a station in One track mode)" is already wrong since
  T-5430/T-5232 (the click is the station's where the station keeps the track): reword to match.

## Readers of what changes
- `deletePick`: toolDelete.ts:402 (hover, its red preview and tag) and :515 (click). Both take the new order, so the
  hover shows what the click will do.
- `stationStyle.boxes` (read only): rendererSelect.ts:87, dragHandles.ts:61, renderer.ts:1365, rendererDraw.ts:66.
- `stationAt` (read only): rendererSelect.ts:84, through renderer.ts:203.

## What the player will see
- Zoomed out (below zoom 14), with One track or All tracks, the delete tool hovers and deletes the station under the
  pointer; zoomed in, as now. In All tracks mode, a siding under a station dot now gives the station (it was the
  siding). No new text, no control. Changelog: one item, area building, `--fix`.

## Check (App logic: typecheck + 1 game run)
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- One `play.mjs` run on artifacts/trainworld/scratch/t6145/fetched/trainsworld-helsinki-day-107.save: delete tool, One
  track; at zoom 13 the hover on a station dot reads that station; at zoom 15 on the same point it reads the track.
  No deletion clicked (hover only).

## Production files and overlap
- map/toolDelete.ts, docs/ui-building.md. No open tree touches either (t6167 changes pick.ts, main.ts, trackHover.ts,
  gradeMarks.ts, docs/ui-map.md).

## Estimate
- Similar: T-5733/T-5735 (+90/-46) 29 min; T-5748 21 min. About 15 lines: **20-25 min**, Claude Sonnet (the brief
  settles the rule).

VERDICT: simplest
