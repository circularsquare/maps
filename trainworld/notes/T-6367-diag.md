# T-6367 diagnosis (read-only, from code; not reproduced)

Path of a rename: BusStopInspector.tsx rename() sends op renameBusStop with x,y = the stop's world position
(`here?.x ?? 0`) -> clockDemand.renameBusStop -> TrackApi.name_keep (sim/src/track/wasm/keeps.rs) makes or renames a kept
stop at (x,y) -> clockMain posts `save.keeps` (keptStops) -> game/stops.ts namedBus gives each bus stop the name of the
nearest named keep within 50 m (this is why the stops keep their names) -> map/stationLabels.ts setBusNames() makes one DOM
label per named keep (`div.stn-label.bus`, CSS `position:absolute; left:0; top:0`) -> place() moves it with a transform.

What I could confirm
- Label position has no data fault: the keep's x,y are the stop's own world metres (the stops pick the name up by distance
  to them), and the label x,y come from the same numbers via packToLngLat/toLocal. So the label's world position is right.
- A bus label's screen position exists ONLY as `style.transform`, written in place() (bus loop, ~l.481-497) and follow().
  `.stn-label` has left:0, top:0, so any label that is visible without a valid transform sits in the top left corner.
  A transform string with NaN is dropped by the browser, which gives exactly this.
- setBusNames() makes new labels `visibility:hidden` (comment at l.209: "a label made between two placements would show at the
  corner"), so the author already knew the failure. Visibility is owned by place(), follow(), hide() and this creator;
  transform by place() and follow(): two writers each, with `l.hidden` and `l.transform` as copies of DOM state that can drift.
- Second, separate fault: BusStopInspector.tsx l.69 falls back to x=0,y=0 when `busStopsById(w).get(stop)` is empty; a rename
  then creates a keep at the world origin, which would name nothing and draw its label at the frame origin. Not what the
  screenshot shows (stops keep names), so I rank it second, but it is a silent 0,0 where the op should refuse.

What I could not find by reading
- No path where a bus label is made visible with no transform: l.hidden/visibility are only cleared right before the transform
  is written, in the same call. I did not find the exact trigger. Needs one run: paused game, zoom 14+, rename 2-3 stops, then
  read each `.stn-label.bus` element's style (visibility, transform) in the page. Suspects to check in that run: a NaN
  `l.h`/`l.w` (offsetWidth of a label inside `display:none` box, l.481-483 measures bus labels with offsetWidth, station labels with canvas metrics)
  and place() returning early on the throttle (l.398 `follow()`) while `needsPlacement` stays set and the game is paused, so no
  map frame comes to finish the placement.
- Live 0.4.7.x vs 0.5 beta: bus labels come from T-4080 stage 6 / T-4378 / T-4229 (stationLabels.ts); not compared against the
  0.4.7.4 tag, so I cannot say if live has it.

Simplest fix under "one owner for a label's position"
- Give each bus label one writer: a single `apply(l, x, y)` that sets transform and visibility together, and refuses (hides)
  when x, y or l.w are not finite; place(), follow() and the creator all call it. Labels are created hidden and appear only via apply.
- In BusStopInspector rename(), refuse (disable the field) when `here` is undefined instead of sending 0,0.

VERDICT: The label's world position is correct, so the corner is a DOM label shown with no valid transform (stationLabels.ts setBusNames/place/follow split visibility and transform across several writers), which I could not pin to one trigger by reading alone and which needs one paused-game run reading the labels' style; the stop panel's 0,0 fallback is a second, lesser fault.
