1. **Terminal alternate-platform crossovers and branches (`EndTurn.alt`) are outside `segs` and `w.edges[].lines`.**
   - Plan leaves out `ls.ends[r].alt` (`way_in`, `way_out`, `legs`, `branch`) even though it says crossovers at a line's ends count.
   - Master: [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L567-L583), [turn_end.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/turn_end.rs#L458-L478), [runrows.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/runrows.rs#L269-L290), [capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L442), and [clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L121-L131) (`runRows.alt` is only polyline points, not in `backPathOf`).
   - Seen: if a border puts a spreading Terminal's alternate-platform crossover or branch piece's middle in a deactivated city while the station and `runs[r].segs` stay active, trains still use that track at 0 upkeep and the bar does not count the line.

2. **Opening Deactivate mode frames only stations, not track-only cities.**
   - Plan leaves out `locateAllCities`, which places the camera when the mode opens.
   - Master: [cityPicks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/cityPicks.ts#L113-L115) calls `locateAllCities()` in [locate.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/locate.ts#L144-L149), which fits only `save.stations` (built, or all if none is built).
   - Seen: a track-only city outside the built stations' bounding box starts off-screen when entering Deactivate mode, even though its bubble exists and "Deactivate all" selects it.

MISSED: 2
