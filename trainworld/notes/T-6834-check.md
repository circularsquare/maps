VERDICT: simplest
Nothing new is stored: dim circles are read directly from `TrackRec::way` via a shared `side_tracks` walk in [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L685-L711), `against_places` in [platgoal.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/platgoal.rs#L42-L55), and a third `Option<&mut Vec<f64>>` sink on `station_platforms` in [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1353-L1442). Keeping dims in a separate `line_platforms_against` read avoids changing the 7-number stride or breaking click-all-rows readers of `line_platforms`, and `stop_point_as` ([stops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stops.rs#L64-L68)) already resolves `by_track` platforms independent of `way`.

2. edit time ok
`line_platforms_against` is a single per-node pass walking each station's anchor piece or ports once, queried only in `askPlats` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L436-L455)) alongside `linePlatforms` and `linePlatformUsers`. Hovering a dim circle skips `askPlatReach` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L521-L549)), so it sends no dry-click worker query.

3. derived state: none
Dims are computed on demand from `track(t).way` on each `askPlats` call and merged into `this.plats` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L450)), which is replaced on every `askPlats` and cleared on line switch / `clearPlats`.

4. visible: as asked
Matches Anita's 12-17 request ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L834-L836)): dim grey `.cut` circle on one-way tracks running against the arrival at 2+-track through stations in exact mode, hover says `"Stopping here needs this one-way track reversed"`, and click sends no edit (showing the same text in the red tag as grey no-route circles do).

4b. limits: ok
No fixed speed or memory stop rules, and no penalties, track rules, or test limits removed.

5. gaps: none
All readers verified by `git grep` match the plan's table (`side_arriving_tracks` in [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L731), [perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L49), [platgoal.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/platgoal.rs#L47); `platform_sides_for` and `station_platforms` in [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L312-L332), [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L926); `CirclePlat`, `this.plats`, `platReachOf`, `platWhy`, `askPlatReach`, and `linePlatforms` across [stopCircleLayout.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopCircleLayout.ts#L15), [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L442-L549), [clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L23), [protocolEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolEdits.ts#L580), [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L90)). Dropping dims in `buttonsFor` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L459-L464)) while `stopRowAdd` / `viaTap` is armed prevents [lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L53-L60) from calling `addExactStopAfter` on a dim circle. Done command, `scenes::double_line()` ([scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L131)) and Berlin save fixtures, and caller updates are all accounted for; no new default-off setting and no edit pricing step.

6. No goal tag on `T-6834` in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L834-L836).
goals: none further away
Read-only hover/display cue on exact-mode platform circles; adds 0 track rules (T8 unchanged) and adds no track-draw or station-placement refusal (T4/T9 unchanged).

CHECK: PASS
