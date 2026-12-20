VERDICT: simplest
- Reusing `Network::trackless` ([store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L704-L706)) behind one `TrackApi::no_track_stop` helper and replacing `Issue::PortStop` with one `Issue::NoTrackStop { line, node }` variant (split to `"PortStop"` / `"BrtStop"` only in `issue_kind` at [wasm.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L592-L620)) avoids a second `Issue` variant across every match arm and removes the redundant `net.is_port(s) ||` checks in [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L52) and [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L83) plus the duplicate refusal lookup in [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L1332).

2. edit time ok
- `Network::trackless` ([store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L704-L706)) is two `Option::is_some` lookups replacing `is_port` ([store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L696-L698)) at the same sites; no new scan, loop, or cache bypass is added.

3. derived state: none
- `trackless` and `is_brt_station` read the station's stored berth/road fields ([store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L700-L706)), and `stopMarkers.ts` reads `brtStation` from the existing `WorldView` node ([clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L440)).

4. visible: as asked
- A train or tram line refuses a BRT station as a stop the same way it refuses a ferry port, with one matching string `issues.brtStop` ("BRT stations are for BRT lines.").

4b. limits: ok
- No fixed speed or memory stop rule, no penalty/rule/test limit removed, and 0 rows added or rewritten in `docs/track-rules.md` (`wasm/bus_tests.rs` is in `UNKEYED` at [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L151)).

5. gaps: one missed reader of tier `"port"` in `stopMarkers.ts`
- `RANK: Record<StopTier, number>` at [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L189) uses key `port` and must be renamed to `noTrack` (missing from the plan's Readers table, Changes bullet, and Production files list; doc comments at [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L113) and [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L1029) also mention `port`).
- All other readers of `Issue::PortStop`, `port_clash`, `is_port` (all 8 rail-stop sites), `trackless`, and `issues.portStop` match the codebase; the done command, `bus_tests.rs` fixture ([bus_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus_tests.rs#L997-L1009)), and `ferry_tests.rs` compatibility ([ferry_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/ferry_tests.rs#L349-L376)) are accurate. No off-by-default setting and no post-edit pricing step.

6. goals: none further away
- `T-7206` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L979-L981)) carries no goal tag in its head line.
- Track 4 (drawing track) and Track 9 (placing a station) do not cover line stop edits; refusing a trackless BRT station on a rail line aligns with Track 3 ("Trains run only on the track you can see"), and saves that already contain such a stop still load and do not block unrelated edits because `apply_checked_core` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1341-L1342)) drops pre-existing issues via `same_issue` ([reroute.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L649-L655)).

CHECK: PASS WITH FIXES
