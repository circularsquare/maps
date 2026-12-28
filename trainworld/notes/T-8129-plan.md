# T-8129 plan: any number of waypoints between two stops

Landing B of notes/T-8106-plan.md (section 5, accepted by the track lead). Starts once t8142 is on master: both change `wasm/vias.rs`.

## Rule
A waypoint goes in wherever one can stand; how many the gap already holds doesn't matter. The router takes a list of any length and saves store a plain count, so nothing needs the limit.

## Steps
1. Delete `MAX_HOP_VIAS` (`vias.rs:14`), `ViaSlot::Full` and its refusal (`wasm/vias.rs:85`, `:282`), the `full` flag `via_places` returns (`wasm/vias.rs:280-337`: it then returns only the places), and `Issue::ViaFull` (`net.rs:1021`, `wasm/copy.rs:97`).
2. Code 13 goes from `wasm/click_path.rs:130` and `app/src/map/stopMarkers.ts:1226`. Don't renumber the other codes.
3. The string `issues.viaFull` goes from `app/src/game/issues.ts:85`, `context.json` and every language's messages file.
4. `docs/track-and-service.md:1948` drops the limit, stated as it is now.
5. The test at `wasm/vias_tests.rs:113` expects `ViaFull`: it now expects a fifth waypoint to go in and the line to pass all five in order. This changed result is approved here.

## Check
That test, `agent_cargo.py check`, typecheck, gates. Report the work of one waypoint click with 4 and with 8 in the gap (counts, not seconds). If a click at 8 does more than about twice the work of one at 4, report it before anything else.
Changelog, area `lines`: "any number of waypoints between two stops" (was at most 4).
Size: 25 min, Neon.

## Production files
- `trainworld/sim/src/track/vias.rs#MAX_HOP_VIAS`
- `trainworld/sim/src/track/net.rs#Issue`
- `trainworld/sim/src/track/wasm/vias.rs#*`
- `trainworld/sim/src/track/wasm/copy.rs#*`
- `trainworld/sim/src/track/wasm/click_path.rs#*`
- `trainworld/sim/src/track/wasm/vias_tests.rs#*`
- `trainworld/app/src/game/issues.ts#*`
- `trainworld/app/src/map/stopMarkers.ts#*`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/track-and-service.md`

VERDICT: simplest (a limit goes, nothing takes its place)
derived state: none
visible: a fifth waypoint between two stops goes in like any other
goals: none further away
