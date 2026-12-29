# T-8198: Opus's second look, at fab7bacd8 (12-29)

All four, on claude/t-8198. 1 as one rule where placed stops become the line's stops: opposite directions on one point are one stop for both ways (then try whether the special case in try_put_bus_stop can go). 4 first: the helper makes 1 to 3 shorter. A row each for 1 (redraw, new station), 2 (roads 30 m apart) and 3 (out-and-back line: turned, turned back, redrawn from the other end).

I read the mends and the first build's sim code, and ran nothing. Points 1 and 3 hold in general, but 4, 5 and part of 2 don't. File lines are for the mended branch, worked out from the diff.

1. **Two opposite stops can still end up on one point (Opus 4).** Only the shift click guards against it.
   - **Redraw:** `sim/src/track/wasm/bus.rs:142` (mends diff 2556). Take a one-way loop on roads 20 m apart, with an eastbound stop and a westbound stop facing each other. The player redraws both ways onto one street. `project_driven` puts both stops on the same point, and `placed` maps each stop alone, so they stay two.
     - **Player sees:** one marker that is really two stops. Shift click can say "Too close to another stop", and a click removes only one of the two.
   - **New station:** `hand_stops`, `sim/src/track/bus.rs`, about line 1160 (first diff 11728). An out-and-back line has an out stop, and a back stop 50 m on. A station is built within reach, and both stops snap to its one pass. `same_station` then drops the second without looking at its direction.
     - **Player sees:** the pair becomes one stop, and buses the other way no longer stop there.
   - **Simpler:** make it one rule where placed stops become the line's stops: opposite directions on one point are one stop for both. The special case in `try_put_bus_stop` could then probably go.

2. **Shift click still picks the unclicked road when the roads are 25-60 m apart (Opus 5).**
   - **Where:** `app/src/map/busStops.ts:225` (`meetOn`), then `ways_from`, `sim/src/track/bus.rs:1032`.
   - **Cause:** another line's stop is still projected onto only the nearest road, and the pointer snaps to it from up to 60 m. `toward` helps only if the clicked road is within `NEAR_PASS_M` (25 m) of the snapped point. Past that, the sim sees one pass.
   - **Player sees:** on a one-way loop with roads 30 m apart, they shift click the eastbound road and the stop lands on the westbound one. The tag has no shift row. On a loop run both ways, `toward` is ignored and the stop takes the way out of the wrong road.
   - **Fix:** snap only to a point on the stretch under the pointer, or skip a meeting point whose `heading` runs against `here.heading`.

3. **A "Boarding only" mark doesn't really turn with its stop on an out-and-back line (new in the mends).**
   - **Where:** `try_turn_bus_stop`, `sim/src/track/wasm/bus.rs:419` (mends diff 2753-2755).
   - **Cause:** only the mark's direction changes. Its kind is stored per run (`pack_only`), and turning the stop moves it from run 0 to run 1. `service/build.rs:712-716` then reads run 1, which is empty. The new test uses a one-way loop, where the run never changes, and checks only that the mark exists.
   - **Player sees:** a boarding-only stop turned to the other way lets riders off again, with the old setting hidden. Turning it back brings the setting back.
   - **Fix:** when a one-way stop's served run changes, move the kind to the new run. The same applies when the route is redrawn from its other end.

4. **The one rule is copied.**
   - **Where:** the test "is this road driven that way" (`along(g, way) || (!one_way && along(g + PI, way))`) is written out three times in `sim/src/track/bus.rs`: `project_driven` (550), `places` (1047) and `passes_of` (1073).
   - **Player sees:** nothing today. If one copy changes, a redrawn stop could land on a road that `places` says it doesn't serve.
   - **Fix:** one helper that returns the runs driving a heading at a road metre. `places` uses the bits, and the other two check for non-zero.

**What holds**
- **Redraw (1):** a one-way stop goes to the nearest road driven its way within 200 m, corners included. It uses the nearest road only when there is none.
- **Marks (2):** `marked` is used in all three places. A mark belongs to its nearest stop and spreads only to stops with the same direction setting.
- **Homes (3):** each run is measured separately and the farther reach is used. The example gives 160 m.
- **Lines without a one-way stop:** homes come out the same, and marks cover the same stops within 25 m as before.
- **Old saves:** marks load by stop index onto the same points with no direction, so they land where they did.
- **Touch and tags (Neon 1, 3, 6):** all three are right. `suppressTap()` is cleared by the next press, so it can't swallow a later tap.

VERDICT: FIX 1 2 3 4
