# T-8198: Opus's and Neon's reviews of claude/t-8198 at 2f4558602 (12-29)

## What to do (orchestrator), on claude/t-8198

One rule behind most of it: **a stop with a direction is always looked up along the passes driven that way**, never at the nearest point of the road, wherever a place or a stop is matched (redraw, snap, marks, removal, homes).

- Opus 1 (redraw), 2 (marks, in all three places; the call sent before: nearest stop only), 3 (homes: for each run the stop serves, halfway to the next stop that run makes), 4 (never two stops on one point: turn that stop to both ways), 5 (the direction comes from the road under the pointer, before any snap). A row each; 1 with a redraw that really moves one road.
- Neon 1 (`suppressTap()` in place of the private flag, `pressEnd()` in `leave()`), 2 (the tag after a turn or an undo, through the page's one hover path: T-8242, landing now, gives main.ts a shared refresh; use it, no second one), 3 (cursor and name), 6 (no "Click to add a stop" where a plain click is refused).
- Not needed: Neon 4 (T-8242 settles it), 5 (a turnback over 150 degrees on an open route: both ways is right there; only the tag is off, leave it unless it is one line).
- Opus 6: if it is a few lines, ask the sim only where a stop or the end of the spacing is near; otherwise leave it.

## Opus

I read the diff, the plan, the check and the surrounding sim code; I ran nothing. Points 1-5 should be fixed before landing. Point 6 doesn't block. Diff lines are in `t8198.diff`.

1. **Redrawing the route can move a one-way stop to the opposite road, or drop it.**
   - **Where:** `sim/src/track/wasm/bus.rs:123` (`onto` in `set_bus_route`, diff 12794-12805).
   - **Cause:** the stop goes to the nearest point of the new route within 200 m, whatever direction the bus drives there. The direction is kept but not used to choose the road.
   - **Example:** on a one-way loop the roads are 20 m apart, with a westbound stop on the west road. The player redraws that road 60 m from the eastbound one. The stop's old point is now 20 m from the eastbound road and 40 m from the new westbound road, so it snaps to the eastbound one. Only one pass is in reach there, so `two_ways` gives None and the stop serves eastbound buses.
   - **Player sees:** the westbound stop jumps to the other road. If an eastbound stop is within 50 m, one of the two vanishes.
   - **Fix:** project a stop with a `way` onto the nearest pass driven that way, and use the nearest road only when there is none. The current test redraws the identical route, so it can't catch this.

2. **"Boarding only" on one stop also applies to the stop across the road.**
   - **Where:** `resolve_only` and `matches_street_stop` (`sim/src/track/bus.rs`, about 167-196), `edit_stop_only` (`sim/src/track/wasm/lines.rs`, about 940), and stop removal (diff 13081).
   - **Cause:** marks match every stop within 25 m, and on a one-way loop the same run makes both stops. The builder reported this and left it. It is Anita's own case, with roads 20 m apart.
   - **Player sees:** setting one stop to boarding only stops riders getting off at the other one too.
   - **Not in the builder's note:** removing one stop also deletes the mark that belongs to the other. This happens on lines run both ways as well.
   - **Fix:** the builder's proposal is right: a mark belongs to its nearest stop, and spreads only where neither stop is one way. Use that one rule in all three places.

3. **Homes beside a pair of one-way stops are assigned to the wrong stops.**
   - **Where:** `sim/src/track/bus.rs:1329` (`cover`, diff 11930-11935).
   - **Cause:** a two-way stop's stretch now ends only at the next stop that serves both runs, so it runs straight past an out and back pair. Demand keeps only two bus stops per home (`BUS_SLOTS`, `demand/kernel/access.rs:92`) and doesn't count the walk along the route.
   - **Example:** on an out-and-back line there is a two-way stop at 0 m, an out stop at 300 m, a back stop at 320 m and a two-way stop at 620 m. The first stop now covers 0-310 m. Homes at 160-310 m are in reach of three stops at about the same walk, so one is dropped. On equal walks that is the back stop, which comes last.
   - **Player sees:** too few boardings at the back stop, and too many at a two-way stop 300 m away.
   - **Fix:** for each run the stop serves, go halfway to the next stop that run makes, then take the farther of the two. Here that gives 160 m. A lone one-way stop and lines without one come out as they do now.

4. **Shift click can put two opposite stops on exactly the same point.**
   - **Where:** `try_put_bus_stop` (`sim/src/track/wasm/bus.rs`, about 335, diff 12956-12978), with the snap in `app/src/map/busStopPick.ts` (`pickOnRoute`).
   - **Cause:** near another bus line's stop, the pointer snaps to one fixed point from up to 60 m away. On an out-and-back line, the first shift click puts the way out there. A second one, with the pointer off the marker, finds that direction taken and adds the way back at the same point.
   - **Player sees:** one marker that is really two stops. Shift click on it says "Too close to another stop". Clicks, and the remove button on either row, always act on the first of the two.
   - **Fix:** where the landing place is an existing stop's own place, turn that stop to both ways or refuse. Station stops already refuse through `same_pass`.

5. **Near another line's stop, shift click can pick the direction of the road that wasn't clicked.**
   - **Where:** `app/src/map/busStops.ts`, about 226 (`meetOn`, diff 8847-8857), then `ways_from` (diff 11583-11595).
   - **Cause:** each nearby stop is projected onto only the nearest of the two roads. A shift click on the other road, 20 m away, snaps across, and the sim then reads the direction from the snapped point.
   - **Player sees:** they shift click the eastbound road and get a westbound stop on the other side. Streets with many bus lines, like Argyle Street, will show this often. The marker does preview it, and holding Ctrl avoids it.
   - **Fix:** project the other line's stop onto the stretch of route under the pointer, or pass the clicked point along for choosing the direction.

6. **Hovering a loop now asks the sim all along the route (not blocking).**
   - **Where:** `app/src/map/busStops.ts` (`hover`, diff 8986-9004) and `busStopTry` in `clockQueries.ts` (diff 10756-10761).
   - **Cause:** away from stops and stations this used to ask nothing. On a closed route each new pointer position now runs both the click try and the shift try. Each one scans every node in the network (`passes`) and places all the line's stops at least twice.
   - **Limits on it:** only one question is in flight and only the latest hover waits, so they can't pile up. Out-and-back lines still ask nothing away from stops.
   - **Player sees:** possibly a late tag on a long loop in the big save. I have no timing for it.
   - **Cheap gain:** work out the served stations and the "before" stops once for both tries.

**What holds up**
- **Lines with no one-way stop:** spacing, stretches, run times and costs come out the same. The one difference is cosmetic: on a one-way loop, a stop at a turn sharper than 150 degrees now shows as both ways.
- **Saves:** `LBW1` is read after `LBH1`, `LOW1`, `LBA1` and `LBY1`, and before `LAF1` and `LBO2`, the two that plan a route while reading. Headings are rounded to the saved precision when set, so a loaded route is the same. Old saves get no direction.
- **First and last stops:** they always serve both ways, also with the start taken out.
- **Passed stops:** departures, rider spans and gaps skip them, and the bus loses no time there.
- **Direction no longer driven at the stop's place:** the stop serves both ways, as planned. Point 1 is about the stop being put in the wrong place first.

VERDICT: FIX 1 2 3 4 5

## Neon

**Simplicity first:** Asking the sim (`bus_stop_turn`, `bus_stop_shift_try`) on hover via `createSimStore` instead of adding per-stop direction/two-way flags to `ClockBus` and re-implementing spacing/turn rules in TypeScript is the simplest model that keeps hover and click in agreement. Plain clicks (`shift = false`), i18n strings (`"Shift click to stop the other way"` and the reused `stopMarkers.*` keys), `BusInspector.tsx` half-dots/standing time, and mode checks (none guessed from size or speed) are all in order.

1. **Touch long-press swallow race (and simpler with `suppressTap`)** — [busStops.ts:366-383], [busStops.ts:391-395], [busStops.ts:441-447]
   `pressDown` uses a private `this.swallow` flag instead of `suppressTap()` ([touch.ts:17], consumed at [main.ts:714]). Because the long-press timer starts an edit before `pointerup`, the browser's synthetic `click` is queued by `waitClick` (`editsOut() > 0`); a quick second tap clears `this.swallow = false` in `pressDown`, so the queued synthetic tap replays as a plain tap and removes the stop the player just added or turned. Also, `leave()` does not call `this.pressEnd()`, so exiting Edit stops mid-hold still vibrates after 500 ms.
   *Player sees:* on touch, tapping soon after a held press can delete the stop just set one-way; leaving stop editing mid-hold still buzzes. Using `suppressTap()` and calling `this.pressEnd()` in `leave()` fixes both and removes `this.swallow`.

2. **Hover tag not refreshed after Shift+click turn or Undo** — [busStops.ts:152-252], [busStops.ts:404]
   `click()` hides the tag on a stop, and `load()` updates `this.items` without re-hovering `this.at` (when `!touchInput.peek()`).
   *Player sees:* Shift+clicking a stop to cycle directions hides the tag until the mouse moves, instead of showing the next step (`"Shift click to stop the other way"` / `"Shift click to stop both ways"`); pressing Ctrl+Z while hovering leaves the pre-undo tag text on screen until the pointer moves.

3. **Blocked stop cursor and dropped station name** — [busStops.ts:322], [busStops.ts:412-413]
   When hovering a `StopTurn.Blocked` stop with Shift held, `rows` is `["Too close to another stop"]` (`rows.length === 1`), so line 322 keeps `cursor = "pointer"` even though Shift+click is refused. And on Shift+click / touch long-press at line 413, `showHit({ kind: "blocked", why: "close" }, px, py)` omits `hit.name`.
   *Player sees:* a pointer cursor over a stop that refuses Shift+click, and a station's name disappears from the `"Too close to another stop"` tag when clicked or long-pressed.

4. **Stale hover coordinates when toggling Shift right after a map drag** — [busStops.ts:359-363], [tools.ts:407-416]
   Dragging skips `map.on("mousemove")` ([main.ts:809]), so `busStops.at` holds the pre-drag screen point while `tools.pointer` is updated during drags.
   *Player sees:* pressing Shift right after panning without moving the mouse can flash the ghost/tag at the pre-drag screen position.

5. **Open-route hover fast path vs. sharp >150° hairpin** — [busStops.ts:347]
   Away from stops on a non-closed route, hover skips `stopTry` and assumes `shift: true`, whereas `bus::heading_at` returns `None` at a >150° turnback.
   *Player sees:* hovering a sharp U-turn on an open route shows `"Shift click to add a one way stop"`, while Shift+click places a both-ways stop.

6. **Tag wording when Shift is held on a spot blocked for plain click** — [busStopPick.ts:82]
   When `res.click` is blocked (`close`) but `res.shift` goes, holding Shift turns the hit into a `RouteHit` and `tagRows` still prints `"Click to add a stop"` above `"Shift click to add a one way stop"`.
   *Player sees:* holding Shift beside an existing one-way stop shows `"Click to add a stop"` even though a plain click there is refused.

VERDICT: FIX 1, 2
