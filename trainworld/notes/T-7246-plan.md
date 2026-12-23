# T-7246 and T-6907: markers only where a line can stop, and refusal tags fixed to the map

This comes from reading the code; nothing was run. The two changes share a file but no code, so they are two landings for one builder, in one tree.

**Settled by the orchestrator (12-23):** both changes land together, as one landing. In step 3 of the first, `tk.stops` is optional outside the first guard: use `tk.stops?.isRefused(id)`. T-7517 holds `context.json`: leave step 4 (two translator notes) for last, after rebasing onto T-7517, and report before it if T-7517 is still out.

## Context

- **T-7246:** a train or tram line being edited shows grey markers on ferry ports and bus (BRT) stations, which it can never stop at. Anita wants none there.
- **T-6907:** a refusal tag stays at one screen spot for 4 seconds while the map moves under it. Following the map is easy, so it keeps its 4 seconds.

## Landing 1: T-7246

**The rule already exists, once.** `no_track_stop` in `sim/src/track/wasm/lines.rs:1515` says a train or tram line can't stop at a station with no track.
- The worker's edits refuse by it.
- `marker_tiers` sends it to the app as tier 10 (`noTrack`).
- The marker and its click both read that tier. No sim change is needed.

**Which markers show**

| Line being edited | Rail station | Tram stop | Rail and tram tracks together | BRT station | Ferry port |
|---|---|---|---|---|---|
| Train | yes | yes, see below | yes | **none** (was grey) | **none** (was grey) |
| Tram | yes | yes | yes | **none** (was grey) | **none** (was grey) |
| Bus, manual stops | no station markers, only its route's stops: unchanged | | | | |
| Ferry | its own tool, ports only: unchanged | | | | |

- **A tram stop keeps its marker on a train line**, because the click works: the line becomes a tram line (`net/edit.rs:125`).
- **Stations refused for their route keep their markers.** One-way track, or a rail station reached only over tram track, is a route problem the player can fix.
- **A port or BRT station beside a rail station** is its own station. It loses its marker and the rail station keeps its own.

**What a click there does**

- **Now:** a red tag and the notice say "Ferry ports are for ferry lines." or "Trains and trams can't stop at bus stations."
- **If only the marker were hidden:** the click would fall through to the drawn station under it (`lineTool.ts:96`) and be sent as a real stop edit. The stop list would briefly show the stop, then the worker would refuse it. With "Add a stop after" on, that button would also switch off.
- **Keep:** clicking the drawn port or BRT station gives the same tag and notice, and sends no edit.

**Small differences that follow from having no marker**

- Hovering shows no tag and the plain crosshair.
- A right click there does nothing, as on empty map. Today it says why no loop can be made.
- Where the station itself isn't drawn (below zoom 9, or with stations hidden), a click gives the usual line hint, as on empty map.
- A waypoint or proposed crossover under the old marker can now be clicked.

**Steps**

1. `stopMarkers.ts#place`: treat a `noTrack` station as not on screen, so the existing hide path runs and `hit` skips it. Keep its tier in `tiers`, because the click still needs it.
2. `stopMarkers.ts#words`: remove the `noTrack` case, which can no longer be reached. `noTrackText` stays for the click.
3. `lineTool.ts#lineClick`: after each of the two `stationAt` lookups (lines 62 and 96), if `tk.stops.isRefused(id)`, call `tk.stops.activate(...)` and return. In the first, do this before `stopRowAdd` is cleared, so the button stays on as it does today.
4. `context.json`: remove "and the hover on a ... marker" from the notes on `issues.portStop` and `issues.brtStop`.
5. `docs/ui-building.md`: update "A round toggle marker on every station", the "or ferry ports" grey marker, and "such as a ferry port" under Pick platforms.

**Screenshot:** a train line being edited with a rail station, a tram stop, a BRT station and a port in view. The first two have markers and the last two have none. Take it just after clicking the port, so the red tag shows too.

## Landing 2: T-6907

**Which tags are about a place**

| Tag | Now | Change |
|---|---|---|
| Refused stop, platform, loop or waypoint while editing a line | 4 s at a screen spot | **fixed to the map** |
| "Trains reverse at ..." after a click (same code, not red) | 4 s at a screen spot | **fixed to the map** |
| Track and station tools' refusals | mostly drawn at the snapped map point each frame; a few at the pointer | none |
| Hover tags, and the bus, ferry and delete tools' tags | belong to the pointer, no timer | none |
| Money and every other refusal in the bottom notice | not about a place | none |

`stopMarkers.ts` has the only timed tags on the map (`REASON_MS`).

**What to reuse:** the manual bus stop marker in `busStops.ts` already follows the map. It stores a map point with `toMerc01` and places it with `overlay.mercToScreen` after each map frame. Use the same two calls.

**Steps, all in `stopMarkers.ts`**

1. `flashTag` and `refuseMark` repeat the same hide, show and timer lines. Fold them into one private `holdTag(id, lines, px, py, bad)`, which also stores the map point under (px, py) from `map.unproject`.
2. Move the tag's transform into one small helper used by `showTag` and the new step.
3. In the existing `afterMapFrame` hook, after `place()`, move a held tag to its stored point.
4. `hideTag` clears the stored point, so ordinary hover tags are never moved.
5. `docs/ui-building.md`: one sentence saying these tags stay on their map spot for four seconds.

**When the place leaves the screen:** the tag hides, including behind the globe. It returns if the place comes back within the 4 seconds. The timer never restarts and the tag never sticks to the screen's edge.

**It also helps when the game moves the view itself.** A refused stop can move the map to show an offscreen gap, and the tag now stays with the clicked station.

**Left alone:** a refusal that waits for the worker (a waypoint) appears where the pointer is when the answer comes, as today, and is fixed to the map from there.

**Game run:** click a platform whose one-way track runs against the line, then drag the map about 200 px within 4 seconds.
- The tag moves the same distance as the station.
- Dragging the station off screen hides the tag, and dragging back shows it.
- It is gone 4 seconds after the click.

## Checks, strings and time

- **Checks:** typecheck, one screenshot for landing 1 and one game run for landing 2. No benchmarks and no new standing check.
- **Strings:** none added or changed.
- **Changelog:** one item each.
- **Minutes:** about 10 per landing, 20 in all, mostly the typecheck and game runs. Waiting to land is extra.

## Overlaps

- **T-7399 and T-7529:** no shared code file. T-7529 edits `docs/ui-map.md`, which this plan leaves alone.
- **T-7517:** this plan leaves `world.ts` and `en.json` alone. If T-7517 also edits `context.json`, the only overlap is the two lines in landing 1.

## Production files

- `trainworld/app/src/map/stopMarkers.ts`
- `trainworld/app/src/map/lineTool.ts#lineClick`
- `trainworld/docs/ui-building.md`

VERDICT: PASS - simplest: hide the marker by the tier the click already refuses on, and store a refusal tag's map point once
