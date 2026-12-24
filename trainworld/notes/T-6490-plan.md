# T-6490 plan: a bus stop stays at the station clicked

I read the code only. Nothing was run, so the scene's "before" result still needs confirming.

**Settled by the orchestrator (12-23), these win over the steps below:**
- Two landings, landing 1 first. Landing 2 waits until T-7517 is on master (net.rs, saves), and comes after the tasks for old 0.4 saves.
- `plan.reach` uses every pass that can be served (not the list merged at 100 m) on a Manual line, so the farther of two close stations can be clicked.
- `same_service` ignores `Station` against `Near` in both `hand` and `hand_kept`.
- `util.rs` also shifts the node in `HandAt::Station(n)` when it renumbers nodes.
- Run `held-saves.mjs` on master once first, to compare with. If the scene doesn't show the fault in 2 runs, stop and report the shape you need.
- The two end stops of a route are T-7544.

## What happens today

**Stored:** `BusRoute::hand` holds bare route points, and `BusRoute::exact` holds copies of the Ctrl-placed ones, matched by equal coordinates (`sim/src/track/bus.rs:204,210`). No station is stored. `hand_stops` (`bus.rs:771`) works it out on every plan, as the nearest station within 120 m along the road.

**The survey's cause is only partly right.** The marker snaps, so a click already stores the station's own route point (`busStopPick.ts:74`, `wasm/bus.rs:262`). A bus station built nearby can tie with that point but not beat it. The pick is lost in these cases:

1. **Two train or tram stations within 100 m along the road.** `reach` (`bus.rs:596-606`) keeps only the one nearer the route. If you click a subway station and then build a tram stop on the street, the stop moves to the tram stop. This is the reported bug.
2. **The station is moved.** Past 120 m the stop becomes a plain stop or joins another station.
3. **The route is redrawn.** The point is projected again and can land nearer another station.
4. **Two stations share a route point**, one on each side of the street. The game and the hover tag break the tie differently.

**Silent clicks:** `pickOnRoute` returns null within 50 m of a stop, and up to 120 m from a station that already has this line's stop (`busStopPick.ts:76`). There is no marker, tag or message in either case.

## The model

Store the station once, when it is clicked. One list replaces `hand` plus `exact`:

```rust
pub struct HandStop { pub p: [f64; 2], pub at: HandAt }
pub enum HandAt { Near, Exact, Station(u32) }   // u32: the stop node
```

**The rule:** a `Station` stop is at its station whenever the route can serve it. Otherwise it acts as `Near`, which is today's rule. `Near` is a street click and still joins a station built later, as Anita wants. `Exact` never joins one.

Fixing only the 100 m merge would leave cases 2 to 4. Dropping the merge would change every Auto line.

| Event | Result |
|---|---|
| Another station built closer | Stays |
| Station moved, still within 200 m of the route | Follows it |
| Station moved or route redrawn out of reach | Acts as a street stop, and returns if the station is in reach again |
| Station deleted | Becomes `Near` in the same edit; undo restores it |
| Stations joined or separated | No change, since both keep their stop nodes (`wasm/joins.rs`) |
| Unbuilt bus station clicked | Stored, so the tag "Buses stop here once the station is built" holds even if another station opens first |
| Line copied | Copied with it |

**Deletion must clear the stored node**, because node ids are reused and a later station could inherit the stop.

**Existing saves:** on the first load, each non-exact stop now at a station is stored as that station's. No stop moves on load. A street stop that had already joined a station is fixed there too, because the save can't tell the two apart.

## The 50 m rule

Keep it, and keep refusing:

- Boarding-only and disembarking-only marks find their stop within 25 m, which is half this gap (`ONLY_MATCH_M`).
- Named stops cover 50 m.
- Each stop costs the bus 28 s.

Two different stations stay exempt, as now. The game still returns 0 for a repeated click, because a fast double click shouldn't raise an error. The map's tag gives the reason.

## Landing 1: say why (app only, about 10 minutes)

A similar app change, T-6446, took 6.

1. `pickOnRoute` returns `{ kind: "blocked", why: "close" | "station", name? }` where it now returns null for a stop in the way. Off the ends of the route stays null.
2. `BusStopMarkers.hover` shows the reason, with the station's name above it for `station`. There is no marker, and the cursor stays a crosshair.
3. `click` on a blocked spot sends no edit and shows the same tag, so a tap on a touch screen gets it too.
4. In `busStops.test.ts`, two expected results change:
   - line 42: null -> blocked, `station`
   - line 54: null -> blocked, `close`

**Strings.** No existing one fits: `issues.platformTwice` is about platforms, and `issues.stopTwice` is about stopping twice in a row.

| Key | Old -> new | Where |
|---|---|---|
| `stopMarkers.tooClose` | new: "Too close to another stop" | Hover tag |
| `stopMarkers.alreadyStop` | new: "Already a stop" | Hover tag, under the station's name |

Each needs a `context.json` note.

## Landing 2: store the station (about 35 to 60 minutes)

T-6487, a sim change of this kind, took 33. This one adds a save block.

1. **Types.** Add `HandStop` and `HandAt`, and delete `exact`. `StopRule::Hand` takes the one list. `hand_kept` uses the same type, so Auto and back keeps the station.
2. **One resolver**, used by `hand_stops` and by stop removal:
   - Split `reach` into all passes and the merged list. `Station(n)` looks in all passes that can be served, including the one a loop's closing stop takes.
   - Each place of the point takes the station's pass within 120 m. If none has one, the point takes the station's nearest pass. This keeps routes drawn out and back as they are.
   - A pass outside the line's two end stops doesn't count.
   - Removal must compare resolved places. A stop that followed a moved station is no longer where its point is, so today's test could remove the wrong stop.
3. **The click.** `busHandStop` gains `station?: number`, sent from the pass the tag names, unbuilt ones included. New export `set_bus_stop_at(id, x, y, station)` refuses a node that is no station. Putting a removed first stop back compares this station. `set_bus_stop` keeps meaning a street click, so existing tests stand.
4. **Redraw.** Project the point as now. If it falls off the new route, try the station's own place before dropping the stop.
5. **Deletion.** In `apply_raw`'s `Op::Station` branch, beside the kept-stop clean-up (`world/ops.rs:735-758`), turn matching `Station(n)` in `hand` and `hand_kept` into `Near`, with the old line in the undo. `LineData::same_service` ignores this difference, so a deletion doesn't reset train rates.
6. **Save.**
   - New block `LBA1`: per line, each station stop's place in `LBH1`'s list and its node. `LBH1` and `LBE1` keep their bytes.
   - **It must come right after `LBE1`, not at the end.** `LAF1` and `LBO2` plan the stops while loading, and `LBO2` stores marks by stop position. Read later, a mark could land on the wrong stop.
   - Skip a node that is no station. Add `save-levels/T-6490.level` with `blocks: LBA1`.
7. **Old saves.** Fold `keep_hand_stops` into one function that runs once below the new level. It keeps the older bus-station rule for saves below 109. A point whose places resolve to different stations stays `Near`.

**Tests**, one per claim:
- A tram stop built nearer leaves the stop at the clicked station, through save and load.
- A moved station keeps its stop, and removing that stop removes the right one.
- Delete, then undo. Then delete and build elsewhere on the reused node: the stop doesn't follow.
- A boarding mark survives a save with two stations 40 m apart.

No existing Rust expected result should change. `bus/tests.rs:34` changes form only. Run the full Rust suite and `node trainworld/checks/held-saves.mjs`, since the load path changes.

## One scene for both

On a new map, with a constructed bus line on Manual along a straight street:

1. Build a subway station about 80 m off the street. Click the route beside it. The stop takes its name.
2. Build a tram stop on the street 40 m further along. **Before:** the bus stop moves to the tram stop. **After:** it stays at the subway station.
3. Click the route 300 m away to add a plain stop, then point 30 m from it. **Before:** nothing. **After:** "Too close to another stop". A click shows the same and adds nothing.

Take one screenshot after step 2 and one at step 3.

## Left out

- **A route's two end stops** are still worked out each time, so a tram stop built near the end can take that stop. They come from drawing the route, not from placing stops. This keeps goal T6 partly untrue for bus lines, so I'd file it as its own task.
- **Clicking an end stop's own disc**, or the last stop of a loop, still does nothing and shows no reason.
- **`HAND_GAP_M`** already exists in both Rust and `busStopPick.ts`. This plan adds no third copy.

## Docs and changelog

- `docs/track-and-service.md` 6.7 "Stops by hand", and `docs/ui-building.md` "Manual".
- The block list comment in `save.rs`.
- Changelog, two fixes: "fixed bus stops moving to another station built nearby" and "placing a bus stop too close to another now says why".

## Production files

Landing 2:
- `trainworld/sim/src/track/bus.rs`
- `trainworld/sim/src/track/bus/tests.rs`
- `trainworld/sim/src/track/net.rs` (`same_service`)
- `trainworld/sim/src/track/world/ops.rs`
- `trainworld/sim/src/track/wasm/bus.rs`
- `trainworld/sim/src/track/wasm/saves.rs`
- `trainworld/sim/src/track/wasm/bus_tests.rs`
- `trainworld/sim/src/track/wasm/tests/util.rs`
- `trainworld/sim/src/track/save.rs`
- `trainworld/sim/src/track/save/frame.rs`
- `trainworld/sim/src/track/save/blocks/early.rs`
- `trainworld/sim/src/track/save/blocks/mid.rs`
- `trainworld/sim/save-levels/T-6490.level` (new)
- `trainworld/app/src/workers/protocolEdits.ts`
- `trainworld/app/src/workers/clockEdits.ts`
- `trainworld/app/src/map/busStopPick.ts`
- `trainworld/app/src/map/busStops.ts`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-building.md`

VERDICT: PASS - ready to build: store the clicked station once on the stop, and show the reason where a click is refused

## Files of landing 1 (landed)

Landing 1 (landing 2's are under their own heading):
- `trainworld/app/src/map/busStopPick.ts`
- `trainworld/app/src/map/busStops.ts`
- `trainworld/app/src/map/busStops.test.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-building.md`

