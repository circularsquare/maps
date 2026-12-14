# T-6446 plan: a bus line can end on another line's stop

Written against master 9cc2e911c. Paths are under `trainworld/app/src/` unless they start with `sim/` or `docs/`. Nothing here was run.

## What stops it today (no refusal, no rule)
- **Nothing refuses it.** No sim op (`sim/src/track/wasm/bus.rs` `set_bus_line`, `set_bus_route`) and no tool path (`map/busDraw.ts` `add`, `movePoint`, `closeLoop`, `loopBack`) checks other bus lines. No string in `busDraw.*` is about another line. Earlier work: none on this (ARCHIVE, notes/, notes/repeats.md grepped; T-2992, T-3890 and T-4080 built the pieces below).
- **A line's ends are its own route's first and last points** (`sim/src/track/bus.rs` `plan_by`: `fixed.push((0.0, KIND_END, None))` and `(len, KIND_END, None)`; ids `stop_id(l, k)`, per line). Plain stops of two lines are never one stop; only a train station's stop is shared (its node id).
- **The bus tool lands a click only on a road** (`map/busRoads.ts` `corner`, `leg`: nearest road point within `SNAP_M`). It never lands on another line's end or stop. So a player who clicks on line A's end square to end line B there gets B's end where the click met the road: anywhere inside A's square plus 3 px, so usually 5-30 m from A's end at street zooms.
- **Two plain stops of different lines 1-100 m apart get a dashed connector** (`game/busLinks.ts` `buildPlaces`, the `d >= 1` join inside a place; `routeMeets` the same while drawing). So the result is two end squares overlapping, a short dashed line between them, and two ends in the stop list. That is pugl's "annoying and ugly". Demand already counts them as one place (100 m merge), so riders are right; only the look is wrong, and the player has no way to make the two ends meet.
- The same happens for a line ending on another line's middle stop (a ring), and for dragging an end point onto one.

## Simplest model and invariant
- **Invariant: a point the player places on another bus line's drawn stop is placed at that stop's place.** One helper in the bus tool turns a screen point into the route point: the place of the other line's stop drawn under it (`BusLayer.stopAt`, the same hit test a click on a stop uses), else the map point. Every way a point enters the draft (click, pointer hover, drag, tap) goes through it, so the leg to the pointer shows where the click will land.
- The leg's road search then lands on that place (it is on a road already: the other line's end or stop was itself placed on one), so B's end is stored at A's stop's coordinates. The two ends are under 1 m apart, the connector's `d >= 1` test drops it, and the two squares are drawn on one spot.
- **Why nothing simpler:** the end is stored once already (the route's last point); the fault is only that the tool never puts it on the other line's spot. A sim-side merge of ends after the fact would repair derived state; snapping at placement stores the right point once.
- **Where it can still part:** if the roads cannot reach the stop from the active end (a one-way street), `leg` lands on another road as today, and the connector stays, which is honest. A middle stop of an Auto line moves when that line is edited (its 400 m grid shifts), so an end placed on one can drift off later; the same is true of Manual's snap today (T-2992). Fixing that is a sim change, under "Not asked for".

## Changes (app only; builder Astra)
- **map/busDraw.ts**
  - New private helper `pointAt(px, py)`: if `this.overlay.renderer.buses.stopAt(this.overlay, px, py)` names a line that is not `this.line` and not a ferry, look its stop up by id in `world.peek().lineStats[...].bus.stops` (the line found by `num` in `save.lines`, as `setQuote` does) and return its `{ lng, lat }`; else `this.map.unproject([px, py])`.
  - `move`: `this.at` from `pointAt(e.point.x, e.point.y)`.
  - `click`: `add(pointAt(...))` in place of `e.lngLat`. `handleAt` still goes first, so the draft's own handles win.
  - `onDrag`: `this.at` from `pointAt(px, py)` before `movePoint`.
  - `tap`: `p` from `pointAt(e.point.x, e.point.y)`, so `touchAt` and `confirm` carry the snapped point.
  - Update the file's header comment: one sentence that a click on another line's stop lands on it.
- **map/busLayer.ts**: read only. `stopAt` is unchanged (it already skips the muted line, the one being edited, whose stops are not drawn).
- **No sim change.** Demand, fares and the stop rules are untouched; the end moves a few metres onto a stop already in the same demand place.

## Readers, from a search
- `BusLayer.stopAt` (busLayer.ts:1263), owner busLayer.ts: pick.ts:583, toolDelete.ts:130, trackHover.ts:211; new caller busDraw.ts `pointAt`. Signature unchanged.
- The draft's pointer point `this.at` / `touchAt`, owner busDraw.ts: set at busDraw.ts:917 (`move`), :739 (`onDrag`), :1173 (`tap`); read by `hoverPt` :321-325, `build` :373, `add` :1069-1095, `touchPoint` :1200. All go through `pointAt` after the change.
- The connector tests that stop firing: busLinks.ts:299 (`if (d >= 1) out.links.push`) and :412 (`if (m >= 1) links.push`), owner busLinks.ts; unchanged.
- Stop places read by the helper: `ClockBus.stops` (`id`, `lng`, `lat`, `station`), owner workers/protocol.ts; read the same way at busDraw.ts:475 and busStops.ts:151.

## Deletes
None.

## What the player will see
In the bus tool, a click on another bus line's end square or stop ring puts the new point exactly there, and the leg to the pointer shows it before the click. Two lines ending at one spot then show one end square (the line drawn later on top), no dashed connector between them, and one bus stop place in the stop panel, as now. Dragging a route point onto another line's stop does the same. No new control, text or shortcut.

## Not asked for (questions for Anita)
- A shared end now shows only the top line's colour. Should a stop two lines share be drawn split in their two colours, or as a neutral square? (Today two lines' rings on one spot already hide each other the same way.)
- A line ending partway along another, on one of its Auto stops: that stop moves when the other line is edited, and the dashed line comes back. Should a bus line hold a stop where another line's end touches its route (like a named stop does today, within 50 m)? That is a sim change (`bus::plan_by`, Neon) and moves other lines' stops, so it is your call.
- Players also ask for "busses not sharing the same stop" along a street two lines both run on: each line places its own stop every 400 m, so the rings sit apart with dashed lines between. Lining one line's stops up with another's is a bigger demand and look change; worth a task of its own?
- Hold Ctrl to place a point without snapping onto another line's stop, as Ctrl already does for hand stops (T-4069)?

## Edit time
One `stopAt` per pointer move while the bus tool is on: a loop over the drawn stops, the same work hover already does in the Select tool (trackHover.ts:211). No whole-world scan in a loop, no cache skipped, no work per edit or preview.

## Derived state
None. The end is the route's stored last point; it is just stored at the other stop's place.

## Production files
- app/src/map/busDraw.ts#pointAt#move#click#onDrag#tap
- docs/ui-building.md ("Drawing a bus line": one sentence after "The point stays where it landed.": a click on another bus line's drawn stop lands on that stop when the roads reach it)
- docs/track-and-service.md (the T-2992 paragraph: "and Manual editing snaps to the other line's stop" becomes the bus tool and Manual editing both landing on it)
- Changelog item (`tools/changelog.py add`, area buses, `--fix`): a bus line drawn to end on another line's stop now ends on that stop, with no dashed line between them.

## Done command, check, fixture
- `npm run check --prefix trainworld/app`
- One game run (`node trainworld/checks/play.mjs`, new game in New York, `?new=1`): draw line A with the bus tool by mouse (two clicks, Enter), then line B from another street, its last click on A's end square. Must show: B's last stop is within 1 m of A's last stop (`lineStats[...].bus.stops`), and `tw.renderer.buses.links` has no connector between those two stop ids. Compare with master: the same clicks on master give a gap of 1 m or more and a connector (one run each, same coordinates). One screenshot of the shared end at zoom 16.
- Fixture: copy the setup of checks/t2992-bus-transfers.mjs (its crossing square in Brooklyn, `C = [-73.9535, 40.6505]`), drawing by mouse as checks/t3084-bus-edit.mjs does. No standing check (no bug that could come back quietly).
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "App logic" (typecheck + 1 game run); no benchmarks.

## Estimate and builder
- Similar: T-6445 (Astra, ferry stop editing, +153/-84 lines, UI) took 10.2 min; T-4069 (Ctrl click hand stop, Sonnet) 38.6 min with a save change this task has none of.
- This: about 30 lines in one file plus two doc sentences: **about 15-20 min**, Astra (app/ only; no sim/ part, so no Neon).
- Overlap: no open tree touches busDraw.ts (last change b529457d3, landed).

VERDICT: simplest
