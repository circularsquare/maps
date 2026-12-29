# T-8198: what was built (cloud builder, 12-29)

Anita's case: a line whose two ways run about 20 m apart. Before, a placed stop was one thing with every pass of the bus over
its point, so a stop for one way could not exist, and the 50 m between stops counted against stops the same bus never makes in
that direction. The rule is now the plan's: a placed stop serves both ways, or the one direction on the road the player chose,
wherever a bus comes by in that direction; the 50 m count only between stops that serve the same direction.

## How it works
- `HandStop::way` is the only thing stored (block `LBW1`, read right after `LBY1`). `HandRoute::places` turns it into the
  passes and runs that stop, `BusStop::serves` carries them, `build_bus` sets `Run.pass`.
- `bus::heading_at` is the one helper for the direction of the road: half a metre before the point and half a metre after,
  as unit vectors. None where the route turns sharper than 150 degrees.
- The app asks the sim what a shift click does (`bus_stop_turn`, `bus_stop_shift_try`), so the tag and the click can't differ.

## Where it differs from the plan, and why
- **Which direction comes first** when a stop is added: the one driven on the road that was clicked. The way out comes first
  only where both ways share the very road (within 1 m). With roads 20 m apart "the way out first" would put the stop on the
  road she did not click. If that direction is too close to a stop, the other is tried, so the stop for the way back can
  stand anywhere beside the one for the way out on a shared road as well.
- **What the app is told**: not a stored direction and a yes or no per stop in every bus row, but the answer itself, asked when the
  pointer is on a stop. It adds nothing to the rows. The question is a dry run like the one that already runs for a point near a stop.
- A turn whose place is taken by another stop is passed over; with no choice left the stop offers no Shift row, and Shift click does what a click does.
- **`cover`** (the stretch whose homes walk to a stop) reached halfway to the next stop in the list. It now goes, for each run the stop
  serves, halfway to the next stop that run makes, and takes the farther. Lines without a one way stop come out the same.

## After the reviews (12-29)
One rule: a stop with a direction is looked up along the road driven that way (`Poly::project_driven`), never at the nearest point.
- Redraw: stops, those kept from an earlier Manual, and marks go onto the road driven their way within 200 m, else the nearest.
- Shift click: the app sends the heading of the route under the pointer (`toward`), and the pointer snaps to another line's stop
  along its own road only: that stop's nearest point there, also where the road driven the other way is nearer. A heading, not a point, so the question stays the same along a snap and its answer is reused.
- A stop at a station whose route moved goes to the station's nearest pass driven its way.
- Opposite directions at one point (within 1 m) are one stop for both ways, by one rule where placed stops become the line's
  (`HandRoute::joined`): a shift click there (the tag says "Shift click to stop both ways"), a redraw onto one street, a station
  built beside two. Both placed stops stay stored, so a later redraw onto two roads gives each its own again.
- Which runs drive a direction is one helper, `Poly::runs_driving`.
- Left: hovering a loop asks the sim at each new point (Opus 6). Away from stops the answer is needed for the tag, as only the sim
  knows where a loop is driven both ways. The tag at a turn sharper than 150 degrees on an open route (Neon 5) stays too.

## Every reader of a bus line's stops
| Reader | Needed |
|---|---|
| `station_departures`, `for_station_departures` | a check of `pass` |
| `service_stop_ways` | two-way lines now answer (`two_way_bus_stop_ways`), a station's weighed over every stop there |
| `route_stop_ways` | the shared direction helper; a one way stop is never joined with the one beside it |
| `placed_as`, the "nothing changed" check of `bus_stop_edit` | compare the direction too |
| `BusInspector.tsx` | half dot and its hover; the standing time counts the runs that stop |
| `line_stop_runs`, `runs_at`, `line_span`, `gap_pass`, `span/gaps`, `busmerge`, `overtake` | nothing, they read `pass` |
| `waiting_cap`, `stop_node`, crowding, `inactive`, `links`, `saves`, `keeps`, `bus_catches`, `LBO2` | nothing |
| `resolve_only`, `edit_stop_only`, removing and turning a stop (boarding-only and disembarking-only marks) | more than `pass`: see below |

## Boarding-only and disembarking-only marks (decided 12-29)
A street stop's mark was matched to every stop within 25 m of its point, which was safe while no two stops stood closer than
50 m. Now a mark is one stop's: the nearest within 25 m that serves the direction the mark was set on, at each of that stop's passes
(`bus::marked`). The mark keeps that direction in memory (`StreetMark`). The save needs nothing new, as `LBO2` has always stored
a mark by its stop's number, so the direction is read from the stop. With two one way stops at the very same point, "the nearest"
alone would have put a mark set on the way back on the way out. A stop that is turned takes its mark along, and as a mark is kept per run,
its kind goes to the run that now stops there (`bus::moved_only`); the same for a station's mark, and for every mark when the route is
drawn again from its other end. A one way stop made to serve both ways has its kind both ways, so turning it all the way round
gives it back. A line with no one way
stop comes out as before: there every stop within 25 m is a pass of the same one.

## Stops and waypoints
A bus route has no waypoints; the road is the drawing itself. Train waypoints already belong to one direction. Nothing to match.
