# T-8211 plan: waypoints on one piece of track are kept in the order trains pass them

Builds on `claude/t-8129`; the two land as one. I tried steps 1-5 as a throwaway prototype, and "tried" below means there. Line numbers are that branch's, under `sim/src/track/`.

## Cause (the reviewer's lead, confirmed)
Where a train runs along one stretch of track, the search (`past_vias`, `net/cycle.rs:894`) and the check of a route (`serve_walk`, `runs.rs:291`) tick off every
waypoint next in the list that lies on it, without looking at which comes first. So every place in the list costs the same, and `price_vias` takes the
first (`wasm/vias.rs:447`): a new waypoint goes in front. Harmless until the piece is cut (or a station goes on it). Then the order counts, and the next edit finds no route.

## Rule
**Waypoints between two stops are listed in the order trains pass them, however they were put in.** The route decides. A line without a route uses the order that adds
least straight-line distance. A waypoint's spot on the track never changes.

## Steps
1. `vias.rs`: `passing_order(line)`. Per gap it finds the route entry each waypoint is passed on, following the list, and sorts those on one entry by distance
   in the running direction. Where the list can't be followed at all (a save cut while in the wrong order), it sorts by first pass.
2. `net/edit.rs:552` `set_line_with_service` calls it: the one door every new route is written through. Undo writes lines back as they were (`put_line_with_service`) and stays so.
3. `save/migrate_runs.rs:129` `vias_to_passing_run`, on load only: also rewrites a line whose list isn't in passing order.
4. `wasm/vias.rs:315`, a click that finds no route: measure what a waypoint adds between its neighbours in the list, not between the two stops, which ties every place.
5. `circuit.rs:459` `place`: where both runs' waypoints end up in one gap, the other run's go in where they add least, not all behind.

The search stays as it is. Making it strict instead would break saved lines at their next edit, and still leave the order wrong when a route turns round on two-way track.

## Every place that stores or orders waypoints
| Place | Today | After |
|---|---|---|
| Click, drag, either run | wrong (tried) | 1-2 |
| A row's + | keeps the place asked for, even where trains pass it otherwise (tried) | On one stretch the passing order wins; on other track the row's place holds, as now |
| Click on a line with no route | **wrong across pieces too: two waypoints clicked in order keep the line broken after the track is opened (tried)** | 4 |
| Cut, station on the piece | keeps the list, so a wrong one breaks the line at its next edit (tried) | the list is right already |
| Track joined again, copied line, side switch | keep the list; only piece, track or distance changes (read; undoing a cut tried) | no change |
| Stops turned round | keeps or reverses the list with its stops (tried) | 2 checks it |
| Both-ways loop made one-way, stops reordered across runs | the other run's go behind: A c b D, not A b c D (tried on lists only, not on a network) | 5 |
| Readers: `line_vias`, `slot_of_shown`, `place_shown`, `via_row`, `put_back.rs:34`, `write_lrw` | trust the list | no change, no sort |

## Saves
A running line in the wrong order is put right on load, also where the track was cut since, and its route doesn't change (tried). A line this already broke has no route
to read the order from: it loads broken, as today. Taking the misplaced waypoint out and clicking it again mends it (tried).

## Tests (no new `#[test]`)
- `t6910_via_path_is_the_click`: the `.rev()` goes, so it clicks in passing order. Tried: fails without the fix. Added: two on one piece, cut between, a third added, the line runs; the same from a save holding the wrong order.
- `t7785_broken_line_waypoint_survives_stop_edit_and_save`: two waypoints on two pieces, clicked in order with no route; the line runs once the track opens.
- `waypoints_keep_their_place`: one more row for step 5.
- A new row in `docs/track-rules.md` with the rule above names these three (R25 is full). R53 and `ui-building.md:1397` say a + goes right after its row: both get "except on one stretch of track".
- No other expected result changes: both full Rust suites passed on the prototype.

## Edit time
No more searching: a click settles as many states with it as without (320 at 4 waypoints, 448 at 8; onto the other rail 757 and 1201). Writing a line adds one walk along its route,
only where a gap holds two or more waypoints. Changelog, a fix, area `track`: "a line no longer breaks when you add a waypoint after cutting track between two others".
