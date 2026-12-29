# T-8163: a waypoint clicked on a one-way loop's other rail

**Closed, 12-28. Anita, on R53's new wording, 19:31 (to the orchestrator): "waypoint: no.... it goes where you click..."** This counts over everything below.
A waypoint stays on the track that was clicked and never moves to the one beside it. R53 stays as it is, and the build (`claude/t-8163-waypoint`) doesn't land.
Only the guard against the panic lands. On a loop set to One way, a click on the rail its trains don't use keeps the waypoint there, and the trains reach it by a long lap. That stays:
no player has reported it, the hover shows the lap before the click, and undo takes it back. Refusing the click isn't it either: trains can get there, and she wants the click obeyed.

**Verdict, 12-28 (track lead). This counts over everything below.** From reading; nothing run.
1. **Move the click**, as recommended. The rail beside is a miss of about 4 m, and on this loop no train can take it, so nothing the player could have
   meant is lost. The rest as planned: only where `line_runs_once(d)`, only within the clicked piece, and a rail trains can take stays as clicked.
2. **R53, whole new row** (passes the row checks; the plan's added words would go over 30): "A waypoint goes where the round trip is quickest (on a One way
   loop, on the trains' own track beside); from a waypoint row, right after it in that hop." "Run 0 wins ties" leaves the row; `track-and-service.md`
   "Waypoints" has it already. Every changed row needs Anita's yes: asked 12-28. Build, but land only after it.
3. **Track drawn apart: no rule and no task.** No player has reported it, the hover shows the long lap before the click, and undo takes it back.
   A line in the note is enough. If a player reports it, start from "Open questions" below.

**Two fixes to the text below.** Dragging: a waypoint that sits on the other rail today makes trains use that rail, so `on_own_rail` finds it in the path and keeps it
there. Fine; don't build around it, and drop "Dragging it follows the new rule". Step 1 is in t8125: take it from master, land after it.
**Stops and waypoints differ here** because a platform is picked by its own circle, and a waypoint only by the nearest rail.

Plan only, 2026-12-28, on master c6bdc061b. Marked [run] where a scratch test showed it (section "Scratch tests", not committed), else by
reading. Nobody has looked at it in the game.

**The rule.** On a loop that goes round once, a waypoint clicked on a rail its trains can't take the way they pass there goes on the rail
they do use beside it, so between the stops where the player clicked.

## A crash next door, worth landing first

The same click made from the stop list ("Add waypoint" on row B, then the rail trains don't use between B and C) panics on master [run]:
`wasm/vias.rs:414`, `floors[order[0]]`, "the len is 0". The clicked row has no trip, so `via_slot` prices the other run's places to choose
the reason. A one-way loop has no other run, so `price_vias` gets an empty list. The line isn't test-only, so I expect it in the game too (not
run there). Any one-way track with no trip from that row can do it. Step 1 is one line and could land alone.

## The cause
1. The app sends the rail under the pointer (`lineTool.ts` `viaTrack`). `put_line_via_in` takes it as the waypoint's own rail (R25).
2. `via_slot` lists every gap of both runs, and `price_vias` keeps the quickest round trip (R53). Nothing asks where the click was. On a two-way
   line the answer comes out right by itself, since the other rail is the other run's.
3. A one-way loop has no other run. Between B and C a train would have to turn back twice and cover track again, and the search
   forbids that inside one gap once a waypoint is passed (`net/cycle.rs` `Pass::search`, "cannot be reached by a giant loop", T-6040).
4. From another gap the train can go round the loop backwards to that rail without covering any track twice inside the gap, so that check lets it
   through. The only places with a trip are the wrong ones.

**The rule that is broken** is T-6040's: a wrong-way waypoint is not reached by a giant loop. R53 is followed to the letter; it has no words for this case.
T-8148 got A to B. On the oval of `double_ring` it is C to D (lap 13.3 -> 23.4 km), or A to B with Auto-build crossovers off (26.6 km) [run].
It is never B to C.

## What the same click does elsewhere [run]

| Click between B and C | One-way loop | Two-way loop |
|---|---|---|
| Waypoint, rail trains use | B to C | B to C, way out |
| Waypoint, other rail | wrong gap, long lap | C to B, way back |
| Waypoint, other rail, from row B | **panic** | refused, `OneWayReach` |
| Stop, the station's marker | B to C, on the rail trains use | not tried |
| Stop, a platform on the other rail | B to C on that platform, turning back twice (13.3 -> 16.0 km) | C to B, way back |

## The two ends
- **Move it to the rail trains use (recommended).** The rails are about 4 m apart, so at most zooms a player can't tell which one is under the
  pointer, and about half the clicks on the loop's own track hit the wrong one. The game already does this when it loads an old save
  (`vias_to_passing_run`). The hover shows the result, since it runs the same code.
- **Refuse it** with `OneWayReach` ("One-way track runs the wrong way between these stations."). Same check, one line different. It keeps "you get
  the rail you clicked", but half the clicks fail for a reason the player can't see at that zoom.

**Line shapes.** Two-way lines, open lines and end loops: not touched, because there a run can go the other way and moving the way back onto a rail is
a real use. A one-way loop that covers a stretch both ways: untouched there, since trains do take the clicked rail. Four tracks: a
rail the same way as the trains stays as clicked, a rail against them moves. A rail set both ways stays as clicked.
**Stops stay as they are.** A marker click means any rail and already lands on the trains' own. A platform click names a platform, drawn as its
own circle, and trains obey it in the right gap. A waypoint has only the one kind of click.
**Old saves.** Nothing is converted. A waypoint already on the other rail keeps its rail, gap and trip, and the line keeps running. Dragging it
follows the new rule. The save format doesn't change.

## Steps (about 15 lines)
1. `via_slot`: its `price` closure answers None for an empty list. The row click then does what an unreachable waypoint does today: it stays in
   that row and the line shows as broken.
2. New `Network::on_own_rail(d, spot)` in `track/vias.rs`. If `line_runs_once(d)`, take the path entries on the clicked piece whose
   `path_window` holds the spot. If the clicked track may run the way of any of them, or there are none, return the spot as it is. Else
   return it with the key of the first.
3. `put_line_via_in`: wrap the `spot` given to `ViaAsk` in it. That covers the click, the row, the drag and the hover, and both rails share one
   remembered answer. No change to `price_vias`, `net/aims.rs`, `net/cycle.rs` or the app.
4. Docs: a sentence in `track-and-service.md` "Waypoints" and in `ui-building.md` "Waypoints" (now "on the one track under the pointer"), and R53 gets
   "; on a loop set One way, a click on the rail its trains don't use goes on the one beside it". One changelog item. No new game text.

## Production files
- `trainworld/sim/src/track/vias.rs#on_own_rail`
- `trainworld/sim/src/track/wasm/vias.rs#put_line_via_in`
- `trainworld/sim/src/track/wasm/vias.rs#via_slot`

## Tests
One new test in `wasm/vias_tests.rs` on `double_ring`, one way, with Auto-build crossovers on and off: free click, row click and drag onto the
other rail each give run 0, gap B to C, the trains' rail and an unchanged lap. The two-way loop keeps the table above. A row click on a
one-way single track against the loop doesn't panic. It fails today on the gap and on the panic.

**Scratch tests.** Steps 2 and 3, with step 1's guard put in `price_vias`, gave that result everywhere. The default suite then passed with no
expected result changed: 1433 = master's 1431 and two probes, 41 ignored. The demand suite wasn't run with it.

## What could go wrong
- **Track drawn apart is not covered.** Where the way back is a single track of its own, one way against the loop, a free click still lands in a wrong gap
  (24 to 27 km laps) [run]. It isn't a rail beside the trains', so moving the click would be wrong; it should be refused.
- A one-way loop with no route has no path to read, so the clicked rail is kept, and it stays wrong once the line has a route again.
- A player can't make the loop double back with a waypoint any more, only with a platform.
- `wasm/vias.rs` is being changed by another builder: steps 1 and 3 are one line each there, so land after it.

## Open questions
- Should track drawn apart be refused in the same task? It needs a rule of its own ("a waypoint may not take a gap's trains past another of the
  line's stops") in `price_vias`, the other builder's file. I left it out and would file it as its own task.
- Do R53's added words need Anita's yes, as other rule texts do?
