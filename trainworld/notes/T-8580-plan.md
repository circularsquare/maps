# T-8580: a waypoint past a line's last stop takes the turn with it

**Approved while it was built (orchestrator, 2026-12-31 19:45):** with only the sign against arriving trains lit, the test's "no slower" becomes two exact comparisons: the distance driven equals that of the same line without a Terminal, and the round trip time equals that of the line without a Terminal and with that same platform picked. (Against the line that stops on the way out it came to 795.5 s and 794.3 s: same track, braking in other places.) Also changed, beyond the list below: `net/costs.rs` (the distance formula as its own function), `net/cycle.rs` and `net.rs` (re-exports), `docs/code-map.md`.

Checked twice: failed first (`T-8580-check.md`), then pass with fixes (`T-8580-check2.md`). All findings are worked in.

Plan, 2026-12-31, by the track lead. [R] = read in the code of tree `t8371b` (T-8371 landing 2, on 97e7de87b), [T] = tried on that tree's WASM, [I] = inferred, check it first. Rust paths are under `trainworld/sim/src/track/`.

**This is landing 2 of `T-8583-plan.md`**, which goes first and makes trains turn close behind the last thing they pass. After it the round trips below that turn at the end of the track (964 s) get shorter: about 860 to 895 s with the waypoint within 500 m. The tests here compare with the same line without a Terminal, so they hold either way; compare the pictures with a round trip taken after landing 1.
**Not built before 0.6 is cut.** T-8371 landing 2 is on master (4f559c7d7). Needs Anita's yes to a-2026-12-31-37 (asked, not answered); landing 1 doesn't.

**What her yes has to cover.** GOALS.md Track 6: "Anything you pick (a platform, a track, a station's size and side, a waypoint) stays as you picked it through later edits." The stop stays, on a platform she lit. What goes is its sign, and
where two signs were lit the stop keeps one of the two platforms: trains that go on past a station stop at one. The version that keeps the goal to the letter refuses the waypoint until the sign is off. It can't work: clicking the last lit sign takes the stop off the line (R93), so there is no way to turn it off by hand.

## 1. The rule

**Stops and waypoints stay where the player put them, and trains turn at a line's last stop only while nothing lies past it.** A stop or a waypoint past it makes it an ordinary stop: same station, one of its lit platforms, no sign.

- So nothing hangs on which click came later. Where the player put something always wins over where trains turn, and no click ever takes out another stop or waypoint. A sign can't be clicked back on while something lies past it, because there is none to click: an end trains go past shows no signs.
- It is the same for both. For a stop it is on master (T-8498, `turn_passed_ends`, `end_lists`). For a waypoint it is missing, and this plan adds it in the same step.
- Against `docs/track-rules.md`: R25 already says the run passes the waypoint "in order, like an exact stop", and the precedence list puts both clicks in class 1 without saying which wins. **No row added, removed or reworded.** The detail goes in `docs/track-and-service.md`, "Only a line's ends turn its trains".
- Differs from the orchestrator's proposal in one point: "the later act wins" would also mean that a sign clicked later removes the waypoint. Under this rule it can't come up.

**Do arrow, sign and waypoint share one path?** They share the state (a last stop with a list, or without one) and its one reader in the route search (`RunStop::turns_here`). What takes the list off is not shared: the arrow moves the stop (`TurnEnd::clicked`), a stop past the end
goes through `end_lists` and `turn_passed_ends`, and a waypoint has nothing. After this plan the last two are one step, `passed_end.rs`, called by `settle_edit`. The arrow stays apart: it is the player moving the stop, not a stop that something was put past.

## 2. What happens today [T]

West, Mid, East on double track, 2 km of track past East, Exact stops, automatic crossovers on (`artifacts/trainworld/scratch/track-lead/t8580/past.mjs`, `more.mjs`, `arrow.mjs`). Round trip in seconds with a waypoint past East:

| East | Shift+click on the track | "Add a waypoint after East" |
|---|---|---|
| no Terminal | 964, stops at East on the way out | the same |
| Terminal, both signs lit | 1,398: put between East's neighbours, trains run out past East and back | refused, "One-way track runs the wrong way between these stations." |
| Terminal, one sign lit | 1,398 | **the running line stops** |
| the waypoint first, the Terminal bought after | 964, still so after a stop is taken off | the same |

The last row is the state this plan makes: an end at a Terminal without a list already works.

Three more, found while trying it:
- **The same on a normal line** once a sign was clicked there (1,398 s, or refused). With the game's own signs the waypoint works, but both signs stay lit though trains now turn farther out.
- **East on the platform whose track runs against arriving trains.** With only that sign lit, taking it off isn't enough: without a Terminal the same stop gives 1,397 s or a stopped line too. Trains can only stop there on the way back. That state runs (964 s, `arrow.mjs`, with Exact stops on and off): the stop at the same platform, trains coming in by the other side, the waypoint before it. A stop put past such an end already does this (T-8498).
- **At a line's first station** it is the same fault mirrored: 1,346 s for 906.

A waypoint between Mid and East on the way back works with the signs lit (823 s) and must keep them. So "a waypoint in the hop after East" isn't the test; whether it lies past East is.

## 3. The build

1. **Past or not**, `waypoint_past(net, d, (r, i), line_side)`, new, in `wasm/passed_end.rs`: some waypoint in the hop before or after end `(r, i)` lies on shortest track that leaves the station (`s.node`, never `serves`) by the other side than `line_side`, the side the rest of the line comes in by.
   - `line_side` is the stop's own `side`: trains turn there, so they come in and leave by it. No walk to a neighbour, so a line on a ring whose other arc is shorter is judged right.
     That holds only where the line has a way that ends there, `d.path` or the way back. Without one the stored side can be old (its last neighbour taken off and one put on the other side of it) or open (`EXACT_ONLY`), and then it is the side towards the stop next to it in that hop, by `HopWalks::leaves_by`. `HopWalks` gets a second way to be made, from `d` alone (`for_line`), so `TurnEnd::at` and its callers need no line id.
   - The walk to the waypoint is `least_hop_m` with its goal as a parameter: a node, or the step that covers the spot. A step is looked at when it is made, not when its far node is taken, and `from == to` ends only a walk to a node: with track drawn in one stroke the spot is on the first step from the station. That is the common case, test it first.
     Same limit as `HopWalks::walk`. No track found under it: not past, as today (see 6).
   - A spot on the station's own platform beyond its middle counts as past. It is: a train that turns there never reaches it (`travelled`), and today it is refused.
2. **The step** `turn_at_waypoints(net, d)`, new, same file, of a line with a way back, for each last stop trains turn at only because it is the last: one with a list, the player's or the game's, or one picked on a platform whose track runs against arriving trains (`faced_on`), which with Exact stops needs no Terminal. Asked first: does either hop beside it have waypoints at all. If one lies past it:
   - The list goes. An automatic stop needs nothing more.
   - A picked one keeps a platform from its list (its own where it had none), and **that platform's track decides which way trains stop there**. If one of the list lets trains stop on the way out (its track doesn't run against the side they come in by, `against_places`), it is that one, its own first: the waypoints past it stand first in the hop after it.
     If none does, the stop keeps its own platform and goes over to the other side (`turned_round`), trains stop on the way back, and those waypoints stand last in the hop before it. `remove_via` and `insert_via` move them where they stand in the wrong hop.
   - So both hops beside the end give the same line, whichever the click asked for, and there is no tie between them. The same on an end loop, where both hops are in one lap (`Circuit::arrival`).
   - **My call:** "Add a waypoint after Mid" with a spot past East can so end up after East in the list. The lit platform wins over the row's place. In its own hop the only trips were 1,293 s and more, for 964.
   - Running it twice changes nothing: the second time there is no list, and the platform's track runs the way trains come in.
3. **Its callers.** `settle_edit`, after `turn_passed_ends`, so every edit that is priced or stored goes through it, also a stop taken off that leaves a waypoint past the new end. And `wasm/vias.rs` `with_via`, the one function all waypoint clicks build their line with: pricing, the click, a drag, the hover, a stopped line and a waypoint no trip reaches. `with_via` gets `net`; its eleven calls pass it.
   `ViaPlace` stays what the click asked: the memo, `left_out` and a drag's `prefer` compare places with places, and `with_via` makes the same line of the same place each time. `via_trip_ok` reads its run only for loops, where both hops are in that run.
4. **No other change to the search.** The number of places tried stays the same. Among them the quickest wins as today (R53), and the hop past the end is now quicker than the trip through the station twice.
5. **No signs where a waypoint lies past**, `TurnEnd::at`. An end with one is no turning end, so there is no sign to click that `settle_edit` would take off again. Two places need it, both asked of `waypoint_past`, and only where a hop beside the end has waypoints:
   - a line without a route, which today counts as turning where it ends (`turns`), with `line_side` by the walk. On a stopped line on a ring whose shorter arc goes the other way it can be wrong: a sign shows or not, nothing else;
   - a normal line at a Terminal whose trains stop on the way back (`past`, the arrow's state), with `line_side` the side asked for. On an exact line that branch is off already.
6. **The refusal.** No new text and no new reason. The wrong message came from `via_slot`: the row's own hop has no way, the other run has, so it blames the arrows. With the sign off the row's hop has its way, before East as well as after it.
   "One-way track runs the wrong way" stays where it is true: a waypoint on the outbound track between Mid and East asked for on the way back [T].
   One case is left where a sign still holds up a waypoint: the track to it is longer than twice the straight line plus 2 km. It gives what it gives today. A waypoint is put where the player looks, close past the station, so no text for it.

**Taking the waypoint off again.** Straight after placing it, the click is taken back whole and the signs return (`row_back`, R113). Later, the stop keeps its one platform and trains turn there again, both signs show with one lit [T]; an automatic end gets its free platforms as a new end does (`EditFrom::gave_end` [R]). One undo always brings everything back.

**Moving it back** between the stops is like taking it off later: the signs show again, one lit.

## 4. What the player will see

At a Terminal with turn back signs, shift+click the track past the station, or "Add a waypoint after" it: trains stop at the station on the way out, turn past it and come back. The signs disappear and an ordinary dot stays. One undo brings the signs back. If the only lit sign was on the platform trains can't leave going outward, they stop there on the way back.

Changelog, one item, area track, fix: "a waypoint past a terminal works: trains stop at the terminal, go on to the waypoint and turn there". Strings in the game: none new or changed.

**Not asked for:** nothing. The normal line, the first station and the picked platform without a Terminal are the same fault.

## 5. Readers

`turns_here` (owner `runs.rs`): `net/cycle.rs` `append_layers`; `runs.rs` `settle_auto`; `save/migrate_runs.rs` `drop_passed_lists`. None changes: they see a stop without a list.
`settle_edit` (owner `wasm/platforms.rs`): `wasm/lines.rs` (2), `wasm/platforms.rs` (`settled` and 3), `wasm/route_search.rs`, two calls in `wasm/tests/reach_tests.rs`. None changes.
`with_via` (owner `wasm/vias.rs`): `put_via_in` (3), `via_slot`, `price_vias` (5, two of them only in test builds), and two calls in the file's own test.
`least_hop_m` (owner `net/aims.rs`): `net/detour.rs`, `wasm/stop_places.rs` `HopWalks::walk`, and four calls in `wasm/gap_tests.rs`. Each passes a node as today.
`TurnEnd::at`: `shown_side`, `of_stop`, `under`, `station_platforms`. None changes.
Saves: nothing stored in a new way, no save level. A line stored by 0.6 with the long way round keeps it until its next edit; no repair on opening.

## 6. Edit time

`turn_at_waypoints` reads two hops of one line and walks only where such an end has a waypoint in a hop beside it. Then one walk for each waypoint in those two hops, and one to the stop next to it only where the line has no way, each ended by its distance limit (twice the straight line plus 2 km), the same walks `turn_back` makes for a stop.
A click asks it once for each place priced in those two hops, usually one or two places, and each such place is followed by a route search over the whole line, which covers more track than the walks. Places in other hops walk nothing. `TurnEnd::at` runs for the line whose stops are edited, and walks only where such a line has no route or stops on the way back. The search itself gets shorter where it used to prove that no way exists. No scan of the world, no cache, nothing per edit on other lines. Derived state: none.

## 7. Tests

Steps in existing tests, no new `#[test]`. Automatic crossovers are on, so the click lays the crossover it turns by, as in the scripts of section 2; `lay_tail_crossover` stays private to `plats_tests.rs`. Shift+click, the row after East and the row after Mid, each time.

- `t7864_a_click_changes_one_stop` (`wasm/exact_tests.rs`), a helper beside `a_stop_past_the_end_takes_its_sign_off` on that one's scene (`scenes::straight`, A, B, C; the line A to B, C's place free track):
  - both signs lit, then each one alone: the line runs, stops at B once, trains turn past it, no list, no signs. The round trip is that of the same line with B's Terminal sold first, for the sign with the flow. With only the sign against arriving trains: same platform, the way back, the waypoint before it, no slower; the same with no Terminal and that platform picked, where the row after B stops the line today.
  - one undo: the line's stored data equals what it was. The waypoint taken off straight away: the same.
  - a stop taken off elsewhere, save and open: still so.
  - a stopped line whose end faces away from its new neighbour (its only other stop taken off, one added on the other side): a waypoint past it and one between, each judged right.
  - the line's first station: the same scene, the line from B to C, a waypoint before B.
- `t6543_exact_end_uses_all_turning_room` (`wasm/plats_tests.rs`), in `the_last_sign_holds_trains`: its waypoint on the way back keeps the sign, unchanged; the same waypoint by the row after East keeps it too.
- `a_waypoint_on_double_track_stores_a_joined_return` (`wasm/vias_tests.rs`), on `scenes::double_line()`: a normal line with one sign clicked; with the game's own two, no sign shows after; the waypoint taken off after another edit, two lit again; the arrow clicked and then a waypoint past East: no signs.
  The same on `scenes::straight_in_parts`, the waypoint on another piece than the station.
- Same helper: automatic crossovers off, the click offers crossovers and changes nothing; an unreached waypoint past a Terminal end (a stopped line) shows no signs, and the line runs once the crossover is drawn.
- One line on `scenes::double_ring()`, West to East the longer way round: a waypoint between Mid and East keeps the signs, one just past East takes them off.
- `wasm/balloon_tests.rs`, a step in the test nearest to `insert_via(1, 1, 0, ...)`: a Terminal at the end of the stem, a waypoint past it.

**Expected results that may change: none is approved.** `t8460_waypoint_retries_an_unreachable_auto_end` asserts a list of two after a waypoint: if its waypoint turns out to lie past the end, stop and send me the scene. Any other changed assert: stop and report.

Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` once, the filtered names first; `node trainworld/checks/edit-work.mjs <tree> --saves typical` once, then `--saves big` before the report. It compares the tree with master in the same run: the same work is expected in every step but a waypoint put past an end; any other difference is named with its edit and explained. One game run: West, Mid, East as in `artifacts/trainworld/scratch/t8371b/setup.js`, a Terminal at East, Exact stops, the waypoint by the row and by Shift+click; a picture before and after. If it doesn't reproduce on master in 2 runs, stop and report the shape you need.

## Deletes

Nothing: no path is replaced. The list is taken off by one step in place of none.

## Production files

New test steps for waypoints go with the exact stops tests: T-8579 holds the waypoint test file tonight. If an existing assert there must change, report it.

- `trainworld/sim/src/track/wasm/passed_end.rs#turn_at_waypoints#waypoint_past` (both new)
- `trainworld/sim/src/track/wasm/stop_places.rs#HopWalks#for_line` (`for_line` new)
- `trainworld/sim/src/track/net/aims.rs#least_hop_m`
- `trainworld/sim/src/track/wasm/vias.rs#with_via#via_slot#price_vias#put_via_in`
- `trainworld/sim/src/track/wasm/platforms.rs#settle_edit#TurnEnd`
- `trainworld/sim/src/track/wasm/exact_tests.rs`, `trainworld/sim/src/track/wasm/plats_tests.rs`, `trainworld/sim/src/track/wasm/balloon_tests.rs`
- `trainworld/docs/track-and-service.md` ("Only a line's ends turn its trains"; "Waypoints")
- `trainworld/changelog/next.json`

Builder: Astra, with an Opus review. One landing, about 90 minutes, after T-8583's.

VERDICT: simplest
