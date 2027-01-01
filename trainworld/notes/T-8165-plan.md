# T-8165: a circle with one-way stops can be closed

Checked: pass with fixes (`T-8165-check.md`), all worked in.

Plan, 2027-01-01, by the track lead. [R] = read in master's code, [T] = tried on master's WASM of 12-31 20:29. Rust paths are under `trainworld/sim/src/track/`. Scripts: `artifacts/trainworld/scratch/track-lead/t8165/` (`ring2.mjs`, `ring3.mjs`, `ring4.mjs` by hand; `count3.mjs`, `two.mjs` on saves).

**Smaller than filed, and worth doing: P3, after 0.6.** The task said "a loop's laps stop wherever their track has a platform". I found three cases where they don't. One is in a player's save and is planned here. The other two are in no save and get nothing (section 6).

## 1. Who meets it [T]

149 saves (43 held, 106 from players), 9,308 rail lines, 532 of them loops. 854 of 143,049 stations serve one direction only.

- 235 open lines have such a stop. 5 of them have ends near each other. **2 can't be closed into a circle because of those stops**, both in one player's save (`4fmscrmc-r9`), and both are city ring lines:
  - line 139, Nizhny Novgorod: 24 stops, 4 of them one way, ends about 300 m apart
  - line 113, Kazan: 52 stops, 8 of them one way
- **With exact stops it is offered, and loses stops** (by hand, a ring with two one-track stations): the line's list names only the stops of the way out, so closing drops every stop that only the way back makes, with no message. Not counted in saves: the 235 leave out exact lines.
- No report names either. On a normal line the game says nothing: the first stop just isn't offered for closing.
- Around it: take the one-way stops off, close, put them back. Both lines then run as circles with every stop, Nizhny Novgorod 6.48 km round, Kazan 33.68 km.

## 2. The cause [R]

An open line already knows which way each stop is made: a stop with a platform for the way back only is in run 1 alone. Closing throws that away. `set_stops_data` hands the line's whole list, plus its first stop, to `edited_stops_in`, which routes it as one lap. That lap goes round until it has stopped at the other way's stops too: 53 km for a 13.3 km ring by hand, 321 km in Kazan. `close_offer` then refuses it, rightly, because it runs over the line's own track again.

`routing_base` says the same in a comment: "A loop's two laps may stop at different one-way stations, which one list of stops can't say."

## 3. What changes

**Invariant: closing a line keeps every stop each way makes, and adds only the one that closes it.**

1. `close_runs(runs: &Runs) -> Runs`, new, in `runs.rs` beside `opened_at` (its opposite). Out A..D gives lap 0 A..D, A. Back D..A gives lap 1 A, D..A. Nothing is routed and nothing worked out again; stand-ins, one-way marks and picked platforms stay. At the first stop it follows what `autofill_in` does today when a line closes: a lap's departure is Auto, its arrival has the picked platform, and the old departure's stop time goes.
2. `circle_data(net, line) -> Circle`, new, in `wasm/route_search.rs`. It takes the line with those laps and `LoopKind::Circle`, through `settle_edit` and `route_existing`, and says one of three things:
   - **`Closed(LineData)`**: both laps route, lap 0 doesn't run over the line's own track again (`close_offer`'s check, moved here), and the laps share no stretch of track in the same direction. On a one-way ring lap 1 would otherwise be a second lap the same way round that skips the stops between (R62 wants One way there).
   - **`No`**: lap 0 runs over the line's own track again, or has no route even alone. It is asked alone (`single_lap`) only where the two laps have no route together. A longer list of stops can't close where lap 0's own stops don't.
   - **`AsListed`**: the rest (one-way rings), and every line that isn't asked: one set One way, or with fewer than two stops on either way.
3. `set_stops_data` is split. Its body today becomes `listed_data`. `set_stops_data` asks `circle_data` when the line is open and the list is its own plus its first stop, takes a `Closed` line, and otherwise goes to `listed_data` (one-way rings, a stem with a loop, a line that only goes out and back: all as today).
4. `close_offer`: yes at `Closed`, no at `No`, and at `AsListed` it asks `listed_data`, with today's checks. It never goes through `set_stops_data`, which would ask `circle_data` twice.

**Work:** a line that is no circle ends at `No` after one or two searches. Today it takes the lap's search, `autofill_in`'s where it has a one-way stop, one or two in `close_way` and the one in `close_offer` [R]. Only a one-way ring takes more than today: one search for the pair and one alone.

The preview and the click still read one function (R36).

**Exact lines** take the same way: each stop stays as it is, which R48 asks for. Today they lose the way back's own stops.
**Waypoints** need nothing of their own: `Circuit::set_runs` carries them, as it does when a line closes today. Tested below.

Left as today: a ring whose first stop serves one direction only. Both laps start and end at the first stop, and one of them can't stop there, so it closes One way [T] or isn't offered.

**Rule rows:** none added, dropped or reworded. R44 and D3 already say it. **Goals:** none less true. **Derived state:** none. **Old saves:** nothing stored changes. **Needs Anita's yes:** nothing.

## 4. What the player will see

On a ring where some stops have a platform for one direction only, the first and last stop can be right-clicked to close it, as on any other ring. Each way round keeps its own stops, with exact stops too. Other lines that close today close the same.

Strings: none. Changelog, one item, area track, fix: "a line around a ring can be closed into a loop when some of its stops are only one way, and with exact stops it keeps them".

## 5. Tests

Every row it could belong to (D3, R62, R24, R44, R36) has its 5 tests, so no new `#[test]`: a helper `a_ring_with_one_way_stops_closes`, called from `t6122_loop_closed_on_one_way_track_is_set_one_way` in `wasm/loop_way_tests.rs`, which already asks for the closing offer. On `scenes::double_ring()` with a station X between A and B on one track (`set_station_one`, as `t7554_a_loop_whose_laps_order_…` lays Side).
- X on each track in turn, line A, B, C, D and X: closing is offered (tier 5), and after it each lap makes what its way made before, plus the closing stop. Lap 0's path is as long as the ring without X.
- The same with two such stations, one on each track; with the line on exact stops; with a waypoint between C and D, which stays where it was; and after a save and load.

Existing tests that must hold as they are: `t6122_loop_closed_on_one_way_track_is_set_one_way`, `t6544_end_loop_one_way_track`, `t7554_…`, `t7661_…`. **No changed expected result is approved.** One that changes: stop and report it.

Before the report, on real lines (one script, about 3 minutes): every open rail line of `4fmscrmc-r9` (in `artifacts/trainworld/scratch/t7491/community/`) and of the typical and the big save, master against the tree. Every line offered for closing on master is still offered, and closed it has the same stops on both laps and the same length, except an exact line that keeps stops only its way back made: list those. New offers: lines 113 and 139, closed at 33.7 and 6.5 km with all their stops; list any other. A line id is not its place in `lines_info`, whose rows are 27 numbers long.

Done: the filtered tests, `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` once, `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big`. Selecting a line asks `close_offer`, so no hover or selection may count more than on master by more than the tool allows; if one does, stop and report which line and which answer of `circle_data` it is. One game run on `4fmscrmc-r9`: line 139 in Edit stops, its first stop right-clicked, a screenshot of the closed ring.

## 6. Looked at and left

Both need a one-way stop on the stem of a line with an end loop, where trains pass it out and back. **No save has one** (3 end-loop lines have one-way stops, all on the loop itself, and the stop edits I tried on them were right).
- Both ways, a stop added on the loop: the second lap goes round twice (2,678 s, 1,833 before). `autofill_in` takes lap 1 as lap 0 reversed.
- One way, another stop taken off: 18.5 km in place of 8.0. `every_pass` asks for a stop at each pass, platform or not.

`lap_stops` is the right rule for both, and turning round an end loop uses it already. Swapping it in for `every_pass` alone breaks `t7554_…`, and **that test is right**: both laps run the stem out and back, so each stops at Side on its own way back. So `autofill_in` has to take lap 1 from `return_lap` first (with the three gaps in point 6 of `T-7661-check.md`). Reopen when a player's line shows it.

Seen on the way, cause not looked for: 4 lines go round some of their track twice without a one-way stop. In `4ethjj2g-r3` a Kyoto circle (line 53) lists every stop twice. In `z48f8pau-r1` (Bolu) it is right: one stop lies on the far side of the loop. No task until someone reports one.

## Deletes

The track check in `close_offer` moves to `circle_data`. Nothing else goes: `edited_stops_in` and `every_pass` still serve one-way loops and lists with a stem. About 45 lines in, 10 out.

## Production files

- `trainworld/sim/src/track/runs.rs#close_runs` (new)
- `trainworld/sim/src/track/wasm/route_search.rs#Circle#circle_data#close_offer` (the first two are new)
- `trainworld/sim/src/track/wasm/lines.rs#set_stops_data#listed_data`
- `trainworld/sim/src/track/wasm/loop_way_tests.rs`
- `trainworld/changelog/next.json`

Builder: Astra, with an Opus review. One landing, about 60 minutes (a guess; `T-8591`, of about this size, was put at 45).

VERDICT: simplest

**After the code review (01-01, orchestrator):** the "same stretch, same direction" check goes, because the router holds that rule already (mirror_of); opening a ring cuts its two laps at the chosen stop (opened_at), so an exact ring opened again keeps the stops only its way back makes. Review: artifacts/trainworld/review/ringclose-T-8165-code-written-20270101144338081451-opus.md.
