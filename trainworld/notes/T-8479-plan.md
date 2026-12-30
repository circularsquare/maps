# T-8479: a click that slides onto a station at the track's end joins it

Track lead, 2026-12-30. Found on Anita's Mumbai save (Khadak and Kalbadevi, two stations on one spot). Measured on master's WASM on fresh track:
`artifacts/trainworld/scratch/track-lead/t8479/clicks.mjs`.

**What happens.** A station on one pair of a quad, 300 m platform, against the track's end. A click for the other pair:

| Click, metres from the track's end | Today |
|---|---|
| 130 to 170 (over the station's middle) | adds platforms to that station |
| 2 to 100 | slides to the end and makes a second station on the same spot |
| 200 and more | a station of its own, where clicked |

**Why.** `stations.rs` `resolve_place` asks for a station to join at the clicked spot (`anchor_joined`), then slides the platform against the loose end,
and never asks again at the spot it slid to. The same goes for a station on track beside it (`beside_level`), which is asked last.

**Invariant: whether a click joins a station is asked where the platform ends up.** No rule row: E14 places it against the end, E15 joins it there.
Rows added 0, removed 0. Nothing simpler works: asking only after the slide would miss a station already under the click when the slide is refused.

## Change
`resolve_place`, inside `if let Some((at_b, end_node, dist))`, after `end_slide` and `carry_platforms`:
1. `anchor_joined(slid.home, slid.s, platform)`: if some, the same `Place::Join` as the first branch, with `piece: slid.home` and the carried platforms.
2. else `beside_level(slid.home, slid.s, platform)`: if some, the same `Place::Beside` as the last branch, with `piece: slid.home` and the carried platforms.
3. else `Place::End` as today.
Put the join and the beside answer each in one small closure or helper used by both places, so there is one copy of each.
The 12% rule stays (Anita, 11-30): a 200 m platform beside a 300 m one at the end is 50 m off its middle and stays a station of its own.

Readers of the result, unchanged: `resolve_edge_pick` (hover and click alike), `station_ops_with`, `station_pick_with` (its `joined` lights the station in
the hover). `free_station` passes `allow_end` false and never slides. Station moves don't come through here.
App: none. `stationTool.ts` already draws a joined answer.

## What the player sees
A click for the other pair near the track's end adds platforms to the station there, and the hover shows it before the click. One more thing changes: a click
short of the middle on tracks that station **already** serves is refused today with "no room, a station is in the way"; it will say that the tracks already have platforms, as a
click on the middle does. Both are refusals with today's strings. Not asked for: nothing else. Stations already on one spot stay as they are; T-8476 makes their lines turn.

## Edit time and state
Two reads of the stations on one piece, only on a click or hover near a loose end. No derived state. No deletes.

## Production files
- `trainworld/sim/src/track/wasm/stations.rs#resolve_place`
- `trainworld/sim/src/track/wasm/station_join_tests.rs`
- `trainworld/docs/track-and-service.md` (the T-5067 paragraph, "A placement aligned within 12%": one clause, measured where the platform ends up)
- `trainworld/docs/track-rules.md` (E15's Check cell only)

## Tests
One, `t8479_a_click_short_of_the_end_joins_the_station_there`, in `station_join_tests.rs` with its `route`, `side` and `anchors`, named on E15 (2 tests today):
a. quad, station on one pair against the end, click for the other pair 30 m from the end: one anchor, four slots, and the hover's `joined` is that station;
b. two doubles 8 m apart, the same click: two anchors level with each other and one `station_of`; c. 200 m platform beside a 300 m one: still two stations.
a and b fail on master (b by `station_of`; if it passes there, keep it and say so), c passes. If a doesn't reproduce in 2 runs, stop and report.
Done: `agent_cargo.py test --full`. No game check, no picture: the hover and click paths on the page don't change.
Changelog (area track): "Clicking near the end of the track for the other two tracks of a quad now adds platforms to the station there, not a second station."

Builder: Neon, about 25 minutes (guess). Independent of T-8476 (other files).

VERDICT: simplest
