# T-7134: A platform on a two-way track serves both directions

## Settled by the track lead, 12-28 night: not built, R17 says what the game does

By reading, nothing run. The code change is small, what it does to a line isn't. With one platform on the middle track of three, between stretches of double track, the middle joins one rail of
each double. Serving both ways would put the stop in both runs at a saved line's next edit, and the line then needs up to two crossovers, or is left with no route where they don't fit (the check's point 6).
A platform that makes trains cross over is no gain for the player, and an edit elsewhere on the line shouldn't bring it on.

"Both ways only where both directions already reach it" isn't built either: a stop is put in both runs before any route is searched, so it needs a search of its own for each such stop, for a rare station.
Anita, 12-19: "i think ideally it would do both. how much complexity would that add? if its not easy lets just do whatever is simplest for now".

A player who wants both directions adds a second platform: with two, each track's own directions count, and the middle one serves both.

R17, waiting for her OK (the fallback wording at the end of this plan would have been wrong for an island, which is one platform touching two tracks):
- Old: "A platform serves one direction only when every track it touches runs one way."
- New: "A platform serves one direction only when every track it touches runs one way, or when it is the station's only one and touches just one of several tracks."

On her yes: the row's words change, code and tests cells stay (`t7054_held_track_platform_keeps_its_way` pins the middle track), and T-7134 closes. The rest of this plan is kept as the record.

Read on master, 2026-12-28 (nothing run). Still true. It is simple, so R17 keeps its words and the code follows it.
Outside the files held tonight.

## Cause

A station with one platform on a piece of 2 or more tracks gets a direction in `net/stations.rs#one_side`. It asks `station_one_built`, which
always answers 1 or 2 for one platform. Where the platform's track is laid both ways, `platform_one_way` falls back to "the side of
the piece it is on". So the middle track of 3 serves one direction, though a station with two platforms, one of them on that same
middle track, already counts it for both (`side_arriving_tracks` reads each track's own ways).

Single track has the same label and no fault: `station_one` says 1 there, but `one_side` says None because its track runs both ways.

## The rule

R17 as written: a platform serves one direction only when every track it touches runs one way. A single platform on a two-way track of a
wide piece is treated as one on single track.

## The change

1. `one_side`: return None where the station's one constructed platform names a track whose `laid_way` is both ways. `laid_way`, not
   `slot_ways`: a track held until Construct reads as both ways there, and must keep its direction (T-7054).
2. Leave `station_one` and `platform_one_way` alone. Their value is saved, `t7054_held_track_platform_keeps_its_way` pins it for the
   middle track, and the readers that use it as "has one platform" (price, `joins.rs`, `home_pick`) need it non-zero.
3. Comments: `one_side`, and `station_one_code` (code 2 is now "one platform, trains both ways"); the same words on `one` in
   `app/src/game/types.ts`. The app treats 1 and 2 alike; only the heading is dropped, which is right.
4. `docs/track-rules.md` R17: owner column `one_side`, tests column the new test.

No other reader needs a change: service, routing, exact stops and the hover go through `one_side`, then through the by-track
rules (`side_stops`, `anchor_serves`, `served_ways`), which already say both ways for this track. About 6 lines of code.

## What the player sees

- New stops at such a platform: trains of both directions stop there, and the station loses its "one way" note and half dot.
- Saves: a line that stops there one way keeps doing so on load (its runs are stored) and changes at its next edit, or with a
  shift-click, whose hint "Shift click to stop both ways" then shows. No player text changes.
- Changelog: "A single platform on a track that runs both ways now serves trains in both directions."

## Checks (row "Trip figures, sim")

- New test in `wasm/bundle_ways_tests.rs`, `t7134_single_platform_on_the_two_way_middle_serves_both`, both hands of traffic: 3 tracks, end
  stations with platforms on all tracks, one platform on the middle halfway. `station_one` as pinned today, `one_side` None,
  `served_ways` 3, not `one_way_station`; a line over the three stops there in both runs, passes nowhere, not broken. The same with the platform on an
  outer track: one direction, as today.
- In the same test: a line stored with the stop in one run only (as master saves it), saved and loaded: still running, same runs.
- `python trainworld/tools/agent_cargo.py test t7134`, then `test t7054`, `test t4980`, `test one_track`, then `test --full`.

## Stop and report if

- 3 tracks between two stretches of double track: a new line over the middle platform is broken, or lays a crossover, where on master it
  ran without. Then the other direction can't reach the middle track, and the simple answer is to keep today's behavior (below).
- A line of a test save changes state on load, or any pinned value moves outside the new test.

If stopped: R17 becomes "A platform serves one direction only when its track runs one way, or when it is the station's only platform on
2 or more tracks." That wording needs Anita's OK.

## Production files

- `trainworld/sim/src/track/net/stations.rs#one_side`
- `trainworld/sim/src/track/wasm/onetrack.rs#station_one_code`
- `trainworld/app/src/game/types.ts#*`
- `trainworld/docs/track-rules.md`
