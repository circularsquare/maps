# T-7434: a second single drawn between two doubles isn't laid on top of the first

Written 2026-12-25 by the track lead, cut down the same evening. One landing, Claude Sonnet, budget row "Trip figures, sim". After T-7868 (same files). Low priority, nothing waits for it.

## Anita's words

- 12-25, on the + joining the double by itself: "i think adding a second track beside a single that splits into a double doesnt necessarilyhave to join anything. idk. i guess we can make this change. but its not like... required? idk. i think this is kinda on the plyaer".
- Before that, 12-19: "A definitely." (the new track also joins the fork leg on its side), picked from two ways of joining it. 12-14: added tracks "can join a loose end they line up with and not merge into the track beside them."

So **+ stays as it is**: beside a single that forks into a double, the new track ends loose, and the player joins it. Its design (version A) is in this file's first version, 3ca702d1a, if she or players ask for it. Reports so far: 12-18, 12-24.

## The fault that is left

A player who does it by hand is let down. They draw a second single from one double's free track to the other double's, beside a single that forks into both tracks of each. R70 says what should happen: "A single drawn with no clicks between the two ends of a piece it runs along joins that piece as one more track, on the side its ends lie." Instead the new single is laid exactly on top of the old one, with no warning (`artifacts/trainworld/scratch/doubling/`; replayed through the sim's calls, not with the pointer).

Cause, by reading: `drawn_added_track` (`wasm/crossings.rs`, `pick_side`) wants the picked track to lie beside the piece's own rails. At a fork, both of the double's tracks lie at the same point as the single's end, so it gives up and a plain track is laid.

## The change

1. In `pick_side`, where the picked track lies at the piece's own end point, take the side from its order among the tracks of the double. Where that gives no side (one track, or the two ends on different sides), as now.
2. The rest is what R70 does already: add a track on that side, join its ends to the two tracks the player picked (`link_end`), lay the ramps. Nothing placed moves, and the old single keeps its fork.
3. `off_track_in` (`net/conns.rs`) calls the old single's join to the picked track broken once both its ends join something else too, unless one of the two is marked `Join::Link`. The player picked that track, so it is marked, as a loose one is today. The check stays as it is.

**Step 1 of the work:** draw it with the pointer in the game on a single between two doubles. If the game doesn't lay it on top there, stop and report: then there is nothing to fix.

## Tests

- R70's own test gets one more case: a single between two doubles, forked at both ends; a second drawn from the upper track to the upper, and one from the lower to the lower, each drawn both ways. One piece with two tracks, new ends joined to the picked tracks, old pairs and rails kept, `off_track_pairs` empty, undo gives the same bytes.
- `t6612_add_track_beside_a_single_keeps_its_joins` and `t6491_an_added_track_never_merges` pass unchanged: + does what it did.

Checks: `agent_cargo.py test --full`, and the game run of step 1 again after. No row changes, no strings. Changelog: one item.
