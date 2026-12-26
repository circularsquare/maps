# T-7434: a doubled single joins the double at both ends

Written 2026-12-25 by the track lead. One landing, Claude Opus (a wrong join here is quiet), budget row "Trip figures, sim". After T-7868 (same files). Replaces the build steps of `notes/T-7168-plan.md`, which are for the version Anita turned down.

## Anita's words

- 12-19, on a double platform with a doubled main line: "A definitely." A: "the new track also joins the fork leg on its side; nothing you placed moves, but a pinch stays visible at the joint."
- 12-14: added tracks "can join a loose end they line up with and not merge into the track beside them." Still so everywhere else; A is the one exception.

Players: 12-18 (picture of the pinch), 12-24 "doubling a single is harder than before", 12-24 a passing track with one end not joined.

## What happens now

Replayed on master (`artifacts/trainworld/scratch/doubling/`, `pinch2.txt`). Where a single runs into a double, it forks: its one end is joined to both tracks of the double, all at one point. With +, the new track ends 4 m beside that point, joined to nothing. Nothing shows it, and lines never use the track.

The same fork, so covered here, at both ends each: a single between two doubles; a single between two stations with passing loops; a station with two platforms on a single.

Loose on purpose, or not this: doubling only the middle of a single (her 12-14); a single off the middle of a double, and any place where three pieces meet (T-6718 keeps those forks); a single joined to one track of a double, whose other track is free (+ joins that already).

## The change

1. **The pair**, in `store_joins` (`net/conns.rs`), in the pass over added ends, after it finds no free end across: at a joint of two pieces, where the new track's placed neighbor is joined to two ends across that meet at its own point, the new end joins the one of the two on its side. Side is by track order, since both lie at the same point. Existing pairs stay.
2. **The bend** needs no new code, by reading: with one partner, `end_target` (`ends.rs`) gives the partner's place and `end_eases` lays the ramp, for the new end only. If the old single or the double's tracks move at all, stop and report.
3. **The mark.** `off_track_in` calls the join between the old single and that track broken, since both its ends now join something else too. It lets joins that meet at one point pass when one of the two ends is marked `Join::Link`. So the new end and the double's track are both marked Link, as a join a player draws by hand is. The check stays as it is.
4. **Direction**: the new track takes the way of the track it joins, starting end first (R90), as now.
5. **Drawing the second single does the same as +.** R70 says so already: "A single drawn with no clicks between the two ends of a piece it runs along joins that piece as one more track, on the side its ends lie." At this fork it doesn't: `drawn_added_track` (`wasm/crossings.rs`, `pick_side`) wants the picked track to lie beside the piece's own rails, and here it lies at the same point. So the new single is laid exactly on top of the old one, with no warning (`scratch/doubling/`, replayed through the sim's calls, not with the pointer). Where the picked track lies at that point, take the side from its order among the tracks of the double. A point where that gives no side (one track, or the two ends on different sides) stays as now.

## Tests

- `t6612_add_track_beside_a_single_keeps_its_joins` keeps its scene. Changed expected result, by Anita's 12-19 answer: the old pairs are all still there (as now) and the new end has one, to the double's track on its side (now: none). Rails kept, the line runs its old way, `off_track_pairs` empty, before and after Construct, and undo gives the same bytes.
- In the same test: a single between two doubles, + on each side, both ends joined; a line that has its stop taken off and put back runs with one way on each track. If it stays on the old track both ways, stop and report: that is what the player asked for.
- `t6491_an_added_track_never_merges` and `t6491_added_tracks_join_free_tracks_they_line_up_with` pass unchanged. If one lays this fork, stop and ask.
- Then make the old track one-way in the same scene: the line keeps running, and each track carries on into its own track of the double.
- In R70's own test, one more case: a single drawn from one double's track to the other double's, over a single that forks at both ends, gives one piece with two tracks, the same as + on that side. Nothing lies on top of anything.
- One game run: + on a single between two stations with passing loops, one screenshot of a joint for the track lead to look at (the pinch, and trains passing).

Checks: `agent_cargo.py test --full`; held saves load the same, since nothing is joined on load. A loose end in an old save stays loose; + again beside it, or drawing, joins it.

## Rules and docs

- R13 ("joins are stored at laying and survive track additions and deletions") and R90 hold as they are. No row changes.
- `docs/track-and-service.md` "Add a track": "or stays loose" gets the new case. The comment on `store_joins` that says "never merging" names the exception.
- No strings. Changelog: one item, doubling a single track beside a passing loop or a double.

## Not here

- Lines already running stay on the old track until they are next edited (R33; her 12-22 "drop the platform change thing yeah").
- The 12-24 report of a passing track with one end not joined isn't explained by this for sure: T-6195.
