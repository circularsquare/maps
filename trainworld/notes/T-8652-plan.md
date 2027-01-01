# T-8652 plan: figures and trains wait by one rule

Track lead, 2027-01-01. **Wider than asked:** it also changes what the trains do. Slower trains leave sooner after a faster one on every line, as T-8089 already has them do where a line is short of
time. Keeping the trains as they are does not reach the goal (see Turned down). Nothing built: counted with the script copy described in `notes/T-8651-plan.md`. Land T-8651 first.

## Line 9's 112 minutes (Korea L36 behind L47, round trip, busiest hours)

| Part, taken out in this order | Waits after it | Minutes |
|---|---|---|
| The figure | 195.6 | |
| T-8651, double counting | 195.6 | 0 |
| The figure holds a local back behind the express it has just let by, at every next station; trains are not held so | 147.5 | 48 |
| The figure runs expresses 309 s apart all day at one offset; real ones thin out after 10:00 and vary | 126.1 | 21 |
| T-8089's 1 s gap, which only one direction's trains use | 83.9 | 42 |

It is spread out, not at one station: about 35 passing stations each way, 150 to 270 s at most of them in the slow direction. With a full gap (about 95 to 135 s) and an express every 309 s, a local leaves so late
that the next express catches it before the next station, so it waits at nearly every one. The figure is then very sensitive: expresses 5% further apart take it from 131 to 70 min one way.
## Rule
**A slower train leaves as soon as the faster one has passed, but never so soon that it reaches the next stopping place before the faster one has left it. The figures and the trains both
wait by this.**
- The gap is 1 s, or longer where the faster train also stops at the next place and that place has no passing tracks (13% of passing points).
- It replaces three things: the 60 s and spacing gap, T-8089's shorter gap for late lines, and the figure's own hold behind the train ahead.
- Unchanged: when a slower train waits at all (a faster one would come within the spacing before its next passing station), the longest wait, and how a faster train is held behind a slower one.

| 591 waiting lines, 49 saves, busiest hours | Now | With the rule |
|---|---|---|
| Figure within 2 min of its trains, round trip | 412 | 509 |
| Within 5 min | 514 | 559 |
| Off by over 10% of the round trip | 17 | 1 |
| Line 9: figure and trains | 195.6 and 83.9 | 34.2 and 32.4 |

Over all 65 saves with waits, in each line's worst period, 44 of 803 waiting lines are off by over 10% today, in 18 saves: 31 too long, 13 too short. Of the 32 still over
5 min apart, 21 have two or more faster lines, which the figure adds one at a time (T-2241, closed). Leave them.

**Turned down.** (1) Full gap in both, dropping only the figure's hold: mean miss 2.9 min, as now. (2) The 1 s gap in the figures only: the trains keep the full gap where no train is late, so 137 lines stay over 2 min apart against 82.
(3) The figures read back the trains' real waits: exact, but the departures depend on the round trip, so each edit near such a line settles and times twice, and a price preview, which times no trains, would disagree with the result.
## The change
1. `overtake.rs`: new `behind_gap`, the rule's gap from the two trains' times to the next place. `sweep` and `timing.rs` `stations_of` both call it. New constant `LEAVE_BEHIND_S` (1 s; its comment moves from `LATE_LEAD_S`).
2. `sweep`: a slower train is no longer held behind the train ahead. `Outcome::behind` is then always 0: delete it and its part of the cost in `best`.
3. `timing.rs` `passing_waits`: delete the second working out of the waits for late lines.
4. `PASS_CLEAR_S` stays for a faster train behind a slower one stepping aside, and for platform clearance.
5. Docs: `docs/track-and-service.md` "Waiting for faster trains" and "The floor"; `wiki/slower-trains.md` "Passing tracks" and "Averages in the figures". One changelog item.
Readers of the gap (`Pass::lead`): `overtake.rs` `train_waits`, `conflicts`; `timing.rs` `passing_waits`, `note_waits`. Owner: `behind_gap`.
Track rule rows: 0 added, 0 removed. Goals: none less true. Derived state: none new, one field gone.
Edit time: slightly less work. One walk per run and slot where late lines took two; no new scan.
## Deletes
`LATE_LEAD_S`; the late-line block in `passing_waits`; `Outcome::behind`.
## Tests
- `timing/tests.rs`: `bad_passes` holds locals to 60 s; change it to `LEAVE_BEHIND_S`. `late_locals_at_a_merge_leave_right_behind` keeps "no trip missed" and "none runs through", and drops "some leave sooner than the full gap".
- `overtake/tests.rs`: drop the `behind` terms. Extend `passing_tracks_on_headway_lines`: the plan's mean wait is within 60 s of what `train_waits` gives the same departures. List every other changed number, old and new.
- Done: `agent_cargo.py test --full`, `edit-work.mjs` on typical. Not checked by me: trains drawn on top of each other. One game run on the Korea save at Line 9 at 08:00 should look for that.
## Who sees what
- **Figures (after T-8651):** round trips move by over 1% on 286 of the 591 lines, over 5% on 74, over 10% on 22; all but 3 get shorter. Korea L36 349 to 188 min and about 7 of 16 trains fewer; big save L24 187 to 134 and L2 173 to 142.
  Typical save: 5 lines, all over 1%, about 2 trains fewer. Big: 20 of 42 lines over 1%, about 19 trains fewer.
- **Riders:** not run. Expect over 1% on many of those 286 lines, more riders on the slower ones. Past the "within 1%" aim, so the orchestrator decides, with the landing's figure diff.
- **What the player will see:** in an old save, slower lines that wait at passing tracks get shorter trip times and need fewer trains. On the map their trains set off right behind the express; before, most left at least a minute later.
  Trains wait over 30 s less on 232 lines and more on 65. **Not asked for:** the closer departures on lines that are not short of time.
## Production files
trainworld/sim/src/track/overtake.rs#behind_gap#sweep#best#slow_over_at (behind_gap new)
trainworld/sim/src/track/timing.rs#stations_of#passing_waits
trainworld/sim/src/track/overtake/tests.rs
trainworld/sim/src/track/timing/tests.rs
trainworld/docs/track-and-service.md
trainworld/wiki/slower-trains.md
## Estimate
3 to 4 hours for a Gemini Neon builder, mostly changed test numbers. T-8089 (45 lines added, 18 removed, same functions) took just under 4 hours from launch to landing.

## From the final review (the orchestrator's yes, 2027-01-01; wins over all the text here)
- The gap is taken over every place from the passing station to the next one (left out), or to the stretch's end (included), not only
  over the next place: the largest of "the faster train leaves it" minus "the slower one reaches it", plus the 1 s. One function,
  `Plan::behind_gap`, for the figures and the trains. The end holds the time the faster train really leaves it.
- A slower train may go ahead of a faster one only while that is still to come. One that has left the station, or leaves it in the same
  second, is ahead on the shared track, so the slower train stays behind it however long its stops take (`goes_first`, for `sweep`,
  `train_waits` and `conflicts`). Before, one that lost more than the spacing at its stops was run through. Master had this too.
- Waits are rounded up to 2 s over the trip so far, not at each station.
- From the second review: the next passing station counts too, by when the faster train reaches it, so the slower one doesn't get there
  first where it is the quicker of the two on that hop.
- From the second review: in the figures the trains' order changes only at passing stations. Between them a faster train is held behind every
  train that left the last one before it, and never behind one that waited for it.

## From the check (wins over the text above)
- The gap at the next stop is measured from when the faster train **leaves** it, plus the 1 s, never from when it arrives: rounding under half a second must not let the slower one in first.
- Old saves: a save at or over `END_GAPS_LEVEL` (122) skips the search for its end waits on load, so a line that now waits less would keep the old wait until edited. Raise that level in this change, with a test on a save from before.
- Lines set by how often trains come lose a few trains on load (about 19 over the big save); lines set by train count keep them and run a little more often. The changelog says so.
- If the express stops at the passing station too, the slower train may be drawn close behind it for a moment: the one game run looks at that.
- Wiki: `slower-trains.md`, its lines on the gap, on late lines, and its code references. No track rule row changes.
