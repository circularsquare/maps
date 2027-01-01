# T-8657 plan: real lines get the train that still fits

P4, for the next rebuild of the real networks after 0.6. Counts and causes: `notes/T-8657.md`.

**Rule:** where a place is too full, lines are rounded to whole trains one at a time, and the room each rounding leaves is shared
among the lines not yet rounded.

## Why
`fit_once` cuts all lines at a full place by the same percentage, then rounds each down by itself, so the room from 13 roundings
goes to nobody. About 186 lines could have some 117 more trains an hour (0.6% of all). Small lines lose most: tram 93 in Berlin runs 1 of its 2 trains.

## Who gets the train
Next to be rounded is the line that loses the smallest share of its trains by it (4.1 trains to 4 before 1.85 to 1). Equal shares: the lower line
number. So a line that would lose half its service waits longest and has the best chance that the others' leftovers make it whole.
Fair by share, and the same on every run. No line gets more than it was first given (what it asks, in whole trains).
Only the last line rounded at a place leaves room unused, less than one train of it.

## Steps
1. **Find the second cause first** (30 minutes, stop and report if it isn't clear). In a scratch probe, print Tokyo's Tozai
   Line at each pass: trains, rate, round trip, and its fullest places. It ends at 35 trains where 40 look right. If the cut is measured
   while too many trains run, set the rates, rebuild, and measure again before rounding. If use really jumps near 27 an
   hour, leave it and say so. Don't add a step that hands trains out afterwards.
2. In `fit_once`, per demand row and after the first `fill`, loop over the cut lines: pick the next line by the rule, round it down
   (at least one train, two for a two-way ring, never more than the row above), store its whole-train rate as the line's rate, leave
   it out of `want`, and call `fill` again for the rest. `fill` already counts lines outside `want` as taking room at their own rate, so
   it needs no change. The round trip stays the one from the rebuild at the cut rates, as now.
3. One line of text in `docs/architecture.md` ("Real networks", the sentence on rounding down).

Time: one `fill` per cut line per row, at most about 75 lines (London). If that adds over 10% to a city's build, round
all lines of separate places in the same turn.

## What may move in cities that are fine
Nothing where no line is cut: 35 of the 63 cities have no such room and most of them have no short line at all. Elsewhere only the trains of lines at a full place, and the
waits of lines that share track with them. Routes, stops and platforms are settled before this step. A line can also lose a train
it has now, where that train goes to a smaller line; the city comparison lists every one.

## Proof
- A unit test: three lines on one track, room for the sum but not for each rounded up; one has two trains. Today it gets one; then it
  keeps two, the place stays at or under 90%, and a second run gives the same counts.
- Full Rust tests.
- City builds before and after with the same binary otherwise: Berlin, Melbourne, London, Tokyo (step 1), and Bucharest (`bue`) as a city that
  must come out identical. Done when no place is over 90%, no line falls below 60% of what it ran, and `t8657.py` finds room for
  a whole train on no line that shares its fullest place, other than rings.
- Ring and doubled lines: build after T-8653 and T-8661 land, so their changes aren't mixed in.

## Production files
- `trainworld/sim/src/real_finish.rs#fit_once#fit_trains` and its test (new)
- `trainworld/docs/architecture.md`

## Size
About 40 lines and one test. Claude Opus, 90 minutes: 30 for step 1, 30 for the code and test, 30 for the builds. Similar: T-8551.

## Unsure
- Step 1: 28 lines and up to 42 trains an hour (Tokyo mostly) depend on it, and there may be no room there at all.
- The room is estimated from each place's average train, so the true gain can be smaller.
- Worth it? About 1% more trains in all, and no player has reported it. The case for it is the lines with one or two trains, which
  could run twice as often, and that it replaces a step instead of adding one. It isn't worth a rebuild of its own.
