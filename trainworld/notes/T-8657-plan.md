# T-8657 plan: real lines get the train that still fits

P4, for the next rebuild of the real networks, after T-8653 and T-8661. Counts and causes: `notes/T-8657.md`. Check: `T-8657-check1.md`.

**Rule:** where a place is too full, lines are rounded to whole trains one at a time, and the room each rounding leaves is shared
among the lines not yet rounded.

## Why
`fit_once` cuts all lines at a full place by the same percentage, then rounds each down by itself, so the room from 13 roundings
goes to nobody. About 186 lines could have some 117 more trains an hour (0.6% of all). Small lines lose most: tram 93 in Berlin
runs 1 of its 2 trains. A repeat pass has the same fault: a place a hair over 90% can cost every line there a train, where one would do.

## Who gets the train
Next to be rounded is the line that loses the smallest share of its trains by it (4.1 trains to 4 before 1.85 to 1), so a line that would
lose half its service waits longest for the others' leftovers. A line rounded up to its one train (two for a two-way ring) loses
nothing, so it goes first and the rest see the room it takes. No line gets more trains than it had before the pass.
**Ties:** lines that would lose the same share (within a millionth) are rounded in the same turn. Equal lines then run equal trains,
and a spare train that only one of them could have stays unused. That is fairer than picking by line number, and leaves
`assert_eq!(a, b)` in the merge test as it is.

## Steps
1. **Probe the second cause first** (30 minutes; stop and report if it isn't clear). `notes/T-8657.md` rules out the three readings so far. In
   a scratch probe, print for Tokyo's Tozai and Chiyoda Lines and, as a good case, the Asakusa Line: trains, rate and round trip before
   and after `allocate_unallocated`, and in each pass the rate `fill` gives, the round trip read, the trains set, and the place that
   limited the line with every line there (also places under half full, which the files leave out). Either the rate was cut or the round
   trip was short: Tozai's 35 trains are 23.7-24.4 an hour at its 88.5 minutes, or 27 an hour at 78-80 minutes.
2. `fit_once`, in this order:
   - The first `fill`, the rates and the rebuild stay as now. **The round trip is read once per pass, right after that rebuild**, and used for
     everything below; the next pass catches what the whole trains change.
   - Per demand row, each line's `want` becomes the trains it had before the pass (never more than the row above now has) at that round trip, over `TARGET`.
   - Loop: `fill`; stop when it cuts no line that isn't rounded; else round the next line by the rule and give its whole-train rate
     **over `TARGET`** as both its `want` and its `base`, the others having a `base` of 0. `fill` serves `base` first and shares only
     what is left, so rounded lines hold their room, all rates are on one scale, and neither `fill` nor the network's own rates change.
     **Lines the one-train floor lifts (more whole trains than `fill` gave) are rounded first, in a turn of their own, never tied with a line
     that loses little or nothing:** they take room, and the others are then filled around them.
3. Keep `fit_trains` as it is: up to 5 passes, trains only going down.
4. `docs/architecture.md`, "Real networks": the sentence on rounding down.

Time: one `fill` per cut line per row, at most about 75 lines (London). If that adds over 10% to a city's build, round the next line of
every separate place in the same turn.

## Why not start each pass again from what the lines asked
It doesn't replace the rounding order. How long a train holds a place is fixed, so the same asks give the same rates from `fill` in every
pass; only the round trips differ, and the rounding still leaves its room to nobody. It can also swing: one line's train back lengthens
another's trip, which takes a train from a third, and the 5th pass could stop on a state over 90%. Going only down always ends.

## What may move in cities that are fine
Nothing where no line is cut. Elsewhere only the trains of lines at a full place, and the waits of lines that share track with them. A line can
lose a train it has now, where that train goes to a smaller line; the city comparison lists every one.

## Proof
- A new unit test: three lines on one track with room for the sum but not for each rounded up, one of them with two trains. Today it gets one;
  then it keeps two, and a second run gives the same counts. No place ends over `TARGET` in any row, unless a line there was lifted by the one-train floor. (Accepted by the orchestrator, 01-01: several such lines on one overfull place can leave a second place they also use a little over the target, `T-8657-check.md`. The target is 90%, not full, and no extra pass is built for it. The builder prints how many places that is in the proof cities; over 1.0 anywhere is a stop.)
- The existing merge test passes unchanged. Full Rust tests.
- City builds before and after: Berlin, Melbourne, London, Tokyo, and Bucharest (`bue`), which must come out identical. Done when no place is
  over 90% (but for that floor), no line falls below 60% of what it ran, and `t8657.py` finds room for a whole train on no line that
  shares its fullest place, other than rings and ties.

## Production files
- `trainworld/sim/src/real_finish.rs#fit_once` and its test (new)
- `trainworld/docs/architecture.md`

## Size
About 50 lines and one test. Claude Opus, 100 minutes: 30 for step 1, 40 for the code and test, 30 for the builds. Similar: T-8551.

## Unsure
- Step 1 covers 28 lines and up to 42 trains an hour, mostly Tokyo. Its fix isn't planned here: report it before building it.
- The room is estimated from each place's average train, so the true gain can be smaller.
