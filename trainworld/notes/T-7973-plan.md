# T-7973, landing 3: a place that is the same line is priced once

**Call made mid-build, 12-28 04:11 (orchestrator, to t7973):** Diff read, go on: the rule is right and small. Now the WASM build and the click count first, since the stop rule decides: if 1:0's click saves under 30 G, take the change out, report the counts and end with 'Fate: done' for a no. If it stays: does (slots.line)(b.0) build that line anew for every candidate? Keep the best one's LineData beside best if that is no more code. Then edit-work typical and big, one after another, and the report with the counts before and after (9506 and 5515). Leave the full suites to the cloud. An Opus review follows.

12-28, by reading tw/stack9 (e7823172b: T-7751 landing 2 on master); nothing was built or run. It replaces part B, "the trip that priced a place is the trip that gets laid". Landing 1 and part A are in
(`notes/T-7973.md`); their plan is in git (c36c332b5 and before). One landing, Sonnet or Opus, under an hour. It starts when T-7751 landing 2 is in. G = 1e9 WASM instructions, Boston save, line 60, platform 1:0 of 5515.

## Does part B still stand?

**T-7751 landing 2 takes nothing off it.** It saves searches after a crossover was refused for room, and 5515's platforms have no such refusal: the whole click was 241.9 G before it and 239.6 to 242.5 in its builds.

What the hover does now, put together from the counts in `T-7973.md`, `T-7970.md` and `T-7977.md` (161.1 G in all):

| Work | G |
|---|---|
| First place priced, over new crossovers | 24.9 |
| **Second place priced, over new crossovers, twice** | **46.5** |
| Trial build: 83 of laying, whose first search is the first place's again | 83 |
| The rest | about 7 |

**The second place is the first one again.** The platform goes in at an end of the line, both runs stop at the new end, and `pinned` (in `plan_click`) pins the platform once from each run: two equal lines. That holds for every
platform click that makes a line longer at an end, on existing track too. Part B wanted to keep the answers of searches in a list. It is simpler not to ask.

**The hand-over of the trip is dropped.** It would save one 25 G search in the hover and up to two in the click, out of about 115 and 193 left. In an ordinary click it is one search of about ten **[guess, from T-7970's 10 to 14]**.
For that it needs a trip on `RouteMemo`, a fourth guarded way into `lay_input`, a stop flag kept over all of `propose_cycle_under`'s searches, a rule for trips past the stop, and the route handed through five functions for platform
clicks. The hover would still take about 90 G. All four fixes of `T-7973-B-check.md` were about it, so none is left to fold in.

## The rule

**A place whose line equals the one held isn't priced.** The same line gives the same trip. It could not win either: at equal cost `beats_choice` keeps the lower index, and equal floors keep their order. So no pick changes.

## Steps

1. `wasm/slot_price.rs#price_slots`: in the loop, beside the `left_out` test: `continue` where `best` is held and its line (`(slots.line)(b.0)?`) equals `line`. Compare the whole `LineData`, as `SlotAsk` does.
   Compare with the held place only, not with all tried before: one that lost is cut off by the limit already.
2. Nothing else. `pinned` stays: one place in `price_slots` covers rings, one-way places and all other callers.

Deletes: nothing. About 3 lines.

## Expected, not measured

Hover of 1:0: 161 to about 114 G. The click: 240 to about 193. A click on a platform at a line's end on existing track: one route search less.

## Checks

Edit speed row.
- `t7618_a_bound_drops_no_winner` gets one case, in its scene that needs a crossover: `choose_runs` over the place's line twice makes as many proposals (`take_search_counts().2`) as over it once, and picks 0. Its checks of On, Off and Check pass unchanged.
- `agent_cargo.py test --full`; no expected result changes.
- `scratch/t7751/count.mjs` with 60:5515:1:0, 60:5515:0:3 and 245:4961, tree against master, and `scratch/t7970/clicks.mjs` (20 clicks on Boston, 10 on the big save): same answers.
- One game run: a line made longer by a platform click at its end. Then `edit-work.mjs`, typical, then big: no step does more.

Player text: none. Changelog: none, landing 1's item covers it. Rule rows: none.

## Stop and report if

- any click ends otherwise than on master;
- 1:0's hover or click saves under 30 G: then the two lines aren't equal, and I want to know in which field.

## After it

T-7973's goal, under 2 seconds with the same answer, isn't met for 5515. What is left there is a search of 25 G and the trial build's three or four of them. T-7977 lets a click go before a hover's next stretch.
I would close T-7973 with this landing.

## Production files

- `trainworld/sim/src/track/wasm/slot_price.rs#price_slots`
- `trainworld/sim/src/track/wasm/stop_edit_tests.rs`
