# T-7805: pointing a waypoint at track the line doesn't use is quick

Written 2026-12-26 by the track lead. Read on master d3d97cded; one probe run (big save loaded, `artifacts/trainworld/scratch/t7497/joinvia.mjs`, which walks the track without asking which way trains go). Check: `T-7805-check.md`, pass with one fix, taken in. One landing, Claude Opus, about 60 min. **After T-7777 landing 2** (makes `cut_off`) **and T-7727 landing 2** (rewrites the answers of `via_slot`).

## Judged again with T-7781 on master (track lead, 12-28; by reading, nothing run)

**Still needed, and after T-8115.** T-7781 changed who asks `via_slot`, not how it searches: `price_vias` still prices new crossovers for every place without a floor or a limit (`best3`), and nothing asks `cut_off` for a waypoint's track.
T-8115 is being built in the same two functions. It bounds the existing-track search first (twice the least time), then crossovers, then existing track without a limit. It leaves the crossover search and track joined to nothing as they are.

What changes in this plan, for the builder:

1. **Count first, on master with T-8115 in**: 227 on 5248, each step apart. 35 on 4075 is joined to nothing and still needs `cut_off`; never run it on master.
2. "The change", item 1, follows T-8115's order: ask `cut_off` with new crossovers before anything is priced (no: T-7727 landing 2's answer at once), and on existing track alone only before the last search without a limit (no: skip it).
   `cut_off` has its `with` now, and starts from a `RunStop`; it still needs a start from a piece's track.
3. "The change", item 2, is about the crossover step only: floors, cheapest first, and the best trip so far as its limit, inside the steps T-8115 leaves.
4. The limits under "Done" are against master in the same run, so master with T-8115 in. If 227 on 5248 is under about 2 s there already, item 2 is dropped and only `cut_off` is built.

A short check of these four points before the build. T-8115's own follow-up (an estimate that knows which way trains go) is not part of this.

## Does T-7777 landing 2 cover it? Half, so it stays a task of its own

| Spot | Joined to the line? | What answers it |
|---|---|---|
| line 35, piece 4075 (no answer in an hour) | **no**: 22 pieces on their own | `cut_off`, at once, if `via_slot` asks it |
| line 227, piece 5248 (459 G, about 57 s) | **yes**, 16 pieces away. The waypoint goes in, over new crossovers | not `cut_off`: there is a way. The places are priced without a limit |

T-7777 landing 2 asks `cut_off` in `best_runs`, which is stops only. It can't fold in there: `via_slot` belongs to T-7727 landing 2 until that is in.

## Cause, read

`via_slot` (`wasm/vias.rs`) prices in two passes.
1. **Existing track.** It has floors and a limit, but where no place works the limit goes up twice (60 s, 600 s, none) and then every place is searched to its end. `broken_hop`, which proves early that no trip closes, leaves waypoints out.
2. **New crossovers.** `propose_cycle` for every place, in list order, with no floor and no limit. Stops don't do that: `price_slots` gives `propose_cycle_under` the best trip so far.

How the 459 G divides between the two isn't known.

## The rule

**No place is searched when no place can work, or when its least possible time is over the best trip found. The same for both passes, and for stops and waypoints.** The answers don't change.

## The change

1. **Ask `cut_off` for the waypoint's track**, for both runs together: can trains come from any stop of the line onto this track, and go on from it to any stop. Two questions, each only where its pass would run: before pass 1 on existing track alone (no: skip pass 1), before pass 2 with new crossovers (no: straight to T-7727 landing 2's answer for "no way at all"). T-7777 landing 2 gives `cut_off` its `with: Option<&Candidates>`, as `broken_hop` has. Here it also gets a second place to start from beside a station's arrivals: a piece's track, in the directions its trains may run.
   It may only err towards "there may be a way", as written there.
2. **One loop for both passes.** Pass 1's loop (cheapest floor first, stop when the floor is over the best, ties to the earlier place, a trip that keeps the way back before one that doesn't) takes its pricing step as an argument. Pass 2 gives it `propose_cycle_under` with the limit, and floors worked out on the same input it prices (`without_plats`). `cycle_floor` already holds over new crossovers (its own comment, `net/aims.rs`). `best3` and its loop go.
3. Nothing about where a waypoint may go, what is built or what is said changes. No strings, no rule rows.

About 30 lines out, 45 in.

## Production files

- trainworld/sim/src/track/wasm/vias.rs#via_slot
- trainworld/sim/src/track/net/cycle.rs#cut_off
- trainworld/sim/src/track/wasm/vias_tests.rs#t7618_a_waypoint_click_builds_what_its_hover_showed
- trainworld/changelog/next.json

## Checks

- **First, before coding**: count line 227 on 5248 with each pass timed apart (a temporary counter, taken out). If pass 1 is most of it and its `cut_off` says "may be", item 2 won't help enough: stop and report the two counts.
- `Bound::Check` compares pass 2 with and without the limit too, as it does pass 1, and prices every place where `cut_off` says no and asserts that none works. That runs in every waypoint test of the suite.
- `t7618_a_waypoint_click_builds_what_its_hover_showed` gains a waypoint on track joined to nothing: hover and click agree, and the answer is T-7727 landing 2's.
- `agent_cargo.py test --full`, `track-rules.mjs`, `agent_cargo.py wasm`, then a copy of `artifacts/trainworld/scratch/t7777/hover2.mjs` with the tree's path in it: the four spots on the lines' own way, 227 on 5248, 35 on 4075, tree against master. Never run 4075 on master. The hover's answer, the waypoint's place and both ways are the same on the first five.
- `edit-work.mjs <tree> --saves typical`, then `--saves big`: no step does more work.
- Changelog, one item: `tools/changelog.py add "pointing a waypoint at track a line doesn't use no longer takes up to a minute on huge saves" --area performance --task T-7805` (check the area's name in `AREAS`).

**Done**, against master in the same run: 227 on 5248 does at most 1/28 of master's work (459 G on 12-25, so about 16 G or 2 s), and 35 on 4075, which can't be run on master, at most twice the tree's own hover in the middle of line 35. **Stop** if any answer changes, if one of the four spots on the line's own way does over 10% more work, or if either spot misses its limit with both items in: report the counts, and land what is there if the answers are the same.
