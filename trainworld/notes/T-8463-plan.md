# T-8463: a place a waypoint could take is priced over new crossovers once a click

Small. Safe for 0.6 if the last sim round has room, after T-8366. No answer changes, no rule, no save field. By the planner, 12-31, rewritten 01-01 after
`T-8463-check.md`: only the crossover prices are kept now, direct trips are searched as today. `wasm/vias.rs` is the same on 88baadf90.

**What a player sees.** Shift+hover or Shift+click on some track beside a long running line, where no trip can be built, keeps the answer waiting for many seconds. The line
then gets a waypoint it can't reach and stops running, as it should.

**Cause, wider than the task says.** Pricing finds a trip over new crossovers, and building it then fails. `try_places` (`wasm/stop_places.rs:874-895`) asks for the next
best place, up to 8 (`STOP_PLACES_MAX`), and its `next` (`wasm/vias.rs:96`) runs all of `price_vias` (`wasm/vias.rs:399`) again for every place but those tried.
A failed try leaves the network as it was (the check agrees), so each crossover price comes out the same.

**The count** (player-big.save, one hover, Auto-build on; WASM built 23:38 on 12-31, after c44739298). Two spots no trip can be built to: line 193 (30 stops, piece 4187, 58
places) and line 15 (40 stops, piece 2114, 78 places). Work is instructions run, over the hover and the click after it.

| | line 193 | line 15 |
|---|---|---|
| crossover searches: today, and under either way of keeping | 463, 85 | 624, 106 |
| direct searches: today, and if only crossover prices are kept | 475, 475 | 657, 657 |
| direct searches if what the raw search proves is kept too (the check's rule) | 80 | 104 |
| share of the work: crossover, direct, tries, floors | 84, 6, 8, 2% | 89, 6, 4, 1% |
| work saved, keeping crossover prices only (worked out) | 67% | 73% |
| work saved, the check's rule as well (worked out) | 72% | 78% |

The direct searches are many but cheap: most stop at twice the least estimate. Keeping them too needs four conditions on limits and waiting trips, for 5 points more. Not worth it.
With Auto-build off, line 193 is much the same (463 crossover and 467 direct searches, 82 and 7% of the work). Five lines were looked at, a few spots each, so how
common such spots are is not known.

**The rule.** In one click, what a place was found to cost over new crossovers holds until the click is over.

## Change, all in `wasm/vias.rs`
1. `put_via_in` makes one empty list for the call, place to crossover price (keeps the return run or not, and its cost; or that there is none), and hands it through
   `via_slot` to the loop over `ViaCrossoverAsk` in `price_vias`. It isn't in `StopMemo` or the save. (`next` is an `Fn`, so a `RefCell`.)
2. That loop takes a place's price from the list, or searches and puts it there. Never for a pause: `hover.step` gave None, and the function returns as today.
3. Nothing else: floors, `near`, the direct searches and the picking (ties, `keeps_back`, `last`) run as today over the places left.

**Why it is safe.** The crossover search takes no limit (`propose_cycle`), so its answer depends on the line, the place and the network only. None of the check's three
faults can arise: they are all about direct trips found under one limit and used under another.

**Hover.** The list starts empty on every look and the first pricing meets each place once, so it never skips a step there. Later pricings run after
`waits_before_trial` has closed the steps.

**The click after a hover** has the hover's first pick (`StopMemo::via`) but not its prices, so it prices the places left once itself: 84 and 105 crossover searches.

**From the check.** *Missing* (`Bound::Off` in `Bound::Check` must not use the kept prices): no longer applies, since both modes are about direct searches and those keep nothing. The
"stale waypoint pick" comparison (`vias.rs:63`) does get an empty list of its own. *More than needed* (the other run's prices kept apart): dropped. Its places differ by run.

**Left as it is:** the first pricing looks at every place, 58 and 78 here, not "a few" as the task's goal says. Change the goal to: each place is priced over new
crossovers once a click.

**Stops:** `next` for a stop click prices all its places again too (`pick_best_runs`, `best_runs`, through `choose_slots`) [read, not counted]. Those searches do take
limits, so this change can't be copied there. Count first, and file it only if a player's stop click shows it.

## Tests
One new test beside `t7727_a_waypoint_takes_a_place_it_can_build`: `detour_line()` with Auto-build on and a free click (no row), on a spot with no direct trip, every
place refused (`REFUSE_PLACES`). The proposals in `take_search_counts` are no more than one pricing of all places makes, and the line and its waypoint are as today. In
`Bound::Check`, a kept price is compared with a fresh search. `t7618_a_waypoint_click_builds_what_its_hover_showed` covers hover against click. No changed expected
results are approved.

**Checks:** module tests, `check`, gates, WASM, `edit-work.mjs <tree> --saves typical`, then `--saves big`. Its steps don't click such a spot, so also count one hover each at the two
pieces above (slot 0, half way along): crossover searches 85 and 106. Sonnet can build it (about 25 minutes), with an Opus review. Full Rust is the
landing's. Changelog: "fixed a long wait when you add a waypoint a train can't get to".

## Production files
- `trainworld/sim/src/track/wasm/vias.rs`
- `trainworld/sim/src/track/wasm/vias_tests.rs`
