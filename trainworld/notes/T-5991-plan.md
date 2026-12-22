# T-5991 plan: one in-zone mode choice, the trip explorer included

**Plan check 12-22 (notes/T-5991-check.md): pass with one fix:** `trainworld/sim/src/demand/api.rs` is a production file too (`want` and `ferry` need `pub(crate)` for trip.rs).

Written 12-22 from master's code, read only. Nothing was run, so every figure below is read from code or marked as a guess. Paths in the text are under `trainworld/sim/src/demand/` unless they start with `docs/` or `app/`.

**Say first**
- **All four copies are still on master:**
  - the commute loop: `kernel/mode.rs`, `mode_choice_with`
  - the outings: `everyday.rs`, `EverydayApi::pass`
  - the explorer's commute: `trip.rs`, `pair_choice`
  - the explorer's outings: `trip.rs`, `everyday_choice`
- **After this there are two:** one plain function for outings and both explorer answers, and the commute loop's 8-at-a-time version, held to it by test.
- **One corner stays different between commutes and outings.** It concerns ferry fans where the walking rule refuses most of their station pairs (disagreement 1). Making outings follow the commute loop there would move game figures, so each keeps its own rule and the explorer follows whichever it is showing.
- **Goals:** none is made less true.

## Simplest model and invariant
- **Invariant:** for one pair of places inside a zone, the train, walk and car shares, and each station pair's part of the riders, come from one function. The outings and both explorer answers call it.
- Whatever differs between a commute and an outing is an input: distance, band, walk cost, walks at each end, car weight, fan costs and fan share.
- **Why nothing simpler works:**
  - Adding fans to both explorer copies keeps the copies, which is how they drifted.
  - Outings can't use the commute loop. It works on whole rows of destinations; outings are scattered sampled pairs with their own distances.
  - The commute loop can't call the plain function without losing its 8 lanes.
- **Track rule rows:** 0 added, 0 removed. This is not track code.

## Where the copies disagree
1. **Fans whose station pairs are mostly refused.** Where the walking rule refuses over half the fans' weight but not over half of everyone's, the commute loop has fans choose as everyone does (a rounding guard). Outings don't.
   - Pick: one yes/no input, on for the explorer's commutes, off for outings.
   - Turning it on for outings would lower rail near ferries. The most it could move is those pairs' fans, 15% of their trips or 7.5% for airport and medical. The size is unmeasured. The NYC figure diff on a save with ferries would show it.
2. **Trips home.** `CommuteFans` drops a ferry way whose trip home ends at a station nobody searched to. Outings use `FanCosts` as is. Each explorer answer uses its own layer's fan costs.
3. **Where the numbers come from.** Commutes take band, ride and walk cost from the two zones; outings take them from the pair's mean distance. These are inputs.
4. **Order of adding.** `pair_choice` sums by exit station first, the outings by entry station first. The shared function keeps the outings' order, so only the explorer's commute answer moves, in its last digits.

## What changes
- **`kernel/choice.rs` (new)**
  - `in_zone_choice` (new) holds the middle of `EverydayApi::pass`, moved with its expressions and order unchanged: station pair weights, walking rule and sliver, fans' sum, rail cost, the walk tier, and the share at today's fare and at the slightly higher one.
  - `ChoiceIn` (new) is its input. `ChoiceOut` (new) holds the shares and sums. `ChoiceBuf` (new) holds the reused lists.
  - One helper gives a station pair's share of the riders, for the explorer.
- **`kernel.rs`:** declare and re-export the module.
- **`everyday.rs`**
  - `pass` fills the input, calls the function, and keeps only the loading.
  - Its list of searched stations moves to `searched_ends` (new), which the explorer reads too.
  - `TripInputs` gains the ferry lines, the purpose's fan share and that list.
- **`trip.rs`**
  - `pair_choice` and `everyday_choice` become two short input builders and one `choice` (new).
  - `explain` builds the fan costs once per answer and uses them for all three of its calls (subzones, cells, limits lifted).
  - While a ferry line exists, it also searches towards the ferry ports, but only those the solve itself searches. Otherwise it would offer ferry ways the game never had.
  - The shown effective time stays the ordinary rider's.
- **`kernel/fans.rs`:** `CommuteFans::new` takes "was this station searched to" as an argument. The pass gives what it uses now, the explorer gives the commutes' own list. This saves searching the home stations on every click.
- **`kernel/mode.rs`:** `walk_kept` goes, and two comments name the new function. The loop is untouched.
- **Docs**
  - `docs/demand-mode.md`: drop "the trip explorer shows an ordinary rider"; say that the routes listed are still an ordinary rider's.
  - `docs/demand-kernel.md`, `docs/demand-views.md`, `docs/code-map.md`: the new function's name, and the extra port searches.

## Readers, from a search
| Thing | Readers (file:line) | Owner after |
|---|---|---|
| `pair_choice` | trip.rs:828, :871; trip/tests.rs:190, :255, :271, :273, :487; comments mode.rs:250, :793; docs/demand-kernel.md:408, docs/demand-views.md:85 | `in_zone_choice` |
| `everyday_choice` | trip.rs:829, :872; trip/tests.rs:133; docs/demand-views.md:95 | `in_zone_choice` |
| `walk_kept` | trip.rs:180; kernel/tests.rs:2390, :2395; docs/demand-kernel.md:460 | deleted |
| `TripInputs`, `trip_inputs` | trip.rs:21, :262, :872, :1018, :1037; everyday.rs:988, :1011, :1025; trip/tests.rs:126, :130 | everyday.rs |
| `FanCosts` | everyday.rs:785, :1321; fans.rs:14-191; api/tests.rs:1931; kernel/tests.rs:824, :830 | fans.rs |
| `CommuteFans` | api/pass.rs:80; mode.rs:309, :315, :325; api/tests.rs:1828, :1838, :1932 | fans.rs |
| `tier_choice` | trip.rs:225, :355; everyday.rs:1495-1496; checks/ceiling/t1056_ceiling.rs:74 | kernel.rs, unchanged |
| `ratio_mix` | trip.rs:357; everyday.rs:1500; kernel.rs:809; trip/tests.rs:281 | kernel.rs, unchanged |
| `bound_share` | trip.rs:221, :355; everyday.rs:1492; intercity.rs:911; intercity/pass.rs:577, :655; intercity/t2216.rs:175 | kernel.rs, unchanged |
| The answer's numbers | app/src/workers/demandWorkerQuery.ts:339; app/src/game/trip.ts:224-248 | layout unchanged, no app edit |

## Deletes
- `trip.rs`: the bodies of `pair_choice` (about 126 lines) and `everyday_choice` (about 124)
- `kernel/mode.rs`: `walk_kept` (about 21)
- `everyday.rs`: the choice inside `pass` (about 135)
- Guess: about 400 lines out, 330-360 in with tests, so **40 to 70 fewer**. No old path is kept and no follow-up is needed.

## What the player will see
- **Staten Island to Lower Manhattan, with a ferry line built.** The trip panel's per-period hovers now give the chance of an ordinary rider only. The game had already counted some riders as ferry fans: 15% on outings, 7.5% on commutes, airport and medical trips. After this the hovers include them.
- Transit can rise by at most 15 points on an outing and 7.5 on a commute, with driving and walking down by the same. The builder reports one real before and after.
- The same goes for the "Counted with the homes and places near here" note, and for the headline when the game counts no trips between the two places. When it does count some, the headline already includes fans and does not move.
- Trips with no ferry way keep their numbers. Riders, fares, income and line figures do not change. There is no new text. One raw changelog item (a fix).

## Not asked for (out of the build until Anita says yes)
- Should the trip panel list the ferry fans' boat ride as its own route? The list follows an ordinary rider, so the boat can be missing from it even though the chances now include fans. Guess: 40 more lines.

## T-5992 (trips across a zone line)
Do not share the function now.
- Those trips have no station walks per place, no walking rule, no fans, no free or paid parking split, and use finer number precision. Using this function would change their figures.
- Its own fix lowers rail on short cross-line walks, which is a figure change for world data to approve.
- It stays its own small task: one shared function for the two cross-line copies.

## Edit time and derived state
- **Edits and previews:** no new work. The solve does the same steps in the same order.
- **A trip click:** one extra search per ferry port and period, plus one pass over the outings' pairs, only while a ferry line exists.
- **Derived state: none.** Fan costs are made for one answer and dropped.

## Speed, counted as work
- `in_zone_choice` is inlined, uses lists that live outside the pair loop, and allocates nothing per pair. Every exp is still taken and then kept or zeroed, because the branch made loading 8% slower.
- **Count:** a temporary test-only counter of exp and log calls in the outings pass, read before the first edit and again after. The two must be equal. Remove it before reporting.
- `edit-work.mjs` can't count this: it reads only the track module. The counter also can't see a lost inline, so the builder confirms the scratch lists are made once per pass.

## Tests, fixtures and done command
- **Before the first edit:** a one-off ignored test writes the outings' figures as raw bits: loads, purpose parts, pair chances and summary with its milliseconds zeroed. Cover free flow and one crowded round, with and without ferries, and with school pupils. Run it again at the end in the same tree. **Stop rule: any byte differs.** Delete it before reporting.
- **Tests must show:**
  - `everyday_choice_reproduces_the_pass`: still true, and also with a ferry line, for a purpose with each fan share.
  - `pair_choice_reproduces_mode_choice`: still true, and also with a ferry line, where origins and station pairs (ordinary plus fans') add up to the loop's.
  - Some fans really switch in both, so the test can't pass on nothing.
  - A port no trip ends at gives the explorer's commute no ferry way.
  - `walk_kept`'s two cases (a refused pair, a sliver let be) hold on `in_zone_choice`.
- **Fixtures:** `small` and `small_everyday_with` in `trip/tests.rs` with `set_ferry`. For the port, copy `commute_fans_go_back_by_stations_searched_to` in `api/tests.rs`. If one doesn't reproduce in 2 runs, stop and report the shape you need.
- **Real place:** read the Staten Island trip through the setup of the ignored `ferry_fans_real_cost` test, before and after. If its network has no ferry there, report that and use the ferry it does have.
- **Done:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`
  - `node trainworld/checks/gates.mjs --change refactor`
- **Budget row:** "Trip figures, sim". At landing the orchestrator runs the full suite and the NYC figure diff, expected identical.
- **Not checked:** each command against `worker_allowlist.py`, and whether an open tree holds these files (the handoff file names none).

## Found while planning, not changed
The search tables are shared between commutes and outings. By reading, a ferry port only commutes search to could give outings a ferry way depending on which ran first. This would be rare and is on master today. It is worth its own task if a test reproduces it.

## Production files
- trainworld/sim/src/demand/api.rs#want#ferry
- `trainworld/sim/src/demand/kernel/choice.rs#*` (new)
- `trainworld/sim/src/demand/kernel.rs#choice` (new module line and re-export)
- `trainworld/sim/src/demand/kernel/mode.rs#walk_kept#walk_ok#mode_choice_with` (the last two: comments only)
- `trainworld/sim/src/demand/kernel/fans.rs#new`
- `trainworld/sim/src/demand/kernel/tests.rs#the_walking_rule_reads_the_real_minutes_between_stations`
- `trainworld/sim/src/demand/api/pass.rs#pass`
- `trainworld/sim/src/demand/api/tests.rs#commute_fans_are_the_mix_of_two_choices#commute_fans_go_back_by_stations_searched_to`
- `trainworld/sim/src/demand/everyday.rs#pass#TripInputs#trip_inputs#searched_ends` (last one new)
- `trainworld/sim/src/demand/trip.rs#PairChoice#pair_choice#everyday_choice#choice#explain` (`choice` new)
- `trainworld/sim/src/demand/trip/tests.rs#everyday_choice_reproduces_the_pass#reproduces_the_pass#pair_choice_reproduces_mode_choice#a_train_slower_than_walking_gets_no_riders_and_a_quicker_one_all#trip_real_network`
- `trainworld/docs/demand-mode.md`
- `trainworld/docs/demand-kernel.md`
- `trainworld/docs/demand-views.md`
- `trainworld/docs/code-map.md`

## Estimate
- **About 90 minutes, one Claude Opus builder, one landing.** Similar finished tasks: T-5990 77 min (+282/-142), T-6041 94 min (+218/-153), T-5677 77 min (+124/-143).
- **If it runs over:** land the outings and the explorer's outings first, with ferries. The explorer's commute and `walk_kept` then become a second task of about 40 minutes, a guess.

VERDICT: simplest
