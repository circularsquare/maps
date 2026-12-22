# T-5992 plan: one choice of train, walk or car across a zone line

**Call made mid-build, 12-22 03:49 (orchestrator, to t5992):** Review findings in C:\Users\anita\projects\maps\artifacts\trainworld\review\t5992-T-5992-code-written-20261222034354656009-neon.md. Check each against the code, fix the real ones and name the others.

**Call made mid-build, 12-22 03:49 (orchestrator, to t5992):** Both findings hold up on my reading; fix them (guard the tiered branch below 0.9 and add the dear car case to the test), then go straight on with the closing steps: rebase, the named demand tests, test --full --demand, WASM if the gates want it, gates --change fix. End with Fate: done and an archive outcome under 60 words. The New York comparison is mine.

**Call made mid-build, 12-22 03:49 (orchestrator, answering t5992's question 1):** Yes, A: add the condition share < 1 - walk_tier, with the dear car case in the test (a school outing at 400 perceived minutes and shares of 0.90, 0.95 and 1.0 gives its stored share back). It carries out the plan's invariant, so it is no change of rule. Then the closing steps as in my earlier message. Question: "T-5992 review finding 1: may walk_for_no_rail take the over-800 m answer only when the stored share is under 0.9? The plan says: divide the tenth out, and if the walk found is past tier_cost, that is the answer. A share of 0.9 or more cannot have the tenth off, but dividing gives 1 or more, which is clamped, and with a car over about 349 perceived minutes the walk found lands past 800 m, so the tenth is taken off wrongly. The review says a school outing (car counted twice) across a car ferry could reach that. Options: (A) add the condition share < 1 - walk_tier beside far > tier_cost, plus a d"

**Call made mid-build, 12-22 03:50 (orchestrator, answering t5992's question 2):** You're right on both; go with your two corrections. (1) share <= 1 - walk_tier, with a short comment on why equality counts (the pack rounds shares to four places). (2) Drop my 0.95 case: no single walk gives it, and sending that gap to the 800 m walk is what the plan says. Test 0.9 and 1.0 giving their share back at a dear car, and a share in the gap landing on tier_cost. No more questions needed on this finding unless an existing expected result would change. Question: "T-5992, two corrections to the finding 1 fix before I write it. (1) Strict < breaks real walks: at a car of 400 or more, any walk just over 800 m has a share of 0.9 to four decimals, and market_zones.py line 671 rounds to four, so the pack stores exactly 0.9. With < it falls to the under-800 m branch and comes back as 1.0. I would write share <= 1 - walk_tier (both are the same f32). (2) The test you gave cannot hold for 0.95: at a car of 400 one walk gives either at most 0.9 (over 800 m) or at least 0.99999 (under), so no walk gives 0.95 back. It is a mix of walks, and the plan sends that gap"

**Fix from its check (notes/T-5992-check.md):** the new test `outings_across_a_line_choose_as_commutes_do` carries a comment citing `docs/zones.md "4a. Everyday outings across a zone line (T-1163)"` (check the heading's exact words), or the gates refuse it. Gates run with `--change fix`.

Written 12-22 from master, and from tree `t5991` for `kernel/choice.rs` and its notes. Paths in the text are under `trainworld/sim/src/demand/` unless they start with `docs/`. Figures are worked by hand or marked as guesses.

**Say first**
- **The fault is real but small.** It touches outings across a zone line, only where people would walk over 800 m, and it always gives rail too much.
- **The fold is the main gain:** two copies of the choice become one, on the same core the in-zone trips use.
- **One landing, one Opus builder.** It starts after T-5991 lands.
- **Goals:** none is made less true. Nothing differs from what the task asks.

## The fault, by reading
- `cross.rs` `no_rail` stores each outing pair's walk share with no rail. It uses `Params::walk_no_rail`, which has already taken off the tenth who never walk far.
- `intercity/setup.rs:249-250` turns that share w into a weight, w / (1 - w), as if everyone could walk.
- `intercity/pass.rs:658` uses that weight with no tenth taken off. Commutes (`pass.rs:574-585`) start from the full weight and take the tenth off once.
- **Example:** a 1 km walk (19.5 perceived minutes), a car at 35, a train at 25.

  | | Stored share | Walk | Rail |
  |---|---|---|---|
  | Commute rule | not used | 50.3% | 36.4% |
  | Outing today | 74.2% | 43.7% | 41.3% |

- **Size by stored share,** with train and car costing the same and the walk over 800 m:

  | Walk share with no rail | Outing's rail is too high by |
  |---|---|
  | 20% | 0.2% |
  | 50% | 2% |
  | 70% | 8% |

- **The data has the tenth in it.** The unit file with New York is from 12-19, and the oldest I could read is from 12-07. The rule dates from 11-20. `docs/demand-mode.md` still says "only once those are rebuilt", which is out of date.
- `notes/demand-simplification.md` warns that taking the tenth off again would double it. That is true of adding it alone, so this plan divides it out first.

## Simplest model and invariant
- **Invariant:** a pair across a zone line holds one walk cost, and its rail share comes from one function on that cost, whoever makes the trip.
- **A commute's walk** is the walk between the zones' centres, as now.
- **An outing's walk** is the one walk whose share with no rail is the stored share. In-zone commutes already do this (`Gravity::set_walk_fine`), including taking the tenth by that one walk.
- The choice is then `Params::tier_choice`, or `Params::bound_share` between two lands. `in_zone_choice` calls the same two.
- **Why nothing simpler works:**
  - Fixing only the outings' formula keeps two copies.
  - Using the centre distance for outings too would lose nearly all their walking, because 6 km zones' centres are usually 6 km apart. Rail would rise.
- **Track rule rows:** 0 added, 0 removed. This is not track code.

## Why not `in_zone_choice` itself

| Difference | Needed? |
|---|---|
| Station costs come one destination at a time, with no station-by-station table | Yes, memory (T-1545) |
| Up to 8 weighted stations per 6 km zone, summed in finer precision | Yes, the zones are bigger |
| Fares weighed by the home country | Yes |
| No ferry fans | It is the written rule; adding them is a demand change |
| No walking rule | Decided in T-4721 |
| Parking is one mean cost | Yes, the pack stores only the mean |
| Its own walk-and-tenth formula | **No, this goes** |

**The trip explorer has no copy of the choice across a line.** `market_trip.rs` reads the solve's stored shares (`c_frac`, `e_frac`), so it follows by itself. It does have two copies of the step that spreads riders over station pairs, and those fold here.

## What changes
- **`kernel.rs`**
  - `walk_for_share` (new): the walk cost whose share against a car is a given share, before the tenth. It is the expression now inside `set_walk_fine`, moved unchanged.
  - `walk_for_no_rail` (new): the same for a share with the tenth taken off.
    - It divides the tenth out. If the walk found is past `tier_cost`, that is the answer.
    - Otherwise it uses the share as it stands, with the walk at most `tier_cost`.
    - A share of 0 gives `NO_WALK`.
- **`kernel/gravity.rs`** `set_walk_fine` calls `walk_for_share`.
- **`intercity.rs`**
  - `LineTrip` (new) holds car, walk cost, band, ride and apart. `CPair` and `EPairOn` each hold one, beside their own index.
  - `walk_e` and `tiered` go. By field sizes, a pair takes no more memory.
- **`intercity/costs.rs`:** `walk_odds` goes. `LineTrip` gets three functions:
  - `new`: the drive, parking, crossing, band and walk, now written twice in `set_served`.
  - `theta`: the station choice's scale, now written four times.
  - `rail_share`: the choice. It takes the purpose's weight on the car (`car_mul`) and goes straight to `ratio_share` where there is no walk.
- **`intercity/setup.rs`** `set_served` builds both kinds through `LineTrip::new`. An outing's walk is worked out against its weighted car.
- **`intercity/pass.rs`** `pass_window`: both `share_at` closures become calls to `rail_share`.
- **`intercity/market_trip.rs`** `market_trip_w`: one closure spreads a pair's rail riders over station pairs, for outings and commutes.
- **Docs:** listed under Production files. `docs/demand-plain.md` needs no change, since none of its lines states this rule.

## Readers, from a search

| Thing | Readers (file:line) | Owner after |
|---|---|---|
| `walk_e`, `tiered` | intercity.rs:1247, :1249, :1275; setup.rs:228, :229, :250; pass.rs:574, :580, :584, :658; intercity/tests.rs:3091 | deleted |
| `walk_odds` | costs.rs:118; setup.rs:228; intercity/tests.rs:3092; docs/regional.md:280 | deleted |
| `.car` | pass.rs:559, :577, :579, :583, :637, :650; market_trip.rs:430, :462; intercity/tests.rs:3081, :3090, :3092 | `LineTrip` |
| `.band` | pass.rs:559, :637; market_trip.rs:430, :462 | `LineTrip::theta` |
| `.ride` | pass.rs:116, :121, :145, :155, :561, :639; setup.rs:560, :573; market_trip.rs:429, :461 | `LineTrip` |
| `.apart` | pass.rs:576, :654; selection.rs:1227, :1262; t2216.rs:140, :141, :146, :159, :160, :297 | `LineTrip` |
| `local_drive` | costs.rs:111; setup.rs:223, :247 | `LineTrip::new` |
| `EPair::walk` (stored share) | build.rs:625, :678; exports.rs:212; market_trip.rs:423; pass.rs:665; selection.rs:752, :769, :1043, :1056, :1072, :1077, :1551, :1564; setup.rs:128, :249 | unchanged; only setup.rs:249 is edited |
| `tier_choice` | everyday.rs and trip.rs, through choice.rs:240-241; checks/ceiling/t1056_ceiling.rs:74 | kernel.rs, unchanged; gains `rail_share` |
| `CPair`, `EPairOn` sizes | mem.rs:63, :78, :79 | read by size, no edit |

## Deletes
- `intercity/costs.rs`: `walk_odds`
- `intercity.rs`: the fields `walk_e` and `tiered`, and the shared fields written twice
- `intercity/pass.rs`: both `share_at` bodies
- `intercity/setup.rs`: the second copy of the drive, car and band
- `intercity/market_trip.rs`: the second station-pair block and `weigh_c`
- **Expected:** 15 to 25 fewer lines of sim code outside tests, a guess. Tests grow by about 10.
- **Stop rule:** if sim/ as a whole, tests included, doesn't end with fewer lines than master, stop and report the count.
- Saves hold none of this. No old path is kept.

## What the player will see
Nothing they could notice. On short errands and visits across a zone line, a few riders move from the train to walking or driving. The trip panel and bubbles follow the solve. There is no new text and no changelog item (too small to describe).

## Not asked for
Nothing is added. One idea, out of the build: should ferry fans count on trips across a zone line too? Today a ferry between two zones gets none.

## Figures: which way, and what to compare
- **Outings across a line:** rail falls. It shows most where one built-up area is split by a line and driving is dear (Guangzhou and Foshan), and at small pieces of one zone inside another.
- **Commutes across a line:** the same to the last digits, because the exp is now the shared fast one.
- **Trips inside a zone, and longer trips:** no change of their own. Crowding can carry a trace across.
- **New York, a guess:** in T-4721's run, outings across lines were 3,525 of 13.9 million rail trips a day. Even a 2% fall is about 70 trips, under 0.001% of the total.
- **At landing** the orchestrator runs `agent_cargo.py figures --zones nyc --save <bytes> --rounds 3 --lines FILE` on master and the tree, on the same save bytes, and compares:
  - total rail trips
  - the market's outings by rail: should fall
  - the market's commutes by rail: should hold
  - the lines that move most: look first at Metro-North's New Haven line and its Waterbury and Danbury branches
- **This is not a new complicating factor.** It applies a rule outings already have.

## Edit time, speed and derived state
- **Edits and previews:** no new scan. `set_served` does the same one pass over the pairs, only when stations or access change.
- **Exp calls per pair, per calculation:**

  | Pair | Before | After |
  |---|---|---|
  | Commute with a walk | 2 full | 4 fast |
  | Outing with a walk | 2 full | 4 fast |
  | Outing with no walk | 2 full | 0 |
  | Commute with no walk, or two lands | 0 | 0 |

- No logs are added per calculation. At setup a commute loses 1 exp, and an outing with a walk gains 1 or 2 logs.
- **No slower, by reading:** each pair already takes one full exp per station pair, up to 64, plus a log per home station. The fast exp is a short polynomial. The total call count depends on how many pairs have a walk, which I have not counted.
- **Derived state: none new.** The walk cost sits where the walk weight sat and is made at the same moment.

## Tests, fixtures and done command
- **New: `outings_across_a_line_choose_as_commutes_do`** (`intercity/tests.rs`). Give an outing the share `walk_no_rail` makes of a commute's walk. Its rail share must equal the commute's, for walks under and over 800 m, cheap and dear cars, and several train costs. It must include the example above, which master's formula fails (41.3% against 36.4%).
- **Changed, approved here: `commutes_and_outings_across_a_zone_line_take_the_local_car`.**
  - Old: the commute's `walk_e` and `tiered`, and `walk_odds` past the reach.
  - New: the commute's walk cost by hand, `NO_WALK` past the reach, and the outing's walk giving back its stored 10%.
- **Must pass with no change to what they expect:** `everyday_pairs_across_a_zone_line`, `school_outings_weigh_the_car_twice`, `everyday_pairs_by_purpose_in_selections_and_the_explorer`, everything in `t2216.rs` and the kernel's fine-walk tests. Only field paths may change.
- **Stop rule:** any other expected result that would have to change.
- **Fixture:** the two-place pack in the changed test, and `with_everyday` in the same file. If a shape doesn't reproduce in 2 runs, stop and report the shape you need.
- **Done:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`
  - `node trainworld/checks/gates.mjs --change fix`
- **Budget row:** "Trip figures, sim". No game checks or benchmarks in the tree. The full suite runs at landing.
- **Not checked:** these commands against `worker_allowlist.py`, and whether an open tree holds these files (the handoff names none).

## Left alone
- **T-5991's ferry port gap.** Outings' fans can use a port only commutes searched to. The fix is one argument in `everyday.rs` and moves figures inside zones, so this change doesn't close it for free.
- **One walk for a whole pair.** It stands for the mean of many cells' walks, so pairs with mixed walks can still be slightly off. In-zone commutes have the same approximation. It gets one line in DECISIONS.md.
- **The two loading loops in `pass_window`** are near copies too. They are the busiest code here and fit better after T-5993's shared layout.

## Production files
- `trainworld/sim/src/demand/kernel.rs#walk_for_share#walk_for_no_rail` (both new)
- `trainworld/sim/src/demand/kernel/gravity.rs#set_walk_fine`
- `trainworld/sim/src/demand/intercity.rs#LineTrip#CPair#EPairOn` (`LineTrip` new)
- `trainworld/sim/src/demand/intercity/costs.rs#walk_odds#new#theta#rail_share` (last three new)
- `trainworld/sim/src/demand/intercity/setup.rs#set_served#set_st_pattern`
- `trainworld/sim/src/demand/intercity/pass.rs#pass_window`
- `trainworld/sim/src/demand/intercity/market_trip.rs#market_trip_w`
- `trainworld/sim/src/demand/intercity/selection.rs#*` (field paths at :1227 and :1262 only)
- `trainworld/sim/src/demand/intercity/t2216.rs#island_pairs_ride_by_the_bound_and_every_other_pair_as_before#zones_off_their_main_land_ride_by_the_bound` (field paths only)
- `trainworld/sim/src/demand/intercity/tests.rs#commutes_and_outings_across_a_zone_line_take_the_local_car#outings_across_a_line_choose_as_commutes_do` (last one new)
- `trainworld/docs/regional.md` (5.1: the function's name, and that outings choose the same way)
- `trainworld/docs/zones.md` (4a: the walk; 4: its "`asc_rail` 0.4 plus the country's" is out of date, it is 0)
- `trainworld/docs/demand-mode.md` (the "only once those are rebuilt" sentence)
- `trainworld/docs/demand-worldwide.md` ("Everyday outings across zone lines": the walk and the tenth)
- `trainworld/DECISIONS.md` (one line)
- `trainworld/notes/demand-simplification.md` (the T-5992 lines)

## Estimate
- **About 75 minutes, one Claude Opus builder, one landing.** T-6041's run took 81 minutes and T-5990's 42. T-5991's took 148, but it had two fan rules and a review finding to settle.
- **If it runs over:** leave out the `market_trip.rs` fold, about 10 minutes, and report the line count without it.

edit time ok
derived state: none
visible: nothing a player would notice

VERDICT: simplest
