# T-7442 plan: price a stop's lines when the search reaches it, and Anita's halves idea

**After the count, 12-22 (notes/T-7442.md); this wins over everything below.**
- Run 2 as planned (pricing at the turn) is not built: at most 41.9% of Belgrade's search could go, about 19% by estimate, and it moves riders.
- **Built instead, now:** a change node is dropped once every arrival that could use it has settled: `offer_line` stops pricing lines for it, and `settle_change` never settles it. No new stored value, no change to any figure: the loads hashes must be identical on Belgrade with every bus and on New York with 10 buses. A different hash stops the build. Expected: about 19% off Belgrade's calculation.
- Calls made while it was built: `Search::closed` moves the start of the node's `feed` range and marks it `done`; `settle_change` returns early on a done node; `offer_line`'s two station joins are one, and `list_by_edge` calls `list_by_edge_kept`, to stay under the file's line limit. Changelog without a percentage.
- Anita's halves idea (run 1b) is counted after that lands. The figure rows in "Tests, commands, budget" still hold.

This is a plan only: I ran nothing, changed no file, and have no write tool here, so the orchestrator saves it over `trainworld/notes/T-7442-plan.md`. Paths are under `trainworld/sim/src/demand/kernel/` unless written whole.

## Context: read first
- **No idea here is proven to reach twice as fast.** Run 1 decides that before anything is built.
- **Anita's halves idea:** as asked, it saves no searches. A changed form could save up to about 24% of them, so it comes second, and only if needed.
- **The task's stated cause is mostly wrong.** From T-7355, Belgrade with 0 buses against all 231 (busy machine, so rough):

| | 0 buses | all buses | growth |
|---|---|---|---|
| searches | 7,742 | 32,125 | 4.1x |
| time per search | 0.41 ms | 25.7 ms | 62x |
| search time | 3.2 s | 824.3 s | 258x |

- About 14x of the 62x is a bigger graph. The other 4x or so is each node costing more.
- **Which problem more players meet:** (a), the big bus network. The real saves measured already run 14-17 of 20 rounds with no buses. The quiet network that buses switch on (b) was made by multiplying rail cars by 6.

## Simplest model
**Invariant: a waiting node's lines are priced only when the queue reaches it, never when a line is offered.** A node is a station, or a change node (riders off one line, barred from some departures).

Today, by reading, each offered line reprices every line at its station and at every waiting change node there. Settled nodes with two or more lines are then priced again for shares.

New rule:
- **An offer joins the list and moves the node's turn earlier**, by the most that line could save: (`cut` before it joined, minus the line's cost)², over twice its spread. The turn never moves before the line's own cost.
- **At its turn the node is priced.** It settles if nothing queued comes before that cost; otherwise it goes back in at that cost. Expect one or two pricings a node.
- **A change node's first turn** is its cheapest open departure plus the fixed change minutes, or its station's cost if later. With no open departure yet, it has no turn.
- **A change node is dropped unpriced** only if all its arrivals settled before that turn. Most will still be priced; the main saving is the repricing on offers.
- **An old queue entry is skipped** unless its cost equals the node's current turn. The turn is kept in `dist` until the node settles.

Why nothing simpler works:
- **No estimate, just the old turn:** busy stops leave the queue up to half a headway late.
- **Cheaper pricing on each join:** T-4054 got 2-3% on New York. It still priced on every join, on a save with no buses.
- **No change nodes at bus stops:** this reverses her T-575 and T-4064 rules.

On the edge: the "most it could save" estimate is an extra part, but it is one sum and is stored nowhere else.

**The lie:** the estimate is a true limit for the 75% who take the first arrival, and approximate for the 25% who board the first bus. A stop can leave the queue slightly late.

**Track rules:** 0 rows added, 0 removed.

## Anita's idea: drop half, double the other half
**1. As asked, it saves no searches.** Confirmed in `skims_extend`: one search answers every origin for one destination station.
- A search goes away only if every trip to that station is dropped. Belgrade has 5.6 million commute pairs over 1,576 stations, so random dropping empties almost none.
- It would thin mode choice, which is 2% of Belgrade's time. Small commute pairs are already dealt out in chunks this way (T-921).

**2. Dropping stations in the early rounds has three problems in the code:**
- **Early rounds are not only for crowding.** The final figures average all four passes equally. With rounds 0-2 thinned and round 3 full, a dropped stop ends at 25% of its riders and a doubled one at 175%.
- **Round 0 must stay full.** It is shown as the first result, and its boardings set the platform queue limit. That leaves rounds 1 and 2.
- **Dropped stations don't drop their trips.** A home or workplace lists up to 6 stations and 2 bus stops. With one missing, its riders pick another, which is then doubled.

**Small bus lines get the worst of it.** With 8 destination stops, a line's load in a thinned round is off by about a third (one over the root of 8). Its last stretch reads empty or double. A bus at 60% of its rated load, doubled to 120%, is priced as if the ride were 3.5 times as long; at 60% there is no penalty.

**Her follow-up, 12-22: a dropped station still counts as an origin, so could its trips stand in for the ones to it?** With half searched, trips between a dropped and a searched station have an answer one way, which could be read backwards; that covers about three quarters of pairs. Not covered: a quarter (dropped to dropped), and crowding, waits and one-way track that differ by direction. Keeping the last answer below has none of these gaps, so it stays first (orchestrator's reading, not counted).

**The form that could work: search half, and let the other half keep its last answer.**
- Round 1 searches half A and round 2 half B. The half not searched keeps its route costs and riders from the pass before. Rounds 0 and 3 search everything.
- Nothing is doubled, every stop keeps full weight in the average, and rail stations need no exception.
- Rounds 1 and 2 must run as a pair, so a period can't stop between them.
- The lie: half the stops react to crowding one round late.

Upper bounds on searches saved, from T-7355's rounds and assuming equal searches a pass:

| | Belgrade, all buses | New York, 10 buses | Berlin, 10 buses |
|---|---|---|---|
| passes run | 17 | 17 | 15 |
| half in rounds 0-2 (doubling, as suggested) | 35%, 11,300 | 35%, 10,000 | 33%, 8,800 |
| same, rail kept and bus stops thinned | 29%, 9,300 | 5%, 1,500 | 2%, 600 |
| **half in rounds 1-2, other half kept** | **24%, 7,600** | **24%, 6,700** | **20%, 5,300** |
| same, cities only, market whole | 17% | 15% | 13% |

**3. Choosing the half.** Use the stop's own place on a fixed longitude and latitude grid, hashed to A or B. Never use its number or rank.
- The same network gives the same halves after an edit, an undo or a load. Confirm that loading doesn't round a stop across a grid edge.
- A new stop gets its own half and moves nobody else's. A merged bus group takes the half of its lowest grid square, so an added stop can change only the groups it joins or splits.

**4. Against the main recommendation:**

| | Price at the turn | Halves, other half kept | Both |
|---|---|---|---|
| Gain on Belgrade | unknown until run 1 | at most 24% of searches, 22% of the time | multiply |
| Error | expected about 0.1% of boardings | unknown, likely larger | adds |
| Size | one landing | two or three: cities, market, pairing the rounds | three or four |
| Memory | none | about 15 MB a period on Belgrade for the cities | the same |

Halves saves about as much as running two rounds in place of three. She rejected that because 11 of New York's 104 lines moved over 2% (T-434). Halves is worth building only if it moves clearly fewer.

## Runs
### Run 1: count for the main model, nothing lands
Throwaway counters and cycle timers in `search.rs`, free flow, on bel-all and nyc-10. Report:
1. Share of search cycles in: joins at stations, making change nodes, offers to change nodes, shares, `ban`, `late_fix`, `entry_costs`, the queue.
2. Pricings, and lines in them, by the same places.
3. Change nodes made, settled, and with all arrivals settled before the new first turn.
4. The removable share, assuming one pricing per node still needed. This is an upper bound.

**What bel-all's removable share decides.** Halving 888.7 s, with 64.4 s outside search, needs 54% of search gone.
- **54% or more:** do run 2.
- **40% to 54%:** do run 1b, since only both together could reach twice as fast.
- **Under 40%:** stop and report. Even both together can't reach it.
- If `ban` or the queue is the largest part, say so. That is a different fix.

### Run 1b: count for halves, nothing lands
**Ruled out, don't count it:** dropping half the destinations and doubling the trips to the rest. The final figures average all the rounds, so dropped stops show too few riders and kept ones too many, worst on small bus lines (told Anita 12-22, 08:32).

Also run this if run 2 lands short of 54%. In scratch, the half not searched reuses its last pass's costs and routes, cities only. Run bel-all and nyc-10 three ways in one session: master, halves, and master with `--rounds 2`.

**It stops if any of these holds:**
- half or more of the lines with 50+ boardings move over 1%
- total rail trips move over 1%
- it moves as many lines over 2% as simply running two rounds

If it passes, file it as its own task.

### Run 2: the landing
1. Run the `figures` baseline **before editing `search.rs`**.
2. Build the rule, run the same commands, compare.
3. The task closes only if bel-all's search cycles fall by 54% or more. If they fall by less and riders hold, it can land and the task stays open with the real number.

## Expected gain and who moves
- **Belgrade:** unknown until run 1. **New York:** small; pricing was about 38% of its search, and much of that stays.
- **Who could move:** riders changing where several lines cost about the same. T-4054's similar change moved 0.075% of boardings.
- **Limit:** rail riders within 1% in total and most lines within 1%. List each line past it. A bigger shift is her call.

## Changes (run 2)
- **`search.rs`**
  - `price_node` (new): the one place a waiting node is priced. It leaves `sh` in edge order, which `settle_station` and `settle_change` read.
  - `IdHeap::pop`: also returns the cost, so old entries can be told apart.
  - `Search::run`: skip old entries; price, then settle or requeue.
  - `offer_line`: join and move the turn.
  - `settle_station`: make change nodes from bar, arrivals and first turn.
  - `settle_change`: drop, or list, price, then settle or requeue.
  - `leaf_join`: join all, price once. Same answers, since only the last price was used.
  - `Change`: its comment, and a mark for "not listed yet".
- **`tests.rs`**: the two tests below.
- **`trainworld/docs/demand-kernel.md`**: when a node is priced, and the lie.
- **`trainworld/DECISIONS.md`**: one line for the lie, at landing.

## Readers (grep, master, `search.rs`)
- **Pricing** (`pool_at`, `join_cost`, `one_cost`, `note_shares`, `note_station`): 2204, 2444, 2458, 2461, 2585, 2593, 2620, 2651, 2654, 3147, 3166. Owner: `price_node`. After the queue, `late_fix` keeps 2777 and 2787.
- **`IdHeap::pop`:** 2182. Owner: `run`.
- **Station `dist` while waiting:** 2202, 2622-2625, 3059. Owner: `offer_line`, then `price_node`.
- **`Change.cut`, `n`, `head`, `dist`:** 1332, 2643-2660, 2780-2787, 2833-2852, 3043, 3127-3149, 3162-3169. Owner: `settle_change`, then `late_fix`.
- **`cn_bits`:** 1334, 1351, 2647, 2783, 2843, 2859, 2994, 3042, 3138, 3179, 3198-3202. Same owners.
- **`cn_of`:** 2639, 3056, 3153. Owner: `settle_station`.
- **`st_head`, `joined`:** 2442-2460, 2634-2635, 2776, 2834, 3031. Owner: `offer_line` and `leaf_join`.
- **`offer`:** 1330, 2027, 2091, 2524, 2563, 2581, 2611, 3116. Unchanged.

## Deletes
- `join_cost`, and `list_lines` if nothing else reads it.
- Both pricing branches in `offer_line`.
- The sort and pricing in `settle_station`.
- The per-join pricing in `leaf_join`, and the second pricing in `note_station`.
- No switch and no old path kept. All of it fits in run 2.

## What the player will see
Trip figures arrive sooner on saves with many bus lines sharing stops. Rider numbers may shift very slightly. No text or screen changes. Add a changelog item only if the gain is noticeable.

## Edit time and derived state
- **Edit time:** no added scan, no skipped cache, no added work per edit or preview.
- **Derived state:** none. Turns live inside one search. Halves would add kept costs per period, cleared with the period.

## Production files
- `trainworld/sim/src/demand/kernel/search.rs#price_node#pop#run#offer_line#settle_station#settle_change#leaf_join#note_station#join_cost#list_lines#Change` (`price_node` is new)
- `trainworld/sim/src/demand/kernel/tests.rs#a_settled_node_costs_what_its_lines_do#a_change_nobody_needs_is_not_priced` (both new)

## Tests, commands, budget
**New tests**, on `common_test_net` with six lines at mixed headways:
- `a_settled_node_costs_what_its_lines_do`: each settled node costs what `pool_cost` gives for the lines it accepts, including one whose turn moved earlier and was then requeued.
- `a_change_nobody_needs_is_not_priced`: no pricing for a change node whose arrivals all settled before its first turn.

**Must pass unchanged:** `leaf_stations_leave_every_strategy_as_it_was` (it turns on the leaf check itself, so no environment variable is needed), `riders_take_the_line_that_gets_them_there_first`, `common_lines_pool_wait_and_split_by_first_arrival`, `a_dearer_line_on_one_track_fades_out`, `a_change_off_a_line_takes_the_stations_other_lines`, `riders_wait_for_a_full_line_rather_than_ride_back`, `a_lollipop_line_changes_onto_itself_at_its_junction`.

**Commands** (budget row "Trip figures, sim"; master's results are not yet recorded):
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full --demand`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py figures --zones <cities> --market <markets> --net beg --snapshot C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/bel-all.json --rounds 0 --lines <file>`
  - `<cities>` and `<markets>` are the lists inside `bel-all.json`. Run 2 uses `--rounds 1`; run 1b uses `--rounds 3`.
- The same for `nyc-10.json` with `--net nyc` and the default zones and markets.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
- `node trainworld/checks/gates.mjs --change feature`

The brief must approve the native solves by name. `edit-work.mjs` loads only the track side, so the counters stand in for it. The orchestrator runs the one New York figure diff at landing.

## Goals
None further away. No refusal, rollback or undone edit is added.

## Estimate
- **Run 1:** 40-50 min. **Run 1b:** 60-75 min. T-7355's measuring run took about 105 min for eleven saves.
- **Run 2:** 80-90 min. `landings.jsonl` has no matching search landing, so this leans on T-7391's 60-80 min plan.
- **Builder:** Opus. A wrong queue order gives believable wrong figures.

## Found on the way
`trainworld/docs/demand-kernel.md` says a period stops once a round moves loads by under 1%. The code uses 3% (`SETTLED` in `stalls.rs`). One of them is out of date.

## Not asked for
- May buses leaving one stop for the same next stop count as one evenly spaced service, as trains on one track do? It shortens the lists at busy stops, but reverses "buses can pass".
- Should T-7442's context line say that the cost of each search grew most?

## For Anita, to relay
Dropping random trips wouldn't speed it up, because one search already covers every trip to a station. Your idea does work in another form: in the two middle rounds, search half the stations and let the other half keep their last answer. That saves at most about a fifth of Belgrade's calculating time. We would try the other fix first and count yours if that falls short.

VERDICT: simplest
