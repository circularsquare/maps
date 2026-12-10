# T-5958 plan: weekend and holiday long trips lean towards touristy places

Written 12-10 against master 44f403fa9. Read-only; nothing was run. Background: artifacts/trainworld/review/japan-tourism-2026-12-09.md
option O3. Paths are under `trainworld/sim/src/demand/` unless they start with `app/`, `pipeline/` or `docs/`.

## Simplest model and invariant
- **Invariant:** a zone pair's longer trips on any kind of day are the weekday's, times the day's rate, times one weight
  `Market::day_weight(day, a, b) = 1 + lean_sign(day) x zone_lean(a, b) + tour_tilt(day) x (t_a + t_b)`.
  - `t` is the zone's touristiness (`Zone.tour`, 0-1), one number per zone, set once at build (`Market::set_tourism`).
  - `tour_tilt` is 0 on a weekday and on the rush days, `WEEKEND_TOUR` (0.5) on Saturday, Sunday and the away day
    (public holidays run as Sunday), and the weekend's share of it on the average day. So the weekday's weight is exactly 1.
  - Today every reader builds its own lean closure from `lean_sign` + `zone_lean`. After: they all call `day_weight`.
- **Why nothing simpler works:**
  - Raising the longer trips' weekend rate moves every pair alike. That is the bug.
  - Reusing the rush lean (O3's words) keeps each pair's trips and only flips their direction. Saturday's Hakone line would
    carry the same riders, and Sunday's trips into resorts would fall.
  - A weekend destination weight (a weekend beta) needs weekend normalisers and a weekend solve. The weekend is not solved:
    it is scaled from the weekday (days.rs top).
  - A separate "leisure" purpose gives the same figures, but adds a 10th purpose to every table, plus a UI label.
- **Additive ends, not max(t_a, t_b):** the weight stays linear in each end. So `zone_longer_all`'s once-per-place
  far sums survive: one more sum, weighted by each far place's `tour`. With max(), weekend and average-day zone
  selections would loop over every far place for every zone, as rush days already do.
- **Loads need one more weighted column.** The lean's column (`odrc`, `lean` DestAssign) carries an antisymmetric
  weight; the tilt is symmetric. One column can't give both.

## Two landings (one task is over 90 min)
- **T-5958, "Weekend and holiday long trips lean towards touristy places"** (this plan, below). About 85 min. Opus.
- **New task, "Touristiness counts Japan's resort towns"** (world-rebuild line, after nothing).
  - Goal: the touristy lean reads the resort table as well as attractions.json, so Kinosaki or Atami count as touristy
    on rush days, weekends and holidays.
  - Effect arrives when Japan's market zone files are next written. Land it before jp-join starts, if world data
    agrees (jp-join imports pipeline code fresh), and the join carries it for free.
  - About 30 min. Opus, or Sonnet with this section as its brief.
- Either can land first. They touch different functions (`set_tourism` against `day_weight`).

## What the player will see
On Saturdays, Sundays, public holidays and a superholiday's days away, long trips (25 km and more) between two zones get
up to half again for each touristy end: places with many attraction visits for their people (Kyoto, Nara, a theme park's
zone, and after the second landing Japan's resort towns). Lines into those places carry more riders and earn more on
those days. The average day shows about a fifth of that: up to +19% for a fully touristy end, from 0.5 x (1.69 + 1.48)/7 over 1.167.
Weekdays are exactly as before. Superholiday going-out and coming-back days are unchanged. The day's trip totals for a
city and for the market keep the plain weekend rate, so they read a few % under what the lines carry on a weekend.
That is the approximation, recorded in DECISIONS. No new control, no new player text. One changelog item (demand area),
draft: "On weekends and holidays, more long trips go to touristy places." Ack for her: "a complicating factor added to demand".
Demand acks go through world data (docs/orchestrator.md).

## Changes, T-5958
- **days.rs**
  - `WEEKEND_TOUR = 0.5`, T-1374's strength reused as a game choice.
  - `tour_tilt(day)`: SATURDAY, SUNDAY, AWAY `WEEKEND_TOUR`; AVERAGE `WEEKEND_TOUR x (WEEK[1] x DAY_RATE[0][LONGER] + WEEK[2] x
    DAY_RATE[1][LONGER]) / day_rate(AVERAGE, LONGER)`; every other day 0. The average's daily total is exact; its timing
    follows the average's period shares, not the weekend's.
  - `day_factors()` appends `[lean_sign, tour_tilt]` per day after the day_rate block. The app reads both from the table.
    That folds demandSums.ts's own copy of `lean_sign`.
  - Fix the module comment ("every purpose's trips are a fixed multiple of a weekday's").
- **intercity/market.rs**
  - `day_weight(day, a, b)` for zone to zone. `day_weight_place(day, zone, place, dir)` for an end that is a place with no pack open,
    which uses that place's `tour`.
  - `pair_tour(a, b) = a.tour + b.tour`, which the pass uses.
- **intercity/pass.rs** `pass`
  - One more column per trip slot (`odtc`) and per mirrored slot (`mt`), on the same `lean_on` gate as `odrc`/`mr`.
  - Filled with `rr x pair_tour` beside `rr x ln`.
  - A `tour` and `mtour` DestAssign taken and walked beside `lean`/`mlean`, and mirrored the same way. A column of zeros
    is only scanned (`take` false), never walked.
  - `Pass` gets `t_loads`.
- **intercity/costs.rs** (`Pass`), **logsum.rs** (`Period.t_avg`), **exports.rs**:
  - averaged next to `r_avg`; capped by `cap_part` next to it.
  - `lean_loads(q)` returns six blocks: the lean's seg, board and alight, then the tilt's. Fix its doc comment.
- **mem.rs**: count `t_avg` next to `r_avg`.
- **Query readers**: each `lean` closure goes, and each calls `day_weight` or `day_weight_place`:
  - **intercity/selection.rs**: :333, :576, :778, :1167. In `zone_longer_all`, `rush` becomes "the day leans" (`lean_sign != 0`).
    Off a rush day, the far sums get a second set weighted by `places[j].tour`, so the zone's far trips are
    `(1 + tilt x t_z) x sums + tilt x tour_sums`.
  - **selection.rs** station far zones (:1391): find `here` whenever the day weighs pairs.
  - **intercity/market_trip.rs** (:370-389).
- **intercity/api.rs** `place_trip_bands`: each zone pair's `lw` times `day_weight`, and each closed place times
  `day_weight_place`. The weekday is unchanged.
- **app/src/workers/demandWorkerMarket.ts** `purposeParts`: the lean block is `6 * m`, copied whole.
- **app/src/workers/demandSums.ts**
  - `dayWeights(dayTable, day)` beside `dayFactor`.
  - `dayResult`: longer is `max(0, p + sign x L) x f + tilt x T x f`, both read from the table. The `6 * nr` check replaces `3 * nr`.
  - `summaryOnDay` and the summaries are untouched (the approximation).
- **Docs**: see Production files.

## Changes, the resort-table task (second landing)
- **pipeline/market_zones.py**, where `zone_tw` is written: also write `tw_beta` (the `TOURISM["beta"]` it was made with).
  The beta has one home, market_tourism.json, and each file says the beta it was made with. A beta copy in the sim would be
  wrong today: the shipped files were made at beta 4, the config says 13.
- **intercity.rs**: `ZoneRaw`/`ZoneIn` take `tw_beta` (serde default 0).
- **intercity/build.rs**: where `zone_tw` joins `mz[..].a`, also keep each zone's resort visits a year (`zone_tw x 365 / tw_beta`,
  raw, not times income). None when `tw_beta` is 0. Pass them to `set_tourism`.
- **intercity/market.rs** `set_tourism(attractions, resort)`: each zone's visits are its attractions' plus its resort visits.
  It returns early only when both are empty.
- **Tests:** `resort_towns_join_a_zones_ground_attraction` (intercity/tests.rs:720): with `tw_beta` set, the zone carrying
  `zone_tw` is touristy and the others unchanged; without it, tour as before. pipeline/test_market_tourism.py: a file with
  `zone_tw` carries `tw_beta` equal to the config's.
- **Docs:** regional.md 5.1 "Resort towns"; demand-market.md "Touristy zones"; demand-worldwide.md "Superholiday trips to
  touristy places" (now "from attractions.json and, in Japan, the resort table").

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `lean_sign` | days.rs:47; intercity.rs:20; selection.rs:333, :576, :778, :1167, :1391; market_trip.rs:370; app marketRule.ts:158 (copy); demandSums.ts:564 (copy) | days.rs |
| `zone_lean`/`zone_place_lean` | market.rs:147, :152; pass.rs:456; selection.rs:339-340, :582-583, :783, :1194, :1345, :1357, :1366, :1404; market_trip.rs:389 | market.rs `day_weight` |
| `Zone.tour`/`Place.tour` | intercity.rs:708, :999; market.rs:148, :153, :200, :206; build.rs:211; tests.rs:436 | `set_tourism` |
| `set_tourism` | build.rs:678; market.rs:158 | market.rs |
| `zone_tw` | build.rs:271-278; intercity.rs:342, :522, :578; market_zones.py:571 | market_zones.py |
| longer `day_rate` by day | api.rs:122; days.rs:144-154; app marketRule.ts:140-153 (copy) | days.rs |
| `day_factors` | days.rs:201; app demand.worker.ts:78; demandClientSolve.ts:447; demandSums.ts:462 | days.rs |
| lean column and loads | pass.rs:206, :322, :328, :355, :358, :496-498, :515-517, :717, :742, :774-776, :787, :815-817, :835; costs.rs:40; exports.rs:194, :436-440, :493-495, :599-601; logsum.rs:355-357; mem.rs:73, :82 | pass.rs |
| `lean_loads` / `parts.lean` (app) | demandWorkerMarket.ts:235-279; demandSums.ts:405, :563-571; demandShown.ts:61-64, :204; demandWorkerAside.ts:60; demandProtocol.ts:195, :571; demandWorkerTools.ts:293-300; demandWorkerSolve.ts:753-755 | exports.rs; dayResult combines |

Only the two app readers with a length check (demandWorkerMarket.ts:273, demandSums.ts:565) change. The others pass the array through.

## Deletes
- The five `lean` closures in selection.rs and the inline lean in market_trip.rs:389: replaced by `day_weight`.
- demandSums.ts:564's `sign` copy of `lean_sign`: read from the day table instead.

## Edit time
- No whole-world scan inside a loop. `zone_longer_all` keeps its per-place far sums, made possible by additive ends.
- Each pass (each solve after an edit), per period and round, while `lean_on`: one multiply-add per pair entry, one
  `take` scan (O(stations)) per destination station, and one strategy walk per destination with a touristy pair.
  That is about one more walk among the pass's 4-10. It also needs one more column per live trip slot and one more `Loads` per period.
- Ask for one `perf_bench` NYC run at landing: the market solve's time and peak memory against master's in the same run.

## Derived state
None stored. `Zone.tour` is set once at build from the stored tables. Every day figure is worked out on read
from the weekday loads, the two columns and the day table.

## Production files
- T-5958 code: days.rs, intercity/market.rs, pass.rs, costs.rs, logsum.rs, exports.rs, mem.rs, selection.rs,
  market_trip.rs, api.rs, intercity/tests.rs; app/src/workers/demandWorkerMarket.ts, demandSums.ts.
- T-5958 docs: **docs/demand-worldwide.md** (the "Weekends" bullet; a "Weekend, holiday and superholiday trips to touristy
  places" bullet replacing the superholiday one); docs/demand-timing.md "Kinds of day"; docs/demand-market.md "A superholiday's
  lean" (six-block column, the tilt); docs/demand-plain.md (touristy places); SPEC.md, the weekends sentence;
  wiki/between-cities.md "When"; DECISIONS.md Demand: 0.5 a game choice, additive ends, summaries keep the plain rate (the lie, with its NYC size).
- Second landing: pipeline/market_zones.py, pipeline/test_market_tourism.py, intercity.rs, intercity/build.rs, market.rs,
  intercity/tests.rs, docs/regional.md, docs/demand-market.md, docs/demand-worldwide.md.

## Done command, tests, fixtures
- **Commands:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand`; `npm run check --prefix trainworld/app`;
  `agent_cargo.py wasm`, then `node trainworld/checks/boot-smoke.mjs --city nyc`; `node trainworld/checks/gates.mjs --change feature`.
  Second landing: the same, plus `venv/Scripts/python.exe -m pytest trainworld/pipeline/test_market_tourism.py`.
- **days.rs test:** `tour_tilt` is 0 on a weekday, OUT and BACK, `WEEKEND_TOUR` on Saturday, Sunday and AWAY, the formula on
  AVERAGE; `day_factors()` has its new tail.
- **intercity/tests.rs, new `weekends_lean_towards_touristy_zones`**, copying `rush_days_lean_towards_touristy_zones`
  (:426: `api()`, `selection_all_day`, set `m.zones[z].tour = 1.`):
  - weekday flows `assert_eq` before and after (the stop rule for "weekday must not move");
  - Saturday flows to and from the touristy zone are times exactly `1 + WEEKEND_TOUR` (1e-5);
  - a pair with no touristy end is unchanged;
  - with every zone at tour 1 and `network(&mut a, 6., 1.)` + `solve_all` (:398-401), `lean_loads` has six blocks, and the
    tilt's seg is 2 x seg;
  - `place_trip_bands(p, WEEKDAY)` is equal before and after.
- **Budget:** "Trip figures, sim", without `--full` (the solve is untouched).
  - The orchestrator's NYC figure diff at landing: weekday must be identical to master in the same run; Saturday reported (total, lines that move most).
  - Plus the one perf_bench run above.

## Gaps, each with its owner
- **Beta 13 (T-5959) assumed an average day of 1.167 weekdays.** A fully touristy resort's average day becomes 1.394.
  With the second landing the median town goes from about 0.97 to about 1.16 of its target (estimate). Refitting beta moves
  the weekday. World data's call.
- **T-5975's counter** (average day by default) moves with `place_trip_bands`; the weekday doesn't. World data: does
  T-5976's fit run before or after this?
- **Inherited from the lean:** past 8,192 stations the loads take no tilt but selections do (T-1503); demandWorkerTools.ts:268-279's
  window delta carries no lean column; marketRule.ts `rowsAnswer` (places with no workers) has no touristiness, an existing hand
  copy of days.rs, named here, not folded.
- Open trees: the orchestrator checks for trees touching pass.rs, selection.rs and demandSums.ts before launch.

## Estimate
- Similar work: T-5980 +129/-36 in 55 min (Opus, sim feature); T-5859 +193/-287 in 54 min (agent-tokens.jsonl).
- **T-5958:** about 260 lines over 13 files plus docs: **80-90 min**, Opus.
- **Resort-table task:** about 50 lines: **25-30 min**.

VERDICT: simplest
edit time: one more weighted column and walk per market pass, measured by one perf_bench NYC run
derived state: none
visible: weekend, holiday and away-day long trips up to half again per touristy end; average day up to +19%; weekdays unchanged; city totals keep the plain weekend rate
gaps: beta-13 fit and T-5975 counter on the average day (world data); T-1503 gate, window delta, marketRule.ts rows (inherited)
