# T-5958 plan: weekend and holiday long trips lean towards touristy places

**Calls made mid-build (orchestrator, 12-10):**
- `intercity::world_json` takes the attractions, and the trip counter (bin/trip_bands.rs) and the figure diff (bin/demand_mem.rs) pass theirs: those tools built the world without touristy zones, unlike the game, so they couldn't show the tilt. tests.rs `real_world` keeps its own world JSON for now (a code-health fold).
- The tilt column sits beside the rush lean's as the second element of arrays of two, each pass walked once for both.

Written 12-10 against master 44f403fa9; re-checked 12-10 against master 9f768522a, after T-5990 L1-L3 (T-5990 L1,
T-6041, T-6042: every purpose fact in one table, sim/src/demand/purpose.rs, and the app's generated purposeTable.ts)
and T-5998 (the trip counter's elsewhere by country). Read-only; nothing was run. Background:
artifacts/trainworld/review/japan-tourism-2026-12-09.md option O3. Paths are under `trainworld/sim/src/demand/` unless
they start with `app/`, `pipeline/`, `checks/` or `docs/`.

## Simplest model and invariant
- **Invariant:** a zone pair's longer trips on any kind of day are the weekday's, times the day's rate, times one weight
  `Market::day_weight(day, a, b) = 1 + lean_sign(day) x zone_lean(a, b) + tour_tilt(day, LONGER) x (t_a + t_b)`.
  - `t` is the zone's touristiness (`Zone.tour`, 0-1), one number per zone, set once at build (`Market::set_tourism`).
  - The strength is a purpose fact, so it lives in the purpose table beside `day_rate` and `away`: a new row field
    `day_tour: [f32; 2]`, a Saturday's and a Sunday's lean towards touristy places (`OUTING` `[0., 0.]`,
    `LONGER_ROW` `[0.5, 0.5]`, T-1374's `TOUR_LEAN` strength reused as a game choice). Only the market's pairs have
    touristy ends, so only the longer row sets it.
  - `days.rs tour_tilt(day, p)` reads the row the way `day_rate` does: 0 on a weekday and on the rush days (OUT, BACK),
    the row's Saturday or Sunday figure on SATURDAY and SUNDAY, Sunday's on AWAY (public holidays run as Sunday), and the
    weekend's share of it on AVERAGE. So the weekday's weight is exactly 1.
  - Today every reader builds its own lean closure from `lean_sign` + `zone_lean`. After: they all call `day_weight`
    (or its symmetric half, `Market::tilt`, where the lean was never taken: `place_trip_bands`).
- **Why nothing simpler works:**
  - Raising the longer trips' weekend `day_rate` moves every pair alike. That is the bug.
  - Reusing the rush lean (O3's words) keeps each pair's trips and only flips their direction. Saturday's Hakone line would
    carry the same riders, and Sunday's trips into resorts would fall.
  - A weekend destination weight (a weekend beta) needs weekend normalisers and a weekend solve. The weekend is not solved:
    it is scaled from the weekday (days.rs top).
  - A separate "leisure" purpose gives the same figures, but adds a 10th row to `TABLE`, to `day_factors()`, to every
    purpose block the workers send and to purposeTable.ts, plus a UI label.
- **Additive ends, not max(t_a, t_b):** the weight stays linear in each end. So `zone_longer_all`'s once-per-place
  far sums survive: one more sum, weighted by each far place's `tour`. With max(), weekend and average-day zone
  selections would loop over every far place for every zone, as rush days already do.
- **Loads need one more weighted column.** The lean's column (`odrc`, `lean` DestAssign) carries an antisymmetric
  weight; the tilt is symmetric. One column can't give both.

## Two landings (one task is over 90 min)
- **T-5958, "Weekend and holiday long trips lean towards touristy places"** (this plan, below). About 90 min. Opus.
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
- **purpose.rs**
  - `Purpose.day_tour: [f32; 2]` after `away`, one field a line (the wiki's markers read rows). `OUTING` `[0.0, 0.0]`;
    `LONGER_ROW` `[0.5, 0.5]` with a one-line why (T-1374's strength, a game choice).
  - Not written into purposeTable.ts: no app code reads it (the app takes the per-day figure from `day_factors()`), so
    `render_ts` and `purpose_table_file_is_current` stay as they are.
- **days.rs**
  - `tour_tilt(day, p)`: SATURDAY `t[0]`, SUNDAY `t[1]`, AWAY `t[1]`, AVERAGE `(WEEK[1] x r[0] x t[0] + WEEK[2] x r[1] x t[1])
    / day_rate(AVERAGE, p)` (`r` the row's `day_rate`, `t` its `day_tour`), every other day 0. The average's daily total is
    exact; its timing follows the average's period shares, not the weekend's.
  - `day_factors()` appends `[lean_sign(d), tour_tilt(d, LONGER)]` per day after the day_rate block (14 floats). Fix its doc
    comment (days.rs:118-119). The app reads both from the table, which folds demandSums.ts's own copy of `lean_sign`.
  - Fix the module comment ("every purpose's trips are a fixed multiple of a weekday's", days.rs:4-5): the longer trips
    of a pair also carry its touristy tilt.
- **intercity/market.rs**
  - `tilt(day, t_a, t_b) = tour_tilt(day, LONGER) x (t_a + t_b)`, the symmetric half.
  - `day_weight(day, dir, here, there: Option<&Zone>, p)`: 1 + the rush lean signed by `dir` (as the closures at
    selection.rs:334 and :577 do today) + `tilt` with `here.tour` and `there`'s tour, or `places[p].tour` for a place with
    no pack open. One function covers zone to zone and zone to closed place.
  - `pair_tour(a, b) = a.tour + b.tour`, which the pass uses.
- **intercity/pass.rs** `pass`
  - One more column per trip slot (`odtc`) and per mirrored slot (`mt`), on the same `lean_on` gate as `odrc`/`mr`
    (pass.rs:206, :355, :358; the zeroing loop :345 takes them too).
  - Filled with `rr x pair_tour` beside `rr x ln` (:497, :516), on its own `!= 0.` gate.
  - A `tour` and `mtour` DestAssign made beside `lean`/`mlean` (:322, :328), taken and walked beside them (:717, :742,
    :774, :787), and mirrored the same way (:815). A column of zeros is only scanned (`take` false), never walked.
  - `Pass` gets `t_loads` (:835).
- **intercity/costs.rs** (`Pass`, :40), **logsum.rs** (`Period.t_avg` beside `r_avg`, :355-357), **exports.rs**:
  - made beside `r_avg` (:194), averaged next to it (:431, :436-440), capped by `cap_part` next to it (:493-495).
  - `lean_loads(q)` (:599-601) returns six blocks: the lean's seg, board and alight, then the tilt's. Fix its doc comment.
- **mem.rs**: count `t_avg` next to `r_avg` (:73, :82).
- **Query readers**: each `lean` closure goes, and each calls `day_weight`:
  - **intercity/selection.rs**: :333-343, :576-586, :778-784, :1167-1168 (its rail branch :1194 too). In
    `zone_longer_all` (:1297) the `lean: &dyn Fn(usize, f32)` argument becomes the day, and `rush` (:1305) becomes "the
    day leans" (`lean_sign != 0`). Off a rush day, the far sums (:1328-1331) get a second set weighted by
    `places[j].tour`, so the zone's far trips are `(1 + tilt x t_z) x sums + tilt x tour_sums` (:1371-1373, `out += zz.g ...` at :1372). The near
    zones (:1345) and closed near places (:1357) call `day_weight`.
  - **selection.rs** station far zones (:1391-1404): find `here` whenever `day_weight` can differ from 1 (the day leans or
    tilts), not only on a rush day.
  - **intercity/market_trip.rs** (:370, :389).
- **intercity/api.rs** `place_trip_bands` (:89-166): the tilt alone, `1 + Market::tilt`, never the rush lean, which the
  counter has never taken (it counts each pair's trips both ways, where the lean cancels). Open zone pairs (:133) with
  both zones' `tour`; closed near places (:152) with the zone's and the place's; closed far places (:159-161), which have
  no zone, with `places[place].tour` and `places[q].tour`. The weekday, OUT and BACK are unchanged.
  `place_elsewhere_split` (:235) keeps the plain rate: elsewhere is world cells, which have no touristiness.
- **app/src/workers/demandWorkerMarket.ts** `purposeParts`: the lean block is `6 * m`, copied whole (:272-276: the
  length check, `newSum`, and the block loop).
- **app/src/workers/demandSums.ts**
  - `dayWeights(dayTable, day)` beside `dayFactor` (:458): `[sign, tilt]` from the table's tail, at
    `DEMAND_DAYS.length x PURPOSE_KEYS.length x (PERIODS.length + 1) + 2 x day`.
  - `dayResult` (:552): longer is `max(0, p + sign x L) x f + tilt x T x f`, both read from the table. The `6 * nr` check
    replaces `3 * nr` (:561); the `sign` copy (:560) goes.
  - `summaryOnDay` and the summaries are untouched (the approximation).
- **app/src/workers/demandProtocol.ts**: the `lean` doc comment (:568-570) says six blocks, the tilt's after the lean's.
- **checks/t1148-market-rule.mjs** (:112-114): it works out the purpose count from `day_factors()`'s length, which the
  tail breaks (392 floats give 9.33). Read it as `(lf.length - 2 * DAYS) / (DAYS * 6)` and name the tail in its comment.
- **Docs**: see Production files.

## Changes, the resort-table task (second landing)
- **pipeline/market_zones.py**, where `zone_tw` is written (:589): also write `tw_beta` (the `TOURISM["beta"]` it was made
  with). The beta has one home, market_tourism.json, and each file says the beta it was made with. A beta copy in the sim
  would be wrong today: the shipped files were made at beta 4, the config says 13.
- **intercity.rs**: `ZoneRaw`/`ZoneIn` (:343, :523, :579) take `tw_beta` (serde default 0).
- **intercity/build.rs**: where `zone_tw` joins `mz[..].a` (:271-278), also keep each zone's resort visits a year
  (`zone_tw x 365 / tw_beta`, raw, not times income). None when `tw_beta` is 0. Pass them to `set_tourism` (:678).
- **intercity/market.rs** `set_tourism(attractions, resort)` (:158): each zone's visits are its attractions' plus its
  resort visits. It returns early only when both are empty.
- **intercity/mem.rs** (:107): nothing new is kept per zone after build, so no change unless the visits are stored.
- **Tests:** `resort_towns_join_a_zones_ground_attraction` (intercity/tests.rs:720): with `tw_beta` set, the zone carrying
  `zone_tw` is touristy and the others unchanged; without it, tour as before. pipeline/test_market_tourism.py: a file with
  `zone_tw` carries `tw_beta` equal to the config's.
- **Docs:** regional.md 5.1 "Resort towns"; demand-market.md "Touristy zones"; demand-worldwide.md the touristy-places
  bullet (now "from attractions.json and, in Japan, the resort table").

## Readers, from a search (master 9f768522a)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `lean_sign` | days.rs:46, :212 (test); intercity.rs:20; selection.rs:333, :576, :778, :1167, :1391; market_trip.rs:370; app marketRule.ts:157-158 (copy, read at :640); demandSums.ts:560 (copy) | days.rs |
| `zone_lean`/`zone_place_lean` | market.rs:147, :152; pass.rs:456; selection.rs:339-340, :582-583, :783, :1194, :1345, :1357, :1366, :1404; market_trip.rs:389 | market.rs `day_weight` |
| `Zone.tour`/`Place.tour` | intercity.rs:709, :1000; market.rs:148, :153, :200, :206; build.rs:211; tests.rs:436 | `set_tourism` |
| `set_tourism` | build.rs:678; market.rs:158 | market.rs |
| `zone_tw` | build.rs:271-278; intercity.rs:343, :523, :579; mem.rs:107; tests.rs:720-739; market_zones.py:589 | market_zones.py |
| longer trips' day facts | purpose.rs:247-256 (`LONGER_ROW`); days.rs:62-74 (`day_rate`), :78-92 (`share`); api.rs:123, :235; app purposeTable.ts:21 (generated); marketRule.ts:143-155 (`longerShare`, reads `PURPOSE_DAYS.longer`, its day mapping a copy of days.rs) | purpose.rs rows, days.rs per day |
| `day_factors` | days.rs:121; app demand.worker.ts:78; demandClientSolve.ts:447; demandSums.ts:458-461, :790; demandClientPublish.ts:706; demandWorkerTools.ts:190 (indexes from the start, unaffected); demandAside.ts:621 and checks/t4220-aside-equal.mjs:168 (pass the table on); checks/t1148-market-rule.mjs:112-118 (count from length: breaks) | days.rs |
| lean column and loads | pass.rs:206, :322, :328, :345, :355, :358, :456, :497, :516, :717, :742, :774, :787, :815, :835; costs.rs:40; exports.rs:194, :431, :436-440, :493-495, :599-601; logsum.rs:355-357; mem.rs:73, :82 | pass.rs |
| `lean_loads` / `parts.lean` | demandWorkerMarket.ts:235-279 (length check :273); demandSums.ts:402, :559-566 (length check :561); demandShown.ts:61-64, :204; demandWorkerAside.ts:60; demandProtocol.ts:195, :568-571; demandWorkerTools.ts:293-300; demandWorkerSolve.ts:753-755; busmerge.rs:654-666 (`out_loads3`, chunks of three blocks, so six work); tests.rs:407-408 (asserts three blocks: breaks) | exports.rs; dayResult combines |
| market transfers by day | exports.rs:876-886 (`transfers_day`, the plain `load_factor`); demandWorkerTools.ts:188-212 (`xferDays`) | exports.rs |

Only the two app readers with a length check (demandWorkerMarket.ts:273, demandSums.ts:561), t1148's count and the
test at tests.rs:408 change. The others pass the array through.

## Deletes
- The five `lean` closures in selection.rs (:334, :577, :779, :1168, the inline one at :1404) and the inline lean in
  market_trip.rs:389: replaced by `day_weight`. `zone_longer_all`'s `lean` argument goes with them.
- demandSums.ts:560's `sign` copy of `lean_sign`: read from the day table instead.

## Edit time
- No whole-world scan inside a loop. `zone_longer_all` keeps its per-place far sums, made possible by additive ends.
- Each pass (each solve after an edit), per period and round, while `lean_on`: one multiply-add per pair entry, one
  `take` scan (O(stations)) per destination station, and one strategy walk per destination with a touristy pair.
  That is about one more walk among the pass's 4-10. It also needs one more column per live trip slot and one more `Loads` per period.
- `place_trip_bands` gains one multiply per pair it already visits.
- Ask for one `perf_bench` NYC run at landing: the market solve's time and peak memory against master's in the same run.

## Derived state
None stored. `Zone.tour` is set once at build from the stored tables. Every day figure is worked out on read
from the weekday loads, the two columns and the day table.

## Production files
- T-5958 code: purpose.rs, days.rs, intercity/market.rs, pass.rs, costs.rs, logsum.rs, exports.rs, mem.rs, selection.rs,
  market_trip.rs, api.rs, intercity/tests.rs; app/src/workers/demandWorkerMarket.ts, demandSums.ts, demandProtocol.ts;
  checks/t1148-market-rule.mjs.
- T-5958 docs: **docs/demand-worldwide.md** ("Timing, weekends and superholidays": the weekends bullet; a "Weekend,
  holiday and superholiday trips to touristy places" bullet replacing "Superholiday trips to touristy places" at :1099);
  docs/demand-timing.md 4.2, the kinds-of-day paragraphs (:51-76, beside the `away` sentence at :71); docs/demand-market.md
  "A superholiday's lean and the zone pairs" (six-block column, the tilt); docs/demand-plain.md (touristy places, :93);
  SPEC.md, the weekends sentence (:176-182); wiki/between-cities.md "When"; DECISIONS.md Demand: 0.5 a game choice kept in
  the longer row, additive ends, summaries keep the plain rate (the lie, with its NYC size).
- Second landing: pipeline/market_zones.py, pipeline/test_market_tourism.py, intercity.rs, intercity/build.rs, market.rs,
  intercity/tests.rs, docs/regional.md, docs/demand-market.md, docs/demand-worldwide.md.

## Done command, tests, fixtures
- **Commands:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand` (runs purpose.rs's
  `purpose_table_file_is_current`, which must still pass with purposeTable.ts untouched); `npm run check --prefix trainworld/app`;
  `agent_cargo.py wasm`, then `node trainworld/checks/boot-smoke.mjs --city nyc` and `node trainworld/checks/t1148-market-rule.mjs`
  (its period-shares line must PASS on all 7 days); `node trainworld/checks/gates.mjs --change feature`.
  Second landing: the same, plus `venv/Scripts/python.exe -m pytest trainworld/pipeline/test_market_tourism.py`.
- **days.rs test:** `tour_tilt` is 0 on a weekday, OUT and BACK, the longer row's `day_tour` on Saturday, Sunday and AWAY,
  the formula on AVERAGE, 0 for every other purpose; `day_factors()` has its 14-float tail.
- **intercity/tests.rs:408** (`rush_days_lean_towards_smaller_places`): `6 * seg.len()`.
- **intercity/tests.rs, new `weekends_lean_towards_touristy_zones`**, copying `rush_days_lean_towards_touristy_zones`
  (:427: `api()`, `selection_all_day`, set `m.zones[z].tour = 1.`):
  - weekday flows `assert_eq` before and after (the stop rule for "weekday must not move");
  - Saturday flows to and from the touristy zone are times exactly `1 + day_tour[0]` (1e-5);
  - a pair with no touristy end is unchanged;
  - with every zone at tour 1 and `network(&mut a, 6., 1.)` + `solve_all` (:36, :328), `lean_loads` has six blocks, and the
    tilt's seg is 2 x seg;
  - `place_trip_bands(p, WEEKDAY)` and `place_trip_bands(p, OUT)` are equal before and after, and a closed far place set
    touristy raises `place_trip_bands(p, SATURDAY)`'s long trips to it.
- **Budget:** "Trip figures, sim", without `--full` (the solve is untouched).
  - The orchestrator's NYC figure diff at landing: weekday must be identical to master in the same run; Saturday reported (total, lines that move most).
  - Plus the one perf_bench run above.

## Gaps, each with its owner
- **Beta 13 (T-5959) assumed an average day of 1.167 weekdays.** A fully touristy resort's average day becomes 1.394.
  With the second landing the median town goes from about 0.97 to about 1.16 of its target (estimate). Refitting beta moves
  the weekday. World data's call.
- **T-5975's counter** (average day by default) moves with `place_trip_bands`; the weekday doesn't. T-5998's elsewhere
  split keeps the plain rate, so the counter's long trips and its elsewhere drift apart on the average day by the tilt.
  World data: does T-5976's fit run before or after this?
- **Inherited from the lean:** past 8,192 stations the loads take no tilt but selections do (T-1503); demandWorkerTools.ts's
  window delta (T-1735, :221 and :305) carries no lean column; the market's transfers by day (exports.rs:876-886) take the plain rate,
  as they never took the lean; marketRule.ts `rowsAnswer` (:640, places with no workers) has no touristiness and keeps its
  hand copies of `lean_sign` and `longerShare`'s day mapping. Named here, not folded.
- Open trees: the orchestrator checks for trees touching pass.rs, selection.rs, purpose.rs and demandSums.ts before launch.

## Estimate
- Similar work: T-5980 +129/-36 in 55 min (Opus, sim feature); T-5859 +193/-287 in 54 min (agent-tokens.jsonl).
- **T-5958:** about 280 lines over 16 files plus docs: **85-95 min**, Opus.
- **Resort-table task:** about 50 lines: **25-30 min**.

## Neon's check, folded in
Neon (notes/T-5958-check.md): VERDICT simplest, CHECK PASS WITH FIXES. Each fix checked against master 9f768522a:
1. **t1148-market-rule.mjs breaks when `day_factors()` grows**: right. It reads the purpose count as
   `lf.length / (DAYS * 6)` (:114); 392 floats give 9.33. Folded: the check is in the file list and Changes, it reads
   `(lf.length - 2 * DAYS) / (DAYS * 6)`, and it runs in the done commands. demandWorkerTools.ts:190 is in the readers
   table; it now takes `K = PURPOSE_KEYS.length` (T-6042), not Neon's `2 + EVERYDAY_KEYS.length`, and still indexes
   from the start, so it is unaffected.
2. **`rush_days_lean_towards_smaller_places` breaks**: right, tests.rs:408 asserts `3 * seg.len()`. Folded into the
   tests list. busmerge.rs's `out_loads3` chunks of three blocks take six.
3. **A closed far place in `place_trip_bands` has no zone**: right about the missing zone (api.rs:159-161 works place to
   place). Folded as a place-to-place weight, but the tilt alone (`Market::tilt` with both places' `tour`), not a full
   `day_weight`: the counter has never taken the rush lean, and adding it there would move going-out and coming-back days.
Since the plan was written: the weekend strength moved from a days.rs constant to the purpose row (`day_tour`), where
`day_rate` and `away` now live; t1148's and the test's breaks, purpose.rs, demandProtocol.ts's comment and the transfers
gap were added; every line number is master's as of 9f768522a.

VERDICT: simplest
edit time: one more weighted column and walk per market pass, measured by one perf_bench NYC run
derived state: none
visible: weekend, holiday and away-day long trips up to half again per touristy end; average day up to +19%; weekdays, going-out and coming-back days unchanged; city totals keep the plain weekend rate
gaps: beta-13 fit and T-5975 counter on the average day (world data); T-1503 gate, window delta, transfers by day, marketRule.ts rows (inherited)
