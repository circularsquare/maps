# Docs review: demand (12-24)

Share: demand.md, demand-worldwide.md, demand-runtime.md, demand-kernel.md, demand-mode.md, demand-market.md,
demand-sources.md, demand-timing.md, demand-plain.md, regional.md. All read in full.

## Summary

- **Size**: 4,870 lines, about 423,000 characters. demand-worldwide.md is a third of it (135,000), demand-runtime.md 78,000.
- **Could go without losing a rule**: about 30% (423,000 to about 300,000). An estimate: the sizes in the cut plan below,
  each section measured by script and judged by hand. No text was test-cut.
- **Finds**: 23 wrong now (9 of them in demand-plain.md), 5 contradictions inside or between docs, 6 said in several places,
  5 that shouldn't be there, 5 hard to use, 4 design. One find can touch several files; each is counted once.
- **Does the ten-file split help?** Partly. The split by area (sources, timing, mode, kernel, runtime) helps: code comments
  and other docs link those files by heading, and an agent can open one part. Three files hurt:
  - demand-worldwide.md restates nearly every rule of the others before saying why it may not carry over. That second copy
    is where most wrong figures are.
  - demand-market.md has no subject of its own: half is regional.md's rules again, half is memory and workers (runtime's).
  - demand-plain.md is a hand-typed third copy of figures the wiki fills in from the code.
  One rule can sit in five places (its area file, worldwide, plain, SPEC.md, the wiki). The fare weight does, with two values.

"World data" marks finds about what the figures should be, or about packs: the world data orchestrator's.

## 1. demand-plain.md: statements no longer true (first, as asked)

| Line | It says | True now | Evidence |
|---|---|---|---|
| 213-214 | A fare dollar counts 6.0 minutes in the UK, 8.4 Japan, 16 China, 51 India, "to the power -0.7" | 5.5, 7.0, 11.2, 25; power -0.5. US 4.4 is right. Line 260 of the same page already uses 0.5 | `income.ts` `FARE_E` 0.5, worked out from `countryIncome.json` |
| 215-216 | New game fares start at $1.30 in Japan, $0.22 in India | $1.55 and $0.45. US $2.50 is right | `fareDefault.ts` `startNodesAt`, `incomeScale` |
| 225-227 | New York: $1.50 plus $0.10 a km to 20 km, then $0.25; $3.50 at 20 km, $23.50 at 100, $98 at 400; Beijing - Shanghai $75 | $2.50 plus $0.20 a km: $6.50 at 20 km, $22.50 at 100, about $82.50 at 400. Beijing - Shanghai needs working out again | `fareCurve.ts` `START_NODES` times the US scale |
| 38-43 | About 34,000 attractions, all from Wikidata; the world's tourists see 1.08 listed places a trip; Kiyomizu-dera 2.2M, Nagoya Castle 2.7M | 50,378 places (33,746 Wikidata, 16,632 OpenStreetMap). A country's own tourists see its own places, about 2 a trip. No area over 21 visits a resident a year. Kiyomizu-dera 1.75M, Nagoya Castle 2.2M | `attractions.json`; `attractions_json.py` `AREA_MAX`, `TOURIST_POWER` |
| 47-48 | New York 280,000 attraction visits a day, London 410,000, Tokyo 380,000 | About 354,000, 364,000, 391,000, summing the file over the build's own city boxes / 365. The page's area may differ, so the figures are approximate; the order has changed for certain | `attractions.json` |
| 14-17 | Older packs keep an earlier curve until solved again | 4,859 of 4,928 packs are on the one curve; 69 are not (section 5) | pack headers, `gravity.decay_*` |
| 50-52, 58-59 | State lines stop cutting commutes "once re-solved"; trips across zone lines "come with the next rebuild" | Every pack has factor 1; 4,873 of 4,928 carry the cross-line shares | `border_factor`, `everyday_kept_*` |
| 199 | "a boat 480" | 240, 480 or 1,920 by size. Lines 353-354 of the same page have it right | `boats.ts` `BOATS` |
| 320-323 | The worked drive costs $2.00 and $0.13 a km: 18.2 minutes, 58% walk | $2.10 and $0.1365: 18.5 and 59%. Line 262 has the right prices | `kernel.rs` `car_own_usd_trip`, `car_own_usd_km` |

Also: "Last updated 2026-11-06" (line 4), though it was edited as late as 12-22. The notes named at lines 379-380 are in notes/archive/.

**Missing**, though a player would notice them: beach and resort towns worldwide (319 places, T-6732; it names Japan's
79 only), closed borders (no trips at all), people who work at home or on their own farm (T-6307, T-7041).

**Checked and still true**: the distances where the chance halves, one in five into town, airport reach, 1% long commutes, the
pull cap of 20, weekend and holiday rates and which days they fall on, superholiday lengths, the train-against-car curve, walking's
rates and the tenth who won't walk, boarding 2 + 2, changes, waiting room, crowding, 30 minutes for room, 80 minutes for
access, driving to a station, parking at both ends and by income, ownership cost, high-speed, bus, BRT and ferry fare
multiples, bus reach, bus speed (25 km/h floor, about 17 with stops), ferry fans, the plane's cost, the long-trip power, the Channel and Tsugaru crossings.
**On trust**: the two tests' figures, New York's 2.4M legs, London - Paris 30,000, the split examples (52%, 41%), island place names.

## 2. Wrong now, the other docs (in order of harm)

1. **demand-mode.md:13 "Buses are out of scope (Anita, 2026-10-09)"**, and line 15 counts the bus as "car". Buses, BRT and
   trams are lines in demand (`network.rs` `BUS_RIDE_WEIGHT`, `BUS_REACH_M`; demand-kernel.md 108-113, 220-224). It opens the
   mode choice section. Fix: delete the sentence; "car" stands for car and taxi, walking also for cycling (the wiki's wording).
2. **demand-mode.md:38 and 53: the regional market "keeps its damped logit" and "damps the same way"**. Longer trips split by
   1 / cost^8 with no damping (`LONG_POWER` 8, `intercity.rs:838`, `marketRule.ts:80`; regional.md 180-184). Fix: one line, linking regional.md "Mode choice".
3. **demand-worldwide.md country sections give commute curves nothing uses**: Canada d^-1.2 exp(-d/20) (31), China power 1.4 (235),
   India d^-1.65 exp(-d/32.7), "the rule for India" (261-264), Nigeria borrowed (289), Brazil d^-1.8 exp(-d/19) (302-307), Korea 156 km
   (357), Australia borrowed (372). Every country takes d^-1 exp(-d/R): R is 10, 8, 5, 5, 5, 5, 15 km there (`borders.json`; headers of tor, sha,
   mum, sao, seo, syd checked; Lagos itself is one of the 69 packs in section 5). Lines 125-140 ("without a national reach") and 472-485 (the flat near end) describe a case that can't
   happen now, since `commute_reach_default_km` covers every country. Fix: delete the curve bullets; keep the reach rule at 1445-1449.
4. **demand-worldwide.md:1361 "each visit a day counting as 4 people"**: 13 (`market_tourism.json` `beta`; regional.md 87).
5. **demand-worldwide.md:1278-1280 bus lane "never under 30 km/h", about 19 km/h with stops**: 25 (`streets.rs` `BUS_LANE_KMH`), about 17.
6. **demand-worldwide.md:1120-1122 the weekend "runs the weekday's trains (T-2335)"**: weekends run their own counts
   (`Boarding::kind_row`, T-3521; demand-timing.md 61-69).
7. **demand-mode.md:229-230 ownership cost $2.00 and $0.13, a trip $2.90-5.25, $13 a day**: $2.10 and $0.1365, so about $3.05-5.50 and $14
   (`kernel.rs`; demand-worldwide.md 639 is right).
8. **demand-kernel.md:229 "A boat is 2 cars (`BOAT_DEMAND_CARS`)" and 495 "a boat two cars, 480"**: 1, 2 or 8 cars by size (`ferry.rs` `Boat::cars`,
   `boats.ts`). The constant no longer exists. The comment in `api/tests.rs:1606` names it too.
9. **demand-runtime.md:211-212 the pool is "half the logical cores less one, at most 5"**: Auto takes 3 workers from 12 threads, 2 from 6, else 1, and at
   most 2 where the browser hides its memory; only a count picked on the slider reaches 5 (`coresByRule`, `coresMax`). Line 773 says "at most 3".
10. **demand-runtime.md:421-426 the market shares the cities' tables on a small cluster, and searches alone past 256 MB (`MARKET_STRATEGY_BYTES`)**:
    it always searches for itself (`pass.rs` `pass`, T-3256). The constant is gone.
11. **"In every worker" in demand-runtime.md** (40, 94, 99, 105-108, 110, 112, 124, 126, 687): since the split pool (T-3373) a pack opens in its
    holders and the aux worker (`demandClientPacks.ts` 847-854). Lines 221-246 explain that a hundred lines later. Fix: say "in its holders" throughout and move the holding plan to the top.
12. **demand-market.md:157-163 and 182-189**: "recomputes every open city population", "per-city dirty filtering remains future work", "all three
    populations", "each solving worker holds both local APIs and the regional API". Clusters, local solves and the split pool replaced all four. Fix: delete both paragraphs.
13. **demand-market.md:17 the car costs "15 cents a road km"**: each country's fuel and tolls (`countryIncome.json` `car`); 15 cents only for a row without one (`costs.rs` `CAR_USD_PER_KM`).
14. **regional.md:128-129 and 295-296, demand-market.md:84-86 weekend factors 0.30 for commutes and 1.58 for longer trips**: Saturday and Sunday have their own,
    0.37 / 0.24 and 1.69 / 1.48 (`purpose.rs`; demand-timing.md 101, 109). Fix: link the table in demand-timing.md.

Smaller, same kind, not counted apart: demand-timing.md:127-128 says the clock knows "only the three kinds" of day (six, `days.ts` `DAY_KINDS`);
demand-sources.md:356 says outings across zone lines "remain later work", 166-170 describe them; demand-sources.md:240 says other countries' universities need
adapters, tier 0 has them; demand-worldwide.md:1477 gives a default border factor of 0.5 (it is 1 inside a country, 0.05 between countries);
demand-worldwide.md:1456 defends a population grid threshold no rule uses; demand-market.md:69 cites `t1204_signature`, which is gone.
In code: the comment on `startNodesAt` (`fareDefault.ts`) still says Japan $1.30, Germany $1.90, India $0.22.

## 3. Contradictions (which the code follows)

1. Fare weight: plain 214 (-0.7) against mode 56, worldwide 749 and plain 260 (0.5). Code: 0.5.
2. demand-kernel.md:59-62 contradicts itself: a reach "keeps its near end" under the heading "The flat near end". Code: no flat end except in 69 packs.
3. demand-kernel.md:32-34 "a country whose own OD data shows an admin-1 effect can fit one", against 38-40 "1 within any country". `borders.json` has no place for a factor inside a country. Code: 1.
4. demand-sources.md:108 counts escorting as errands; 219 says there is no escort demand. Code: escorting is in the rate.
5. demand-sources.md:11-20 and 48-60: "every place outside the US" is tier 0 with a proxy for jobs, and "everyone else, China included". France, Germany, Brazil, Mexico, New Zealand and
   others use real job counts (demand-worldwide.md, data-register.md). Fix: drop the list, link data-register.md.

## 4. Said in more than one place

| Rule | Where | Keep |
|---|---|---|
| Attractions, the whole recipe | sources 288-354, worldwide 1054-1096, plain 38-49, SPEC 4 | sources |
| Fare weight, starting fares, line fare multiple | mode 55-85, worldwide 748-804, plain 213-227, wiki fares | mode; the wiki for the reader |
| Long-trip market formula and levels | regional 23-83, worldwide 1325-1352, wiki between-cities | regional |
| Changes, passages, buildings, island platforms | kernel 304-342, worldwide 1183-1246, plain 178-194 | kernel |
| Which line riders take, room on trains, riders left behind | kernel 129-194 and 488-535, worldwide 818-830 and 856-887, plain | kernel |
| Weekend rates and touristy places | timing, worldwide 1102-1163, market 98-113, plain 72-102 | timing; market for the formula only |

demand-worldwide.md is on the losing side each time. Its own part is "Why it may not carry over" and "Check" (59 passages, about 36,000 characters).

## 5. World data

- **69 packs are still on an old commute curve with the flat near end**: 66 on d^-1.4 exp(-d/16), and Lagos, Bahrain and Macau on
  d^-1.8 exp(-d/80). Mostly islands, with Cyprus, Malta, Reykjavik (`hou`), Puerto Rico (5), Indonesia
  (9), Spain (3), Russia (4), India (2). Lagos should be on 5 km. Once they are solved, `decay_flat_km`, the borrowed curves and their text can all go.
- 55 packs have no `everyday_kept_*`. Many are islands with no neighbour, which may be right; not checked one by one.
- `domestic_taper_km` is 0 (off) for every country, though `joint_solve.rs` carries it on 57 lines. Use it or delete it.

## 6. Shouldn't be there

1. demand-runtime.md:623-661 "An edit solved aside": never runs for a player. T-7656 (planned) deletes the code; its landing must delete this and the
   mentions at 604-608, 616, 761-771.
2. Measurements and before-and-after figures: demand-market.md 34-70, demand-worldwide.md 1027-1035 and 538-548, demand-runtime.md 193-194, 763-767, regional.md 96-101. To the task notes.
3. History: "300 until T-3856, 600 until T-4224" (kernel 110), T-1464's bus figures (worldwide 1286-1289), "before it d^-0.8" (kernel 57, worldwide 466, 494-500), Japan's old
   curves (worldwide 411-414), plain 340-345. DECISIONS.md already holds why state lines weigh nothing (2026-12-12), so 494-500 can go.
4. demand-worldwide.md 13-440, how each country's packs are built (about 37,000 characters): pipeline rules, not demand rules. data-register.md already has the sources.
5. demand-mode.md 317-328 (byte table layout) and demand-kernel.md 361-371 (bytes a node): the code says it better.

## 7. Hard to use

1. **demand-kernel.md step 4 is one list item of about 280 lines** (124-385) holding some 15 rules: route choice, service span, buses, ferries, changes, complexes,
   buildings, islands, table layout. Its heading, "Access and station-to-station times", names none. Fix: a heading each.
2. **demand-runtime.md "Solving clusters"**: 24,600 characters, one paragraph over 120 lines. The rule an agent needs (local solve, whole solve, idle refresh, in that order) is never stated in one place.
3. demand-worldwide.md "Value of time": the fare weight, starting fares, high-speed, line multiple and transfer fare are one bullet of 57 lines.
4. A cell's stations: kernel step 2 leaves out that at most 3 of the 6 may be tram-only stops (`TRAM_SLOTS`); only worldwide 736-744 says it.
5. code-map.md never links a demand doc from `src/demand/` or the demand workers. One line there, file to section, would do it.

## 8. The design itself (possible tasks)

1. **demand-plain.md against the wiki.** The wiki has the same subjects for the same kind of reader, with figures filled in from the code. The plain page has 40 commits since
   11-20 and nine false statements. Either it goes and the wiki takes what only it has (Anita's two tests, worked examples), or its figures are filled in the same way. The page is hers: her call.
2. **Settings that are zero for everyone**: `asc_rail`, `everyday_asc_rail`, `COUNTRY_ASC_RAIL`, `walk_bonus_min`, `prune_trips`, and `walk_easy_min` with `w_walk_far` equal to `w_walk`. The docs spend
   paragraphs saying they do nothing. Two Rust tests set them; whether a sweep does wasn't checked.
3. **The unsplit pool (`?split=0`)**: a second way to deal work, with its own rules (runtime 255-258, 781-800). T-7656's plan keeps it for perf_bench and the phone's one worker. When T-6260 is done, see whether the phone can use the split code with one worker.
4. **The old curve kinds** (flat, borrowed, borrowed_zone, fitted): see section 5.

## 9. Cut plan (each row is one agent, one sitting; in this order)

| Edit | Characters before | After |
|---|---|---|
| A. The fixes of sections 1-3: numbers and false sentences only | 423,000 | about 415,000 |
| B. demand-worldwide.md: each entry becomes the rule's name and link, why it may not carry over, and the check | about 97,000 (outside the country sections) | about 50,000 |
| C. Country sections and Tier 0 (13-440) out of it to a pipeline doc, less curves and history | about 37,000 | about 24,000 |
| D. demand-runtime.md: after T-7656 lands. Holding plan first, "Solving clusters" as an ordered list with headings, measurements out | 78,000 | about 58,000 |
| E. demand-kernel.md: step 4 split under headings; history and byte counts out | 50,000 | about 42,000 |
| F. demand-market.md merged away: lean and touristy zones to regional.md, composition and corridor book to runtime; the rest dropped | 17,000 | about 9,000 |
| G. demand-mode.md, demand-sources.md, regional.md, demand-timing.md: history, layouts and measurements out | 108,000 | about 92,000 |
| H. demand-plain.md: her answer on 8.1. If it stays, corrected only | 33,000 | about 30,000, or 0 |

B before C, and check DECISIONS.md for each reason before cutting it. Headings that code comments cite must keep their names or have the comment changed
(`git grep "docs/demand"` lists them; "Access and station-to-station times" and "Warm-up and the worker pool" are cited most).

## 10. What I checked, what I took on trust

**In the code or data**: `Params` defaults, `purpose.rs` rows, shared constants, fares and income, attractions file, boats, buses, `borders.json`, `longhaul.json`, resort settings, plane and crossing costs, the pool's size, the market's
pass, weekend trains, holiday weeks, every pack header's curve and cross-line arrays. A script looked for every backticked name and path in the ten docs: only `MARKET_STRATEGY_BYTES` and `t1204_signature` are missing (it misses names that survive only in comments, as `BOAT_DEMAND_CARS` does).

**On trust**: the order of steps in runtime's local solve, focus pool and refine rules (names and constants exist; behaviour not traced); search details in kernel step 4 (leaf stations, late lines, change nodes); school, university
and medical build rules; country source descriptions; every measured figure; what interface text the docs quote. demand-views.md, SPEC.md and the wiki were only looked at where these ten overlap them. Nothing was run in the game.
