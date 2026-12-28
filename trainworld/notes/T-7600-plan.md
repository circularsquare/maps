# T-7600 plan: domestic long trips from two rules, nothing set per country

**Off hold (Anita, 12-25 11:08, in the trips abroad session: "and yeah things are no longer on hold. i dont see any issues with current plan").** `T-7600-joint.md` has the order.

Anita agreed to it 12-24 ("yeah sure it's settled"), held it that night, and let it go on 12-25. **Released only together with trips abroad (T-6730) and holiday places (T-6846)**, her words the same hour: A, 0 and B move no trip and may land; **C is held: it is step 1 of the switch days.** The joint order is `notes/T-7600-joint.md` ("the joint file"); on order and queue it wins. The model and its words:
`notes/T-7600-model.md`. Her calls: the table at the top of `notes/T-7600.md`. Paths are from `trainworld/`; `intercity...` is under
`sim/src/demand/`; commands run from the maps root; `s2/` is `artifacts/trainworld/scratch/t7600/s2/`. Every code line: `s2/inventory/report.md`,
written for an earlier form (`th`, `tah`, country sums): where the two differ, **this plan wins**.
First plan check: pass with fixes (`s2/plancheck/report.md`), the fixes are in. Landings A, B, C get task ids from the orchestrators.

## What the player will see
Domestic long trips change everywhere. This plan moves no trip abroad, commute or everyday trip; the same update does move trips abroad and holiday places, and income by region shifts some pairs below. "Today" is the game now.

| | Today | New | Real |
|---|---|---|---|
| China, faraway trips (over 300 km) per person per year | 2.9 | 2.5 | 1.9 |
| US, the same | 5.5 | 5.0 | 4.5 |
| Norway, the same | 0.9 | 1.5 | 3.1 |
| San Francisco - Los Angeles, trips a day both ways | 42,200 | 39,300 | 40,900 |
| New York - Chicago, the same | 66,100 | 27,300 | 27,300 |
| New York - Los Angeles, the same | 78,600 | 15,300 | 13,800 |
| Tokyo - Osaka, the same | 213,000 | 115,000 | 138,000 |
| Moscow - St Petersburg, the same | 84,700 | 42,700 | 38,100 by rail and air |
| Beijing - Shanghai, the same | 34,200 | 8,200 | 23,600 by air alone |

- **The longest trips between a big country's biggest cities fall**, mostly to about real: Hanoi - Ho Chi Minh City 61,000 to 15,800 (10,100 in 2008; 24,400 by air alone in 2025, so it ends below real: `T-7600-pairs.md`). China's fall below real: Shanghai - Guangzhou
  35,500 to 7,400. Players will notice this first, on long high-speed lines.
- **Thinly settled rich countries get more faraway trips**: Australia 1.5 to 2.4 a year, Canada 1.5 to 2.7, Sweden 1.0 to 1.5 (Stockholm - Skane 2,200 to 6,700 a day).
- **All domestic long trips** (25 km up, per person per year) move by group, since nearby trips go from today's levels to one number: Europe's open area
  11-14% down (Germany 41 to 35, the Netherlands 38 to 33), the US +7%, China +11%, Japan +22%, most others +10 to +20%, Kazakhstan +24%.
  World 16.6 to 18.0 a year; faraway 2.0 to 1.7.
- **Far-off territories make nearly a full pot**, since almost their whole country is far away. Over 300 km, made there and going there, per resident per year: Bonaire 0.1 to 5.6, Martinique and Guadeloupe
  0.7 to 2.3, French Guiana 0.7 to 2.4. Honolulu 5.2 to 4.3.
- No label changes.

**Under real** (she fits totals, not pairs; named so nobody is surprised): over 300 km Norway 47%, Finland 47%, Sweden 51%, Australia 77%; at 100-300 km the Netherlands 52%, Switzerland 59%, Denmark 61%,
Sweden 71%, Finland 72%, Korea 81%. Pairs: Beijing - Shanghai above, New York - Miami 14,400 (58,400), New York - Orlando 5,800 (28,000), Madrid - Barcelona 23,900 (38,200), Paris - Lyon 11,200 (24,300 by rail),
Berlin - Munich 5,100 (14,700 by rail and air), Tokyo - Fukuoka 18,900 (26,500); the middle US pair past 500 km at 44%, elsewhere 72%. **Over real**: over 300 km Brazil 2.6x, Russia 2.0x, India 1.6x, Turkey 1.5x;
at 100-300 Brazil 3.1x, Turkey and India 2.5x, Israel 2.0x, Russia 1.8x, Ireland 1.5x; Los Angeles - Las Vegas 71,500 (43,500), Istanbul - Ankara 52,400 (27,400 by rail and air), Rio - Sao Paulo 33,800 (20,000).

Figures: `s2/short/final2.txt` and `final2.json`, "split1.4" (126 countries, 4,944 zones), totals by `s2/inventory/split.py`; a year = 0.365 x trips per 1,000 a day.

## The rule

rule: a person's domestic long trips go by income; nearby ones by the share of the people around them who are in their own country, faraway ones by the share of their country that
lives far away, and then more of them go to the closer, bigger and denser places.

For zones or places i and j of country c, a weekday, `s` the income factor, `u` people in the 250 km2 hexagon over 100,000:

1. **Nearby** = L x g_i x ground(d) x a_j. Only L is new: `g_i` = people x 0.107 x s / `zone_ng`, and `zone_ng` counts foreign people at the border
   weights. So foreign people around you shrink the domestic pot, and trips abroad take nothing from it.
2. **Faraway: how many, then where**, between places whose centres are 250 km or more apart.
   How many: people x P_i, with P_i = W x s x F_i; F_i = the share of the country's people far from i, faded in over 300-700 km. No density on the leaving side.
   Where: shared by `ta_j` x (1 + resort boost of j) x fade-in(d) x d^-1.4, over Q_i, the same product summed over the country. `ta_j` is the arriving weight the game has already
   (attraction x s x u^0.75), untouched. So distance, density and resorts move trips and never change how many a person makes.
   **F_i and Q_i run over the world field, never over the rows**: packs hold 9% of Nigeria's people, 62-89% in ten more countries.
3. **Fit**: L and W to country totals in two bands (100-300 and over 300 km), over and under weighing the same, on the stored sums: **L 0.9993, W 5.51 per 1,000 residents a weekday** (6.43 on the average day, 2.3 a
   year, at US income with the whole country far away). The power 1.4 was picked on counted pairs against 1.0; totals don't depend on it. Typical miss 1.50 at 100-300 km and 1.58 over 300 (today 1.41 and 1.96).
   Made by `s2/short/final2.py`; the joint file's step 5 refits L and W on the rows of the day.

| Exception | Keep or drop | Why |
|---|---|---|
| No faraway domestic trips between places whose centres are under 250 km apart | keep | 0.03% of the world's (measured on an earlier form, `s2/inventory/nearfar.txt`), but **all of Uruguay's, Croatia's and the UAE's (about 1,100, 150 and 70 a day) and a third of Paraguay's**. Their nearby trips past 300 km stay. It keeps W, F and Q out of every stored near total, and lets the distance curve be one factor a pair of places |
| Far-off territories (Bonaire, Guadeloupe, Martinique, French Guiana, Honolulu) get nearly a full pot | keep | the rule as it stands; a rule for them would be one per country |
| No resort boost for residents of the US, Japan, Britain, Korea, Russia, Turkey | keep | as today; ends with the holiday work (T-6846), step 3 of the same switch |
| Japan's 79 resort towns draw nearby trips by their visitors | keep | as today (T-3280) |
| People behind a closed border still count as foreign neighbours | keep | the stored sums count them; it lowers nearby domestic by 4.1% in Armenia, 2.9% in Finland, under 2% elsewhere |
| Zone pairs under 0.01 trips a day are not solved | keep | as today |
| The levels of 9 named countries, the open area's 32 and the default | **drop** | what this plan replaces |

In C trips abroad keep today's budget, sums, border weights, distance curve (0.703), density on both sides and resort boost: equal to the digit.
**Income by region is step 2, right after C** (`notes/T-7600-model.md`, "For income by region"): it changes only a place's faraway leaving weight (`s` in P, so `fh`), averaged inside each country.

**One value a place is enough** for F and Q (`s2/inventory/split.txt`): against sampled zones, 90% of faraway trips leave places whose centre is within 1.3% of their zones' mean; the most trips moved are Osaka's, 8%; larger ratios only where F is near 0. Destinations are at the
centres' distance anyway. A pass for every zone would take about 40 min on one core and is not needed.
**When a zone is added** no other trip moves. A resort zone redrawn or retired moves where its country's faraway trips go, not how many there are.
**A place can hand out a little more or less than its pot, and that stays.** Built places weigh by census people at one centre, the field by satellite people in their hexagons: 104% on average, 9% off in the middle of the 44
countries built 95-105% (Bolivia 1.40, Saudi Arabia 1.16, Austria 0.86). 7 places in Bolivia and Paraguay go over 1.5 times, 0.02% of the trips; values per zone wouldn't change that, since the gap is at the arriving end. The fit and every
figure above include it. Summing over built places would close it, but then every rebuilt zone would move its country's trips a little.

### What domestic shares with trips abroad
Both kinds are built from the same constants in `longhaul.json`, one stored sum and one stored `ta`, so today **retuning any of these for trips abroad would move domestic trips too**:
- both kinds: `eps` and `y_us` (income), `tail_onset_km` (the 300-700 km handover), `near_km` (250) and `min_trips` (0.01);
- nearby: `R`, `A`, `onset_km`, `d0_km`, and the four border numbers `border`, `border_eps`, `open_area`, `open_area_border` (the weights in the domestic share);
- faraway: `u_ref_people`, `TH` (0.75, the draw), and `pull_off` (`market_pull.json`: who sees no resort boost).

Rule to write down: *a retune of trips abroad must not move domestic trips: a constant on this list that has to change for one kind gets a value of its own for it first.* A test pins every value on the list and names the
rule (landing C). **T-6730's landing F (step 4) separates the border weights**: trips abroad then read one number a place (`near_open`) and one per country pair, and the four border numbers are domestic
only; F and G keep them in `longhaul.json` and `market_zones.Field` (agreed). Free to move for trips abroad alone: the distance curve `G` and `D1_km` (domestic has its own 1.4), `Rt`, `THo`,
`eps_t`, `pull_gamma_x`.

## What is stored
| Number | How many | Where | Written by | Rewritten when |
|---|---|---|---|---|
| L, W, 1.4 | 3 | `pipeline/longhaul.json` | by hand | a refit |
| L as `domestic`, 1.4 as `domestic_fall` | 2 | registry `market.rule` | `market_zones.assign_places` | a refit |
| `fh` = P / Q, to 7 digits (as `zone_ng`: the landing compares two runs byte for byte) | 1 a place | rows | the rows step, for every row on every run (field 20 to 40 s to load, then about 80 s on one core, 16 ms a place, measured 12-26) | every run |

- **The country constant is gone, and with it two holes of the first check.** C1 (one resort zone redoing every row): neither W nor anything made from the field is in the rule, so nothing has to be kept out of its hash; a new W, F or
  resort outline rewrites `fh` and the corridor file (10 s) and redoes no row. L and 1.4 are in the hash. C2 (a new country): its first zone gets its number in the run that adds it.
- **No second distance curve in the code.** Faraway domestic trips only ever run at the distance between two places' centres, so the pair's factor holds the difference: `fh` x max(d, D1_km)^`G` / d^1.4, times today's `tail`. It is set
  once a pair in `pair_trip_rule` and in its two copies (`TripPrep`, `marketRule.ts`). The leaving weight is then `pop`, on every zone, place and row already; `ta` arrives as before.
- A row without `fh` makes no faraway domestic trips (`market_pack` opens its rows before Python has written it); `checks/market_check.py` fails on one.

derived state: `fh`, written by the command that writes the rows; nothing refreshed in the game or after an edit.
edit time ok: no loop, cache or scan added; the leaving weight is picked once a pair of places. More zone pairs pass the 0.01 cut: about 2-4% from nearby trips in New York, Tokyo and Riyadh
(`s2/plancheck/pairs.py`, at an L 1.5% lower; output `s3/pairs1.txt`). Memory: nothing a zone, about 0.1 MB on the 14.5 MB rows file.

## Landings
**A, 0 and B are on master (12-25 and 26)**, with T-6730 B and A3 and holidays H1 and H2. Their sections below are the record. **C is next.**

### 0. "Elsewhere" goes (trainworld, with its pipeline readers) - 45 min
"Elsewhere" is a place's departures minus the mean of its trips out and in. In the new form places send and draw very different numbers, so it would invent trips to nowhere (23% of Brazil's faraway trips, all of Uruguay's).
**Dropped, not corrected**: a correction needs each direction of every pair in four places and keeps all this for a number no player sees; without it C has no departures to work out and stores one number a place, not two.
- Sim: `dep`, `leaving_by` (the corridor file gets a new version), `IntercityApi::elsewhere`, `place_elsewhere_split`, `known_trips`, `known_shift`, `near_was` and the copies in `borders.rs` that only they use (`near_scale` and `rule_b` stay); reading and refusing on `zone_dg`, `zone_dt`
  (`build.rs` 194-203, 267); `info()[4]` (`exports.rs:232`) and its print (`market_pack.rs:91`); a selection's last two head numbers (`selection.rs` 427-448, 476, 711-724).
  App: `intercityHead` (`demandSums.ts:27`, "icSel" 3 + 12 a place becomes 1 + 12) and 153, which find those by position; `elsewhere` in `demandSums.ts`, `demandWorkerMarket.ts`, `demandProtocol.ts:518`, `demand.ts`, `intercityView.ts`.
  Pipeline: `country_parts.py` and its test. Docs: `demand-market.md` 14-16, `regional.md` 45-47, `data-register.md` 320, `code-map.md` 636.
- **`market_zones.build` goes on writing `zone_dg`, `zone_dt` until C**: a world run freezes `sim/` but not `pipeline/`, so its older sim would refuse files without them. So 0 needs no empty world queue, and C has one anyway.
- **Who loses it**: `trip_bands` (its elsewhere lines and `--country-parts`), `survey_targets.py compare` (its three elsewhere lines, and the part added to rows of every distance), the demandview explorer's "Elsewhere" and departures. The
  fit board and the pack gate never read it. In its place `compare` prints how much of the country is built (the rows' people over the field's), so a low figure in a partly built country is explained.
- Seen by a player: "No intercity trips are modeled here yet." (`CityInspector.tsx:167`) would show for a city with no trips to other places: for no city today (the fewest is 33 a day each way).
- Done when: the three `figures` lines under "Solve work" give master's "market loads hash", t1148 its 4 PASS lines, and the Rust tests pass with only the elsewhere checks gone (`tests.rs` 1646-1653, 2979-2982, 3232-3373, `t4632.rs`, `t4199.rs`).
  The loads hash can't see a shifted selection answer, so also **one game run** on the typical save (`play.mjs`), in the tree and in master: open the same selection with longer trips; its totals, places and far zones are the same.
- T-6730 gets smaller: `zone_ag`, `zone_at` and `--abroad` were only for this number, so it drops them (its rewritten plan stores no sums per zone at all). Compared: T-5998, which built half of it, 41 + 25 min.

### A. The border fit keeps its near level (world data) - 20 min
- `pipeline/border_fit.py#Inputs`: `NEAR_LEVEL` US 0.910, JP 0.802, open area 1.149, default 0.856, beside `FAR_LEVEL` (60-63), read by a `near_levels` like
  `far_levels` (146-148) in place of 242-244. `open_area` is still read from the rule. One test beside `test_the_far_level_is_the_fits_own`.
- `test_border_fit.py:15` takes `tiny_field` from `test_country_parts.py`, which 0 deletes: copy it into `test_border_fit.py` and drop the import.
- Before C, or the fit silently reads 1.0. Done when `border_fit.py --dry` prints the same tables before and after. Compared: T-7609 33 min, T-7577 47, both several times the size.

### B. Each side of a pair asks for its own rates, nearby and faraway; no figure moves (trainworld) - 85 min
- `intercity.rs#PairRule#pair_rule#Zone#Place`: a `home` flag on the pair (domestic or abroad), and one function that gives a zone's or place's **four numbers for that pair**: leaving nearby and faraway, arriving nearby and faraway.
  In B it returns today's `g`, `t`, `a`, `ta` for both kinds. The four fields are renamed (`rate_g`, `rate_t`, `draw_a`, `draw_ta`), so the Rust compiler finds every caller that reads them directly.
- **All four, so nobody goes through these callers twice**: C changes only the domestic faraway leaving answer (`pop`); the visitors step gives foreign travelers an arriving weight of their own (it turned out to need none: it goes into `tx`, `T-7600-holidays.md`); T-6730's F changes the two leaving
  answers abroad (nearby `g` x `near_open`, faraway `pop`). T-6730's landing E is not built.
- Callers: `intercity/market.rs#apart#directed#eachway#eachway_split#place_residents#eachway_with#place_eachway#zone_place_eachway#zone_row_each`, `ClosedPlace`; `intercity/selection.rs#zone_longer_all`
  (its sums over far places, leaving and arriving, kept apart for domestic and abroad); `intercity/api.rs#place_trip_bands`; `intercity/corridor_file.rs#TripPrep`; `intercity/borders.rs#near_scale`, whose pairs all cross a border.
  Find them by name: landing 0 has moved the lines, and has deleted the `..._rule` copies in `borders.rs`.
- `market.rs#place_share` and `apart`'s own share divide a zone's nearby rate by its place's, so they take the pair too.
- App: `marketRule.ts#directed` and `workSums`' `free` ask one function the same way. **No compiler help here**: `g`, `t`, `a`, `ta` are the rows' names, so grep for them; only those two read them today.
- **Proof 1, every trip bit-equal.** With the same rows, a corridor file from master's WASM and one from the tree's (every pair's sum, each place's totals and 1,024 pairs, as f64), then the zone-level solve's "market loads hash" on two sets.
  The orchestrator runs the first pair at review (a worker may not run a script there). The tree needs the main tree's `registry.json` and `market-rows.json`, or the file's key differs: run it after a freeze and sync, or check the two files are equal first.

      node trainworld/tools/corridor_file.mjs --strict --out <file>                              once in master, once in the tree
      venv/Scripts/python.exe artifacts/trainworld/scratch/t7600/s2/inventory/cmp_corridor.py <master's> <the tree's>
      the three `figures` lines under "Solve work" below, in master and in the tree: same hash

  t1148 prints master's 4 PASS lines (the app's copy).
- **Proof 2, no caller missed.** Proof 1 can't show one: both kinds get the same numbers, so a caller that skips the function gives the same trips. So once, in the tree, the function answers domestic pairs with each of the four numbers x a different factor (1.1,
  1.3, 1.7, 1.9), in Rust and in the app, and the views must still agree with each other: a place pair is the sum of its zone pairs, `TripPrep` = `place_eachway`, `place_trip_bands` and a selection add up to the same trips, t1148 passes. Then it is taken out. The
  report says which checks were run with it in.
- **One game run**, tree and master: 0's selection once more (its sums are now added in two parts, so an f64's last digits may differ; same figures on screen), and one country's panel with its trips across each border (`workSums`, which no check reads).
- Compared: T-6730's plan had 80 for its E, the same callers; T-4632 46 min in two runs, T-5958 56. The second proof is about 10 more. A guess.

### C. The switch, step 1 of the switch days (trainworld for the code, world data for the runs) - 30 + 45 min
Built in the one tree the four steps share. **Checked against master on 12-26 (3ba455b35); where an older line here names a place in the code, this wins:**
- **Run 1 can start on master as it is.** Its Rust tests make their own worlds. Before step 2 of "Order around the switch" (not before run 1): the waiting rows with `near_open` on master, one freeze and sync, the tree rebased.
- B's function is `PairRates::of(home, g, t, a, ta)` (`intercity.rs`), reached only through `Zone::pair_rates` and `Place::pair_rates`; in the app `pairRates` in `marketRule.ts`. C gives it `pop` too and returns that as `t` at home. No caller changes.
- `fh` has its function: `market_zones.far_rate(F, parts, inc, country)`, from T-6730 A3. **Give it the country's own 250 km2 cells, `[(0, own, km)]`, not `F.cells`**: that is what the figures here were made with, while `F.cells` is up to 2.5% off (coarse cells far away) and slower (26 ms a place against 16).
  Its share far away equals `final2.json`'s for 48 places in 8 countries (`s3/fhcheck.py`, `s3/fhfast.py`).
- The constants `FAR_W` and `FAR_FALL` in `market_zones.py` go to `longhaul.json` as `far_w` and `domestic_fall`, and stay as names read from there (`border_fit.py` and its test use them). `far_w` is left out of the registry's rule. `NEAR_ABROAD` and `LIST_STRENGTH` stay for F and H3b.
- **For T-6730 F (agreed with the trips abroad session, 12-26)**: `fh` x max(d, D1_km)^`G` / d^1.4 sits in one function a language, so F can drop the max()^`G` part for both kinds; `PairRates::of` goes on seeing `home` for its arriving side too (abroad will be `ta` x `tx`); income by region (step 2) goes in through `far_rate`, so `fx` takes the same.
  Abroad keeps `t`, `D1_km`, `G` and `eps_t` in `longtrip_fit.py#Market#directed` and in `market_zones.py#Field#_terms`; `directed` keeps its two parts and its signature. `far_w` is 5.51e-3 and `domestic_fall` 1.4, no more digits. `far_curve` goes on reading the module's constant, not the rule it is handed: the field's rule and the registry's have different keys.
- `t7789.rs` already has the place 600 km off at home: C puts `fh` in that place's and place 0's rows in the test (Python writes `fh`, `world_rows` doesn't), and adds no world of its own.
- `tests.rs` lines have moved; go by name: `RULE`, `pipeline_longhaul_and_borders_json_zero_drift_and_fi_ru_closed`, `long_trip_pull_by_destination_excess`, `domestic_levels_move_only_own_residents_domestic_trips`. The skip list of rule keys is at `market_zones.py#assign_places`, `longtrip_fit.py#check`, `test_longtrip_fit.py#base_rule`.
- **Files, run 1**: `sim/src/demand/intercity.rs`, `intercity/build.rs`, `borders.rs`, `corridor_file.rs`, `tests.rs`, `t7789.rs`, `app/src/game/marketRule.ts`, `pipeline/longhaul.json`; `market.rs`, `selection.rs` and `api.rs` only if a caller needs it. **Run 2**: `pipeline/market_zones.py`, `longtrip_fit.py`,
  `test_longtrip_fit.py`, `test_market_zones.py` (new), `checks/market_check.py`, `checks/t1148-market-rule.mjs`, `tools/worker_allowlist.py` with its test, the docs and wiki under "Text", the changelog item.

Run 1, sim and app:
- `pipeline/longhaul.json`: the `domestic` block becomes `"domestic": 0.9993`, with `"domestic_fall": 1.4` and `"far_w": 0.00551` beside it. In this run, because `pipeline_longhaul_and_borders_json_zero_drift_and_fi_ru_closed` loads the file as a `Rule`; the code that flattens the block goes from that test.
  Until run 2, `market_zones.py` and `test_longtrip_fit.py`'s level tests don't fit the file: no rows are made in the tree between the runs, and the report names the tests that fail for it.
- `intercity.rs#Rule`: `domestic` becomes one number, L; `domestic_fall`. **Neither has a default**: a registry without them must not load with a wrong curve. `Row`, `Place`: `fh`. B's function returns `pop` as the faraway
  rate of a domestic pair; `pair_trip_rule` and `TripPrep` give it the faraway factor above, 0 between near places. In the app `marketRule.ts#pairFactors` works that factor out, so it gets the km between the two places' centres (`placeKm`), also where `directed` and `nearScale` call it.
- `intercity/borders.rs#rule_b`: its line for a domestic pair goes with the levels it reads (its answer was never used). `app/src/game/marketRule.ts#MarketRow#Rule#pairFactors` and B's function there.
- **Refused**: today's registry, by itself (its `domestic` is a pair, not a number, and it has no `domestic_fall`). The same command writes rule and rows.
Run 2, pipeline and text:
- `pipeline/market_zones.py#domestic_rule#assign_places#_main`, which writes `fh`. The keys left out of the registry rule are listed in three places (above): one function instead.
- C carries step 3's L and W. The refit is the joint file's step 5, with the pipeline tool of its section 3 (from `s2/short/final.py` and `final2.py`; it takes the folder of the tree it runs on). Stop and report if either moves more than 5%.
- `pipeline/longtrip_fit.py#Market#directed#check`, the deletes below, `checks/market_check.py`, `checks/t1148-market-rule.mjs`, tests, docs, wiki, changelog.
- Compared: T-5998 41 + 25 min, T-6048 42, T-4720 50; T-6732, the nearest in kind, has no minutes on record.

**Order around the switch** (world queue empty and no run live from step 0 to step 7: a run writes its own copy of the rule back). **All four steps are one landing**: a landing takes a tree's whole change as one commit, so they can't go in one by one from a shared tree.
C refuses the old registry, and a landing refuses edited game files, so new rows are made in the tree and lie outside it when it lands. The shared `data/work/market_rows.inputs.json` is not touched: a tree has a
`data/work` of its own, where that file doesn't exist, so the run makes every row. `data/packs` is the shared one, only read here, except that step 3's `--holidays` rewrites `hol` in the holiday places' files (nothing on master reads it).
0. World data first puts its waiting rows (`near_open`, no `dep`; equal to master's in every trip number, checked 12-26) on master. Then in the main tree: `venv/Scripts/python.exe -I trainworld/pipeline/freeze.py`, then `-I trainworld/pipeline/run_commit.py sync`. The main tree's two files are usually uncommitted, and a tree gets the committed ones.
1. Rebase the tree; check its `registry.json` and `market-rows.json` are the main tree's; keep a copy of both: **the state before C**. (With an older registry `--rows` would rewrite shared packs that name a gone zone.)
   The trainworld orchestrator opens a merge window (`agent-tree.mjs hold`) only for step 5, and tells world data the day before.
2. In the tree, for each of the joint file's four steps in turn: `venv/Scripts/python.exe <tree>/trainworld/pipeline/market_zones.py --rows` (7-8 min on 2 cores; stop if it prints "market packs naming a place no zone holds"), then its proof against the step before it, then a copy of the
   two files in `artifacts/trainworld/scratch/t7600/rows/`: `1-domestic/`, `2-income/`, `3-visitors/`, `4-abroad/`. For C the proof is `agent_cargo.py test --demand`, `agent_cargo.py wasm`, t1148, `longtrip_fit.py --check`, `market_check.py` and "Done when" 1-4: **trips abroad equal to the digit is
   proved here**, against step 1's copies.
3. In the tree, the joint file's step 5: the refit tool on the tree's rows (L, W), the border fit, rows; copy to `rows/5-final/`. **Here and not after the landing**: `longhaul.json` is compiled into the sim and the
   app, so a refit on master would need a second landing, with the market shut for over an hour.
4. In the tree: "Done when" 5, solve work, with its stop rule. Nothing has landed yet, so a stop costs nothing.
5. Put the kept files back and land it, one landing with all four task ids, `TW_REGISTRY` and `TW_ROWS` naming `rows/5-final/`: the Rust tests that open the real world read those (`tests.rs#real_world`, 13 calls, one of them in `t4720.rs`), also when the landing runs them again.
6. In the main tree: `market_zones.py --rows` once. Its inputs file sees new code and a new rule, so it makes every row and records it. Both files must equal `rows/5-final/` byte for byte.
7. Demand WASM, then:

       node trainworld/tools/corridor_file.mjs --strict --need-drives
       venv/Scripts/python.exe -I trainworld/pipeline/freeze.py
       venv/Scripts/python.exe -I trainworld/pipeline/run_commit.py sync        puts the freeze's registry and rows on master

Between 5 and 7 master's committed rows are the old ones and the market refuses to open: about 15 minutes, one rows run and the rest. The freeze can't be made earlier: `data/frozen` is shared, and any sync would put the new rows on master before the code. **Nothing else lands from 5 to the sync**, and no tool holds that
(the window ends with the landing, and a sync refuses while one is open): the trainworld orchestrator lands nothing itself and has world data's word that it won't. A hotfix goes from the release branch (joint file, section 5).

### Checks for a builder
All allowed for a Claude worker (`worker_allowlist.py`). In C, the Rust tests that open the real world, t1148 and `--check` wait for step 3 above; C's builder reports the first by name.

    venv/Scripts/python.exe trainworld/pipeline/border_fit.py --dry                          A, C
    venv/Scripts/python.exe -m pytest trainworld/pipeline/test_border_fit.py                 A
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand                    B, C
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm                             B, C
    npm run check --prefix trainworld/app                                                    B, C
    node trainworld/checks/t1148-market-rule.mjs                                             B (master: 4 PASS), C (3 PASS)
    venv/Scripts/python.exe -m pytest trainworld/pipeline/test_longtrip_fit.py               C
    venv/Scripts/python.exe -m pytest trainworld/pipeline/test_market_zones.py               C
    venv/Scripts/python.exe trainworld/tools/wiki_build.py                                   C
    node trainworld/checks/gates.mjs --change feature                                        all

### Done when, for C (1-4 in the tree, new rows against the kept ones, same zone files; 5 in the tree on the whole update, before it lands; 6 at the joint file's step 6)
1. Trips abroad equal to the digit: `s2/inventory/cmp_rows.py <old registry> <old rows> <new registry> <new rows>` says 0 differences (every row's `g t a ta`, the 17,576 near totals
   across a border, the border numbers of the rule).
2. `border_fit.py --dry` (about 8 min) prints the same before and after C, on the same zone files: once on step 1's copies, once on C's rows. It refuses rows without `near_open`. Leave out the lines that print seconds, and commit no table from it: `near_open` already belongs to `zone_nh`.
3. (`final2.json` is from 12-24 19:46. Since then every trip number of a place moved under 1% but for two in Germany and Hong Kong, so it stands.) Domestic: each country's trips of 100-300 km and of over 300 km (both kinds together: `trip_bands` counts by distance, not by kind) within 5% of "split1.4" in `s2/short/final2.json`. **Redo it first if it is
   stale**: the file names what it was made on and a hash of the registry parts it reads; the recipe is the heads of `final.py` (after `pot0.py`) and then `final2.py`, about 40 min on one core. Countries built under 90% (Nigeria,
   Iceland, Palestine, Cambodia, the Bahamas, Laos, Israel, Luxembourg, Nepal, Suriname, Syria) are listed with their coverage, not judged.
4. No place gets over 26 trips a day over 300 km per 1,000 of its residents (expected over 20: Chicago 24.2, New York 22.8, Kansas City 21.4, St. Louis 20.7; today 13 places, New York highest at 27.0).
5. **Solve work**, three sets, before (master at step 0) and after (the tree with `rows/5-final/`): riders by line, and "served zone pairs". `figures` always reads master's committed rows, so the "after" runs start the tree's built
   `sim/target/agent/demand_mem.exe` with the same flags and `TW_GAME_JSON=<tree>/trainworld/app/src/game`. `--player` alone runs with no market, so each names its own (the first flag wins):

       agent_cargo.py figures --parts --rounds 3 --zones nyc --market nyc,phl,pvd,nhv,spf,wor,hfd,lhg,lck --player typical        New York
       agent_cargo.py figures --parts --rounds 3 --zones tyo --market tyo,ngo,osa,szo,shg --player typical                        Japan, dense
       agent_cargo.py figures --parts --rounds 3 --zones riy --market riy,jed,mec,mei,dam,byd,atf,tbu,ynb,baz,adw,waw --player big   Saudi Arabia, thinly settled
   **Master's figures (12-27, main tree's `demand_mem.exe`, the same loads hashes as on 12-25):** served zone pairs New York 0.03 MB, Japan 1.76 MB, Saudi Arabia 1.22 MB; solve 1.0 s, 12 s, 225 s. Over 15% is above 2.02 MB in Japan and 1.40 MB in Saudi Arabia; New York's figure is too small for its two decimals to show 15%.
   A pair takes the same memory in the switch's code, so the MB compare as counts. Logs: `artifacts/trainworld/scratch/t7600/s3/final/solve-*-master.log`.
6. A look at five countries' biggest domestic pairs in the trip explorer, with the joint file's ten.

Stop rules: any difference in 1 or in step 6's byte compare stops the switch. A country more than 5% off in 3 is reported, never tuned. C brings 2-4% more served zone pairs; over 15% on the whole
in any set, stop and ask, before the landing. After it, C is only ever reverted together with the other three steps. After-check about 40 min.
limits: ok. No fixed speed or memory number. One limit goes, `CurveInvariant`: it held the 300-700 km handover smooth at the US's mean row; she doesn't mind smoothness (12-23 ~18:55), and the
handover is unchanged.

## The last step: domestic long trips x 1.2 (Anita, 12-27: "oh yes, want", in 0.6)
Her standing call of 12-23 ("we fit to reality, and then apply 1.2"). It was in this plan as step 4 and was lost when mentions of it were taken out on 12-24 (7d35597cf), so the switch landed without it. **Every domestic long trip, nearby and faraway alike; trips abroad not at all**:
"also dont want the 1.2x to be applied twice for abroad" (12-27). It comes after every fit and is never part of a comparison with real.
- **Where abroad has its own**: `border_fit.py#MULTIPLIER`, inside each border number, which multiplies nearby and faraway trips across that border. A domestic pair never reads a border number, and an abroad pair never reads `domestic` or `fh` (`intercity.rs#factors`, `longtrip_fit.py#directed`). So the two can't meet, with one trap:
  **`FAR_W` is shared** (`far_rate` makes both `fh` and `fx`). Never multiply `FAR_W`, `far_w` or `far_rate`'s answer for both.
- **Change, pipeline only**: `longhaul.json` gets `"domestic_multiplier": 1.2` beside the fitted `domestic` 0.9993 and `far_w`, which stay as they are. `market_zones.registry_rule` leaves the key out and writes `domestic` x it; the line that first writes `row["fh"]` multiplies `far_rate`'s answer by it. `fx`, `tx`, `near_open` and `border_table` are not touched. No sim or app code.
- **Comparisons with real** (`longtrip_fit.py --check`, `fit_board.py`, `survey_targets.py compare`) take it off domestic trips first, the way they treat the one abroad; if they don't treat that one, the report says so.
- **Test** (`test_market_zones.py`): with the multiplier doubled, `domestic` and every `fh` double, and `fx`, `tx`, `near_open` and `border_table` stay the same.
- **Done when**, old rows against new, same zone files: `fx`, `tx`, `near_open`, `g`, `a`, `ta`, `th` and the border table equal to the digit; `domestic` and every `fh` exactly 1.2 times (to the 7 digits stored); trips across three borders equal in the game, three domestic pairs 1.2 times.
- **Cost**: all rows (7-8 min), then freeze and sync. More zone pairs pass the 0.01 cut: 7.3% in New York, 7.8% in Tokyo, 7.7% in Riyadh from nearby trips (measured 12-24, `T-7600-check.md`). The three solve sets once; over 15%, stop and ask.
- **Order**: before T-8004 gives its verdict, since it judges the new modes on these trips. Builder about 30 min, a guess.

## Deleted in C (landing 0 lists its own)
- `market_zones.build`: `zone_dg`, `zone_dt` (and in `checks/market_check.py:111`); files that have them stay valid. `longhaul.json`: the `domestic` block with every level. `domestic_by_country` in the registry rule, Rust and TypeScript. No second model stays; saves hold none of this.
- `longtrip_fit.py`: `fit_level`, `europe_pair`, `fit_levels`, `level_table`, `group_of`, `members`, `domestic_by_group`, `level_groups`, `national_rows`, `band_parts`, `group_rates`, `at`, `spread`,
  `as_total`, `scenario(levels=)`, `--fit`, `--levels`, `--out`, `LEVEL_BANDS`, `TRUST`, `SIDES`, `MIN_DAY`, `MIN_VOTES`, `VOTE_KM`; `--fit` in `tools/worker_allowlist.py`. `--check` and `Market` stay.

## Tests that change
The two `tests.rs` tests with faraway domestic trips (`long_trip_pull_by_destination_excess`, `domestic_levels_move_only_own_residents_domestic_trips`) run on `world_packs()`, four places and no rows, where `fh` is 0. Both need `t7789.rs`'s fifth place (`packs()`) and rows with `fh` put in: one shared helper for the three.

| Test | Now | After |
|---|---|---|
| `tests.rs:718` `RULE` | no `domestic` | `domestic` 1 and `domestic_fall` 1.4; every made-up world shares it |
| `tests.rs#domestic_levels_move_only_own_residents_domestic_trips` | levels [1.2, 3.5] and [0.85, 1.9] scale trips between places 0 and 1 (100 km) | L scales nearby ones between them; `fh` scales faraway ones to the new fifth place; "abroad untouched to the bit" stays; a rule with a pair or without either key: refused |
| `tests.rs#long_trip_pull_by_destination_excess` | domestic resort boost on `t` between places 0 and 1 | on `pop`, from 0 to the fifth place (0 and 1 are too near for faraway trips), same exp(0.8) |
| `tests.rs#pipeline_longhaul_and_borders_json_zero_drift_and_fi_ru_closed` | flattens the `domestic` block | reads the file as it is, and pins every shared constant listed under "What domestic shares with trips abroad" (run 1) |
| `t7789.rs` | a fifth place 600 km off at home, no `fh` | `fh` in the rows: place pair = sum of its zone pairs, `TripPrep` = `place_eachway`, rows round trip; at twice the distance (past 700 km) 2^-1.4 of the trips |
| `test_longtrip_fit.py:22, 129-177, 180-206` | level tests, skip list, `CurveInvariant` | one test: domestic numbers leave trips abroad alone; the rest go |
| `t1148:102-115` | levels block, 4 PASS lines | gone (the first compare runs on the registry's rule), 3 PASS lines |
| `test_market_zones.py` (new; names `docs/regional.md` "Sites, pairs and what is solved" as its rule) | - | `fh` doesn't change with the zone list; F is 0 where nobody lives 300 km off; a changed W redoes no row, a changed L every row |

## Text
Wiki `wiki/between-cities.md` line 5, last two sentences ("Domestic trip levels are set per region: ... a lower level for the longest trips.") become: "Trips inside a country follow the same two rules
everywhere. For nearby trips it counts how many of the people around you live in your country: nearly all of them in the middle of the US, about one in ten in Luxembourg. For trips of 300 km and up it
counts how much of the country lives that far away, so a big spread-out country has many and a small one has none. Those trips are then shared out: bigger and denser places get more, and a place twice as
far gets about 60% fewer." Line 7 (resort towns: each place sends the same number of far trips) stays: it is true in both kinds. Line 34: "how many trips and per-country domestic levels" becomes "how many trips".

Changelog (one item, area demand): "long trips inside a country now follow one rule everywhere. spread-out countries like Australia and Canada get more of the longest trips, and pairs like Beijing and
Shanghai get fewer".

Docs: `docs/regional.md` 23-52 (rule, numbers, the border rule), 73-83 (resort boost, longtrip_fit), 118-122 (row fields); `docs/demand-worldwide.md` 1296-1330; `docs/demand-market.md` 10-16; `docs/code-map.md`
639; `docs/world-run.md` (what redoes every row; the queue empty). `DECISIONS.md` 350 and 352 get a line that replaces them.

## Plan-check answers not given above
- visible: as asked. The form (how many, then where; twice as far, 60% fewer) and the density strength are her calls of 12-24.
- the fixes of the third check (seven), the fourth (three, on landing 0) and the fifth (nine, on B and the switch, 12-24 22:30) are in. readers: inventory section 1, checked by the plan check on e64afcebc.
- goal D6 is not this task's; the tag should go (T-5549 and T-7559 hold it). goals: none further away.

## Risks
1. **A caller missed in B** would keep today's weight in one view only. Guard: the renamed fields (Rust), B's second proof, the new 600 km test. The byte compare and the loads hash can't show it.
2. **An old rule written back** by a world run over the switch. Guard: the empty queue and the refusals.
3. **Trees open across the switch** have old rows with new code after a rebase until they take master's rows.

## Anita's
Nothing open in the design. She plays the whole update, then the publish waits for her word (joint file, step 7). Say with it: the falls on the longest city pairs, the far-off territories (Bonaire 0.1 to 5.6
trips a year, French Guiana 0.7 to 2.4), and that people behind a closed border still count a little.
