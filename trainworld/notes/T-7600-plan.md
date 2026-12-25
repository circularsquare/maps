# T-7600 plan: domestic long trips from two rules, nothing set per country

DRAFT, 2026-12-24 night. **Not to be built or scheduled until Anita says so in her own words.** The model and its words:
`notes/T-7600-model.md`. Her calls: the table at the top of `notes/T-7600.md`. Paths are from `trainworld/`; `intercity...` is under
`sim/src/demand/`; commands run from the maps root; `s2/` is `artifacts/trainworld/scratch/t7600/s2/`. Every code line: `s2/inventory/report.md`,
written for an earlier form (`th`, `tah`, two country sums): where the two differ, **this plan wins**.
First plan check: pass with fixes (`s2/plancheck/report.md`), the fixes are in. Landings A, B, C get task ids from the orchestrators.

## What the player will see

Domestic long trips change everywhere. Trips abroad, commutes and everyday trips don't. Figures are at the fitted level: step 4 of "The rule" is
applied after, equally to every new figure. "Today" is the game now.

| | Today | New | Real |
|---|---|---|---|
| China, faraway trips (over 300 km) per person per year | 2.9 | 2.4 | 1.9 |
| US, the same | 5.5 | 4.4 | 4.5 |
| Norway, the same | 0.9 | 1.4 | 3.1 |
| Tokyo - Osaka, trips a day both ways | 213,000 | 107,000 | 138,000 |
| Beijing - Shanghai, the same | 34,200 | 8,600 | 23,600 by air alone |
| Moscow - St Petersburg, the same | 84,700 | 31,700 | 38,100 by rail and air |
| Los Angeles - New York, the same | 78,600 | 16,600 | 13,800 |

- **The longest trips between a big country's biggest cities fall a lot.** Shanghai - Guangzhou 35,500 to 7,600, Hanoi - Ho Chi Minh City 61,000 to 17,200
  (real 10,100), Chicago - New York 66,000 to 19,100 (27,300). Players will notice this first, on long high-speed lines.
- **Thinly settled rich countries get more faraway trips**: Australia 1.5 to 2.4 a year, Canada 1.5 to 2.3, Sweden 1.0 to 1.7 (Stockholm - Skane 2,200 to 10,400 a day).
- **All domestic long trips** (25 km up, per person per year) move by group, since nearby trips go from today's levels to one number: Europe's open area
  13-15% down (Germany 41 to 35, the Netherlands 38 to 33), the US +3%, China +9%, Japan +19%, most others +8 to +18%, Kazakhstan +22%.
  World 16.6 to 17.6 a year; faraway 2.0 to 1.6.
- No label or screen in the game changes.

**Under real** (she fits totals, not pairs; named so nobody is surprised): over 300 km Norway 44%, Finland 52%, Sweden 59%, Australia 76%; at 100-300 km the Netherlands 51%,
Switzerland 58%, Denmark 60%, Sweden 69%, Finland 70%, Korea 80%. Pairs: Beijing - Shanghai above, Tokyo - Osaka 77%, Madrid - Barcelona 30,700 (38,200), Paris - Lyon 11,600 (24,300 by
rail), Berlin - Munich 8,200 (14,700 by rail and air), and most US pairs past 500 km (the middle one at 28%). **Over real**: Brazil 2.5x, Russia 1.9x, India 1.6x, Turkey 1.5x over 300 km;
Brazil 3.1x, Turkey 2.5x, India 2.4x, Israel 1.9x, Ireland 1.5x at 100-300; Rio - Sao Paulo 28,700 (20,000), Istanbul - Ankara 48,700 (27,400 by rail and air).

Figures: `s2/short/final.txt` and `final.json` (126 countries, 4,944 zones), totals by `s2/inventory/afterdensity.py`; a year = 0.365 x trips per 1,000 a day.

## The rule

rule: a person's domestic long trips go by income; nearby ones by the share of the people around them who are in their own country, faraway
ones by how much of the country lives far away.

For zones or places i and j of country c, a weekday, `s` the income factor, `u` people in the 250 km2 hexagon over 100,000:

1. **Nearby** = L x g_i x ground(d) x a_j. Only L is new: `g_i` = people x 0.107 x s / `zone_ng`, and `zone_ng` counts foreign people at the border
   weights. So foreign people around you shrink the domestic pot, and trips abroad take nothing from it.
2. **Faraway**, between places whose centres are 250 km or more apart = k_c x th_i x tail(d) x ta_j x (1 + resort boost of j).
   `th_i` = people x s: **no density on the leaving side** (Anita, 12-24). `ta_j` is the arriving weight the game has already, attraction x u^0.75, untouched.
   `tail` = today's fade-in over 300-700 km x max(d, 171.2)^-0.703. `k_c` = W / (the country's sum of people x s x u^0.75 x resort boost).
   **The sum runs over the world field, never over the rows**: packs hold 9% of Nigeria's people, 62-89% in ten more countries.
   `k_c` is worked out from geography, for every country on the field (236), so a country's first zone needs nothing new.
3. **Fit**: L and W to country totals in two bands (100-300 and over 300 km), over and under weighing the same, on the stored sums: **L 0.9775, W 0.7556** (11.2 per 1,000 a day at
   500 km). Typical miss 1.50 at 100-300 km and 1.55 over 300 (today 1.41 and 1.96). Made by `s2/short/final.py`; landing C refits both on the zone files of the day.
4. **Last**: both fitted numbers x 1.2 (Anita's standing call, 2026-12-23). `longhaul.json` keeps the fitted numbers and this one
   apart; `domestic_rule` multiplies. Never part of a comparison with real.

| Exception | Keep or drop | Why |
|---|---|---|
| No faraway domestic trips between places whose centres are under 250 km apart | keep | 0.03% of the world's (measured on an earlier form, `s2/inventory/nearfar.txt`), but **all of Uruguay's (1,077 a day), Croatia's (148) and the UAE's (73), and a third of Paraguay's (137 of 405)**. Their nearby trips past 300 km stay. Keeping it for such countries alone would be a rule per country and put `k_c` back into their stored rows. The exception keeps `k_c` and W out of every row |
| No resort boost for residents of the US, Japan, Britain, Korea, Russia, Turkey | keep | as today; ends with the holiday work (T-6846) |
| Japan's 79 resort towns draw nearby trips by their visitors | keep | as today (T-3280) |
| People behind a closed border still count as foreign neighbours | keep | the stored sums count them; it lowers nearby domestic by 4.1% in Armenia, 2.9% in Finland, under 2% elsewhere |
| Zone pairs under 0.01 trips a day are not solved | keep | as today |
| The levels of 9 named countries, the open area's 32 and the default | **drop** | what this plan replaces |

Trips abroad keep today's budget, sums, border weights, density on both sides and resort boost: equal to the digit.
**Income by region is a later step of its own**: it changes only `s` in `th` (a richer region's people leave more), averaged inside each country.

**Other zones' trips when one is added.** An ordinary new zone moves none. A zone with a resort boost that is redrawn or retired moves its whole country's
faraway trips, since the boost is part of the country's sum: Riga's is 32% of Latvia's, Lisbon's 23% of Portugal's, over 1% for 63 of 318.

**A country's shares don't add up to exactly 1, and that stays.** The packs' weights over the field's come to 1.16 in Sweden, 1.18 in Finland, 1.37 in Bolivia; the mean gap over the
80 countries built 95-105% is 8% (`s2/inventory/sharesum.txt`, "full"). The cause is not that a place counts jobs: rescaling each pack to its people leaves 7%. The packs have census people and the field
satellite people, so they sit in different hexagons. Today's sums have the same gap (demand-worldwide.md "Attraction inside a pack"), and the fit and every figure above include it. Adding up the packs, with
the field only for the unbuilt part, would close it, but then every rebuilt zone would move its country's trips a little, and totals are off by a factor of 1.55 anyway.

### What domestic shares with trips abroad
Both kinds are built from the same constants in `longhaul.json`, one stored sum and one stored `ta`, so today **retuning any of these for trips abroad would move domestic trips too**:
- both kinds: `eps` and `y_us` (income), `tail_onset_km` (the 300-700 km handover);
- nearby: `R`, `A`, `onset_km`, `d0_km`, and the four border numbers `border`, `border_eps`, `open_area`, `open_area_border` (the weights in the domestic share);
- faraway: `G`, `D1_km`, `u_ref_people`, `TH` (0.75, the draw), and `pull_off` (`market_pull.json`: who sees no resort boost).

Rule to write down: *a retune of trips abroad must not move domestic trips: a constant on this list that has to change for one kind gets a value of its own for it first.* No second setting and no second array now;
a test pins every value on the list and names the rule (landing C). **T-6730's landing F separates the border weights**: its C stores sums of their own for trips abroad (`zone_wg`, `zone_wt`), F makes trips abroad
read them, and the four border numbers are then domestic only. T-6730's plan has to say that F and G keep them in `longhaul.json` and `market_zones.Field`. Free to move for trips abroad alone: `Rt`, `THo`, `eps_t`, `pull_gamma_x`.

## What is stored

| Number | How many | Where | Written by | Rewritten when |
|---|---|---|---|---|
| L, W, the last step | 3 | `pipeline/longhaul.json` | by hand | a refit |
| L; `k_c` as `far_home` | 1; 236 | registry `market.rule` | `market_zones.assign_places` | every `market_zones` run (12 s to load the field) |
| `fh`: faraway domestic trips a resident makes a weekday | 1 a place | rows | the rows step, for every row on every run (1.1 s) | every run |

- **`th` and the arriving weight need no field.** `ta` is the same number to the digit (`build.rs:262`; checked against the rows, `s2/inventory/afterdensity.txt`), and `th` is `pop` x the income factor, both on every zone,
  place and row already (`intercity.rs:632, 711, 1008`). Against the plan before this decision that saves two numbers a row, 16 bytes a zone, two constants, the country's second sum, and half of landing B.
- **`far_home` stays out of the rule's hash** (`market_zones.py:759`, one line). No row holds anything made from `k_c` or W, so a changed `k_c` or a new W redoes no row, only `fh` and the corridor
  file (10 s). L is in the hash: a new L redoes every row, as for any rule change.
- **`dep` in a row is all departures but the faraway domestic ones.** The sim adds `pop x fh` to places and open zones after the rows are read (a zone's `dep` is summed before, `build.rs:269, 402`);
  `tools/demandview/helper.py:81, 181` adds it too. Python never adds into `dep`, so a partial run can't add it twice.
- A row with no `fh` reads 0 (`market_pack` opens its rows before Python has written it): only "elsewhere" comes out short. `checks/market_check.py` fails on a row without it.
- **"Elsewhere" (trips to places with no zone) stays** because the agents' `trip_bands` and fit boards need it to compare partly built countries with surveys. Players never
  see the number. Follow-up, own task: drop it with `dep`, `zone_dg`, `zone_dt`, `fh` and `country_parts.py`, before T-6730's C adds two more arrays for it.

derived state: `far_home` and `fh`, one command writes both; nothing refreshed in the game or after an edit. `fh` at a place's centre stands for its zones (within 0.5% in 22 of 27 places tried, 5% in Oslo).
edit time ok: no loop, cache or scan added; the leaving weight is picked once a pair of places. More zone pairs pass the 0.01 cut: about 7-8% from nearby trips in New York, Tokyo and Riyadh once
step 4 is in (`s2/plancheck/pairs.py`). Memory: nothing a zone, about 0.1 MB on the 14.5 MB rows file.

## Landings

Order: A, then B, then C; A and B may run side by side. All three are in before a publish that carries any of them.

### A. The border fit keeps its near level (world data) - 20 min
- `pipeline/border_fit.py#Inputs`: `NEAR_LEVEL` US 0.910, JP 0.802, open area 1.149, default 0.856, beside `FAR_LEVEL` (60-63), read by a `near_levels` like
  `far_levels` (146-148) in place of 242-244. `open_area` is still read from the rule. One test beside `test_the_far_level_is_the_fits_own`.
- Before C, or the fit silently reads 1.0. Done when `border_fit.py --dry` prints the same tables before and after.
- Compared: T-7609 33 min, T-7577 47, both several times the size.

### B. Domestic pairs ask for their own leaving weight; no figure moves (trainworld) - 45 min
- `intercity.rs#PairRule#pair_rule#Zone#Place`: a `home` flag on the pair, and one function that gives a zone's or place's faraway leaving weight for it. In B it returns `t` both ways. The field `t` is renamed
  (`t_abroad`), so the compiler finds every caller that reads it directly. The arriving weight `ta` is the same on both sides and stays as it is.
- Callers: `intercity/market.rs#apart#directed#eachway#eachway_split#place_residents#eachway_with#place_eachway#zone_place_eachway#zone_row_each`, `ClosedPlace`; `intercity/selection.rs#zone_longer_all`
  (only the trips leaving the zone need their sum over far places split in two); `intercity/api.rs#place_trip_bands`; `intercity/corridor_file.rs#TripPrep`. `intercity/borders.rs` is only asked about pairs
  across a border.
- This is T-6730's landing E for the domestic side.
- **Proof that every trip is bit-equal**: with the same rows, a corridor file from master's WASM and one from the tree's (every pair's sum, each place's totals and 1,024
  pairs, as f64), then the zone-level solve's "market loads hash" on two sets. The orchestrator runs the first pair at review (a worker may not run a script there):

      node trainworld/tools/corridor_file.mjs --strict --out <file>                              once in master, once in the tree
      venv/Scripts/python.exe artifacts/trainworld/scratch/t7600/s2/inventory/cmp_corridor.py <master's> <the tree's>
      the three `figures` lines under "Solve work" below, in master and in the tree: same hash

- Compared: T-4632 46 min in two runs on the same files, T-5958 56.

### C. The switch (trainworld for the code, world data for the runs) - 40 + 50 min
Run 1, sim and app:
- `intercity.rs#Rule`: `domestic` becomes L; `far_home`. `Row`, `Place`: `fh`. B's function returns `pop` for a domestic pair, whose faraway factor is `far_home` x the leaving place's income factor, and 0 between
  near places (`pair_trip_rule`, `TripPrep`).
- `intercity/build.rs#build_for#world_rows_for`: `dep` as under "What is stored", with faraway abroad `x (1 - zone_dt)`.
- **Refused**: a world whose rule has no `far_home` for a country it holds, a pack with no `zone_dg` ("run pipeline/market_zones.py --rows"). Rows keep their shape, so old rows can't be told by themselves; the same
  command writes them and `far_home`.
- `intercity/api.rs#place_elsewhere_split`: domestic faraway from `pop x fh`, still equal to the departures within 1e-6. `app/src/game/marketRule.ts#Rule#pairFactors#directed` (its rows have `pop`).

Run 2, pipeline and text:
- `pipeline/longhaul.json`; `pipeline/market_zones.py#domestic_rule#assign_places#plan_rows#_main` and a function for the country sums and `fh`. The keys left out of the registry rule are listed in three places
  (`market_zones.py:850`, `longtrip_fit.py:573`, `test_longtrip_fit.py:22`): one function instead.
- L and W refitted with `s2/short/final.py` on the zone files of the day. Stop and report if either moves more than 5% from step 3.
- `pipeline/longtrip_fit.py#Market#directed#check`, the deletes below, `tools/demandview/helper.py`, `checks/market_check.py`, `checks/t1148-market-rule.mjs`, tests, docs, wiki, changelog.
- Compared: T-5998 41 + 25 min, T-6048 42, T-4720 50; T-6732, the nearest in kind, has no minutes on record.

**Order around the landing** (world data; the world queue empty and no run live from step 0 to step 6: a run writes its own copy of the rule back). C refuses the old registry, and a landing refuses
edited game files, so the new rows are made in C's tree and lie outside it when it lands. The shared `data/work/market_rows.inputs.json` is not touched: a tree has a
`data/work` of its own (`agent-tree.mjs:73-75`), where that file doesn't exist, so the run makes every row. `data/packs` is the shared one, only read here.
0. In the main tree: `venv/Scripts/python.exe -I trainworld/pipeline/freeze.py`, then `-I trainworld/pipeline/run_commit.py sync`. The main tree's two files are usually uncommitted, and a tree gets the committed ones.
1. Rebase C's tree; check its `registry.json` and `market-rows.json` are the main tree's; keep a copy of both. (With an older registry `--rows` would rewrite shared packs that name a gone zone.)
2. In the tree: `venv/Scripts/python.exe <tree>/trainworld/pipeline/market_zones.py --rows` (7-8 min on 2 cores). Stop if it prints "market packs naming a place no zone holds".
3. In the tree, with the new files in place: `agent_cargo.py test --demand`, `agent_cargo.py wasm`, t1148, `longtrip_fit.py --check`, `market_check.py`, and "Done when" 1-6 (its runs read the tree's `app/src/game`, so before step 4).
4. Copy the two new files to `artifacts/trainworld/scratch/t7600/rows/`, put the kept ones back, and land with `TW_REGISTRY` and `TW_ROWS` naming the new ones: the 11 Rust tests that open
   the real world read those (`tests.rs:2244`), also when the landing runs them again.
5. In the main tree: `market_zones.py --rows` again. Its inputs file sees new code and a new rule, so it makes every row and records it. Both files must equal the copies of step 4 byte for byte.
6. Demand WASM, then:

       node trainworld/tools/corridor_file.mjs --strict --need-drives
       venv/Scripts/python.exe -I trainworld/pipeline/freeze.py
       venv/Scripts/python.exe -I trainworld/pipeline/run_commit.py sync        puts the freeze's registry and rows on master

Between 4 and 6, about 15 minutes, master's committed rows are the old ones and the market refuses to open; nothing else lands meanwhile.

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

### Done when, for C (new rows against the kept ones, same zone files)
1. Trips abroad equal to the digit: `s2/inventory/cmp_rows.py <old registry> <old rows> <new registry> <new rows>` says 0 differences (every row's `g t a ta`, the 17,576 near totals
   across a border, the border numbers of the rule).
2. `border_fit.py --dry` prints A's tables.
3. Domestic, step 4 divided out: each country's trips of 100-300 km and of over 300 km (both kinds together: `trip_bands` counts by distance, not by kind) within 5% of `s2/short/final.json`'s. **Redo it first if it is stale**: `final.txt` names the files it was made on and a hash of the
   registry parts it reads; the recipe is the head of `final.py` (after `pot0.py`; about 35 min on one core). Countries built under 90% (Nigeria, Iceland, Palestine, Cambodia, the Bahamas, Laos, Israel, Luxembourg,
   Nepal, Suriname, Syria) are listed with their coverage, not judged.
4. No place gets over 22 trips a day over 300 km per 1,000 of its residents, step 4 divided out (expected: New York 20.9, the only one over 20; today 13 are, New York highest at 27.0).
5. **Solve work**, three sets, before and after: riders by line, and "served zone pairs". `--player` alone runs with no market, so each names its own (the first flag wins):

       agent_cargo.py figures --parts --rounds 3 --zones nyc --market nyc,phl,pvd,nhv,spf,wor,hfd,lhg,lck --player typical        New York
       agent_cargo.py figures --parts --rounds 3 --zones tyo --market tyo,ngo,osa,szo,shg --player typical                        Japan, dense
       agent_cargo.py figures --parts --rounds 3 --zones riy --market riy,jed,mec,mei,dam,byd,atf,tbu,ynb,baz,adw,waw --player big   Saudi Arabia, thinly settled

   `figures` always reads master's committed rows, so the "after" runs start the built `sim/target/agent/demand_mem.exe` with the same flags
   and `TW_GAME_JSON=<tree>/trainworld/app/src/game` while the new files are there (step 3): it reads `attractions.json` from that folder too, which the `rows/` folder doesn't have.
6. A look at five countries' biggest pairs in the trip explorer.

Stop rules: any difference in 1 or in step 5's byte compare stops the landing. A country more than 5% off in 3 is reported, never tuned. 7-8% more served zone pairs is expected; over 15%
in any set, stop and ask. After-check about 40 min.
limits: ok. No fixed speed or memory number. One limit goes, `CurveInvariant`: it held the 300-700 km handover smooth at the US's mean row; she doesn't mind smoothness (12-23 ~18:55), and the
handover is unchanged.

## Deleted, all in C
- `longhaul.json`: the `domestic` block with every level. `domestic_by_country` in the registry rule, Rust and TypeScript. No second model stays; saves hold none of this.
- `longtrip_fit.py`: `fit_level`, `europe_pair`, `fit_levels`, `level_table`, `group_of`, `members`, `domestic_by_group`, `level_groups`, `national_rows`, `band_parts`, `group_rates`, `at`, `spread`,
  `as_total`, `scenario(levels=)`, `--fit`, `--levels`, `--out`, `LEVEL_BANDS`, `TRUST`, `SIDES`, `MIN_DAY`, `MIN_VOTES`, `VOTE_KM`; `--fit` in `tools/worker_allowlist.py:61`. `--check` and `Market` stay.

## Tests that change

| Test | Now | After |
|---|---|---|
| `intercity/tests.rs:718` `RULE` | no `far_home` | has it for every code the made-up worlds use: AA, BB, CC and the names swapped in (FR GB CH DE LI US MA TR FI RU). t4199, t4632 and drives.rs share it |
| `tests.rs:2940` | levels [1.2, 3.5] and [0.85, 1.9] scale domestic trips | L and `k_c` do; "abroad untouched to the bit" stays; no `far_home` or `zone_dg`: refused |
| `tests.rs:2924-2925` | domestic resort boost on `t` | on `pop`, same exp(0.8) |
| `tests.rs:913-935, 962` | flattens `domestic` by hand | reads the new keys, adds `far_home`; pins every shared constant listed under "What domestic shares with trips abroad" |
| `tests.rs:3321` `elsewhere_split_by_country` | domestic faraway from `zz.t` x parts | from `pop x fh` |
| new, beside `tests.rs:748` | no made-up domestic pair over 250 km | a fifth place 600 km off in AA: place pair = sum of its zone pairs, `TripPrep` = `place_eachway`, rows round trip |
| `test_longtrip_fit.py:22, 129-177, 180-206` | level tests, skip list, `CurveInvariant` | one test: domestic numbers leave trips abroad alone; the rest go |
| `t1148:102-115` | levels block, 4 PASS lines | gone (the first compare runs on the registry's rule), 3 PASS lines |
| `test_market_zones.py` (new) | - | country sums don't change with the zone list; a changed `far_home` redoes no row, a changed L every row |

## Text

Wiki `wiki/between-cities.md` line 5, last two sentences ("Domestic trip levels are set per region: ... a lower level for the longest trips.") become: "Trips inside a country follow the same two rules
everywhere. For nearby trips it counts how many of the people around you live in your country: nearly all of them in the middle of the US, about one in ten in Luxembourg. For trips of 300 km and up it
counts how much of the country lives that far away, so a big spread-out country has many and a small one has none. Places get those trips by their people, dense places more than their share, and a place twice as
far gets about 40% fewer." Line 7, "People don't travel more because of it: each place sends the same number of far trips, just more of them to resort destinations." becomes "It moves trips more than it adds
them: the resort towns' share goes up and every other place's goes down." Line 34: "how many trips and per-country domestic levels" becomes "how many trips".

Changelog (one item, area demand): "long trips inside a country now follow one rule everywhere. spread-out countries like Australia and Canada get more of the longest trips, and pairs like Beijing and
Shanghai get a lot fewer".

Docs: `docs/regional.md` 23-52 (rule, numbers, the border rule), 73-83 (resort boost, longtrip_fit), 118-122 (row fields); `docs/demand-worldwide.md` 1296-1330; `docs/demand-market.md` 10-16; `docs/code-map.md`
639; `docs/world-run.md` (what redoes every row; the queue empty). `DECISIONS.md` 350 and 352 get a line that replaces them.

## Plan-check answers not given above
- visible: as asked. The density strength is decided (none leaving, 0.75 arriving).
- readers: inventory section 1, checked by the plan check on e64afcebc.
- goal D6 is not this task's; the tag should go (T-5549 and T-7559 hold it). goals: none further away.

## Risks
1. **A caller missed in B** would keep today's weight in one view only. Guard: the renamed field, the byte compare, the loads hash, the new 600 km test.
2. **An old rule written back** by a world run over C. Guard: the empty queue and the refusals.
3. **Trees open across C** have old rows with new code after a rebase until they take master's rows.

## Open questions, Anita's
1. One update or two? On 12-23 she wanted the domestic and the abroad fits to come out together. Trips abroad is on hold until she picks it up, so together means this waits for it.
2. Her go. Say with it: the falls on the longest city pairs, that people behind a closed border still count a little, and that the border weights are shared with trips abroad until its own switch.
