# T-7600 plan: domestic long trips from two rules, nothing set per country

DRAFT, 2026-12-24 night. **Not to be built or scheduled until Anita says so in her own words.** Replaces the 12-23 draft in
this file. The model and its words: `notes/T-7600-model.md`. Her calls: the table at the top of `notes/T-7600.md`. Code
inventory with every line: `artifacts/trainworld/scratch/t7600/s2/inventory/report.md`. Paths are from `trainworld/`;
`intercity...` is under `sim/src/demand/`. Commands run from the maps root.

## What the player will see

Domestic long trips change everywhere. Trips abroad, commutes and everyday trips don't. Five examples, at the fitted level
(step 4 of "The rule" is applied after, equally to every "new" figure). "Today" is the game now.

| | Today | New | Real |
|---|---|---|---|
| China, faraway trips (over 300 km) per person per year | 2.9 | 2.4 | 1.9 |
| US, the same | 5.5 | 4.5 | 4.5 |
| Norway, the same | 0.9 | 1.3 | 3.1 |
| Tokyo - Osaka, trips a day both ways | 213,000 | 104,000 | 138,000 counted |
| Beijing - Shanghai, trips a day both ways | 34,200 | 7,500 | 23,600 by air alone |

In words:
- **The longest trips between a big country's biggest cities fall a lot.** Los Angeles - New York 79,000 to 15,500, Delhi - Mumbai
  45,800 to 7,700, Karachi - Lahore 79,000 to 9,800, Moscow - St Petersburg 85,000 to 32,000. This is the change players will
  notice first: a long high-speed line in China or India carries far fewer people.
- **Thinly settled rich countries get more faraway trips.** Australia 1.4 to 2.4 a year, Canada 1.5 to 2.3, Stockholm - Skane
  2,200 to 9,000 a day, Auckland - Christchurch 300 to 5,500.
- **All domestic long trips together** (25 km up, per person per year): Europe's open area 9-19% down (Germany 41 to 34, the
  Netherlands 38 to 32), the US +5%, China +7%, Japan +16%, Australia +22%. Largest rises: Mongolia +58%, Israel +42%, the Emirates +37%,
  Kazakhstan +35%, Bolivia +34%. World: 16.7 to 17.6 a year; faraway 2.0 to 1.6.
- No country's number, no cap. No label or screen in the game changes.

**Under real at the fitted level** (she fits totals, not pairs; named so nobody is surprised). Over 300 km: Norway 44%, Finland
55%, Sweden 56%, Australia 76% of real. At 100-300 km: the Netherlands 50%, Switzerland 57%, Denmark 58%, Sweden 72%, Finland 75%. Pairs: Beijing -
Shanghai as above, Paris - Lyon 11,200 (24,300 by rail), Berlin - Munich 7,300 (14,700 by rail and air), Madrid - Barcelona 28,400
(38,000). **Over real:** Brazil 2.6x, Russia 1.8x, India 1.6x over 300 km; Turkey, India, Brazil and Israel over 2x at 100-300.

Figures: `s2/short/pot.txt` and `pot/home/*.npz`, form P0, 126 countries counted square to square on master's 4,944 zones; totals
turned into years with 0.365 x trips per 1,000 a day.

## The rule

rule: a person's domestic long trips go by income; nearby ones by the share of the people around them who are in their own country, faraway
ones by how much of the country lives far away.

For zones or places i and j of country c, a weekday, `s` the income factor, `u` people in the 250 km2 hexagon over 100,000:

1. **Nearby** = L x g_i x ground(d) x a_j. Everything but L is what the game has: `g_i` = people x 0.107 x s / `zone_ng`, and `zone_ng`
   counts foreign people at the border weights. So foreign people around you shrink the domestic pot, and trips abroad take
   nothing from it.
2. **Faraway** = k_c x th_i x tail(d) x tah_j x (1 + resort boost of j). `th_i` = sum of people x s x u^0.25, `tah_j` = sum of attraction x
   u^0.375, `tail` = today's fade-in over 300-700 km x max(d, 171.2)^-0.703.
   `k_c` = W x (country's people / its sum of people x u^0.25) / (its sum of people x s x u^0.375 x resort boost).
   **Both sums run over the world field, never over the rows**: packs hold 9% of Nigeria's people and 62-89% in ten more
   countries, and a new zone must not move other zones' trips. `k_c` is worked out from geography; nobody sets it.
3. **Fit**: L and W to country totals in two bands (100-300 and over 300 km), over and under weighing the same, on the stored sums.
   Refitted for this plan with `zone_ng`: **L 0.984, W 0.792** (11.7 per 1,000 a day at 500 km); typical miss 1.50 at 100-300 km and 1.57
   over 300 (today 1.41 and 1.96). On the squares' own sums it was 0.956 and 11.3; the examples above are from that run and move
   by a few percent. Landing C fits once more with `k_c` from the field.
4. **Last**: both fitted numbers x 1.2 (Anita's standing call, 2026-12-23). `longhaul.json` keeps the fitted numbers and this one
   apart; `domestic_rule` multiplies. Never part of a comparison with real.

Exceptions:

| Exception | Keep or drop | Why |
|---|---|---|
| No resort boost for residents of the US, Japan, Britain, Korea, Russia, Turkey | keep | as today; ends with the holiday work (T-6846) |
| Japan's 79 resort towns draw nearby trips by their visitors | keep | as today (T-3280) |
| People behind a closed border still count as foreign neighbours | keep | the stored sums count them; it lowers nearby domestic by 4.1% in Armenia, 2.9% in Finland, under 2% elsewhere |
| Zone pairs under 0.01 trips a day are not solved | keep | as today |
| The levels of 9 named countries, the open area's 32 and the default | **drop** | what this plan replaces |

Trips abroad keep today's budget, sums, border weights, full-strength density and resort boost: equal to the digit.

### The border weights inside nearby domestic
Rule to write down: *the four border numbers in `longhaul.json` (`border`, `border_eps`, `open_area`, `open_area_border`) are also the
weights in the domestic share, and retuning trips abroad must not move them.* Both kinds read one stored sum today, so there is no second setting
and no second array now. **T-6730's landing F separates them**: C stores sums of their own for trips abroad (`zone_wg`, `zone_wt`), F makes trips abroad read
them, and the four numbers are then domestic only. T-6730's plan has to say that F and G keep them in `longhaul.json` and in
`market_zones.Field`. Until F, a test pins them (landing C).

## What is stored

| Number | How many | Where | Written by | Rewritten when |
|---|---|---|---|---|
| L, W, the last step, 0.25, 0.375 | 5 | `pipeline/longhaul.json` | by hand | a refit |
| L, `k_c` | 1 + 145 | registry `market.rule` | `market_zones.assign_places` | every `market_zones` run (field load 12 s) |
| `th`, `tah` | 2 a place | rows | `market_pack` | with the row |
| `fh`: faraway domestic trips per unit of `th` | 1 a place | rows, and added into the row's `dep` | the rows step, from the field at the place's centre (1.1 s for all) | with the rows |

derived state: `k_c`, `fh`, `th`, `tah`, all written in the same command as the rows; nothing refreshed in the game, nothing after an edit. Changing
`k_c` changes the rule's hash, so every row is redone (as for any rule change). `fh` at the centre stands for the place's zones: within 0.5% in 22 of
27 places tried, 5% in Oslo.

edit time ok: no loop, cache or scan added; the pair formula has the same steps, and picking the domestic or abroad pair of weights is one
index outside the inner loop. What can move is how many zone pairs pass the 0.01 cut and are solved; counted in the after-check. Memory: 16 bytes an open
zone, about 0.3 MB on the 14.5 MB rows file; zone files unchanged.

## Landings

Order: A, then B, then C. A and B may run side by side. All three have to be in before the next publish that carries any of them.

### A. The border fit keeps its near level (world data) - 20 min
- `pipeline/border_fit.py#Inputs`: `NEAR_LEVEL` US 0.910, JP 0.802, open area 1.149, default 0.856, beside `FAR_LEVEL` (60-63), read by a
  `near_levels` like `far_levels` (146-148) in place of 242-244. `open_area` is still read from the rule.
- `pipeline/test_border_fit.py`: one test beside `test_the_far_level_is_the_fits_own` (96).
- Done when: `border_fit.py --dry` prints the same tables before and after (elapsed seconds apart).
- Compared: T-7609 33 min, T-7577 47, both several times the size.

### B. Domestic pairs ask for their own faraway weights; no figure moves (trainworld) - 60 min
- `intercity.rs#PairRule#pair_rule#Zone#Place`: a `home` flag on the pair; the two faraway weights held twice, `far[home]`, both filled with
  `t`, `ta`.
- Every caller picks by the flag: `intercity/market.rs#apart#directed#eachway#eachway_split#place_residents#eachway_with#place_eachway#zone_place_eachway#zone_row_each`,
  `ClosedPlace`; `intercity/selection.rs#zone_longer_all` (its sums over far places split into domestic and abroad);
  `intercity/api.rs#place_trip_bands`; `intercity/corridor_file.rs#TripPrep`.
- `intercity/borders.rs` needs nothing: it is only asked about pairs across a border.
- This is T-6730's landing E for the domestic side; E then has only the abroad side left.
- Done when: demand Rust tests pass with no expected result changed; t1148 gives master's 4 PASS lines; every trip bit-equal.
- Compared: T-4632 46 min in two runs on the same files, T-5958 56.

### C. The switch (trainworld for the code, world data for the runs) - 55 + 45 min
Run 1, sim and app:
- `intercity.rs#Rule`: `domestic` becomes L, `far_home` the `k_c` by country, and the two powers. `Row`, `Place`: `th`, `tah`, `fh`.
- `intercity/build.rs#build_for#world_rows_for`: `th`, `tah` from the sites; a zone's departures = nearby as now with L, faraway abroad `x (1 - zone_dt)`,
  faraway domestic `th x fh`.
- **Refused, not defaulted**: a world rule with no `k_c` for a country it has, a row with no `th`, a pack with no `zone_dg` ("run
  pipeline/market_zones.py --rows").
- `intercity/api.rs#place_elsewhere_split`: the domestic faraway part from `th x fh`, still equal to `dep` within 1e-6.
- `app/src/game/marketRule.ts#MarketRow#Rule#pairFactors#directed`.

Run 2, pipeline and text:
- `pipeline/longhaul.json`; `pipeline/market_zones.py#domestic_rule#assign_places#_main` and a function for the country sums and `fh`.
- `pipeline/longtrip_fit.py#Market#directed#check`; the deletes below; `checks/t1148-market-rule.mjs`; tests, docs, wiki, changelog.
- The refit of L and W with `k_c` from the field. Stop and report if either moves more than 5% from step 3.

Then world data, with **the world queue empty from before the landing until the new rows are committed** (a run carries its own sim copy and writes the
whole rule back):

    venv/Scripts/python.exe trainworld/pipeline/market_zones.py --rows          every row, 7-8 min on 2 cores
    node trainworld/tools/corridor_file.mjs --strict --need-drives              10 s, after the demand WASM build
    venv/Scripts/python.exe -I trainworld/pipeline/freeze.py                    under a minute

`registry.json` and `market-rows.json` are committed with or right after the landing: master in between refuses to open the market, by design.
- Compared: T-5998 41 + 25 min, T-6048 42, T-4720 50; T-6732, the nearest in kind, has no minutes on record.

### Checks for a builder
All allowed for a Claude worker by `worker_allowlist.py`; `market_zones.py --rows` and `freeze.py` are the orchestrator's.

    venv/Scripts/python.exe trainworld/pipeline/border_fit.py --dry                                    A, C
    venv/Scripts/python.exe -m pytest trainworld/pipeline/test_border_fit.py                           A
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand                              B, C
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm                                       B, C
    npm run check --prefix trainworld/app                                                              B, C
    node trainworld/checks/t1148-market-rule.mjs                                                       B (master: 4 PASS), C (3)
    venv/Scripts/python.exe -m pytest trainworld/pipeline/test_longtrip_fit.py                         C
    venv/Scripts/python.exe trainworld/tools/wiki_build.py                                             C
    node trainworld/checks/gates.mjs --change feature                                                  all

In C's tree t1148 and `longtrip_fit.py --check` need the new rows, which a worker may not build: they run after the rows, by the orchestrator.

### Done when, for C (new rows against master's, same zone files)
1. Trips abroad: every row's `g t a ta` equal, every `near` entry across a border equal, and the border keys of the rule equal: 0
   differences in the digits. A one-off script in the scratch folder.
2. `border_fit.py --dry` prints A's tables.
3. Domestic, step 4 divided out (trips are proportional to it, but for the 0.01 cut): each of the 126 countries within 5% of `pot.txt`'s P0 at 100-300 and over 300 km, by `trip_bands`; Nigeria, Israel,
   Iceland and the others built under 90% are listed with their coverage, not judged.
4. No place over 25 faraway trips a day per 1,000 residents without step 4 (P0's highest is 20.7, today's 27).
5. `demand_mem` on the real New York network with its market (`agent_cargo.py figures --parts --rounds 3 --lines <csv>`), before and after: riders by
   line, and "served zone pairs" for the solve's work. **`figures --player` has no market, so it cannot see this change.**
6. A look at five countries' biggest pairs in the trip explorer.

Stop rules: any difference in 1 stops the landing. A country more than 5% off in 3 is reported, never tuned. If "served zone pairs" grows by
more than a tenth over master in the same run, stop and ask. After-check about 40 min.

limits: ok. No fixed speed or memory number. One limit goes, `CurveInvariant`: it held the 300-700 km handover smooth at the US's mean row; she doesn't mind
smoothness (12-23 ~18:55), and the handover itself is unchanged.

## Deleted, all in C
- `longhaul.json`: the `domestic` block with every level, the interim ones included.
- `longtrip_fit.py`: `fit_level`, `europe_pair`, `fit_levels`, `level_table`, `group_of`, `members`, `domestic_by_group`, `level_groups`,
  `national_rows`, `band_parts`, `group_rates`, `at`, `spread`, `as_total`, `scenario(levels=)`, `--fit`, `--levels`, `--out`, and `LEVEL_BANDS`, `TRUST`,
  `SIDES`, `MIN_DAY`, `MIN_VOTES`, `VOTE_KM`; `--fit` in `tools/worker_allowlist.py:61`. `--check` and `Market` stay (border_fit, demandview,
  gtmdview_plan use them).
- `domestic_by_country` in the registry rule, Rust and TypeScript. No second model stays: saves hold none of this.

## Tests that change

| Test | Now | After |
|---|---|---|
| `intercity/tests.rs:2940` | levels [1.2, 3.5] and [0.85, 1.9] scale domestic trips | L and `k_c` do; still "abroad untouched to the bit"; missing `k_c`, `th`, `zone_dg` refused |
| `tests.rs:2924-2925` in `long_trip_pull_by_destination_excess` | domestic boost on `t`, `ta` | on `th`, `tah`, same exp(0.8) |
| `tests.rs:913-935` | flattens `domestic` by hand | reads the new keys; also pins the four border numbers |
| `tests.rs:3321` `elsewhere_split_by_country` | domestic faraway from `zz.t` x parts | from `th x fh` |
| `tests.rs:794` | `g t ta dep` unmoved by resort towns | also `th`, `tah` |
| `tests.rs:748` `world_packs` | no domestic pair over 250 km | a new test adds a fifth place 600 km off in AA: place pair = sum of its zone pairs, `TripPrep` = `place_eachway`, rows round trip |
| `test_longtrip_fit.py:22, 129-177` | level tests, skip list | one test: domestic numbers leave trips abroad alone; the two fit tests go |
| same, `180-206` | `CurveInvariant` | deleted |
| `t1148:102-115` | levels block, 4 PASS lines | block deleted (the first compare already runs on the registry's rule), 3 PASS lines |
| `test_market_zones` (new) | - | country sums from the field don't change when a zone is added |

## Text

Wiki `wiki/between-cities.md` line 5, last two sentences, old: "Domestic trip levels are set per region: the US and Europe match national travel surveys,
and most other countries take a mix of the US and Japan. Japan, China, India, Indonesia, Pakistan, Bangladesh, Egypt and the Philippines have a lower level
for the longest trips." New: "Trips inside a country follow the same two rules everywhere. For nearby trips it counts how many of the people around you live in
your country: nearly all of them in the middle of the US, about one in ten in Luxembourg. For trips of 300 km and up it counts how much of the
country lives that far away, so a big spread-out country has many and a small one has none. Places get those trips by their people, dense places
somewhat more, and a place twice as far gets about 40% fewer."

Line 7, old: "People don't travel more because of it: each place sends the same number of far trips, just more of them to resort destinations." No longer exact for
domestic trips (the boost moves shares of the whole country, and distance comes after). New: "It moves trips more than it adds them: the resort towns' share goes up and every
other place's goes down." Line 34: "how many trips and per-country domestic levels" becomes "how many trips".

Changelog (one item, area demand): "long trips inside a country now follow one rule everywhere. spread-out countries like Australia and Canada get
more of the longest trips, and pairs like Beijing and Shanghai get a lot fewer".

Docs: `docs/regional.md` 23-52 (rule, numbers, the border rule above), 73-83 (domestic departures no longer exactly kept by the resort boost;
longtrip_fit's line), 118-122 (row fields); `docs/demand-worldwide.md` 1296-1330 (rule, fitted on, why it may not carry over, check);
`docs/demand-market.md` 10-16; `docs/code-map.md` 639; `docs/world-run.md` (a refit needs every row; the queue empty). `DECISIONS.md` 350 ("floors, never ceilings") and 352 (interim
levels) get a line that replaces them. `notes/T-7600-model.md`: closed borders ("counted as any other border; up to 4% in Armenia") and "a setting of its own"
("one stored sum until T-6730's landing F").

## Plan-check answers not given above
- visible: as asked. The falls on big city pairs follow from half density strength and fitting totals, both her calls; they have not been shown to her pair by pair.
- readers: inventory section 1 (every reader of the levels, `zone_*`, `t`, `ta`, `dep`), checked against master 46c100c76.
- goal D6 is not this task's (it is about commutes and everyday trips across borders); the tag should go. goals: none further away; D2's hover keeps working, its
  numbers move.

## Risks
1. **A caller missed in B** would keep today's weights in one view only (explorer against map). Guard: the new 600 km test, t1148, and the zones-add-up test.
2. **An old rule written back** by a world run over C. Guard: empty queue, and the refusals.
3. **Every tree open across C** has old rows with new code after its rebase; it takes master's rows with it.
4. **Players meet the big falls soon after 0.5.1**, which is live since 12-24.

## Open questions, Anita's
1. One update or two? On 12-23 she wanted the domestic and the abroad fits to come out together. Trips abroad is on hold until she picks it up, so
   together means this waits for it.
2. Her go on this plan, with the falls on the longest city pairs in front of her (Beijing - Shanghai 34,200 to 7,500 a day).
