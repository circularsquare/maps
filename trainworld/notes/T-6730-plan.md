# T-6730 plan: trips abroad from a no-border budget, one factor per border, one visitors count per place

Rewritten 12-23 (planner t6730-plan) for her 12-23 find (Cairo to Tokyo 7,200 a day, Dhaka to China) and her yes to
"work the budget out as if there were no borders, then apply the border". Her 12-17 answers still hold and are kept
below (notes/T-6730.md has her words). Landing L1 of the old plan is in (T-6845: `pipeline/border_fit.py`,
`border_factors.json`); nothing in the game reads it yet. Prototype scripts and outputs:
artifacts/trainworld/scratch/t6730-plan (terms.py, proto.py to proto4.py, live.py and their .txt). Field level at the
place centres, legs on the average day, as the 12-17 design round; no solve was run.

**Where this differs from what she asked (12-23):**
- Trips at home are not re-tuned. They stay exactly as today; the no-border budget is used for trips abroad only.
  Using it at home too would move trips at home in 100 of 126 countries by over 10% (median -26%; Laos -83%, Jordan
  -71%, Canada -22%, Belgium -12%) and no survey could put them back outside the US, Japan and France.
- The lift is not one multiple on everything. Her rule A of 12-17 stays (a share of the gap to no border), now with a
  believable "no border", and I propose a cap against the real figure (question 2).
- It does not go first on its own. It lands with the switch to the per-border factors (question 3).

**Goals:** none made less true (Demand 1 to 5; Performance 2: a table lookup replaces a power, nothing per edit).
D3 is watched in the visitors landing as before. Track rules: 0 rows added, 0 removed.

## The fault, checked in code

`market_zones.Field._sum_parts` weighs every foreign cell by the border weight (0.26 x income^1.503, or 0.5 inside the
open area) inside the two normalisers, and `build.rs` sets each zone's rates as budget / normaliser (`zz.g`, `zz.t`).
`marketRule.ts` `directed` and `Market::directed_by` then multiply a foreign pair by the same weight. Where nearly all
of a place's destinations are abroad the weight cancels: the place spends its whole budget abroad whatever the border
factor is. Dhaka: factor 0.0098, today's normaliser is 0.0098 of the no-border one, 5.5 far legs a day per 1,000
people, 1% at home. The ground part has the same fault (Singapore: ratio 0.26, 120 ground legs per 1,000, all abroad).
Live 0.4.7.4 (tag v0.4.7.4) has the same border weight in the same normaliser and the same budget: Bangladesh to
China 105,000 there against 112,000 on master, Cairo-Tokyo 7,000 both ways against 7,200, world legs abroad 25.0M
against 26.0M (live.txt). So any drop against master is the same drop against live.

## Simplest model and the invariant

**Invariant:** a border's trips are its stored factor times what would cross it with no border, and "no border" is a
share of the person's budget: the shares to every destination in the world add up to 1. A trip a border stops is not
made; it never moves to another country. Trips at home and every other border's trips stay put when a factor changes.

    budget(p)     as today (income, density): ground R x s, far Rt x s x u^THo / u_mean
    at home:      trips(p > q) = budget x level(country) x w(q, d) / N_home(p)      today's rule, untouched
    abroad:       trips(p > q) = budget x factor(A > B)  x w(q, d) / N_world(p)
    N_home  = sum over home cells of w + sum over foreign cells of (today's border weight x w)   (today's normaliser)
    N_world = sum over every cell of w                                                            (new, stored once)

- Stored once per zone and part: the world normaliser (`zone_wg`, `zone_wt`), beside today's (`zone_ng`, `zone_nt`).
  The sim keeps two more rates per zone and place (`g_ab`, `t_ab` = budget / world normaliser) for pairs abroad.
- The factor is T-6845's table, one per directed country pair. The income rule, the open-area factor and
  `border_floors` leave the trip side. Today's border weight stays in the pipeline only, as the weight places abroad
  compete at for trips at home, so trips at home don't move (the old plan's choice, kept).
- Nothing simpler works. One normaliser for both sides (the literal reading) needs far levels of 3.8 (US), 9.0 (Japan)
  and 12.6 (France) to hold their surveys, since with no border 92% of Tokyo's far trips would go abroad; the default
  blend then moves China's far trips at home +65% and Brazil's -55%. Keeping today's normaliser and only capping the
  lift (the orchestrator's 12-23 idea) fixes pairs with a figure but leaves "no border" meaningless (Bangladesh to
  China: 22M a day, more than its whole budget), so rule A's lift lands on the cap for every poor or small origin.
- The same rule with today's income factors instead of the table (the fix alone) is not a release state: world legs
  abroad fall from 25.8M to 12.3M, countries under 20% of US income sit at 1% to 17% of real, and lifting everything
  back (x2.09, or the exponent refitted to 0.5) brings 100 to 158 pairs back over 10x real. The shape needs the table.

## Prototype (proto4.txt): legs a day, residents of A to B

| Pair | today | fix alone, no lift | table, no lift | rule A 0.05 | rule A, today's total | same, capped 10x | real 2019 |
|---|---|---|---|---|---|---|---|
| Bangladesh > China | 112,517 | 1,772 | 585 | 14,778 | 37,682 | 5,854 | 624 |
| Bangladesh > India | 103,913 | 11,924 | 11,364 | 67,905 | 159,148 | 113,643 | 14,125 |
| Egypt > Japan | 14,101 | 575 | 33 | 2,010 | 5,200 | 334 | 35 |
| Egypt > Saudi Arabia | 11,128 | 1,071 | 15,650 | 17,338 | 20,063 | 21,241 | 7,999 |
| Mexico > US | 154,251 | 35,073 | 156,314 | 191,724 | 248,868 | 273,592 | 190,406 |
| US > Mexico | 174,309 | 138,693 | 303,029 | 315,317 | 335,146 | 343,726 | 367,978 |
| France > Spain | 149,080 | 109,605 | 111,214 | 120,290 | 134,936 | 141,273 | 115,034 |
| Germany > Italy | 117,023 | 84,401 | 87,768 | 95,544 | 108,093 | 113,523 | 88,495 |
| Japan > China | 299,140 | 91,890 | 14,992 | 59,788 | 132,078 | 149,924 | 14,665 |
| China > Japan | 47,666 | 29,807 | 52,518 | 94,440 | 162,092 | 191,362 | 52,572 |
| Singapore > Indonesia | 329,725 | 85,732 | 10,221 | 24,137 | 46,593 | 56,309 | 10,600 |
| Singapore > Malaysia | 344,553 | 89,588 | 55,791 | 67,790 | 87,154 | 95,532 | 67,308 |
| Canada > US | 373,334 | 206,705 | 167,112 | 214,259 | 290,343 | 323,262 | 219,311 |
| US > Canada | 245,323 | 199,279 | 112,282 | 145,099 | 198,059 | 220,972 | 136,754 |
| Britain > France | 153,759 | 116,022 | 58,736 | 72,208 | 93,948 | 103,355 | 71,207 |
| New Zealand > Australia | 1,270 | 862 | 7,370 | 7,370 | 7,370 | 7,370 | 7,856 |
| World, abroad | 25.8M | 12.3M | 15.7M | 19.6M | 25.8M | 25.8M | 20.2M |
| Pairs over 5,000: over 10x / 50x real | 192 / 86 | 34 / 12 | 0 / 0 | 26 / 3 | 114 / 27 | 32 / 0 | |

- "Rule A" is her 12-17 rule: target + lambda x (no border - target). World "no border" abroad is now 93M legs a day
  (615M under today's normalisers, which is why T-6845's lambda 0.0177 gave Bangladesh to China 388,705). Today's
  total needs lambda 0.131, or 0.166 with the cap. The cap is on pairs with a target; a pair with none keeps the
  plain lift. It binds on 3,426 of 31,721 pairs, 1 of them among Africa's 21 land-neighbour pairs.
- Trips at home: identical to today in every country, by construction (same normaliser, same levels).
- Cairo to Tokyo, both ways: 7,200 today, 885 under the capped rule. Dhaka to China: 43,500 to 2,300.
- Small and island countries, legs abroad per 1,000 residents a day, today > capped rule (real): Singapore 139 > 38
  (20), Malta 108 > 35 (18), Bahrain 112 > 28 (11), Hong Kong 121 > 73 (73), Luxembourg 122 > 90 (105), Iceland
  46 > 34 (36), New Zealand 3.8 > 6.2 (5.3; Australia 1,270 > 7,370). Their stopped trips are not made; trips at
  home are unchanged. Fiji has no market places.
- By origin, capped rule over today: Germany 1.6, US 1.3, Britain 1.2, China 3.7, India 3.9, Japan 0.6, France 0.65,
  Egypt 0.43, Bangladesh 0.40, Singapore 0.27. The old plan had the same kind of moves (she saw them 12-17).

## What gets re-tuned (for her)

| Number | Today | Fitted to | How |
|---|---|---|---|
| Domestic levels (`domestic`, US, JP, open area, default blend) | 0.856/1.917, 0.910/2.001, 0.802/1.833, 1.149/3.899 | T-6732's surveys | not re-tuned: trips at home don't move |
| General border factor 0.26 x income^1.503 | trip side and normaliser | trips abroad a resident of the US, Britain and India (T-376; loosely pinned, powers 0.4 to 1.7 scored alike) | leaves the trip side; stays only as the weight at home |
| Open-Europe factor 0.5 (T-5960: 3 in 4 cross-border survey pairs reach their count) | same | six survey pairs | leaves the trip side; the six pairs are reported against the table as checks (her 12-17: read loosely) |
| Per-border factors, 35,140 | fitted on today's unit legs | GTMD 2019, overnight surveys, flights, hand table | `border_fit.py` run again on the new unit legs; targets unchanged |
| Lift lambda (rule A) | 0.0177 | today's world total abroad | refit: 0.131 uncapped, 0.166 capped (question 2) |
| Cap on a lifted pair, new | none | her 12-23: over 10x real reads as wrong | 10 x the pair's target, if she says yes |
| Ground part's normaliser | same fault | | same fix, same landing |
| Resort-town beta, kappa, Japan's towns | | | untouched here; the visitors landing as planned |

Also reads these and follows: `dep` and "elsewhere" (each zone's abroad share, below), the sandbox's border
multipliers (now exact: nothing to re-balance), `longtrip_fit.py` (abroad side), the twtrips preview.

## Landings (each its own task under T-6730; no step changes the game except B3)

**B1. Fit and preview on the world normaliser** (pipeline, tools). `Field._sum_parts` also adds up each term over its
border weight; `border_fit.py` takes its unit legs and "no border" from that (each place's legs times today's
normaliser over the world one, ground and far apart, at the place centre for now), applies the level she picks, and
rewrites `border_factors.json` and the twtrips "Before and after" tab. She looks before any machine time is spent.

**B2. The numbers into the data** (pipeline, sim build; then the market-only pass, 1.5 to 2.3 h of machine time on 6
cores as T-6732's). `market_zones.build` writes `zone_wg`, `zone_wt` and saves each zone's terms by country to
data/work (it already has them in hand); `build.rs` reads them into `g_ab`, `t_ab` and the rows carry both. Then
`border_fit.py` runs on the rows' own `g_ab`, `t_ab` (its place-centre estimate goes), and a light sweep
(`market_zones.py --abroad`, modelled on `parts_only`) writes each zone's abroad share after the factors
(`zone_ag`, `zone_at`: the table's factors on its saved terms over its world normaliser). Extra pack fields are
ignored by the sim today (no `deny_unknown_fields`), so the game is unchanged.

**B3. The switch** (sim trip side, app, docs; the trainworld orchestrator's). Rows are made again after it.

| Where | What |
|---|---|
| `sim/src/demand/intercity.rs#Rule#ZoneRaw#Place#PairRule#pair_floor#border_factor#longhaul_defaults#pair_rule` | factor from the table; `PairRule` knows home or abroad; border constants and their defaults leave `Rule` |
| `sim/src/demand/intercity/build.rs#build_for#world_rows_for` | a zone's departures: each part's budget x (level x home share + its abroad share, `zone_ag` for ground, `zone_at` for far); a world pack without the new arrays is refused ("run pipeline/market_zones.py") |
| `sim/src/demand/intercity/market.rs#directed#directed_by#directed_with`, `selection.rs#*`, `borders.rs#Borders::of#long_b#rule_b#near_scale`, `corridor_file.rs#TripPrep::of#trip`, `api.rs#place_trip_bands#place_elsewhere_split` | one helper gives the origin's pair of rates by side; selection's sums over far places split by side; no closed means 0, no cap at 1 |
| `app/src/game/marketRule.ts#MarketRow#Rule#pairFloor#ruleBorder#borderX#border#pairFactors#directed#nearScale#acrossOf#workSums#borderLong`, `borderMults.ts#ownFactor#stepBorder#ratioOf#NO_BORDER`, `ui/inspector/CountryView.tsx#CountryView` | parity; a factor may be over 1; a typed value over 1 holds |
| `pipeline/market_zones.py#assign_places`, `borders.py#long_factor#long_pair_floor`, `longtrip_fit.py#Market#tables#directed`, `tools/gtmdview_plan.py#countries#place_pairs` | the registry rule carries the table and drops the border constants; abroad = table x `g_ab`, `t_ab` |
| tests, checks | `tests.rs`, `t4632.rs` (closed and cap cases rewritten), `checks/t1148-market-rule.mjs`, `checks/market_check.py`, `test_longtrip_fit.py`, `test_crossunit_borders.py`, `test_border_fit.py` |
| docs | regional.md 5.1, demand-worldwide.md "The world market's long trips", demand-plain.md, wiki/between-cities.md, code-map.md, DECISIONS.md (T-4617's "normalisers are not balanced again" becomes "nothing to balance") |

**B4. Visitors** (T-6846, then its own switch and pass): unchanged from 12-17, below. **L4** explorer catchments: any time.

Readers (grep on master 12-23; the 12-17 list in notes/T-6730-readers.md still holds for the border constants,
closed means 0, the cap at 1 and `border_floors`). Origin rates `g`, `t` on pairs abroad [gain `g_ab`, `t_ab`; owner
build.rs from `zone_wg`, `zone_wt`]: market.rs:393,405,411,425,442,453,683-692,769; selection.rs:1381,1386,1392;
borders.rs:187,201,212,222; api.rs:162,203; corridor_file.rs:165; build.rs:331,334,419-420,444-445,903-904;
marketRule.ts:493-494,610,631-640; longtrip_fit.py:172-173; border_fit.py:201-202,235-237. Normalisers `zone_ng`,
`zone_nt`, `zone_dg`, `zone_dt` [stay; owner market_zones.build]: intercity.rs:331-338,529-532,588-591; build.rs:190-199,
267-268,328; mem.rs:123; market_check.py:69; t1177-data.mjs:14-15; tests.rs:738,2980. Border weight in the normaliser
[pipeline only after B3]: market_zones.py:285,315-317,327; borders.py:95; border_fit.py:200,233; purpose_fit.py:208-210;
longtrip_fit.py:202; country_parts.py:33; gtmdview_plan.py:102; t1148-market-rule.mjs:92-108.

## L2. Visitors (her 12-17 answers, unchanged; T-6846 builds the first half, B4 here)

`pipeline/market_visitors.py` writes `market_visitors.json` (one owner), replacing market_pull.py, market_resorts.py
and market_tourism.py (market_tourism.csv stays: the published counts).
- Hotels: OSM tourism=hotel and guest_house per r5 cell, one sweep by `attractions_osm.py`'s reader (about 2.5 h).
- V, visitors a day: Japan's 79 towns their published count / 365; elsewhere `r x max(0, H - country's hotels per
  resident x people)`, r the median over the 79 towns. Share from abroad f: a hand list for the top 50 or so (Hurghada
  0.95, her figure), else the country's inbound far legs over inbound plus domestic.
- Where they land: each r5 cell and pack site by its share of the place's hotels (her 12-17). kappa fitted on the
  field so the far term adds 2 x 0.8 x V legs a day.
- The switch: each zone file carries `zone_v` and `v_abroad`; build.rs bakes `a` = people + beta x V(1-f), `ta` = far
  people + kappa x V(1-f) for home origins and a third weight (far people + kappa x V f) for foreign ones, read
  through one helper; the resort `pull` slot, `px`, both gammas, the off list, `zone_tw`, `tw_beta`, Japan's `spots`
  and `spot_km` go. `border_fit.py` runs again before its pass, since the far weights move.
- Files and tests as the 12-17 plan listed them (git history of this file, 12-17); the check's fix for the
  home/abroad weight fields stands.

## Deletes

- B2: `border_fit.py`'s place-centre estimate of the world ratio, once rows carry `g_ab`, `t_ab`.
- B3: the income border rule and open-area floor on the trip side (`border_factor`, `pair_floor`, `ruleBorder`,
  `pairFloor`, `long_factor`'s income branch), `border_floors` and its fallbacks, the longhaul.json defaults compiled
  into the sim and app, `NO_BORDER`, every "closed means 0 long trips" (`Borders::of`, `borderX`, `ownFactor`,
  longtrip_fit's `closed` table: the table holds closed borders at a tenth of open, her 12-17; commutes and outings
  across them stay 0), the cap at 1 (`min(1, b x)`: borders.rs once, marketRule.ts twice).
- B4: as "Visitors" above.

## What the player will see

When B3 ships, long trips abroad change country by country and trips at home do not change anywhere. Far pairs with
little real travel drop to near their real figures: Cairo to Tokyo from about 7,200 a day to under 1,000, Dhaka to
China from 43,500 to about 2,300, Singapore to Indonesia from 330,000 to about 56,000. Pairs with real ties rise
(Egypt to Saudi Arabia, India to the Emirates, New Zealand to Australia). With the recommended level the world's
trips abroad stay where they are. A line across a border gains or loses riders with its pair; lines inside one
country carry what they carried. The country view's Border multipliers list shows factors above 1 for some pairs,
and a sandbox value above 1 holds. Old saves need nothing (a save holds no demand). The release needs its own data
version (packs and rows made by the pass); a published page reads only its own version, so old and new never mix for
players. On 8800 the sim refuses a pack without the new arrays instead of mixing.

## Not asked for

None. (The sandbox stepper above 1 is her 12-17 yes.)

## Edit time and derived state

Edit time: nothing per edit or preview. The country-pair table is built once per composition as today.
Derived state: `zone_wg`, `zone_wt` are stored once and depend on no border constant, so a later factor change
needs no normaliser pass. `zone_ag`, `zone_at` (abroad share after the factors, for `dep` and "elsewhere") are worked
out from the table and must be swept again when `border_factors.json` changes (minutes, from the saved terms).
Dropping them (counting only trips to places abroad in `dep`) was weighed and left: trips to unzoned cells abroad
would fall out of "elsewhere" (Nigeria has 20M of its people zoned), and `selection.rs` reads one `dep` per zone.

## Done when (set before the first run)

- B1: every pair with a target within 1% of its levelled figure in the fit's own legs; world legs abroad within 1% of
  master's in the same run (if she keeps the total); with the cap, no pair above 10x its target; the table above
  printed again with master's column.
- B2: every pack has the four arrays; each zone's `zone_wg` at least its `zone_ng`; master's rows unchanged in `g`,
  `t`, `a`, `ta`, `dep`, `near`; the game's figures on the real NYC save equal master's.
- B3, on the new rows against master's in the same run: legs at home equal master's in every country (within 0.1%);
  each fitted pair within 5% of its levelled target; world legs abroad within 1% of B1's; pairs with a real figure
  over 5,000 a day that sit above 50x real: none with the cap (3 with her 5% and no cap; master 86); the six survey
  pairs reported; and the look: Cairo to Tokyo
  under 1,000 a day, Dhaka to China under 5,000, nothing a player would call obviously wrong in twtrips' top rows.
- Done command (B3): `agent_cargo.py test --demand`; `npm run check --prefix trainworld/app`;
  `node trainworld/checks/t1148-market-rule.mjs`; pytest on test_border_fit.py, test_longtrip_fit.py,
  test_crossunit_borders.py; `wiki_build.py`; `market_check.py`; `gates.mjs --change feature`. Fixtures: tests.rs's
  border and closed-border tests, t4632.rs's border table cases. Tests must show: a factor change moves only its
  pair; a place whose destinations are all abroad sends factor x budget, not its whole budget; trips at home are
  bit-equal with and without the table; a closed pair gets a tenth of open; a sandbox value above 1 holds.

## Production files

- B1: `trainworld/pipeline/market_zones.py#Field#_sum_parts#normalisers#r5_terms`,
  `trainworld/pipeline/border_fit.py#Inputs#fill_missing_units#lift_room#at_level#fit_lambda#report#main`,
  `trainworld/pipeline/test_border_fit.py#*`, `trainworld/pipeline/border_factors.json#*`,
  `trainworld/tools/gtmdview_plan.py#countries#main`, `trainworld/tools/gtmdview/plan-countries.json#*`
- B2: `trainworld/pipeline/market_zones.py#build#abroad_only#_main` (`abroad_only` new),
  `trainworld/sim/src/demand/intercity.rs#ZoneRaw#ZoneIn#Zone#Place`, `trainworld/sim/src/demand/intercity/build.rs#build_for#world_rows_for`,
  `trainworld/sim/src/demand/intercity/mem.rs#*`, `trainworld/pipeline/border_fit.py#Inputs`,
  `trainworld/checks/market_check.py#*`, `trainworld/docs/world-run.md#*` (the pass's four steps)
- B3: the table under "B3" above, each path from `trainworld/`.

## Estimate and builders

From T-6845 (the fit, +617 lines, one landing) and T-6732 (+410 / -1114, two builder runs and a pass over about 14 h):
B1 about 100 min, Opus (data correctness). B2 about 90 min, Opus, then about 2.5 to 3 h of machine time (pass, fit,
sweep, rows). B3 about 150 min in two builder runs (sim, then app and docs), Opus, plus about 40 min of after-check.
B4 as before (100 min plus the 2.5 h sweep, then its switch about 120 min and a pass). Not for 0.5.1.

## Questions for her

1. Trips at home: leave them exactly as today (recommended), or use the no-border budget at home too and accept the
   moves at the top of this file?
2. Level abroad: (a) keep today's world total, no pair lifted past 10x its real figure (recommended: Bangladesh to
   China 5,900, Japan to China 150,000, total 25.8M); (b) her "5% can go anywhere", no cap (14,800 and 59,800, total
   19.6M, 24% under today and live); (c) keep the total with no cap (37,700 and 132,000).
3. Order: land the fix together with the per-border factors, with visitors as a later pass of their own
   (recommended), or the fix alone first (trips abroad halve and poor countries sit at 1% to 23% of real until the
   table lands)?

VERDICT: simplest
