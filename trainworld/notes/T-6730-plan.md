# T-6730 plan: trips abroad from a no-border budget, one factor per border, one visitors count per place

Rewritten 12-23 (planner t6730-plan) for her 12-23 find (Cairo to Tokyo 7,200 a day, Dhaka to China) and her yes to
"work the budget out as if there were no borders, then apply the border"; revised the same day for the plan check, the
three reads (notes/T-6730-check.md, T-6730-read-undo.md, -saves.md, -readers.md) and her answers on the level. Her
12-17 answers still hold (notes/T-6730.md has her words). The old plan's L1 is in (T-6845: `pipeline/border_fit.py`,
`border_factors.json`); nothing in the game reads it yet. Prototype scripts and outputs:
artifacts/trainworld/scratch/t6730-plan (proto5.txt is the table below, live.txt the live check). Field level at the
place centres, legs on the average day, as the 12-17 design round; no solve was run.

**Decided 12-23 (nothing is open)**
- Trips at home stay exactly as today; the no-border budget is used for trips abroad only (world data orchestrator,
  told to Anita). Using it at home too would move home trips in 100 of 126 countries by over 10% (median -26%, Laos
  -83%, Canada -22%) and need far levels of 3.8 (US), 9.0 (Japan), 12.6 (France).
- The fix lands together with the per-border factors; visitors come later as a pass of their own (world data
  orchestrator, told to Anita). The fix alone with today's income factors is not a release state: world legs abroad
  25.8M to 12.3M, countries under 40% of US income at 1% to 23% of the real figures.
- The lift is 0.05, fixed (Anita): "yeah the 5% gap was deliberate and i'd like to keep it." Every border's trips
  are its target plus 5% of the gap to no border. It is a stored number, never fitted to a world total. The world's
  trips abroad come out at about 19.6M legs a day, about 24% under today and under live.
- No limit against real travel (Anita): "i'm not really a fan of the 10 times limit ... we deliberately dont hard tie
  anything to "real" since in this game like we will be building trains everywhere". No cap, no extra multiplier, and
  no per-pair tie to the real figure in the rule, the tests or the "done when".

**Goals:** none made less true (Demand 1 to 5; Performance 2: a table lookup replaces a power, nothing per edit).
Track rules: 0 rows added, 0 removed. An ack is due for the second normaliser (a complicating factor in demand).

## The fault, checked in code

`market_zones.Field._sum_parts` weighs every foreign cell by the border weight (0.26 x income^1.503, or 0.5 inside the
open area) inside the two normalisers, and `build.rs` sets each zone's rates as budget / normaliser (`zz.g`, `zz.t`).
`marketRule.ts` `directed` and `Market::directed_by` then multiply a foreign pair by the same weight. Where nearly all
of a place's destinations are abroad the weight cancels: the place spends its whole budget abroad whatever the border
factor is. Dhaka: factor 0.0098, today's normaliser is 0.0098 of the no-border one, 5.5 far legs a day per 1,000
people, 1% at home. The ground part has the same fault (Singapore: ratio 0.26, 120 ground legs per 1,000, all abroad).
Live 0.4.7.4 (tag v0.4.7.4) has the same weight in the same normaliser and the same budget: Bangladesh to China
105,000 there against 112,000 on master, Cairo-Tokyo 7,000 both ways against 7,200, world legs abroad 25.0M against
26.0M (live.txt). So any drop against master is the same drop against live.

## Simplest model and the invariant

**Invariant:** a border's trips are its stored factor times what would cross it with no border, and "no border" is a
share of the person's budget: the shares to every cell in the world add up to 1. A trip a border stops is not made;
it never moves to another country. Trips at home and every other border's trips stay put when a factor changes.

    budget(p)     as today (income, density): ground R x s, far Rt x s x u^THo / u_mean
    at home:      trips(p > q) = budget x level(country) x w(q, d) / N_home(p)      today's rule, untouched
    abroad:       trips(p > q) = budget x factor(A > B)  x w(q, d) / N_world(p)
    N_home  = sum over home cells of w + sum over foreign cells of (today's border weight x w)   (today's normaliser)
    N_world = sum over every cell of w                                                            (new, stored once)
    factor(A > B) = target + 0.05 x max(0, A's domestic level - target), in units of the no-border share (her rule A)

- Stored once per zone and part: the world normaliser (`zone_wg`, `zone_wt`), beside today's (`zone_ng`, `zone_nt`).
  The sim keeps two more rates per zone and place (`g_ab`, `t_ab` = budget / world normaliser) for pairs abroad.
- The world sum adds each cell's term with no weight (it is not today's term divided by its weight). Cells with no
  country count in it and get no trips abroad.
- The factor is T-6845's table, one per directed country pair; targets come from GTMD, overnight surveys, flights and
  the hand table as fitted there. The income rule, the open-area factor and `border_floors` leave the trip side.
  Today's border weight stays in the pipeline only (longhaul.json), as the weight places abroad compete at for trips
  at home, so trips at home don't move.
- Nothing simpler works: one normaliser for both sides moves trips at home (above); today's normaliser leaves "no
  border" meaningless (Bangladesh to China 22M a day, more than its whole budget), so 5% of it is 388,705.

## Prototype (proto5.txt): legs a day, residents of A to B

| Pair | today | fix alone, no table | table, no lift | the plan (lift 0.05) | GTMD 2019 |
|---|---|---|---|---|---|
| Bangladesh > China | 112,517 | 1,772 | 585 | 14,778 | 624 |
| Bangladesh > India | 103,913 | 11,924 | 11,364 | 67,905 | 14,125 |
| Egypt > Japan | 14,101 | 575 | 33 | 2,010 | 35 |
| Egypt > Saudi Arabia | 11,128 | 1,071 | 15,650 | 17,338 | 7,999 |
| Mexico > US | 154,251 | 35,073 | 156,314 | 191,724 | 190,406 |
| US > Mexico | 174,309 | 138,693 | 303,029 | 315,317 | 367,978 |
| France > Spain | 149,080 | 109,605 | 111,214 | 120,290 | 115,034 |
| Germany > Italy | 117,023 | 84,401 | 87,768 | 95,544 | 88,495 |
| Japan > China | 299,140 | 91,890 | 14,992 | 59,788 | 14,665 |
| China > Japan | 47,666 | 29,807 | 52,518 | 94,440 | 52,572 |
| Singapore > Indonesia | 329,725 | 85,732 | 10,221 | 24,137 | 10,600 |
| Singapore > Malaysia | 344,553 | 89,588 | 55,791 | 67,790 | 67,308 |
| Canada > US | 373,334 | 206,705 | 167,112 | 214,259 | 219,311 |
| Britain > France | 153,759 | 116,022 | 58,736 | 72,208 | 71,207 |
| New Zealand > Australia | 1,270 | 862 | 7,370 | 7,370 | 7,856 |
| North Korea > China (closed: a tenth of open) | 0 | 0 | 250 | 738 | 3,041 |
| World, abroad | 25.8M | 12.3M | 15.7M | 19.6M | 20.2M |

- World "no border" abroad is 93M legs a day on the new legs (615M under today's normalisers); the lift adds 5% of
  each pair's gap to it, 3.9M legs a day in all, so it lands in proportion to what would cross with no border.
- Trips at home: identical to today in every country, by construction (same normaliser, same levels).
- Cairo to Tokyo, both ways: 7,200 today, 950 after. Dhaka to China: 43,500 to 5,700.
- Small and island countries, legs abroad per 1,000 residents a day, today > after (GTMD): Singapore 139 > 24 (20),
  Malta 108 > 23 (18), Bahrain 112 > 17 (11), Hong Kong 121 > 66 (73), Luxembourg 122 > 79 (105), Iceland 46 > 26
  (36), New Zealand 3.8 > 5.4 (5.3). Their stopped trips are not made; trips at home are unchanged. Fiji has no
  market places.
- By origin, after over today: US 0.94, Britain 0.97, Germany 1.46, China 2.4, India 3.2, Japan 0.34, France 0.43,
  Egypt 0.36, Bangladesh 0.29, Singapore 0.17.
- Factors on the new legs run far above 1 for small visitor islands (Korea to Guam about 3,200; 12 pairs with over
  1,000 legs a day are above 100): the destination's own people are few. The visitors landing is what brings these down.

## What gets re-tuned (for her)

| Number | Today | Fitted to | What happens |
|---|---|---|---|
| Domestic levels (default blend, US, Japan, open Europe) | 0.856/1.917, 0.910/2.001, 0.802/1.833, 1.149/3.899 | T-6732's surveys | nothing: trips at home don't move |
| General border factor 0.26 x income^1.503 | trip side and normaliser | trips abroad a resident of the US, Britain and India (T-376; loosely pinned, powers 0.4 to 1.7 scored alike) | leaves the trip side; stays only as the weight at home |
| Open-Europe factor 0.5 | same | T-5960: 3 in 4 cross-border survey pairs reach their count | leaves the trip side; the six pairs are printed against the table as checks (her 12-17: read loosely) |
| Per-border factors, 35,140 | fitted on today's unit legs | GTMD 2019, overnight surveys, flights, hand table | `border_fit.py` run again on the new unit legs; targets unchanged |
| Lift | 0.0177, solved each run to hold a world total | | 0.05, stored, hers; the step that solves for it goes |
| Ground part's normaliser | same fault | | same fix, same landing |
| Resort-town beta, kappa, Japan's towns | | | untouched here; the visitors landing as planned |

## Landings (each its own task under T-6730; trips change only at F)

Owners: pipeline and tools landings and every data run are the world data orchestrator's; sim and app landings are the
trainworld orchestrator's to schedule. Minutes are builder time.

- **A. Fit and preview on the world normaliser** (world data; pipeline, tools; about 90 min). `Field._sum_parts` also
  adds up the unweighted terms; `border_fit.py` takes its unit legs and "no border" from them (each place's legs times
  today's normaliser over the world one, ground and far apart, at the place centre for now), keeps `closed_share` as
  it is (a tenth on the factor and on the room), and holds the lift as the stored 0.05 (`fit_lambda` and the world
  total it aimed at go). The twtrips "Before and after" tab is rebuilt. A worker may run `border_fit.py --dry` only;
  writing `border_factors.json` is the orchestrator's run.
- **B. The sim reads the world normalisers** (trainworld; sim build only; about 45 min). `ZoneRaw` takes `zone_wg`,
  `zone_wt`, `zone_ag`, `zone_at` with `#[serde(default)]`; `build.rs` fills `g_ab`, `t_ab` per zone and place where a
  pack has them and `Row` carries both. Nothing reads them; master's packs and tests pass unchanged.
- **C. The numbers into the data** (world data; pipeline; about 75 min, then the data run, about 2.5 to 3 h of machine
  time). `market_zones.build` writes `zone_wg`, `zone_wt` and, through one helper, each zone's abroad share after the
  table's factors (`zone_ag`, `zone_at`: factor x unweighted term, summed over foreign countries, over the world
  normaliser; cells with no country add 0; it may exceed 1). `market_zones.py --abroad` (modelled on `parts_only`)
  rewrites only those two from the same helper when the table changes. `border_fit.py` reads the rows' `g_ab`, `t_ab`
  and refuses rows without them; its place-centre estimate goes. Data run: market-only pass, rows, fit, `--abroad`,
  rows. The game is unchanged.
- **D. Sandbox border values above 1** (trainworld; app and sim; about 60 min; any time before F). One shared limit
  beside `savedBorders` in `saveFile.ts` (finite, 0 to a top value the registry build checks is above the table's
  largest factor) read by the clock worker's `border` op, `savedBorders` (so `sharedSave.ts` and both
  `clockSaveOpen.ts` calls follow), `stepBorder` and CountryView's typed value, which clamps to it so the worker
  never refuses a value the page sent (a refused value breaks undo: T-6730-read-undo.md). The cap at 1 and
  `NO_BORDER` go: a value is the pair's factor. Saved values of 0 to 1 load as they are.
- **E. One way to ask for an origin's rates** (trainworld; sim and app; about 80 min; figures unchanged). `PairRule`
  knows home or abroad; every `directed` caller, `Market::apart` and selection's sums over far places (split by side)
  take the origin's pair of rates from one helper, which still returns `g`, `t` on both sides; the app's `directed`,
  `free` and `workSums` the same.
- **F. The switch** (trainworld; one landing in two builder runs of about 55 min, since a commit between them would
  leave sim and app disagreeing; then rows again and about 40 min of after-check). Run 1, sim: the helper returns
  `g_ab`, `t_ab` abroad; the factor comes from the table; `dep` uses `zone_ag`, `zone_at` (checked finite and at
  least 0, not at most 1); a world pack without the four arrays is refused; closed borders come from the table;
  `place_elsewhere_split` and `country_parts.py` move together (foreign parts unweighted, times the abroad rate and
  the factor; cells with no country add 0). Run 2: `marketRule.ts` parity, `borderMults.ts#ownFactor`, the registry
  rule carrying the table, docs.
- **G. Pipeline tools follow** (world data; about 50 min). `longtrip_fit.py`: `KNOBS`, `Scenario.ratios`,
  `Market.normalisers` and `Field.with_rule` go (a scenario is levels only; abroad = table x `g_ab`, `t_ab`); it and
  `gtmdview_plan.py` stop reading `border`, `border_eps`, `open_area_border` from the registry rule, which then drops
  them. Until G the registry rule keeps those keys, unread by the game.
- **Visitors** (T-6846, then its own switch and pass): unchanged, below. **L4** explorer catchments: any time.

| F, where | What |
|---|---|
| `sim/src/demand/intercity.rs#Rule#pair_floor#border_factor#longhaul_defaults#pair_rule` | factor from the table; border constants and their compiled defaults leave `Rule` |
| `sim/src/demand/intercity/build.rs#build_for` | a zone's departures: each part's budget x (level x home share + its abroad share); the refusal |
| `sim/src/demand/intercity/market.rs#apart#directed#directed_by#directed_with`, `selection.rs#*`, `borders.rs#Borders::of#long_b#rule_b#near_scale`, `corridor_file.rs#TripPrep::of#trip`, `api.rs#place_trip_bands#place_elsewhere_split` | the helper's flip; no closed means 0 |
| `app/src/game/marketRule.ts#MarketRow#Rule#pairFloor#ruleBorder#borderX#border#pairFactors#directed#nearScale#acrossOf#workSums#borderLong`, `borderMults.ts#ownFactor` | parity; closed pairs' own factor is the table's |
| `pipeline/market_zones.py#assign_places`, `borders.py#long_factor#long_pair_floor`, `country_parts.py#parts_of#parts_doc` | the registry rule carries the table; parts as above |
| tests, checks | `tests.rs`, `t4632.rs` (closed cases rewritten), `checks/t1148-market-rule.mjs` (its `border_floors` case becomes a border table case), `test_country_parts.py`, `test_crossunit_borders.py` |
| docs | regional.md 5.1, demand-worldwide.md "The world market's long trips", demand-plain.md, ui-inspectors.md "The country view", wiki/between-cities.md, code-map.md, DECISIONS.md (T-4617's "normalisers are not balanced again" becomes "nothing to balance"; trips abroad about 24% lower by her 5%) |

Readers (grep on master 12-23; notes/T-6730-readers.md still holds for the border constants, closed means 0 and
`border_floors`). Origin rates `g`, `t` on pairs abroad [gain `g_ab`, `t_ab`; owner build.rs from `zone_wg`,
`zone_wt`]: market.rs:65,72 (`apart`),393,405,411,425,442,453,683-692,769; selection.rs:1381,1386,1392;
borders.rs:187,201,212,222; api.rs:162,203; corridor_file.rs:165; build.rs:331,334,419-420,444-445,903-904;
marketRule.ts:493-494,610,631-640; longtrip_fit.py:172-173; border_fit.py:201-202,235-237. Normalisers `zone_ng`,
`zone_nt`, `zone_dg`, `zone_dt` [stay; owner market_zones.build]: intercity.rs:331-338,529-532,588-591;
build.rs:190-199,267-268,328; mem.rs:123; market_check.py:69; t1177-data.mjs:14-15; tests.rs:738,2980. Border weight
in the normaliser [pipeline only after G]: market_zones.py:285,315-317,327; borders.py:95; border_fit.py:200,233;
purpose_fit.py:208-210 (T-6742's trial model, left as it is); longtrip_fit.py:40,160,195-202,579;
country_parts.py:33; gtmdview_plan.py:102-103; t1148-market-rule.mjs:92-108. A sandbox value's 0 to 1 limit [one
shared limit after D]: clock.worker.ts:610; saveFile.ts:348 (`savedBorders`; clockSaveOpen.ts:56,394;
sharedSave.ts:72); borderMults.ts:31-48; CountryView.tsx:110; borders.rs:132; marketRule.ts:475,544.
`zz.dep` against the parts file: api.rs:199-224. The solved lift: border_fit.py:179-185 (`fit_lambda`) and its callers.

## L2. Visitors (her 12-17 answers, unchanged; T-6846 builds the first half)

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
  and `spot_km` go. `border_fit.py` and `--abroad` run again before its pass, since the far weights move.
- Files and tests as the 12-17 plan listed them (this file's git history, 12-17).

## Deletes

- A: `fit_lambda` and the world total it solved for. C: `border_fit.py`'s place-centre estimate of the world ratio.
- D: the cap at 1 (`min(1, b x)`: borders.rs once, marketRule.ts twice) and `NO_BORDER`.
- F: the income border rule and open-area floor on the trip side (`border_factor`, `pair_floor`, `ruleBorder`,
  `pairFloor`, `long_factor`'s income branch), `border_floors` and its fallbacks, the longhaul.json defaults compiled
  into the sim and app, every "closed means 0 long trips" (`Borders::of`, `borderX`, `ownFactor`: the table holds
  closed borders at a tenth of open, her 12-17; commutes and outings across them stay 0), weighted foreign parts in
  the country parts files.
- G: `KNOBS`, `Scenario.ratios`, `Market.normalisers`, `Field.with_rule`, longtrip_fit's `closed` table, the border
  constants in the registry rule.
- Visitors: as "L2" above.

## What the player will see

When F ships, long trips abroad change country by country and trips at home do not change anywhere. The world's
trips abroad fall about 24% (25.8M to about 19.6M legs a day), under today and under live alike. Far pairs that were
inflated drop a lot: Cairo to Tokyo from about 7,200 a day to about 950, Dhaka to China from 43,500 to about 5,700,
Singapore to Indonesia from 330,000 to about 24,000, Japan to China from 299,000 to about 60,000. Pairs with strong
ties rise (Egypt to Saudi Arabia, India to the Emirates, China to Japan, New Zealand to Australia). A line across a
border gains or loses riders with its pair; lines inside one country carry what they carried. The country view's
Border multipliers list shows factors above 1 for some pairs, and in a sandbox a value above 1 can be typed, stepped
to, saved, shared and undone (from D). Saves with sandbox values of 0 to 1 load as before; other saves hold no
demand. The release needs its own data version (packs and rows from the data run); a published page reads only its
own version, so old and new never mix for players. On 8800 the sim refuses a pack without the new arrays instead of
mixing.

## Not asked for

None. (The sandbox stepper above 1 is her 12-17 yes.)

## Edit time and derived state

Edit time: nothing per edit or preview. The country-pair table is built once per composition as today.
Derived state: `zone_wg`, `zone_wt` are stored once and depend on no border constant. `zone_ag`, `zone_at` (for `dep`
and "elsewhere") are worked out from the table by one helper and must be rewritten (`--abroad`, then rows) whenever
`border_factors.json` changes. Dropping them (counting only trips to places abroad in `dep`) was weighed and left:
trips to unzoned cells abroad would fall out of "elsewhere" (Nigeria has 20M of its people zoned), and
`selection.rs` reads one `dep` per zone.

## Done when (set before the first run; no figure here is a multiple of a pair's real travel)

- A: every pair with a target within 1% of target + 0.05 x room in the fit's own legs; a closed pair at a tenth of
  its open figure; world legs abroad printed beside master's (prototype 19.6M against 25.8M); Bangladesh to China
  and Egypt to Japan under a third of master's in the same run (prototype: 13% and 14%).
- B, E: Rust suite passes; t1148 passes as on master (4 PASS lines, worst trips 5.8e-8 of the sim's); master's rows
  unchanged in `g`, `t`, `a`, `ta`, `dep`, `near`.
- C: `market_check.py` reads every pack with 0 problems (master: 4,925 packs, 0 problems); every pack has the four
  arrays; each zone's `zone_wg` at least its `zone_ng`; the game's figures on the real NYC save equal master's.
- D: a value of 5 typed in a sandbox holds, survives save and reload, passes the shared-save check, and undo then
  redo returns to it after 3 s (the case the read found).
- F, on the new rows against master's in the same run: legs at home equal master's in every country (within 0.1%);
  each pair's legs within 5% of its factor x its no-border legs from C's fit; world legs abroad within 2% of that
  fit's total and 20% to 28% under master's; Cairo to Tokyo and Dhaka to China under a third of master's; and the
  look: nothing a player would call obviously wrong in twtrips' top rows for five countries she picks.
- Done command (F): `agent_cargo.py test --demand`; `agent_cargo.py wasm`; `npm run check --prefix trainworld/app`;
  `node trainworld/checks/t1148-market-rule.mjs`; pytest on test_border_fit.py, test_country_parts.py,
  test_crossunit_borders.py; `wiki_build.py`; `market_check.py`; `gates.mjs --change feature`. Fixtures: tests.rs's
  border and closed-border tests, t4632.rs's border table cases. Tests must show: a factor change moves only its
  pair; a place whose destinations are all abroad sends factor x budget, not its whole budget; trips at home are
  bit-equal with and without the table; a closed pair gets a tenth of open; an island zone's corridor share
  (`apart`) uses the abroad rates for a foreign place.

## Production files

- A: `trainworld/pipeline/market_zones.py#Field#_sum_parts#normalisers#r5_terms`,
  `trainworld/pipeline/border_fit.py#Inputs#fill_missing_units#lift_room#at_level#fit_lambda#report#main`,
  `trainworld/pipeline/test_border_fit.py#*`, `trainworld/pipeline/border_factors.json#*`,
  `trainworld/tools/gtmdview_plan.py#countries#main`, `trainworld/tools/gtmdview/plan-countries.json#*`
- B: `trainworld/sim/src/demand/intercity.rs#ZoneRaw#ZoneIn#Zone#Place#Row`,
  `trainworld/sim/src/demand/intercity/build.rs#build_for#world_rows_for`, `trainworld/sim/src/demand/intercity/mem.rs#*`
- C: `trainworld/pipeline/market_zones.py#build#abroad_only#_main` (`abroad_only` and the shares helper new),
  `trainworld/pipeline/border_fit.py#Inputs`, `trainworld/checks/market_check.py#*`,
  `trainworld/docs/world-run.md#*` (the data run's five steps)
- D: `trainworld/app/src/workers/saveFile.ts#savedBorders`, `trainworld/app/src/workers/clock.worker.ts#*` (the
  `border` op), `trainworld/app/src/game/borderMults.ts#stepBorder#ratioOf#NO_BORDER`,
  `trainworld/app/src/game/marketRule.ts#border#borderLong`, `trainworld/app/src/ui/inspector/CountryView.tsx#CountryView`,
  `trainworld/sim/src/demand/intercity/borders.rs#long_b`, `trainworld/docs/ui-inspectors.md#*`
- E: `trainworld/sim/src/demand/intercity.rs#PairRule#pair_rule`, `trainworld/sim/src/demand/intercity/market.rs#*`,
  `trainworld/sim/src/demand/intercity/selection.rs#*`, `trainworld/sim/src/demand/intercity/borders.rs#*`,
  `trainworld/sim/src/demand/intercity/api.rs#place_trip_bands`, `trainworld/sim/src/demand/intercity/corridor_file.rs#TripPrep::of#trip`,
  `trainworld/app/src/game/marketRule.ts#directed#nearScale#workSums`
- F: the table under "F" above, each path from `trainworld/`. G: `trainworld/pipeline/longtrip_fit.py#*`,
  `trainworld/pipeline/test_longtrip_fit.py#*`, `trainworld/pipeline/market_zones.py#Field#with_rule#assign_places`,
  `trainworld/tools/gtmdview_plan.py#countries#place_pairs`

## Estimate and builders

From T-6845 (the fit, +617 lines, one landing) and T-6732 (+410 / -1114, two builder runs and a pass over about
14 h). Builder minutes: A 90, B 45, C 75, D 60, E 80, F two runs of 55, G 50, all Opus (data correctness; quiet wrong
answers). Machine time: C's data run 2.5 to 3 h; rows again after F. After-check after F about 40 min. Visitors as
before (100 min plus the 2.5 h sweep, then its switch about 120 min in two runs and a pass). Not for 0.5.1.

VERDICT: simplest
