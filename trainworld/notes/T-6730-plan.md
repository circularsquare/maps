# T-6730 plan: trips abroad from a no-border budget, one factor per border, one visitors count per place

Rewritten 12-23 (planner t6730-plan) for her 12-23 find (Cairo to Tokyo 7,200 a day, Dhaka to China) and her yes to
"work the budget out as if there were no borders, then apply the border"; revised the same day for the plan check, the
three reads (notes/T-6730-check.md, T-6730-read-undo.md, -saves.md, -readers.md), her answers on the level and the
neighbours' rule (the table at the top of notes/T-6730.md holds her calls). Her
12-17 answers still hold (notes/T-6730.md has her words). The old plan's L1 is in (T-6845: `pipeline/border_fit.py`,
`border_factors.json`); nothing in the game reads it yet. Prototype scripts and outputs:
artifacts/trainworld/scratch/t6730-plan (neigh-both-A.txt is the table below, curve.txt the surveys, live.txt the live
check; the proto files predate the 12-23 find and overcount). Field level at the
place centres, legs on the average day, as the 12-17 design round; no solve was run.

**Decided 12-23 (open: the multiplier's exact value, and counted overnight figures for six big neighbours)**
- Trips at home stay exactly as today; the no-border budget is used for trips abroad only (world data orchestrator,
  told to Anita). Using it at home too would move home trips in 100 of 126 countries by over 10% (median -26%, Laos
  -83%, Canada -22%) and need far levels of 3.8 (US), 9.0 (Japan), 12.6 (France).
- The fix lands together with the per-border factors; visitors come later as a pass of their own (world data
  orchestrator, told to Anita). The fix alone with today's income factors is not a release state: world legs abroad
  25.8M to 12.3M, countries under 40% of US income at 1% to 23% of the real figures.
- The level (Anita): 5% of the gap to no border, then every pair times about 1.2 ("i do want 5% rule. i want like 5%
  and then times 1.2 or something"). Both are stored numbers, never solved for. The multiplier's exact value is hers
  once she has seen the totals below; it is one number in `border_fit.py`.
- No limit against real travel for the result (Anita): "i'm not really a fan of the 10 times limit ... we
  deliberately dont hard tie anything to "real"". Nothing in the rule, the tests or the "done when" ties a pair's
  result to a multiple of its real figure.
- Long trips stay defined by distance (25 km and up). Neighbours are fitted to overnight trips, each of our long legs
  counted by the share likely to be overnight at its distance (her option e); the home ratio goes. See "Neighbours".
- Closed borders: a tenth of the open figure. Jumps at land borders stay. One factor per directed pair.

**Found 12-23, changes every total quoted before it:** the fit's unit legs counted the ground formula's normaliser
terms as trips. The normaliser sums a x d^-2.37 over the whole world, but the trips' own curve fades that formula out
between 300 and 700 km (`Rule::ground`, `marketRule.ts` `ground`), so 54% of its terms abroad make no trip. Today's
game sends 19.3M legs a day abroad, not 25.8M (6.5M were such terms; a place-to-place count from the rows gives
19.4M). T-6845's `border_fit.py` has the same slip in `Inputs` (its factors would under-deliver), and so had the
12-17 design round and this file's earlier tables. Landing A fixes it: unit legs use the trips' curves.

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
105,000 there against 112,000 on master, Cairo-Tokyo 7,000 both ways against 7,200, world legs abroad 18.7M against
19.4M (live.txt's totals with each near pair counted once; the file itself lists them twice). So any drop against
master is the same drop against live.

## Simplest model and the invariant

**Invariant:** a border's trips are its stored factor times what would cross it with no border, and "no border" is a
share of the person's budget: the shares to every cell in the world add up to 1. A trip a border stops is not made;
it never moves to another country. Trips at home and every other border's trips stay put when a factor changes.

    budget(p)     as today (income, density): ground R x s, far Rt x s x u^THo / u_mean
    at home:      trips(p > q) = budget x level(country) x w(q, d) / N_home(p)      today's rule, untouched
    abroad:       trips(p > q) = budget x factor(A > B)  x w(q, d) / N_world(p)
    N_home  = sum over home cells of w + sum over foreign cells of (today's border weight x w)   (today's normaliser)
    N_world = sum over every cell of w                                                            (new, stored once)
    factor(A > B) = m x (target + 0.05 x max(0, A's domestic level - target)), in units of the no-border share;
                    m about 1.2, applied last (her order: "5% and then times 1.2"); a closed border takes a tenth of it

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

## Neighbours: fitted to overnight trips (option e)

Scripts: curve.py, bands.py, neigh.py in the scratch folder (neigh-both-A.txt is the run below).
- **The curve** is the share of long legs that belong to a trip with a night away, by straight-line distance. Two
  surveys on disk hold both: France's EMP 2019 voyages (nights away per voyage, 80 km up: 43% at 70-100 km, 63% at
  100-140, 73% at 140-200, 84% at 200-280, 94% past 400) and the US NHTS 2017 diary (a leg outside a same-day loop
  from home: 10% at 25-35 km, 13% at 50-70, 21% at 70-100, 33% at 100-140, 41% at 140-200, then flat near 60%, which
  I don't trust past 300 km). One curve through both: share = 1 / (1 + (172 km / d)^1.15), so 12% at 30 km, 35% at
  100, 54% at 200, 77% at 500. It is used in the fit only; nothing is added to the game. EMP's voyages abroad show about
  the same shares as those in France from 140 km up (71% at 140-200 km, 85% at 200-280), which is what the method
  assumes; under 140 km they are lower (30% to 37%, on about 45 voyages a band).
- **The fit:** a border's target is its overnight count times (all our long legs over it at factor 1) / (the same
  legs weighted by the curve), never above all visits less our everyday legs over that border where GTMD counts
  them, and never under the overnight count. On the 95 land pairs with an overnight
  count (Eurostat 93, StatCan, INEGI) that multiple runs 1.5 to 3.4, median 2.0 (France to Spain 1.6, Germany to
  Austria 2.1, Netherlands to Belgium 2.8, Slovenia to Croatia 3.3). The ceiling binds on 12 pairs (among them Canada to the
  US, Mexico to the US, Denmark and Sweden both ways).
- **No cap on the multiple is needed.** The proposed 8 (the 30 countries' median multiple at home is 8.4) never binds:
  the 14x to 22x on Slovenia to Croatia came from made-up curves at place centres. One fewer constant.
- **Simpler alternative:** one flat multiple of 2.0 for every neighbour gives the same total (1.63M against 1.67M
  legs a day on the 95 pairs) and lands within 0.89 to 1.13 of the curve for half of them (range 0.65 to 1.69). The
  curve is kept because it is hers and costs nothing in the game; the flat 2.0 is the fallback if the curve is doubted.
- **How far one curve misses each country at home.** On the game's own legs at home the curve gives a multiple (all
  long legs / overnight legs) of 3.0 for Germany, 2.9 for France, 4.5 for Belgium; the data say 9.9, 5.6 and 41.7.
  Over 30 countries data / curve has a median of 2.2 (quartiles 1.4 to 3.6; Belgium 9, North Macedonia 25 and Malta
  0.1 are bad data or too small). So the home ratio was mostly not day trips: the game makes about twice the long
  legs at home that the surveys support (on purpose, DECISIONS 12-09), and multiplying overnight trips abroad by it
  carried that over the border. Under this rule the targets sit at the real level and the generosity abroad is her
  5% and her multiplier, nothing else.
- **Neighbours with no overnight count** (352 directed land pairs, 323 with GTMD's all visits, 4.5M legs a day): all
  visits times 0.17, the median of target / all visits over the measured pairs. This is the weakest number here:
  quartiles 0.09 to 0.35, tenth to ninetieth 0.05 to 0.78, and it is known low for the US to Canada (22,800 against
  about 80,000 if Americans' overnight trips to Canada were about 15M in 2019, a figure from memory, not on disk and not in our table). Six pairs hold over a quarter of these legs
  (Hong Kong and China both ways, US to Mexico, US to Canada, Singapore and Malaysia both ways): give them a counted
  overnight figure in `border_targets.json` before the fit. Taking all visits as they stand outside Europe instead
  adds 3.5M legs a day and puts Moldova to Ukraine at 82,000 and Spain to Andorra at 77,000, so it is not used.
- **Curve choice moves the neighbours by about a third:** the 95 pairs total 1.26M legs a day on France's curve,
  1.67M on the joint one, 2.03M on the US one (today's game 5.97M, the 12-17 home-ratio rule 5.10M, all visits 8.51M).

## Prototype (neigh-both-A.txt, neigh-both-A-extra.txt): legs a day by residents of A to B

Field level at the place centres with the trips' own curves. Long trips are on the average day; everyday trips and
commutes are the game's own today, on a weekday (data/built/pairs cross_everyday files, the rows' commute lists).
All visits (GTMD) and overnight counts are real; commuters are in neither, so commutes stand apart. A rows-based count
of weekday trips (scratch/chk.py) reads lower than the long-trip column by the average-day factor 1.167 and then by 3%
to 7% (zones against place centres): Germany and Austria both ways 156,000 weekday trips = 182,000 legs on the
average day, against 195,000 here. The rows' figure is what the game sends.

| Pair | long now | long, plan (5%, x1.2) | everyday now | long + everyday now | long + everyday, plan | all visits | overnight | commutes now |
|---|---|---|---|---|---|---|---|---|
| Slovenia > Croatia | 24,016 | 34,458 | 7,596 | 31,612 | 42,054 | 113,131 | 8,545 | 7,776 |
| Croatia > Slovenia | 28,316 | 6,049 | 5,866 | 34,182 | 11,915 | 28,590 | 1,091 | 7,912 |
| Germany > Austria | 73,451 | 164,313 | 20,968 | 94,419 | 185,280 | 784,766 | 63,627 | 27,588 |
| Austria > Germany | 121,663 | 42,032 | 16,743 | 138,406 | 58,775 | 73,179 | 13,565 | 21,094 |
| Thailand > Malaysia | 11,141 | 9,986 | 5,833 | 16,975 | 15,820 | 25,083 | none | 12,572 |
| Malaysia > Thailand | 12,169 | 13,306 | 12,733 | 24,902 | 26,039 | 47,784 | none | 3,819 |
| Canada > US | 221,080 | 226,707 | 25,941 | 247,021 | 252,648 | 193,569 | 107,849 | 25,377 |
| Mexico > US | 121,709 | 199,042 | 32,705 | 154,413 | 231,747 | 181,846 | 102,570 | 121,016 |
| Germany > Netherlands | 251,934 | 122,939 | 32,972 | 284,907 | 155,911 | 656,179 | 38,502 | 64,105 |
| Netherlands > Germany | 287,266 | 82,199 | 24,574 | 311,841 | 106,773 | 524,882 | 20,231 | 30,111 |
| Germany > France | 152,375 | 91,990 | 23,206 | 175,581 | 115,196 | 142,643 | 35,117 | 22,092 |
| France > Spain | 95,928 | 62,746 | 8,166 | 104,094 | 70,912 | 111,141 | 27,295 | 14,993 |
| Netherlands > Belgium | 156,285 | 51,282 | 14,411 | 170,696 | 65,693 | 149,301 | 11,056 | 29,475 |
| Belgium > France | 110,011 | 68,607 | 46,428 | 156,439 | 115,035 | 142,747 | 20,629 | 46,513 |
| Germany > Switzerland | 123,026 | 59,305 | 37,734 | 160,760 | 97,039 | 194,921 | 18,178 | 156,524 |
| US > Canada | 173,315 | 57,622 | 17,618 | 190,933 | 75,240 | 131,052 | none | 119,067 |
| US > Mexico | 110,156 | 90,303 | 269,022 | 379,178 | 359,325 | 352,636 | none | 106,437 |
| Hong Kong > China | 733,467 | 124,799 | 58,709 | 792,176 | 183,508 | 429,486 | none | 171,542 |
| China > Hong Kong | 53,134 | 90,573 | 9,485 | 62,619 | 100,058 | 239,799 | none | 73,805 |
| Singapore > Malaysia | 336,800 | 30,113 | 49,925 | 386,724 | 80,038 | 64,939 | none | 430,141 |
| Malaysia > Singapore | 33,943 | 8,281 | 359,827 | 393,770 | 368,109 | 5,894 | none | 327,348 |
| India > Bangladesh | 29,992 | 70,335 | 544,577 | 574,569 | 614,913 | 3,796 | none | 500,550 |
| Bangladesh > India | 101,269 | 59,155 | 364,126 | 465,395 | 423,282 | 13,260 | none | 175,125 |
| India > China | 32,472 | 78,841 | 231 | 32,702 | 79,072 | 4,548 | none | 0 |
| Argentina > Brazil | 14,359 | 7,391 | 7,030 | 21,388 | 14,421 | 22,783 | none | 8,553 |
| Britain > France | 104,887 | 26,870 | 0 | 104,887 | 26,870 | 68,148 | none | 0 |
| Bangladesh > China | 111,678 | 14,717 | 0 | 111,678 | 14,717 | 586 | none | 0 |
| Egypt > Japan | 14,086 | 2,387 | 0 | 14,086 | 2,387 | 33 | none | 0 |
| Japan > China | 235,384 | 53,366 | 0 | 235,384 | 53,366 | 14,995 | none | 0 |

- **The ceiling** for a neighbour's long trips is all visits less our everyday legs over that border, and never under
  the overnight count itself. It binds on 12 of the 95 measured pairs (Canada to the US: 193,569 - 25,941).
- **Our everyday legs alone exceed all visits on 100 land pairs** (India to Bangladesh 545,000 against 3,800, China
  to Vietnam 91,000 against 32,000, Malaysia to Singapore 360,000 against 5,900, where Singapore's count leaves out
  Malaysians arriving by land). That is the everyday border setting's question (T-6174), not this plan's, but it is
  why the floor at the overnight count is needed.
- World legs abroad a day, long trips: today 19.3M; targets alone 9.2M; with the 5% lift 12.0M (-38%); x1.2 14.4M
  (-26%); x1.35 16.2M (-16%); x1.6 19.2M (-1%); 1.61 holds today's. The other order (targets x1.2, then 5% of what
  gap is left) is about 0.6M lower; her order is used. Closed borders are a tenth of open under either order.
- Trips at home: identical to today in every country, by construction (same normaliser, same levels).
- The 5% lift is most of the plan's figure wherever a huge neighbour sits behind a border with little counted
  travel: India to China 78,841 (today 32,472), India to Bangladesh 70,335 (today 29,992).

**Looked-up overnight counts for the six big unmeasured pairs (12-23, public pages; not yet in border_targets.json):**

| Pair | Found | Source, year, definition | Target, then long legs at x1.2 / x1.35 / x1.6 (today) |
|---|---|---|---|
| US > Canada | 15.0M | Statistics Canada, The Daily 2020-02-21, 2019: US tourist (overnight) arrivals; the page read gave 25.0M trips in all, 8.5M overnight by car, 5.6M by air | 113,434 (the ceiling): 160,935 / 181,052 / 214,581 (173,315) |
| US > Mexico | about 39.3M | US NTTO total travel to Mexico, all modes: 36.9M for 2018 stated, 2019 only as a chart figure and "almost on par" with 2024's 39.9M; one night or more is NTTO's usual basis, not confirmed on a page | 206,364 (the overnight count; our everyday legs alone are 269,022): 255,591 / 287,540 / 340,788 (110,156) |
| China > Hong Kong | none split | Hong Kong Tourism Board 2019: 43.77M mainland arrivals; 23.75M overnight from all markets. About 16M mainland overnight by subtraction is my estimate, not a published figure | with 16M: 230,314: 305,994 / 344,243 / 407,992 (53,134) |
| Hong Kong > China | none | only all crossings (236M a year both ways in 2018, 62% by Hong Kong residents) and a 2008 survey (70.3M trips, no overnight split) | stays all visits x 0.19: 133,322 / 149,987 / 177,763 (733,467) |
| Singapore > Malaysia | 10.16M | Tourism Malaysia 2019: tourist arrivals from Singapore, a stay of at least one night; excursionists counted apart | 53,712 (the overnight count): 78,580 / 88,402 / 104,773 (336,800) |
| Malaysia > Singapore | none | Singapore's visitor arrivals (1.2M in 2019) leave out Malaysian citizens arriving by land | 0 target, the lift alone: 8,281 / 9,317 / 11,042 (33,943) |

With these four counts the world's long legs abroad are 9.7M of targets; 15.0M at x1.2 (-23%), 16.8M at x1.35 (-13%),
20.0M at x1.6 (+3%); 1.55 holds today's.

## What gets re-tuned (for her)

| Number | Today | Fitted to | What happens |
|---|---|---|---|
| Domestic levels (default blend, US, Japan, open Europe) | 0.856/1.917, 0.910/2.001, 0.802/1.833, 1.149/3.899 | T-6732's surveys | nothing: trips at home don't move |
| General border factor 0.26 x income^1.503 | trip side and normaliser | trips abroad a resident of the US, Britain and India (T-376; loosely pinned, powers 0.4 to 1.7 scored alike) | leaves the trip side; stays only as the weight at home |
| Open-Europe factor 0.5 | same | T-5960: 3 in 4 cross-border survey pairs reach their count | leaves the trip side; the six pairs are printed against the table as checks (her 12-17: read loosely) |
| Per-border factors, 35,140 | fitted on today's unit legs | GTMD 2019, overnight surveys, flights, hand table | `border_fit.py` run again on the new unit legs; targets unchanged |
| Lift | 0.0177, solved each run to hold a world total | | 0.05, stored, hers; the step that solves for it goes |
| Multiplier on every pair, new | none | her 12-23 "times 1.2 or something" | about 1.2, stored; hers once she sees the totals |
| Neighbours' targets | overnight x the origin's home ratio (Germany 10), or GTMD x 0.86 | Eurostat, StatCan, INEGI overnight counts | overnight x the curve's multiple (median 2.0), never above all visits; unmeasured neighbours all visits x 0.17 |
| Share overnight by distance, new, fit only | none | France EMP 2019 and US NHTS 2017 microdata | 1 / (1 + (172 km / d)^1.15) |
| Unit legs in the fit | normaliser terms | | the trips' own curves (the ground formula faded past 300 km) |
| Ground part's normaliser | same fault | | same fix, same landing |
| Resort-town beta, kappa, Japan's towns | | | untouched here; the visitors landing as planned |

## Landings (each its own task under T-6730; trips change only at F)

Owners: pipeline and tools landings and every data run are the world data orchestrator's; sim and app landings are the
trainworld orchestrator's to schedule. Minutes are builder time.

- **A1. The fit's legs are the game's** (world data; pipeline; about 70 min). `Field._sum_parts` also returns the
  trips' own terms (the ground formula with its fade past 300 km) and the unweighted sums; `border_fit.py` takes its
  unit legs, today's legs and "no border" from them (each place's legs times today's normaliser over the world one,
  ground and far formula apart, at the place centre for now), keeps `closed_share` as it is (a tenth on the factor
  and on the room), holds the lift as the stored 0.05 and the multiplier as a stored number applied last
  (`fit_lambda` and the world total it aimed at go). A worker may run `border_fit.py --dry` only; writing
  `border_factors.json` is the orchestrator's run.
- **A2. Neighbours by the overnight curve, and the preview** (world data; pipeline, tools; about 75 min).
  `border_fit.py`: the curve's two numbers with their sources; a land pair's target is its overnight count times
  unit legs over curve-weighted unit legs (the fit keeps the legs by distance band), never above GTMD; an unmeasured
  land pair takes GTMD times the measured pairs' median share; the home ratio and the 0.86 land share go. The
  overnight counts she adds for the big unmeasured pairs go in `border_targets.json` first. The twtrips "Before and
  after" tab is rebuilt from the file.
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
| docs | regional.md 5.1, demand-worldwide.md "The world market's long trips", demand-plain.md, ui-inspectors.md "The country view", wiki/between-cities.md, code-map.md, DECISIONS.md (T-4617's "normalisers are not balanced again" becomes "nothing to balance"; the new level abroad and today's true total, 19.3M legs a day) |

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

- A1: `fit_lambda` and the world total it solved for; normaliser terms used as legs. A2: the home ratio
  (`read_overnight`'s `home`, `land_targets`' overnight x home) and the 0.86 land share. C: `border_fit.py`'s place-centre estimate of the world ratio.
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

When F ships, long trips abroad change country by country and trips at home do not change anywhere. With the
multiplier at 1.2 the world's trips abroad fall about a quarter (19.3M to about 14.4M legs a day; 1.35 gives 16.2M,
1.6 holds today's), mostly at open European borders, where today's game sends several times the overnight-based
estimate (Germany to the Netherlands 252,000 to 123,000). Far pairs that were inflated drop a lot: Cairo to Tokyo
from about 7,200 a day to about 1,200, Dhaka to China from 43,500 to about 5,700, Singapore to Indonesia from 298,000
to about 27,000, Japan to China from 235,000 to about 53,000. Some rise: Germany to Austria 73,000 to 164,000, Mexico
to the US 122,000 to 199,000, India to China 32,000 to 79,000. Pairs with strong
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

- A1: today's legs abroad from the fit within 3% of a place-to-place count from the rows (prototype 19.3M against
  19.4M); every pair with a target within 1% of multiplier x (target + 0.05 x room) in the fit's own legs; a closed
  pair at a tenth of its open figure; Bangladesh to China and Egypt to Japan under a third of master's in the same
  run (prototype: 13% and 17%).
- A2: every land pair with an overnight count at its count times its curve multiple or at GTMD, whichever is
  smaller; the multiples printed (prototype: 1.5 to 3.4, median 2.0); the three world totals printed (targets, with
  the lift, with the multiplier) beside today's.
- B, E: Rust suite passes; t1148 passes as on master (4 PASS lines, worst trips 5.8e-8 of the sim's); master's rows
  unchanged in `g`, `t`, `a`, `ta`, `dep`, `near`.
- C: `market_check.py` reads every pack with 0 problems (master: 4,925 packs, 0 problems); every pack has the four
  arrays; each zone's `zone_wg` at least its `zone_ng`; the game's figures on the real NYC save equal master's.
- D: a value of 5 typed in a sandbox holds, survives save and reload, passes the shared-save check, and undo then
  redo returns to it after 3 s (the case the read found).
- F, on the new rows against master's in the same run: legs at home equal master's in every country (within 0.1%);
  each pair's legs within 5% of its factor x its no-border legs from C's fit; world legs abroad within 2% of that
  fit's total; Cairo to Tokyo and Dhaka to China under a third of master's; and the
  look: nothing a player would call obviously wrong in twtrips' top rows for five countries she picks.
- Done command (F): `agent_cargo.py test --demand`; `agent_cargo.py wasm`; `npm run check --prefix trainworld/app`;
  `node trainworld/checks/t1148-market-rule.mjs`; pytest on test_border_fit.py, test_country_parts.py,
  test_crossunit_borders.py; `wiki_build.py`; `market_check.py`; `gates.mjs --change feature`. Fixtures: tests.rs's
  border and closed-border tests, t4632.rs's border table cases. Tests must show: a factor change moves only its
  pair; a place whose destinations are all abroad sends factor x budget, not its whole budget; trips at home are
  bit-equal with and without the table; a closed pair gets a tenth of open; an island zone's corridor share
  (`apart`) uses the abroad rates for a foreign place.

## Production files

- A1: `trainworld/pipeline/market_zones.py#Field#_sum_parts#normalisers#r5_terms`,
  `trainworld/pipeline/border_fit.py#Inputs#fill_missing_units#lift_room#at_level#fit_lambda#report#main`,
  `trainworld/pipeline/test_border_fit.py#*`
- A2: `trainworld/pipeline/border_fit.py#Inputs#land_targets#rules#read_overnight#report`,
  `trainworld/pipeline/border_targets.json#*`, `trainworld/pipeline/test_border_fit.py#*`,
  `trainworld/pipeline/border_factors.json#*`, `trainworld/tools/gtmdview_plan.py#countries#main`,
  `trainworld/tools/gtmdview/plan-countries.json#*`, `trainworld/docs/data-register.md#*` (EMP 2019, NHTS 2017 as the curve's sources)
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
14 h). Builder minutes: A1 70, A2 75, B 45, C 75, D 60, E 80, F two runs of 55, G 50, all Opus (data correctness; quiet wrong
answers). Machine time: C's data run 2.5 to 3 h; rows again after F. After-check after F about 40 min. Visitors as
before (100 min plus the 2.5 h sweep, then its switch about 120 min in two runs and a pass). Not for 0.5.1.

VERDICT: simplest
