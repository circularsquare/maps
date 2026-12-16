# T-6732 plan: the long-trip rate as one smooth curve over distance

Her 12-16: "we should probably have it be a smooth curve, right?", and "france's 'new levels' are a bit farther from
EMP data than the 'game today'. are you seeing that?". Planner t6732p, 12-16. Estimates are read-only, through
T-6716's scenario method (tree t5960l): artifacts/trainworld/scratch/t6732p/smooth2.py (out/smooth2.json, smooth2.log;
earlier windows in smooth3.log), plots by plot.py, shape tests by cross.py. Levels home only, pull off, as she decided.

## Simplest model, and why not the proposal

**Invariant:** a resident's long-trip chance falls with distance along one curve with no step, corner or dip that
isn't in the surveys; each part keeps its own destination weighting; levels change how many trips, never where.

- **The proposal (both power laws added everywhere past 25-50 km) fails.** The ground curve (distance^-2.37) on a
  country's spread-out people keeps a lot of weight past 700 km: for an average US place it stays above the far part
  out to about 1,200 km at the new levels. Let it run and the ground alone fills the US's 300 km+ row, so the fit
  wants a far level of -0.94 for the US (impossible) against Japan's +1.26. That is why T-1603 cut the ground off.
- **One curve with one weighting is out too:** it has the same overfill, and it drops the far part's pull to big,
  rich places (u^0.75 and the income ratio, fitted on NHTS in T-376): a US place's far weight against its ground
  weight runs from 0.44x to 4.7x the median (10th to 99th percentile). One weighting would either push short trips
  into hubs or strip the hubs from far trips.
- **Chosen: keep the two parts and the 300-700 km handover, and make the handover smooth.** Today the far part's share
  rises in a straight line over 300-700 km and the ground's share falls the same way, so the total has a sharp
  corner at 700 km (its log-log slope turns by 20 within 1% of distance; 7 at the new levels). Swap that line for a
  smoothstep in log distance (share = 3x^2 - 2x^3, x = how far along 300-700 km on a log scale): same two numbers, no
  new constant, the turn drops to 0.16. The far part is half on at 460 km and fully on from 700 km.
- **Where the 100-300 km trips go is untouched:** the far part still starts at 300 km, so every place's share of
  100-300 km trips is unchanged (checked: 1.000 for the US, France, Japan). Moving the handover earlier (200-500,
  250-600, 200-1000 tested) does worse: France's trips at home past 300 km fall further, the US and Japan disagree
  more (Japan's 300 km+ row 23-38% over), and Boston, Nagoya and Tokyo gain 3-12% of 100-300 km arrivals.
- Cost: one landing plus the one 2.3 h market-only pass that the pull drop and the levels need anyway.

## The fit

Fitted: kR and kT only (A 2.37 and G 0.703 stay: four national rows can't pin four numbers across two countries'
geography). Rows: the US's `us-nhts-100-300` 0.0321 and `us-nextgen-300-up` 0.0142 (LEVEL_BANDS), Japan's
`jp-ir-100-300` 0.0189 and `jp-ir-300-up` 0.0072 (MLIT, a resident a day). Each country solves its own pair; the
world pair is the mean of the two (T-6716's national totals). Japan's pairs-against-rows note stands: its pair set
holds only big pairs, so its national rows set its level.

| | US own | Japan own | World pair | Brazil partway (own one number) |
|---|---|---|---|---|
| Today's handover (T-6716) | 0.91, 1.86 | 0.80, 1.86 | 0.856, 1.862 | 0.63, 0.93 (0.46, pull on) |
| Smooth handover | 0.91, 2.00 | 0.80, 1.83 | **0.856, 1.917** | **0.69, 1.03** (0.556, its 2 pairs) |

Rows at the world pair (smooth): US 100-300 -5.9%, 300 km+ -4.9%; Japan 100-300 +6.7%, 300 km+ +5.2%. The 100-300
misses are the two countries wanting kR 0.91 and 0.80; one world kR splits them, as in her picked pair.

Trips at home a person a day, and km travelled a person a day (all trips at home 25 km+, each counted at its
centre-to-centre km; 300 km+ part in brackets). Brazil at its partway level; France and Brazil with no pull except
"today".

| | Today | New levels (linear handover) | Smooth handover |
|---|---|---|---|
| US 100-300 / 300+ | 0.0353 / 0.0115 | 0.0302 / 0.0138 | 0.0302 / 0.0135 |
| US km | 17.3 (10.3) | 22.2 (16.3) | 22.1 (16.2) |
| Japan 100-300 / 300+ | 0.0236 / 0.0053 | 0.0202 / 0.0073 | 0.0202 / 0.0076 |
| Japan km | 7.8 (2.8) | 8.4 (4.1) | 8.5 (4.3) |
| France 100-300 / 300+ | 0.0251 / 0.0064 | 0.0227 / 0.0049 | 0.0227 / 0.0047 |
| France km | 8.2 (2.8) | 7.0 (2.1); 7.5 with the pull | 6.9 (2.0) |
| Brazil 100-300 / 300+ | 0.0109 / 0.0061 | 0.0080 / 0.0041 | 0.0087 / 0.0043 |
| Brazil km | 7.4 (4.8) | 5.3 (3.5) | 5.7 (3.7) |

These km run above the orchestrator's curve.json sums (US 14.5 to 17.0) because those bins stop at 3,000 km and use
bin middles; coast-to-coast US trips are about 3,900 km.

**Where the x1.92 acts:** only on the far part, which is zero under 300 km, a sixth on at 370 km, half at 460 km,
five sixths at 570 km and all from 700 km. Of trips at home past 300 km the far part is 57% in the US, 73% in Japan,
52% in Brazil and only 20% in France (France's long trips are mostly 300-600 km); the rest get the ground's x0.86.
So "300 km+" trips do not rise 1.9x: US +18%, Japan +42%, France -26% (pull drop -24%, then the level).

## France, like with like

EMP 2019's 0.00652 (`fr-emp-300-up`) counts legs of trips home and abroad, and only trips 500 km+ from home, so it is
a floor. The game's France at 300 km+, smooth handover: home 0.0047 + abroad 0.0089 (today's, held) = 0.0136, **2.1x
the floor**; at 100 km+ 0.0424 against the 0.0382 floor (1.11x). So France ends **above** its floor under every
option, and still above it (about 1.24x) once T-6730 brings trips abroad to EMP's share.
Where she is right: the split is off. EMP's own classes (research/intercity/T-3254-national.md: 374.1M trips 80 km+,
85.8% within metropolitan France) give about 0.0107 home and abroad at 300 km+, of which about 0.0073 at home if
abroad takes 10-35% by distance class as T-3254 assumed. Against that the game's France at home is 0.65x (today
0.88x) and its trips abroad about 2.6x. And 100-300 km is the other way: 0.0227 at home against EMP's 0.0147 (1.5x).
That is a shape gap (too many 100-300 km, too few 300-700 km), not a level gap; Europe's three pairs (302-502 km)
want 1.70x the smooth curve. One world curve holds the US, Japan and France's floor; it does not hold France's split.
Choices for her, not decided:
- (a) Leave France's split for now; T-6730 brings trips abroad down. Cheapest; France at home stays about 0.65x.
- (b) A European level on both parts (like Brazil's): about 1.55 takes France's 300 km+ at home to 0.0073 but its
  100-300 km to about 2.4x EMP's. Not recommended.
- (c) A follow-up that fits the handover's two ends to the distance profiles the surveys publish (EMP's classes,
  MLIT's route bands, NHTS's bins): one world change aimed at the 300-700 km valley. What I'd do, after this lands.

## Done when (stated before any run; judged on the pass's own output)

1. The US's and Japan's 300 km+ rows within 6% (estimate -4.9%, +5.2%), their 100-300 km rows within 7% (estimate
   -5.9%, +6.7%).
2. France: home plus abroad at 300 km+ at or over 0.00652 and at 100 km+ at or over 0.0382 (estimate 2.1x, 1.11x);
   home alone stated beside EMP's 0.0073, not gated.
3. The rule alone (a US resident to one average place): the log-log slope never turns by more than 0.25 within 1% of
   distance past 60 km (estimate 0.16 at 640 km; today 20.5 at 700 km), and the total never rises with distance.
4. Nothing odd for a player: no place's share of 100-300 km arrivals moves more than 1%; trips abroad per country
   within 10% of today's (estimate US -2%, Japan -2%, France -5%) except Brazil, +85% from dropping the pull (0.0004
   to 0.0008 a person a day): reported, left to T-6730.
5. Reported, not gated: Japan's pairs count over game (estimate 0.76) and Europe's (1.70); km a person a day as above.

## The build (one landing, after T-6716 lands)

- **Sim** `sim/src/demand/intercity.rs`: `Rule::tail_on` becomes the smoothstep in log km over `tail_onset_km`
  (`Rule::ground` and `Rule::tail` read it as now). The pair factor `b` splits into a ground and a far factor: across a
  border both are today's `b`; within a country they are `home` (kR, kT), or `home_by_country[c]` (Brazil). The pull
  goes: `pull_gamma`, `pull_gamma_x`, `pull_phase_km`, `pull_off`, `pull_country_gamma`, `pull_near_gamma`,
  `pull_on`, `pull_gamma_of`, `pull_near_gamma_of`; `pair_trip_rule` fills the two factors.
  `intercity/market.rs`: `directed_by`, `directed_with`, `eachway_with`, `pull_w` take the two factors, no pull.
  `intercity/tests.rs` for the handover. `agent_cargo.py test --full` (it moves figures).
- **App mirror** `app/src/game/marketRule.ts`: `tailOn`, `ground`, `tail`, the pull parts (lines near 450 and 566);
  held to the sim by `checks/t1148-market-rule.mjs`.
- **Pipeline:** `longhaul.json` gains `home` [0.856, 1.917] and `home_by_country` {"BR": [0.69, 1.03]};
  `tail_onset_km` stays [300, 700] (now the smooth handover's ends); the registry's `market.rule` copies them and
  loses the pull fields (`market_zones.py` rule writer near line 128). `market_zones.py`: one `handover(d, rule)`
  helper used by `Field.normalisers` and wherever zone pairs and near totals are made, home levels applied there
  (near totals are made offline, so the levels need the pass too); the pull parts (`PULL`, `cell_excess`,
  `_set_rule`'s pull weights) go. `market_pull.json` and `market_pull.py` go (and `market_resorts.json` if only the
  pull reads it). `longtrip_fit.py`: imports the helper (one Python copy), `Scenario` levels become home only, the
  pull knobs and the gamma fit retire. `longhaul_fit.py` (writes `tail_onset_km`): check it still writes a valid rule.
  `test_longtrip_fit.py`: levels (1, 1) give master; home levels leave trips abroad unchanged.
- **Docs:** regional.md 5.1 "Inter-city trips" (the handover, home levels) and "The long-trip pull" removed;
  demand-worldwide.md (the rule summary near its line 1296 and the pull); demand-market.md (T-1603's fade);
  wiki/between-cities.md ("Big cities draw more than their size" and the fade); demand-plain.md does not state the
  rule today (recheck); DECISIONS.md (smooth handover over the proposal, with the -0.94); notes/rule-history.md.
- **Copies of the handover today:** Rust, TS, market_zones, longtrip_fit; after the build three (Rust, TS held by
  t1148, one Python helper).
- **Order:** T-6716 lands (read-only fit, survey rows) -> this build in its own tree (code, values, docs, tests) ->
  the one market-only pass (`market_zones --full`, about 2.3 h on 4 cores, world job) applying handover + no pull +
  levels together -> after-check -> landing of code and pass output together, so rows, packs and registry never mix.
  The orchestrator's NYC figure diff runs beside it.
- **After-check:** `longtrip_fit.py --fit --levels` on the new master (each country's own pair, the world pair, rows
  and abroad); `fit_board.py measure US`, `JP`, `FR`, `BR` (the board's 25-100, 100-300 and 300 km+ bands, the
  real game's trip_bands); France's home + abroad at 300 km+ and 100 km+ against EMP; cross.py's turn on the rule alone;
  each place's 100-300 km arrival shares against today. A row outside the done-when goes to her with the numbers;
  no second pass planned.
- **Changelog** (one raw item): fewer trips 25-300 km, more past 700 km, big cities no longer draw extra long trips.
