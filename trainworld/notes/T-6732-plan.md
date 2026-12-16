# T-6732 plan: the long-trip rate as one smooth curve over distance

Her 12-16: "we should probably have it be a smooth curve, right?"; then, on this plan, "yes S curve", "agree beach and
resort boosts should be its own thing and we are just dropping big city pulls", and "i think we should not be
thinking about international trips here. those are separate." Planner t6732p; plan check notes/T-6732-check.md
(its five gaps are folded in below). Estimates are read-only, through T-6716's scenario method (tree t5960l):
artifacts/trainworld/scratch/t6732p/smooth2.py (out/smooth2.json and smooth4.json; logs smooth2.log, smooth3.log
for earlier windows, smooth4.log for the resort factor), plot.py, cross.py, resort_places.py.

## Simplest model, and why not the proposal

**Invariant:** a resident's long-trip chance falls with distance along one curve with no step, corner or dip the
surveys don't show; each part keeps its own destination weighting; the domestic levels change how many domestic
trips there are, never where they go, and never trips abroad.

- **The proposal (both power laws added everywhere past 25-50 km) fails.** The ground curve (distance^-2.37) on a
  country's spread-out people keeps a lot of weight past 700 km: for an average US place it stays above the far part
  out to about 1,200 km at the new levels. Let it run and the ground alone fills the US's 300 km+ row, so the fit
  wants a far level of -0.94 for the US (impossible) against Japan's +1.26. That is why T-1603 cut the ground off.
- **One curve with one weighting is out too:** the same overfill, and it drops the far part's draw to big, rich
  places (u^0.75 and the income ratio, fitted on NHTS in T-376; a US place's far weight against its ground weight
  runs 0.44x to 4.7x the median, 10th to 99th percentile).
- **Chosen (her "yes S curve"): keep the two parts and the 300-700 km handover, make the handover smooth.** Today the
  far part's share rises in a straight line over 300-700 km, so the total has a sharp corner at 700 km (its log-log
  slope turns by 20 within 1% of distance; 7 at the new levels). The share becomes a smoothstep in log distance
  (3x^2 - 2x^3, x = how far along 300-700 km on a log scale): same two numbers, the turn drops to 0.16. The far part
  is a sixth on at 370 km, half at 460 km, five sixths at 570 km, all from 700 km.
- **100-300 km trips go where they went:** the far part still starts at 300 km, so every place's share of 100-300 km
  arrivals is unchanged (1.000 for the US, France, Japan). Earlier windows (200-500, 250-600, 200-1000) did worse:
  fewer French domestic trips past 300 km, Japan's 300 km+ row 23-38% over, Boston, Nagoya, Tokyo +3-12% of arrivals.
- **The pull: only the big-city part goes** (her call). Kept as its own destination factor: beach and resort towns
  (goal D3, T-3247), as today: a place's resort excess `1.5 x min(1, its resort towns' people / its people / 0.1)`
  (Wikidata resort towns, unknown population 10,000), times `exp(0.6 x excess)` within a country and
  `exp(0.25 x excess)` across a border, none for residents of the US, Japan, Britain, Korea, Russia and Turkey. It now
  multiplies the far part only and has no fade of its own: the far part's handover is its fade (today it faded in
  over the same 300-700 km on both parts, and the ground is fading out there anyway). 5 numbers and the 6-country
  list stay; about 12 go (the scalerank fit, cap 3, the trim's 300 km and 0.5M-5M, the two hand entries, the fade's
  two ends, China's 0.6 factor, Poland's 0.2).
  Dropping the list instead moves little (world kT 1.855) but gives New York a resort excess of 0.93 from its
  Wikidata seaside towns, a big-city boost by the back door. So the list stays.
- Cost: one landing plus the one 2.3 h market-only pass that dropping the big-city pull needs anyway.

## The fit

Fitted: kR and kT only (A 2.37 and G 0.703 stay; four national rows can't pin four numbers across two countries'
geography). Rows: `us-nhts-100-300` 0.0321 and `us-nextgen-300-up` 0.0142 (LEVEL_BANDS), `jp-ir-100-300` 0.0189 and
`jp-ir-300-up` 0.0072 (MLIT), a resident a day. Each country solves its own pair; the world pair is the mean of the
two. US and Japan residents see no resort factor, so their fit is the same with or without it.

| | US own | Japan own | World pair | Brazil partway (its own one number) |
|---|---|---|---|---|
| Today's handover (T-6716) | 0.91, 1.86 | 0.80, 1.86 | 0.856, 1.862 | 0.63, 0.93 (0.46, pull on) |
| S curve, resort factor kept | 0.91, 2.00 | 0.80, 1.83 | **0.856, 1.917** | **0.69, 1.03** (0.551, its 2 pairs) |

Rows at the world pair: US 100-300 -5.9%, 300 km+ -4.9%; Japan 100-300 +6.7%, 300 km+ +5.2%. The 100-300 misses are
the two countries wanting kR 0.91 and 0.80; one world kR splits them, as in her picked pair.

Domestic trips a person a day, and km a person a day (domestic trips 25 km+, each at its centre-to-centre km; the
300 km+ part in brackets). France, Brazil, Poland with the big-city pull off except "today"; resort factor kept.

| | Today | New levels, today's handover | S curve |
|---|---|---|---|
| US 100-300 / 300+; km | 0.0353 / 0.0115; 17.3 (10.3) | 0.0302 / 0.0138; 22.2 (16.3) | 0.0302 / 0.0135; 22.1 (16.2) |
| Japan | 0.0236 / 0.0053; 7.8 (2.8) | 0.0202 / 0.0073; 8.4 (4.1) | 0.0202 / 0.0076; 8.5 (4.3) |
| France | 0.0251 / 0.0064; 8.2 (2.8) | 0.0227 / 0.0049; 7.0 (2.1) | 0.0227 / 0.0049; 7.0 (2.1) |
| Brazil | 0.0109 / 0.0061; 7.4 (4.8) | 0.0080 / 0.0041; 5.3 (3.5) | 0.0087 / 0.0043; 5.7 (3.7) |
| Poland | 0.0255 / 0.0028; 7.1 (1.0) | 0.0219 / 0.0024; 6.0 (0.9) | 0.0219 / 0.0024; 6.0 (0.9) |

These km run above the curve.json sums (US 14.5 to 17.0): those bins stop at 3,000 km and use bin middles.

**Where the x1.92 acts:** only on the far part, which is zero under 300 km and all on from 700 km. Of domestic trips
past 300 km the far part is 57% in the US, 73% in Japan, 52% in Brazil, 23% in France and 3% in Poland; the rest get
the ground's x0.86. So "300 km+" does not rise 1.9x: US +18%, Japan +42%, France -24%, Brazil -29%, Poland -16%.

**What dropping the big-city pull does** (the scenario estimate; the pass confirms):
- France and Europe: the pull drop costs France's domestic 300 km+ about a quarter; the resort factor gives back 3%
  (0.0047 to 0.0049; Nice, Var, Pyrenees coast at excess 1.5). Europe's three pairs (302-502 km) want 1.68x the S curve.
- Poland's own near pull (T-3254, Warsaw 1.7x for Poles at every distance) goes with it: Warsaw - Kraków, all modes,
  7.0k a weekday today against 7.2k by rail alone (2019), falls to 4.4k; Warsaw - Tricity 6.7k to 3.9k against 5.2k
  by rail. Both end under their rail counts, which are floors. Her 11-12 "very slight poland-only pull" is a
  big-city pull, so it goes unless she says keep it (one number, 0.2; it would stay on the ground part as today).
- Beach and resort towns keep their boost: 319 places in 64 countries (France 21, Spain 15, Italy 15, Brazil 9).
- China's pull was 0.36 within China (0.6 of 0.6); its resort factor becomes 0.6 like everyone's. China's packs are
  being rebuilt; its rows are checked when they are back.
- Trips abroad: not judged here (her call). They move from the pull drop and the far part's new normaliser, US -2%,
  Japan -2%, France -6%, Brazil +83% (0.0004 to 0.0008 a person a day); T-6730 fits them.

## France, domestic trips only

EMP 2019's domestic figures (research/intercity/T-3254-national.md, from the long-distance trip module: 374.1M trips
80 km+ a year, 85.8% within metropolitan France): 300 km+ **0.0073** a person a day (0.0069-0.0077 by how the 200-499
km class splits; **0.0036** counting only trips 500 km+, a hard floor), 100-300 km **0.0147**. Those take trips abroad
out at an assumed 10% under 200 km and 25% at 200-499 km; with them left in, 100-300 km would be about 0.017, so
abroad trips move the 100-300 band by about 15%. The survey row the plots draw for 100-300 (`fr-emp-100-up` minus
`fr-emp-300-up`, 0.0317) is EMP's other module, all trips by route-distance class, trips abroad included; it is about
twice the long-distance module's figure (T-3254 point 2: day trips of 80-150 km are the likeliest to be forgotten).
- The game's France, S curve: 100-300 **0.0227** (1.5x the long-distance module, 0.7x the all-trips module), 300 km+
  **0.0049** (0.67x the 0.0073 estimate, 1.35x the 0.0036 floor; today 0.0064, 0.88x).
- **France alone would want kR 0.55, kT 8.4** (from 0.0147 and 0.0073), or kR 1.07, kT 4.5 with the all-trips module's
  100-300. Against the world's 0.86 and 1.92 that is a shape gap: too many 100-300 km trips, too few 300-700 km. No
  level fixes it; a European level of about 1.5 on both parts reaches 0.0073 but takes 100-300 km to about 2.3x the
  long-distance module.
- So one world curve holds the US, Japan and France's floor, not France's central estimate. Choices for her:
  (a) leave it, France's domestic 300 km+ at about 0.67x; (b) a follow-up (my pick, after this lands) that fits the
  handover's two ends to the distance profiles the surveys publish (EMP's classes, MLIT's route bands, NHTS's bins),
  aimed at the 300-700 km valley for every country.

## Done when (stated before any run; judged on the pass's own output)

1. US and Japan 300 km+ rows within 6% (estimate -4.9%, +5.2%); their 100-300 km rows within 7% (-5.9%, +6.7%).
2. France's domestic 300 km+ at or over EMP's 0.0036 floor (estimate 0.0049); its 100-300 km and 300 km+ stated
   beside 0.0147 and 0.0073 with France's own pair, not gated (the shape follow-up's job).
3. The rule alone (a US resident to one average place): the log-log slope never turns by more than 0.25 within 1% of
   distance past 60 km (estimate 0.16 at 640 km; today 20.5 at 700 km), and the total never rises with distance.
4. Nothing odd for a player: no place's share of 100-300 km arrivals moves more than 1% (estimate 0); every place with a
   resort excess keeps it (319); no place without one gains attraction.
5. Reported, not gated: Japan's pairs count over game (0.76), Europe's (1.68), Warsaw - Kraków and Warsaw - Tricity
   against their rail counts, km a person a day per country, trips abroad per country (T-6730's).

## The build (one landing, after T-6716 lands)

**The domestic levels multiply each pair's weight after the normalisers**, never inside them (T-5960-level-plan.md,
"the normalisers don't hold them"): a level inside `Field.normalisers` would cancel itself on domestic trips and invert
on trips abroad. They live in the pair factor: today one `b` per pair (1 within a country); it becomes a ground and a
far factor, both today's `b` across a border, and `domestic` [kR, kT] within a country (`domestic_by_country` for
Brazil). Near totals (pairs under 250 km) are made by the Rust `market_pack` binary through the game's own
`intercity::world_rows`, so they take the levels from the pair factor with no code of their own; market_zones.py
only runs it. `Field.normalisers`' ground sum (`g_terms`) still leaves out the handover (the plain curve: trips the
ground drops past 300 km are not given back to nearer places); the S curve changes only the far sum's share (`ont`),
and the far sum gains the resort factor (`tb` plus its resort part, unfaded) in place of the faded pull.

| Where | What happens |
|---|---|
| `sim/src/demand/intercity.rs` | `Rule::tail_on` the S curve; `Rule` gains `domestic`, `domestic_by_country`; loses `pull_phase_km`, `pull_country_gamma`, `pull_near_gamma`, `pull_on`, `pull_near_gamma_of`; `pull_gamma`, `pull_gamma_x`, `pull_off`, `pull_gamma_of` kept for the resort factor; `PairRule` `b` -> (`bg`, `bt`), `pull_near` gone; `px` on `ZoneIn`, `Row`, `Place` kept (now the resort excess) |
| `intercity/market.rs` | `directed_by`, `directed_with`, `eachway_with`: ground x `bg`, far x `bt` x (1 + resort); `pull_w` gone; `zone_row_each`, `closed_places`, `ClosedPlace::Far` carry the two factors |
| `intercity/borders.rs` | `rule_b`, `near_scale`, `eachway_rule`, `place_eachway_rule`, `zone_place_eachway_rule`: two factors, no `pull_near` |
| `intercity/selection.rs` | the `pull_w` and `r.b` readers near 1296 and 1336: two factors, resort on the far part |
| `intercity/corridor_file.rs` | `TripPrep::of`, `factors`, `trip_by`: domestic and abroad resort arrays (`pull_home`, `pull_abroad`) kept, `pull_near_home` gone |
| `intercity/build.rs` | `px` kept (resort excess) |
| `intercity/tests.rs` | `r.b` readers, the longhaul.json load, `long_trip_pull_by_destination_excess` rewritten as a resort test (far part only, no fade) |
| `app/src/game/marketRule.ts` | `Rule`, `tailOn`, `directed`, `nearScale`, `Across.pullX`, `acrossOf`, `workSums`: the same changes |
| `checks/t1148-market-rule.mjs` | reads the rule from the registry only (no market_pull.json fallback); holds the TS to the sim with the domestic levels |
| `pipeline/longhaul.json` | gains `domestic` [0.856, 1.917], `domestic_by_country` {"BR": [0.69, 1.03]}; `tail_onset_km` stays [300, 700] |
| `pipeline/market_pull.json`, `market_pull.py` | slimmed to the resort factor: `gamma`, `gamma_x`, `off`, `resorts`, `places` (resort excess only); the rank fit, cap, trim, hand, `phase_km`, `country_gamma`, `near_gamma` go; `table` loses its rank part |
| `pipeline/market_resorts.py`, `market_resorts.json` | kept; docstring says resort factor, not pull |
| `pipeline/market_zones.py` | one `handover(d, rule)` helper; `Field.normalisers` as above; `_set_rule` keeps only the far resort weights; `pull_rule()`, `build()` (near 620) and `assign_places` (near 778) copy the slimmed fields into `registry.market.rule` |
| `pipeline/longtrip_fit.py` | imports the helper; `Scenario` levels domestic only, in the pair factor; the pull knobs and gamma fits retire; `rates` adds km a person a day |
| `pipeline/test_longtrip_fit.py` | `Field(ex=...)` kept (resort excess); pull tests become resort and domestic-level tests (levels (1, 1) give master; domestic levels leave trips abroad unchanged); a test of the invariant: the rule alone turns by under 0.25 per 1% and never rises |
| `pipeline/longhaul_fit.py` | writes `tail_onset_km`: check its rule stays valid |
| `tools/worker_allowlist.py` | `market_pull.py --dry` kept (the script stays) |
| docs | regional.md 5.1 (S curve, domestic levels, "The long-trip pull" becomes the resort factor, Poland's line goes); demand-worldwide.md (rule summary near 1296, the pull near 1305); demand-market.md (T-1603's fade); code-map.md (608-609); wiki/between-cities.md ("Big cities draw more than their size" becomes resort towns; its `{{pipeline/market_pull.json:...}}` fields must still exist); demand-plain.md (recheck: it doesn't state the rule today); DECISIONS.md (S curve over the proposal, with the -0.94; resort list kept, with New York's 0.93); notes/rule-history.md |

Copies of the handover today: Rust, TS, market_zones, longtrip_fit; after the build three (Rust, TS held by t1148,
one Python helper).

**Order:** T-6716 lands (read-only fit, survey rows) -> this build in its own tree -> its done command -> the one
market-only pass (`market_zones --full`, about 2.3 h on 4 cores, a world job) applying S curve, big-city pull off,
resort factor and levels together -> after-check -> code and pass output land together, so rows, packs and registry
never mix. The orchestrator's NYC figure diff runs beside it.

**Done command (in the tree, before the pass):** `npm run check --prefix trainworld/app`;
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `agent_cargo.py wasm`, then
`node trainworld/checks/t1148-market-rule.mjs`; `venv/Scripts/python.exe -m unittest` on
`pipeline/test_longtrip_fit.py` and `pipeline/test_survey_targets.py`; `python trainworld/tools/wiki_build.py --check`;
`node trainworld/checks/gates.mjs --change feature`.

**After-check (on the pass's output, repo commands only):** `longtrip_fit.py --fit --levels --out DIR` (each country's
pair, the world pair, the four rows, France's and Poland's domestic bands and km, the pairs, trips abroad);
`fit_board.py measure US`, `JP`, `FR`, `BR` (the board's 25-100, 100-300 and 300 km+ bands from the built game's
trip_bands); the invariant test above for the rule alone; `market_pull.py --dry` for the resort places (319).
A row outside the done-when goes to her with the numbers; no second pass planned.

**Changelog** (one raw item): fewer trips 25-300 km, more past 700 km; big cities no longer draw extra long trips;
beach and resort towns still do.
