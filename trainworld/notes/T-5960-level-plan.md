# T-5960 level plan: fit the trip rates (R, Rt) and the income power (eps), pull left at live

Planner p5960c, 12-16, read-only. Her 12-16 ~01:40: "we should fit trip rates and income power" (the pull has no
evidence behind it). From live's values; counts may pull trips down as well as up; country by country, Europe
bundled, then a trend, not a vote; Japan keeps no pull. Builds on t5960p's tree (it lands first). US source call:
research/us-long-trips-nhts-vs-nextgen.md.

## What applying each dial costs (her question, from the code)
| Dial | Where it lives once applied | What reruns | Time |
|---|---|---|---|
| R (ground rate), Rt (far rate), THo | registry `market.rule` and market-rows.json's g, t, dep, near trips. Not in the zone files: build.rs multiplies `rule.r`, `rule.rt` over each zone file's stored normalisers (`zone_ng`, `zone_nt`) | `market_zones.py --rows`: `main` rewrites the rule from longhaul.json (`assign_places`), `plan_rows` sees the rule's hash change and `market_pack` (`intercity::world_rows`) redoes every row; then freeze | minutes (the T-1976 comment in `main`: every row in 3-4 min) |
| A, d0, onset_km, tail_onset_km, G, D1, TH, eps_t, border, the pull | inside every zone's normalisers (`Field.normalisers`: `g_terms`, `t_terms`; the pull in `Field._set_rule`) | every zone file: `market_zones --full`, the market-only light pass | about 2.3 h on 4 cores (market step 5,912 s; the local-trips step in it isn't needed) |
| eps | both: the origin's rate (`s_inc`, rows) and every destination's weight (`Field.__init__` a, tb) | the same 2.3 h pass, plus fareBits.json (`tools/fare_bits.mjs`: income groups' shares use eps, income.ts `fareBitsStale`) | about 2.3 h |
| Ground onset (25-50 km) | as A, but everyday outings fade by their own hard-coded 40-80 km (everyday.rs `local_share`) | keeping them in step is a sim change plus cross_everyday and every pack's local trips | longer; not proposed |

So far trips are easy, and so is the ground rate: both are rows only. Only the curves' shapes, eps and the pull touch
the zone files (2.3 h). No dial here needs regions or packs rebuilt or solved. Any value change also updates the
pinned Rust tests (intercity/tests.rs `RULE`, `pipeline_longhaul_and_borders_json_zero_drift`) with the trainworld
orchestrator's OK.

## Simplest model and invariant
- **Invariant: a group's level is two numbers, kR and kT, multiplying its residents' ground and far departures
  (exactly what R and Rt do), fitted from counts that like-for-like measure its domestic trips; pull and every curve
  shape stay at live.** Departures are linear in R and Rt and the normalisers don't hold them, so a level scenario is
  master's figures times the factors: no Field rebuild, a fit in minutes, and any world value lands as longhaul.json
  R and Rt alone (rows only).
- **Simplest outcome first:** one world pair (kR, kT), every country alike, eps 0.7 kept. It holds if one value
  sits inside every fitted group's band. Then countries with no counts need no fallback: they take the world rule.
- **Two scales, not one:** every group with counts on both sides tilts the same way. US national bands (helper's
  note): the game 1.1x NHTS at 100-300 km, 0.82x NextGen's linked level (air at ticket counts) over 300 km. Japan's
  MLIT pairs (t5960p fit.json, game / count summed): 1.24-1.36 under 300 km, 0.98-1.27 at 300-700, 0.42-0.98 past 700.
  One scale would move one side the wrong way.
- **Why nothing simpler works:** leaving R and Rt is what the counts reject (ground over, far under in both groups
  measured). A per-group list is only for a group whose band excludes the world value (Model 1 below), and eps moves
  only on a trend. Track rules: none, 0 rows.

## Which dial each count moves
| Count | kR | kT | eps | Note |
|---|---|---|---|---|
| National band 100-300 km (NHTS, MLIT jp-ir) | yes | barely | across groups only | |
| National band 300 km+ (NextGen linked, jp-ir, EMP) | through the 300-700 fade | mostly | across groups only | |
| Pair under 300 km | yes | no | no | votes from 100 km centre distance: nearer, counts carry outings the game makes elsewhere |
| Pair 300-700 km | by its ground share at live | by its tail share | no | `directed` split into its two parts |
| Pair 700 km+ | no | yes | no | |
| One group against another | no | no | yes | the trend |
| Trips abroad (NTTO, ONS, JNTO) | moved | moved | moved | a side effect: see the ask |
| Partial-mode rows | floors only, listed met or unmet, never moving a value | | | |
eps_t is not a level dial: it shares an origin's fixed departures among richer and poorer destinations, so it moves
no group's total. It stays 1.0, as do the pull, G, A and the onsets.

## The groups (votes: all-mode, 1,000 a day+, both ends in the group)
| Group | Evidence | kR from | kT from | Trust |
|---|---|---|---|---|
| US | NHTS 2017 band 100-300 (`us-nhts-100-300`); NextGen 2022 linked 300+ with air at DOT ticket counts (new band row `us-nextgen-300-up`, about 5.1 a year over 240 route miles); NextGen pairs 250-700 km (mostly ground) as checks | NHTS band | NextGen band | medium-high |
| Japan | MLIT 2015 pairs (199 rows: 132 under 300 km, some under 100, 48 at 300-700, 19 past 700); jp-ir bands as checks | pairs under 300 | pairs 700+ | high on rail and air, car from one autumn day |
| Europe (pulled open area) | Madrid - Barcelona, Madrid - Valencia, Milan - Rome (302-502 km: mixed, so one number: the world pair is checked there); FR EMP 300+, DE MiD 50+, GB NTS 100+ (GB alone, pull off) as checks | (check) | (check) | low |
| Australia | HSR Phase 2 Appendix Group 1 (Travel markets) east-coast city matrix, base year; Group 2 only if Group 1 lacks it | Canberra, Newcastle pairs if under 300 | Sydney - Melbourne, - Brisbane, Melbourne - Brisbane | low-medium |
| Brazil | Halcrow 2008, 2 pairs (341, 388 km): the game 2.1-3.1x over | one number | | low: 2008 |
| Vietnam | VITRANSS 2008, 1 pair: 4.5x over | floor | | low |
| China, RU, TR, KR, others | none all-mode | - | - | world rule |

- **US past 700 km:** NextGen pairs don't vote there (mostly air at about 2x ticket counts, worst at hubs; the
  helper's note). The 0.26 median was that plus votes picked on the count, plus a real **shape** problem: too many
  trips coast to coast (LA - New York 2.8x), too few to Florida and hubs (New York - Miami 0.26, Atlanta - Miami 0.09).
  A level can't fix it: its own follow-up (below).
- **A group's value per side = its counts summed over the game's summed** (a level is a total and must agree with the
  national bands), the median beside it; band = the votes' quartiles, as the per-country table. US: the band rows'
  values, band from NHTS against NextGen.
- **Japan's bands disagree with its own pairs** (jp-ir 300+: game 0.74 of it; pairs past 300 km summed: about 1.1),
  from one survey. The worker explains it (route against straight km in `survey_targets` band edges; pairs under 1,000
  a day; trips inside one pack) before Japan's kT is trusted.

## The trend, and the fallback
- Plot each group's kR and kT (with band) against income a head (`measures`, world field) and density.
- **World pair (Model 0)** when the groups' median, one group one value, lies in every fitted group's band. eps stays.
- **A trend worth a rule (eps moves):** at least 4 groups spanning 2x income or more, one eps' line (log k against log
  income, groups equal weight) inside every band, its sign kept with any one group left out. Today the measured
  groups are 48-77k a head; only Brazil (2008, two pairs) is poorer, so most likely no trend: say so plainly.
- **Model 1** (a group's band excludes the world value): that group keeps its own pair as a per-country level, a new
  rule field read beside R and Rt (rows only to apply); a complicating factor, so an ack, out of this round.
- Countries with no counts take the world pair; there is no other fallback to pick.
- **Trips abroad** move with R and Rt (mostly far, so about x kT): her 12-09 rule kept them as they are. Keeping that
  needs the level on domestic trips only, a new field applied after the normalisers (still rows only): her call.

## The work (one landing each; world worker in a tree, pipeline only, Opus: a plausible wrong level survives quietly)
**La, rows (about 45 min, like T-5976's 45 and T-5998's 40):** AU hand rows from Group 1 with a card (page, table,
base year, annual / 365, both ways); `us-nextgen-300-up` band row from the helper's sums (artifacts/trainworld/scratch/
nhts-vs-nextgen/, steps cite the DOT air step); data-register cells for AU, US. The orchestrator then deletes both
Australian PDFs (her: no copies kept; a worker's rm is refused).

**Lb, the level fit (about 80 min; t5960f built the evaluator in about 230, this reuses it):** longtrip_fit.py
- `Market.directed` returns its ground and tail parts apart (callers sum them).
- `Scenario` takes `levels` {country: (kR, kT)} multiplying those places' g and t; normalisers untouched.
- `BANDS` gains 25-100, so the table shows 25-300 km and 300+ km.
- `fit_level` (beside `fit_country`, sharing `group_of`, `members`, the vote filter with the 100 km floor instead of
  MIN_FADE), `world_level`, `trend_level` (the test above), `level_table`; `main` gains `--fit --levels [--out DIR]`,
  read-only, no `--write` path.
- Stop rule: levels (1, 1) give 1.000 on every pair and rate (`--check` unchanged); levels (2, 2) give exactly 2x on
  every domestic pair and rate (the linearity the plan rests on).
- longhaul_fit.py unchanged (T-376's fit stays the record; new R, Rt = its values x the world pair). Run: minutes,
  progress to a log, out to artifacts/trainworld/t5960/levels/ (table.md, fit.json, trend.png).

**To her, one table:** a row per group (and the world pair): votes under 300 / 300-700 / 700+, source and year,
trust, kR and kT with bands, median game / count at live and at the world pair, the change in its residents' trips
25-300 km and 300 km+, trips abroad before and after, floors unmet. Then the trend plot and which model holds.

## Follow-ups (filed by the orchestrator, not built here)
- US shape: too many long trips coast to coast, too few to Florida and hubs (New York's trips to Miami and Orlando at a
  quarter of real). Its fair count past 700 km: DB1B air O&D plus NextGen's vehicle column.

## Deletes; what the player will see; not asked for; edit time
- Deletes: both Australian HSR PDFs once La's rows are stored. Nothing in code.
- Player: nothing this round (no value written). If the world pair lands: fewer trips 100-300 km (about 0.8-0.9x),
  more past 700 km (about 1.1-1.3x), everywhere, by a rows-only market rerun.
- Not asked for: Model 1's per-country field (only if a band excludes the world pair); Taiwan as a fifth group.
- Nothing per edit or preview; no derived state (rows are already rebuilt from the rule).

## Production files
- trainworld/pipeline/longtrip_fit.py#Market.directed#Scenario#BANDS#fit_level#world_level#trend_level#level_table#main
- trainworld/pipeline/survey_targets.json (AU rows, us-nextgen-300-up), trainworld/pipeline/test_survey_targets.py
- trainworld/pipeline/test_longtrip_fit.py (levels (1, 1) give master, (2, 2) exactly double); trainworld/docs/data-register.md
- Done: `venv/Scripts/python.exe -I trainworld/pipeline/longtrip_fit.py --check`, then `--fit --levels --out
  artifacts/trainworld/t5960/levels`; the two test files as unittest (no pytest in the venv). No game runs, no Rust.

## Her answers and the plan check's fixes (12-16, world data orch 0; these override the sections above)
- **Trips abroad stay as they are** (her ~01:20: "probably wouldn't want to raise trips abroad. not sure why this would
  require a new setting? i think we should probably do the 2.3 hour pass rather than doing hacky weird multipliers").
  No new field: the existing border factor `max(floor, 0.26 x origin income^1.5)` shares an origin's far departures
  between home and abroad, so after kT is fitted, lower its 0.26 (and check the open area's floor) until each group's
  trips abroad come back to live's within about 5%. The border factor is a shape dial, so the world values are applied
  and checked with one real market-only pass (about 2.3 h on 4 cores, queued as a world job), not by the multiplied
  figures alone. The multiplied figures stay only as the fast search for kR and kT; the table to her comes from the
  real pass.
- **Brazil moves partway** (her: "brazil can lower a little bit but maybe not fully to study"): about half the gap as a
  ratio, sqrt(world value x study value). That is a per-country level (Model 1's field); her words are the OK for it.
- **Plan check (notes/T-5960-level-check.md) fixes, in La and Lb:** (1) `us-nextgen-300-up` gives the US two floors
  at 300 km and `survey_targets.tiling` raises Mismatch from `fit_board.py`: filter tiling to the 0-start survey's
  source and add "US" to `test_distance_classes`. (2) `Scenario.rates()` hard-codes "100-300" and "300+": iterate over
  `BANDS` once 25-100 joins it. (3) `world_level` and `trend_level` report with and without Brazil.
- **Poorer countries** (research/long-trips-by-income.md, 12-16): no global study counts trips past 300 km by income.
  National overnight-trip surveys (India, Thailand, South Africa, Brazil, Turkey; Eurostat; UN Tourism) put 0.7 right
  for trips under 300 km but suggest a steeper power, about 1.0-1.2, for far trips; Brazil's and Vietnam's 2008 pairs
  fit that once their GDP is taken at 2008. Lb's trend step tests a separate far-rate power against these rows as
  checks (a demand rule change: an ack to her if the table supports it). Brazil PNAD Turismo microdata (free) is the
  best candidate for real fit rows; India's needs her registration.
- **Mid-build call (12-16, orchestrator, on T-6716's review PLAN CHANGE):** the fit reports both pairs side by side,
  the plan's world median (`world_level`) and the national totals (`national_level`, US and JP from their bands), and
  applies neither; which lands is her call (a-2026-12-16-9). Every output uses one measure (`as_total`) throughout.
- **Her calls (12-16 morning):** the national totals, kR 0.86 and kT 1.86 ("we can take the national totals it
  seems"). Trips abroad come out of this fit ("i dont think this necessarily has to be part of the long trip fit"):
  the levels apply to trips at home only and the border values stay at live; fitting trips abroad against surveys is
  T-6730. Whether home-only still needs the 2.3 h market-only pass is the builder's to work out.
- **Her later calls (12-16, ~09:40):** drop the long-trip pull entirely ("i'd be down for that"): Japan's pairs show the
  game already too heavy on busy pairs without it. Trips abroad get one factor per border, fitted to real figures,
  in place of the income rule (T-6730, research/trips-abroad-by-border.md). She asked whether the rate should be one
  smooth curve over distance in place of the two parts; t5960l plots today, new levels, and new levels with no pull
  first, and no game value changes until she has seen it (the read-only fit may land).
- **Her calls (12-16 ~11:15) on T-6732:** "yes S curve" (the smoothstep handover); "beach and resort boosts should be
  its own thing and we are just droppign big city pulls"; "we should not be thinking about international trips
  here. those are separate": France is judged on domestic trips only. She found the talk unclear: say "domestic",
  name the two numbers and the four survey rows they fit.
- **Her calls (12-16 ~12:00) on T-6732:** "we should get rid of poland pull, it's the same thing as big city";
  "i do think we can have separate multipliers per country. i think if we trust france and our intecity actual travel
  pairs we should probably have higher multipliers for europe"; the world long multiplier "something like 2.2
  instead of 1.92. it seems like the us and japan might just be a bit low?" (their rows are floors); and on the
  300-700 km handover: "we picked 300km and 700km kinda arbitrarily right? do we think something lower might make
  sense? i also feel like the handover is quite long which makes it clunky to work with."
- **Her update (12-16 ~12:15):** "i think japan and the us can keep their figures as is maybe since we think they
  work. i think european multiples can maybe just be different." The US and Japan get their own pairs; Europe its
  own; the rest of the world takes the US-Japan blend by default (her question: closer to Europe or the US?).
- **Km travelled (12-16, orchestrator, from t5960l's curve.json; domestic trips 25 km+, km a person a day):** US
  14.5 -> 17.0 (+17%), Japan 7.7 -> 8.4 (+8%), France 8.1 -> 7.3 (-10%; no pull 7.0, -14%), Brazil at half 7.4 -> 5.6
  (-24%). kT works only where the far part has taken over, past about 700 km; 300-700 km is mostly the ground part,
  which kR lowers. She had read "over 300 km x1.86" as all of 300 km+; the smooth curve (T-6732) is what makes that
  true.

VERDICT: simplest
