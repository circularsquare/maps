# T-5960 per-country plan: the long-trip pull fitted one country (or bundle) at a time

Planner p5960b, 12-16, read-only, master e3c173008. Replaces the global fit in notes/T-5960-plan.md (which keeps the
evaluator, stop rule and held 0.72). Her 12-16: "fit coutnry by country ... with like europe bundled ... then
hopefully we can find a trend". From live (0.6, border 0.5); counts may pull down too; nothing lands before she looks.

## Simplest model and invariant
- **Invariant: a country's strength is one number, its home gamma, set only through the rule's existing
  `pull_country_gamma` and `pull_off` (market_pull.json `country_gamma`, `off`).** No new rule field, so any value
  she picks later lands as config alone (sim intercity.rs `pull_gamma_of` and app marketRule.ts already read both).
  Every count is stored once: in survey_targets.json, or in a pair-set file it names under one card, written by one
  converter from the raw download.
- **What gamma can and can't do.** Each place's departures are fixed (the normalisers). Gamma moves a place's trips
  from nearer and smaller destinations to far big ones (fading in 300-700 km). So it raises or lowers 400 km+
  big-city pairs and nudges the 300+ rate (+7-20% at 0.74 in table.md), but cannot change how many trips a country
  makes. When a country's counts sit off at gamma 0 or at the cap, that is a level gap (R and eps), reported, not
  fitted here; a per-country level factor would be a complicating factor (an ack).
- **Independence.** A country's home gamma changes only its own residents' domestic trips (`directed`: home gamma
  by the destination's country, `gamma_x` abroad; `Field._set_rule` likewise). Each country fits alone, with no
  passes against the others. The window (300-700 km), `gamma_x` 0.25 and the open-area border 0.5 stay at live.
- **Why nothing simpler works.** One global gamma is what she turned down; "the least gamma meeting every count"
  only raises and is set by one pair. Two knobs per country (level and pull) need more pairs than any country but
  Japan and the US has; there the level is a diagnostic. Track rules: none touched, 0 rows.

## Which countries can be fitted
A pair votes only when the pull reaches it: centres 400 km+ apart on the 300-700 window (`reached`, MIN_FADE 0.25).

| Country or bundle | All-mode pairs the pull reaches | Source, year | In hand | Trust |
|---|---|---|---|---|
| Japan | dozens of pack pairs over 1,000 a day (165 prefecture pairs 250 km+ are; fewer at 400 km+ once summed to the 41 packs; not counted) | MLIT net-flow 2015, annual | yes | high on rail and air; car from one autumn day |
| US | NextGen zone pairs mapped to the 237 places; plus CHSR LA - SF Bay, SF - San Diego (Table 2-11). NY - Boston and NY - Washington are under 400 km: reported only | NHTS NextGen 2022 annual; CHSR 2012-13 | yes (her download) | medium: phone data cuts trips at long stops; air is airport to airport |
| Europe (ES, IT, FR, DE, PL and the other pulled open-area countries) | Madrid - Barcelona, Milan - Rome. Madrid - Valencia (302 km) reported only. Paris - Lyon, Berlin - Munich, Hamburg - Munich and the Polish rows stay floors | CNMC 2024, FS 2019 | yes | low: two votes; Milan - Rome is rail / 0.69 |
| Australia | Sydney - Melbourne, Sydney - Brisbane (Sydney - Canberra too near) | HSR Phase 2, 2009 | no: the PDF refuses scripts, hers to fetch | low-medium |
| Vietnam | Hanoi - Ho Chi Minh City, 10,139 | VITRANSS 2, 2008 | yes (vn_11999943_02.pdf) | low: one pair, pre air boom, so a floor |
| Brazil | none reached: Rio - Sao Paulo (20,022, about 360 km) gets about 15% of the pull | Halcrow 2008 | figures in the research note | a check only, a floor |
| Egypt | none: a national rate over 100 km, mostly under the pull | JICA MiNTS 2010 | snippet only | level check only |
| GB, KR, RU, TR | no all-mode pairs (RU, TR have rail+air floors) | - | - | no data point |
| China | left alone (her 12-09) | - | - | - |

Three real points now (Japan, the US, Europe), Australia once she grabs the PDF; Vietnam and Brazil are floors. More
later: Spain alone (MITMA phone OD, large), Germany alone (Verkehrsprognose 2040, licence unconfirmed), Korea (KTDB,
an application), Taiwan (open rail OD, freeway trips and air, assembly only).

## What one country's fit means
- **Like for like** (DECISIONS 12-09): one-way trips a day, both ways added, the average day (annual / 365);
  domestic; the count's zones against the game's places summed to the same zones (the pair row's `places` sums).
  Japan: a hand map of the 47 prefectures (Hokkaido in four) onto the 41 packs, checked by population; pairs inside
  one pack drop. US: an NHTS zone pairs with the game places whose centres lie inside it. Each row records both
  ends' populations, so the table shows how well the zones line up.
- **Best = the median.** The country's gamma is where the median over its reached pairs of log(game / count) is
  zero: half its pairs over, half under. Every pair over 1,000 a day votes once (the research note's cut; small
  cells are noise). Beside it: the band (where the lower and upper quartile cross zero) and the trip-weighted value
  (summed game over summed count), so she sees if the big pairs disagree. Japan and the US also show the median
  split by pairs with a big-city end and without: if those differ, gamma is fixing level and pull at once.
- **Few pairs** (Europe's two): the same rule, which is their midpoint, marked "2 pairs". Partial-mode rows are
  floors, listed met or unmet at the fitted value, never moving it.
- **Bounds:** 0 to the cap (3); "0, over even unpulled" or "over the cap" mark a level gap.
- **This drops two 12-09 lines for all-mode pairs:** "floors, never ceilings" and "fitted as if good fast rail
  existed" (a US or Australian count is low partly for want of fast rail). The stored `bound` stays `floor` and the
  run is read-only; DECISIONS changes only with her pick.

## The trend
- Plot each fitted gamma (with its band) against income per head (the game's world field), cars per 1,000 people
  (World Bank or OICA), rail's share of passenger-km (UIC or ITF, where published) and density (the game's people
  over populated area). One labelled dot per country, no fitted line.
- **A trend worth a rule:** the countries' gammas differ by more than their own bands, and their order on one
  measure matches their order in gamma with every country kept and with any one dropped. With three or four points
  this will most likely not be met; say so plainly rather than draw a line.
- **Fallback for countries with no data (her call later):** live 0.6 stays until she picks. Options to show: keep
  0.6; the median of the fitted countries; the trend's value if one holds.

## The work
**L1, pair sets** (world worker, Opus, tree, pipeline only):
- Raw files from artifacts/trainworld/scratch/pairs-research/fetched/ to `trainworld/data/sources/<source>/`.
- `pipeline/pair_counts.py` (new, kept): converters `jp` and `us`, writing `pipeline/survey_pairs/jp_mlit_2015.json`
  and `us_nextgen_2022.json`, each row with places, value and steps.
- survey_targets.json: a `pair_sets` list (id, card, file, modes all, scope domestic); hand rows with cards for
  CHSR (2), Australia (2-3, once the PDF is in), Vietnam (1), Brazil (2), modes as published.
- `survey_targets.pairs` reads hand rows and sets alike, with the same refusals; ids unique across both.
- Test: Kanto 4 - Kinki 4 from the JP converter gives the research note's 135,400 a day; a set's rows cite its card.

**L2, the per-country fit** (same worker resumed, Opus):
- `longtrip_fit.py`: KNOBS gain `pull_off` and `pull_country_gamma`; `Market.normalisers` keys on them and passes
  them to `Field.with_rule`, recomputing only the fitted country's places. New `fit_country` (the median rule above)
  and `country_table`; `main` gains `--fit --by-country [--out DIR]`, read-only, no `--write` path for it.
- Stop rule: each country's live value (0.6, or off) through the per-country path gives 1.000 on every pair.
- One run over JP, US, Europe, AU (if in), VN and BR as floors; cores claimed, progress to a log; output to
  `artifacts/trainworld/t5960/percountry/` (table.md, fit.json, trend.png).
- docs/data-register.md cells for JP, US, ES, IT, AU, VN, BR, EG.

## Readers (grep, master), one owner each
| Thing | Readers | Owner |
|---|---|---|
| survey_targets.json pairs | survey_targets.py:94-120; longtrip_fit.py:304-306; test_survey_targets.py:86-107 | survey_targets.py |
| `pull_country_gamma`, `pull_off` (read by the fit, written by no one here) | market_zones.py:129, :272-273; longtrip_fit.py:140-147; sim intercity.rs:76-87, :180; app marketRule.ts:55, :445; checks/t1148-market-rule.mjs:95; sim intercity/tests.rs:2812 | market_pull.json |

## Deletes
- The pairs-research copies of the MLIT CSV and NextGen zips, once in data/sources. Trials stay in scratch.

## What the player will see
Nothing: this round writes no game value. Whatever she picks lands later as market_pull.json `country_gamma` and
`off` entries with one world market pass (notes/T-5960-plan.md, about 2.3 h).

## Not asked for
- Taiwan as a fourth point from open sources (rail OD, freeway trips, air)? About an hour of assembly.
- A level column per country (game 300+ rate against MLIT's, NHTS's, EMP's band rows, `survey_targets.py compare`)?

## Edit time, derived state
Nothing per edit or preview. No derived state: pair sets are written once by the converter from raw files.

## Production files
- trainworld/pipeline/pair_counts.py#* (new); trainworld/pipeline/survey_pairs/*.json (new, generated)
- trainworld/pipeline/survey_targets.json, trainworld/pipeline/survey_targets.py#pairs, trainworld/pipeline/test_survey_targets.py
- trainworld/pipeline/longtrip_fit.py#KNOBS#Market.normalisers#Market.scenario#fit_country#country_table#main
- trainworld/docs/data-register.md

## Done command and tests
`venv/Scripts/python.exe -I trainworld/pipeline/longtrip_fit.py --check` (unchanged, 1.000), then `--fit --by-country
--out artifacts/trainworld/t5960/percountry`; `venv/Scripts/python.exe -m pytest trainworld/pipeline/test_survey_targets.py`.
Fixture: master's market-rows.json and registry. No game runs, no Rust.

## Estimates and what goes to Anita
- From similar landings (wall minutes: T-5976 45, T-5998 55, T-5547's count fetch 64, t5960f's evaluator, fit and
  table about 230): L1 about 80 min; L2 about 90 min, a fit run of perhaps 30 min inside it.
- To her: one table, a row per country or bundle (pairs used, source and year, trust, live gamma, fitted gamma and
  band, median game / count at live and at the fit, the change in its domestic 300+ trips, a note on level gaps and
  unmet floors), the trend plot, and the fallback options.

VERDICT: simplest
