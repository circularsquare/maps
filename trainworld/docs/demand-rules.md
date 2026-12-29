# Demand rules

[Back to the spec](../SPEC.md). Who travels, where to and on which day: one row per rule, with its number. The docs behind the
rows are listed in Part D.

**Principles** (every demand task reads these first):

- **Simple on purpose**: sensible and fun over fitting real cities. The targets are Anita's two ceiling tests: rail's share of rail
  plus car, walking left out, if a straight train ran between every pair of places, with a 3 minute walk at each end and
  a train every 5 minutes. **A**, at 140 km/h and free: at least 85%. **B**, at 100 km/h for $1.50 plus $0.05 a km: at
  least 50% (`checks/ceiling/`, notes/T-636.md). A complicating factor gets an ack; the work doesn't wait for it.
- **Every task has a "done when"**, stated before the first run: the numbers that end it, plus "would a player see something obviously
  wrong?". Stop when it is met, and never relax it to declare victory. Performance tasks get a looser one.
- **General sources**: global datasets, or a method any census can feed; a one-city source only if very easy.
- **Local demand factors** (by country, region or city kind) are allowed where a worldwide rule misses a real gap and published figures show
  it. A place that already looks right (the US intercity) keeps the worldwide rule.
- **Look outward** for how other games and map makers solve it, and write what you find in notes/ or research/.
- **A demand rule change edits** its row here, and the wiki page that states the rule.

## Part A: Words the rows use

- **Outing**: a trip out and the trip home. **Commute**: the same, to work.
- **Zone**: one of the areas the map is divided into, with its own homes and jobs ([zones.md](zones.md)). **Square**: a 2 km square of a zone.
- **Draw**: how strongly a place attracts trips. A draw that **halves every 5 km** sends half as many people to one of two equal places if it is
  5 km farther. The code stores the distance over which it falls to 37%; the halving distance is 0.69 of that.
- **Shop jobs**: retail and personal services. **Leisure jobs**: food, lodging, arts and recreation.
- **Errands**: shopping, personal business and taking someone somewhere. **Social outings**: visits, meals out, leisure and worship.
- **Longer trips**: trips between places from 25 km apart ([regional.md](regional.md)).
- **Superholiday**: a run of days off people travel home for, with a **going-out day**, **days away** and a **coming-back day**
  ([world.md](world.md) "Calendar").

## Part B: The rules table

One plain sentence per row, max 30 words, max one condition, with its number, in words a player knows. **Source** is the data the number
comes from, or whose call it was and when. **Code** is the file and the name that owns the number: paths are under
`trainworld/sim/src/demand/` unless they start with `sim/`, `app/` or `pipeline/`. **Check** names up to five tests, or `none yet`. Where a rule holds in one country only, the row says so; why a rule may fail somewhere is in
[demand-worldwide.md](demand-worldwide.md).

### Who travels and where to

| # | Rule | Source | Code | Check |
|---|---|---|---|---|
| M1 | A zone's homes send out as many commuters as the zone has jobs, each going to work and home once a weekday. | judgement | `joint_solve.rs` `solve` | none yet |
| M2 | Commuters leave from where job holders live, or from where everyone lives in countries that don't count job holders at home. | US LODES by home block, Canada's 2021 census | `pipeline/wfh.py` `commuters`; `pipeline/tier0.py` | none yet |
| M3 | In the United States, people living in prisons, nursing homes and other institutions make no trips. | Anita; 2020 census, table P5 | `pipeline/group_quarters.py` `remove` | none yet |
| M4 | People who work from home make no commute, and a national figure for them counts up to 20% of workers. | Anita, 2026-12-12; Eurostat, censuses, ACS | `pipeline/work_from_home.py` `share`, `CAP`; `pipeline/wfh.py` `commuters` | `pipeline/test_work_from_home.py` `test_a_local_figure_wins_and_the_table_is_capped`, `test_no_country_goes_over_the_cap` |
| M5 | In the countries listed for it, half of the people working for themselves or their family work where they live and make no commute. | Anita, 2026-12-18; ILO | `pipeline/work_from_home.py` `local_work`; `pipeline/borders.json` `vulnerable_at_home` | `pipeline/test_work_from_home.py` `test_a_listed_country_places_farm_workers_by_rural_people_and_the_rest_evenly` |
| M6 | A job twice as far draws half the commuters, halved again every 17 km in the US and every 7 km in a country with no figure. | ACS commutes, rounded by Anita; each country's in [data-register.md](data-register.md) "Commuting" | `joint_solve.rs` `solve`; `cross.rs` `commute_reach`; `pipeline/borders.json` `commute_reach_km` | `cross.rs` `commute_reach_prefers_country_then_default` |
| M7 | A square's jobs pull workers at most 20 times harder or weaker than the zone's average, so some far-off jobs stay unfilled. | judgement | `kernel/gravity.rs` `PULL_CAP` | `kernel/tests.rs` `pull_cap_leaves_a_far_job_island_short` |
| M8 | State, province and prefecture lines inside a country don't hold back commutes or outings. | Anita, 2026-12-12 | `cross.rs` `border`; `joint_solve.rs` `solve` | none yet |
| M9 | A national border cuts commutes and outings over it to 5% of what they would be, or to the pair's own share, from 0 to 50%. | judgement; published counts for listed pairs | `cross.rs` `border`; `pipeline/borders.json` `national`, `national_default` | `cross.rs` `borders_json_national_factors_and_fi_ru_closed`; `pipeline/test_crossunit_borders.py` `test_national_factors` |
| M10 | Gaza and the West Bank exchange no commutes or outings, and West Jerusalem and Ramallah exchange 20% of what they would with no border. | judgement | `cross.rs` `named_pair`; `pipeline/border_pairs.json` | `cross.rs` `named_pairs_read_either_way_and_name_real_packs` |
| M11 | Commutes and outings under 500 m in a straight line are left out, and no longer trip takes their place. | Anita, 2026-12-09 | `lengths.rs` `MIN_TRIP_KM`; `kernel/gravity.rs` `drop_short` | `everyday/tests.rs` `cutoff_removes_all_modes_without_replacement_and_keeps_boundary`, `cut_trips_are_not_spread_onto_kept_ones`; `lengths.rs` `the_spread_keeps_every_kept_trip_and_none_under_the_cut` |
| M12 | People make as many errands, social outings and medical visits as their country's travel survey counts: 0.58, 0.42 and 0.04 a weekday in the US. | national travel surveys; NHTS 2017 | `pipeline/everyday_rates.py` `block` | `kernel/tests.rs` `everyday_rates_by_name` |
| M13 | In a country with no travel survey, each person makes the other countries' median: 0.50 errands, 0.29 social outings and 0.04 medical visits a weekday. | median of the surveys | `pipeline/everyday_rates.py` `world` | none yet |
| M14 | Errands, social outings and medical visits together stay between 0.4 and 1.2 a person a weekday in every country. | judgement | `pipeline/everyday_rates.py` `banded` | none yet |
| M15 | Errands go to places by their shop jobs. | US LODES sectors; national counts of jobs by trade | `everyday.rs`; `pipeline/enrich_everyday.py` | `everyday/tests.rs` `trips_per_destination_hold_at_any_sample_count` |
| M16 | Social outings go 46% to where people live, 46% to leisure jobs and 8% to parks, or half and half where no park is mapped. | parks from the American Time Use Survey 2023; the rest judgement | `everyday.rs` `PARK_SHARE`, `social_leisure` | `everyday/tests.rs` `parks_share_the_social_destinations` |
| M17 | In a country with no usable count of jobs by trade, errands and social outings go by each square's jobs and its mapped shops and venues. | OpenStreetMap; [demand-worldwide.md](demand-worldwide.md) "Everyday trips" | `pipeline/tier0.py` `everyday_fallback` | none yet |
| M18 | A park 100 times larger draws 10 times as many people, and a park with few people living within 2 km draws fewer. | Anita, "by size and by population nearby"; judgement | `pipeline/enrich_parks.py` `DENSITY_HALF`, `NEAR_M` | none yet |
| M19 | A nature reserve not named as a park draws a quarter of what a park its size would. | judgement | `pipeline/enrich_parks.py` `KINDS` | none yet |
| M20 | A destination's draw halves every 0.7 km for errands and social outings, 1 km for school, 1.4 km for medical visits and 2.4 km for university. | share of short trips in travel surveys | `purpose.rs` `TABLE` (`decay_m`) | `everyday/tests.rs` `outings_weigh_samples_by_their_cells_distance` |
| M21 | One errand or social outing in five goes to a dense centre, where the draw halves every 4.2 km instead. | travel surveys' long trips | `everyday.rs` `CENTRAL_SHARE`, `CENTRAL_DECAY_M` | `everyday/tests.rs` `central_mix_shares`, `central_destinations_reach_a_dense_centre` |
| M22 | Outings thin out from 40 km and end at 80 km, except to big airports. | judgement | `everyday.rs` `local_share` | `everyday/tests.rs` `big_airports_reach_farther_and_small_ones_do_not` |
| M23 | Errands, social outings, school, university, medical and airport trips cross zone lines, and visits to attractions stay in one zone. | judgement; [zones.md](zones.md) 4a | `purpose.rs` `TABLE` (`cross`); `cross.rs` | `purpose.rs` `crossing_lists_are_the_file_format`; `everyday/tests.rs` `kept_share_scales_a_zones_outings` |
| M24 | On a weekday 0.9 trips to school are made for each enrolled pupil, from where children live. | provisional | `purpose.rs` `TABLE` (`rate`); `pipeline/enrich_schools.py` | `everyday/tests.rs` `school_enrollment_sets_budget_and_only_child_cells_supply_homes` |
| M25 | On a weekday 0.8 trips to university are made for each student, from where adults live. | judgement, near UBC's count of 0.83 | `purpose.rs` `TABLE` (`rate`); `pipeline/enrich_universities.py` | `everyday/tests.rs` `university_is_optional_independent_and_conserves_purpose_timing` |
| M26 | Each passenger starting a flight makes one trip to the airport and each one ending a flight makes one from it; passengers changing planes make none. | airport passenger counts; US ticket sample for changes | `pipeline/enrich_airports.py` `main`; `pipeline/tier0.py` | `everyday/tests.rs` `airport_and_medical_purposes_conserve_and_stay_optional` |
| M27 | Airport trips run half to homes, a quarter to jobs and a quarter to leisure jobs, none within 1.5 km of a terminal. | judgement | `everyday.rs` `AIRPORT_RESIDENTS`, `AIRPORT_CLEAR_M` | `everyday/tests.rs` `airport_and_medical_purposes_conserve_and_stay_optional` |
| M28 | The share of people using an airport halves every 14 km from it. | judgement | `purpose.rs` `TABLE` (`decay_m`); `pipeline/enrich_airports.py` `reach_of` | none yet |
| M29 | Airports with over 10 million passengers a year of their own draw from farther, up to three times as far at 30 million, and at most 150 km. | UK airport survey 2023 | `everyday.rs` `air_far`, `AIR_REACH_MAX_M` | `everyday/tests.rs` `big_airports_reach_farther_and_small_ones_do_not` |
| M30 | Medical visits go by size: 1,000 a year for each hospital bed, 10,000 for a clinic, 4,000 for a doctor's practice, 3,000 for a dentist. | judgement, near national totals | `pipeline/enrich_medical.py` `VISITS_PER_BED`, `SIZE` | none yet |
| M31 | An attraction gets its counted visitors a year, or a share of residents' and tourists' visits by how much people read about it on Wikipedia. | Wikidata; Wikipedia page views | `pipeline/attractions_json.py` `figure`, `budget` | none yet |
| M32 | Residents make 6 visits a year each to attractions within 25 km, and no uncounted attraction takes much over 5% of its area's visits. | judgement | `pipeline/attractions_json.py` `OUTINGS`, `POP_KM`, `SHARE_HALF` | none yet |
| M33 | Tourists are a country's yearly arrivals plus one trip for each resident, and each sees about 2 attractions, more in countries that list many. | World Bank arrivals, 2019; judgement | `pipeline/attractions_json.py` `DOMESTIC`, `SEEN`, `SEEN_POWER` | none yet |
| M34 | Where few people read Wikipedia, attractions' estimates count for more: 5 times in mainland China and 2.5 times in South Korea. | visitor figures there; Anita | `pipeline/attractions_json.py` `COUNTRY_SCALE` | none yet |
| M35 | An attraction draws at most 25 million visits a year, and an area's attractions at most 21 for each resident within 25 km, the mosques of Mecca and Medina excepted. | Anita, 2026-12-18; judgement | `pipeline/attractions_json.py` `MAX_FIGURE`, `AREA_MAX`, `FIGURES` | none yet |
| M36 | Attractions under 100,000 visits a year, or over 2 km from the nearest homes and jobs, draw nobody. | judgement | `pipeline/attractions_json.py` `MIN_VISITORS`; `trip.rs` `ATTRACTION_REACH_M` | none yet |
| M37 | Visits to attractions come on top of social outings, half from homes and half from leisure jobs, with a draw that halves every 5 km. | judgement | `everyday.rs`; `purpose.rs` `TABLE` | `everyday/tests.rs` `attractions_keep_their_visits_and_stay_optional` |
| M38 | Within 1 km of an attraction, leisure jobs over 2,000 in one spot draw no social outings, up to one for each 1,000 visitors a year. | judgement, on Disneyland and the Met | `everyday.rs` `social_leisure`, `STAFF_M`, `STAFF_LUMP`, `STAFF_VISITORS` | `everyday/tests.rs` `attraction_staff_leave_the_social_weight` |

### Calendar

| # | Rule | Source | Code | Check |
|---|---|---|---|---|
| M39 | A day has five periods, by local time at the line's first stop: morning peak 6-10, midday 10-16, evening peak 16-20, evening 20-24 and night 0-6. | judgement | `sim/src/shared/mod.rs` `PERIOD_HOURS` | `sim/src/track/boarding/tests.rs` `a_london_line_runs_on_londons_hours` |
| M40 | A weekday's trips start in each period by the shares in "Weekday shares by period". | judgement on US surveys | `purpose.rs` `TABLE` (`out`, `ret`) | `days.rs` `day_shares_sum_to_one_and_weekday_is_the_tables` |
| M41 | Commuters go home between the stations of their morning trip; on other outings the way out and the way home are chosen separately. | judgement | `api.rs` `TO_HOME`; `everyday.rs` | `everyday/tests.rs` `schedules_and_directional_service_are_independent` |
| M42 | Everyone sits in a cable car, so riders only pay for crowding in time spent waiting for room. For other vehicles crowding goes by each period's busiest hour: 1.4 times its average hour in the peaks, 1.15 at midday, 1.3 in the evening, 1.5 at night. | judgement | `sim/src/shared/mod.rs` `PEAK_HOUR_FACTOR` | `sim/src/track/boarding/tests.rs` `shapes_keep_the_period_total_and_reach_the_busiest_hour` |
| M43 | A new game starts on a Monday, and days 6 and 7 are a Saturday and a Sunday where the country says nothing else. | judgement | `sim/src/track/params.rs` `day_kind_at` | none yet |
| M44 | Each country's own weekend and public holidays set the kind of day, and a public holiday runs as a Sunday unless most people work through it. | [world.md](world.md) "Calendar" | `app/src/game/holidayCalendar.ts` `kindOfIn` | `sim/src/track/boarding/tests.rs` `a_holiday_hour_reads_the_sunday_account_on_its_line_only` |
| M45 | A Saturday or Sunday has a weekday's trips times the rates in "Day rates by purpose". | NHTS 2017; US airport checkpoints 2025 | `purpose.rs` `TABLE` (`day_rate`); `days.rs` `day_rate` | `days.rs` `day_shares_sum_to_one_and_weekday_is_the_tables` |
| M46 | Weekend trips start in each period by the shares in "Weekend shares by period". | NHTS 2017 | `purpose.rs` `TABLE` (`day_out`, `day_ret`) | `days.rs` `day_shares_sum_to_one_and_weekday_is_the_tables` |
| M47 | Weekends and public holidays run each line's weekend trains, and a superholiday's days its weekday trains. | [track-and-service.md](track-and-service.md) "Scheduling" | `sim/src/track/boarding.rs` `kind_row` | `sim/src/track/boarding/tests.rs` `a_weekend_hour_reads_the_weekend_account` |
| M48 | Weekend riders choose trains, cars and routes as weekday riders do, so fewer weekend trains crowd them and lose none. | Anita, 2026-11-12, assumed | `days.rs` `load_factor` | none yet |
| M49 | Attractions' weekday visits are set low enough that their busier weekends bring the year to its count. | arithmetic | `everyday.rs` `attraction_sites` | `everyday/tests.rs` `attractions_keep_their_visits_and_stay_optional` |
| M50 | A superholiday's day away is a Sunday with 1.5 times the visits to attractions and 0.7 times errands, social outings, school, university and medical visits. | a game choice, Anita, 2026-10-26 | `purpose.rs` `TABLE` (`away`); `days.rs` `day_rate` | `days.rs` `an_away_day_is_a_scaled_sunday` |
| M51 | On Saturdays, Sundays and days away, longer trips between two places grow by up to 50% for each touristy end. | judgement; [demand-market.md](demand-market.md) "A superholiday's lean and the zone pairs" | `purpose.rs` `TABLE` (`day_tour`); `days.rs` `tour_tilt` | `days.rs` `weekends_and_away_days_tilt_the_longer_trips_alone` |
| M52 | Going-out and coming-back days have twice a weekday's longer trips, more of them toward smaller places going out and away from them coming back. | a game choice, Anita, 2026-10-26; [demand-market.md](demand-market.md) "A superholiday's lean and the zone pairs" | `days.rs` `RUSH_LONGER`, `lean_sign` | `days.rs` `rush_days_are_a_weekday_and_a_sunday_with_twice_a_weekdays_longer_trips` |
| M53 | A going-out day's trips start at a weekday's hours and a coming-back day's at a Sunday's, and trips other than longer ones are as many as on those days. | judgement | `days.rs` `day_rate`, `share_out`, `share_ret` | `days.rs` `rush_days_are_a_weekday_and_a_sunday_with_twice_a_weekdays_longer_trips` |
| M54 | The average day is five weekdays, a Saturday and a Sunday over seven, with no superholiday in it. | definition | `days.rs` `AVERAGE` | `days.rs` `the_average_day_is_five_weekdays_a_saturday_and_a_sunday_over_seven` |

A holiday's share of the longer trips themselves is in [demand-market.md](demand-market.md) "The holiday share".

#### Weekday shares by period

| Trips | 6-10 | 10-16 | 16-20 | 20-24 | 0-6 |
|---|---:|---:|---:|---:|---:|
| To work | 70% | 12% | 6% | 4% | 8% |
| Home from work | 2% | 18% | 58% | 16% | 6% |
| Errands, out | 10% | 55% | 30% | 4% | 1% |
| Errands, home | 6% | 49% | 36% | 8% | 1% |
| Social outings and attractions, out | 5% | 35% | 42% | 17% | 1% |
| Social outings and attractions, home | 2% | 25% | 43% | 27% | 3% |
| To school | 94% | 4% | 1.5% | 0.4% | 0.1% |
| Home from school | 1% | 82% | 15% | 1.8% | 0.2% |
| To university | 65% | 27% | 7% | 0.9% | 0.1% |
| Home from university | 4% | 42% | 42% | 11% | 1% |
| To the airport | 30% | 35% | 22% | 6% | 7% |
| From the airport | 12% | 33% | 28% | 24% | 3% |
| Medical visits, out | 30% | 55% | 12% | 2% | 1% |
| Medical visits, home | 8% | 60% | 25% | 5% | 2% |
| Longer trips | 30% | 35% | 20% | 10% | 5% |

#### Day rates by purpose

Trips on the day for each weekday trip.

| Trips | Saturday | Sunday |
|---|---:|---:|
| Work | 0.37 | 0.24 |
| Errands | 1.39 | 1.05 |
| Social outings and attractions | 1.54 | 1.67 |
| School | 0.11 | 0.06 |
| University | 0.30 | 0.14 |
| Airport | 0.92 | 1.11 |
| Medical visits | 0.30 | 0.18 |
| Longer trips | 1.69 | 1.48 |

#### Weekend shares by period

Saturday / Sunday. School, university, airport and medical trips keep their weekday shares.

| Trips | 6-10 | 10-16 | 16-20 | 20-24 | 0-6 |
|---|---:|---:|---:|---:|---:|
| To work | 58.6 / 48.3% | 15.0 / 17.7% | 11.5 / 11.7% | 6.3 / 12.7% | 8.6 / 9.6% |
| Home from work | 4.0 / 5.1% | 18.4 / 16.3% | 37.1 / 35.9% | 30.4 / 26.7% | 10.1 / 16.0% |
| Errands, out | 11.0 / 8.2% | 62.3 / 64.3% | 22.8 / 23.2% | 3.1 / 3.5% | 0.8 / 0.8% |
| Errands, home | 7.0 / 6.0% | 57.2 / 59.9% | 28.3 / 27.1% | 6.7 / 6.5% | 0.8 / 0.5% |
| Social outings and attractions, out | 5.9 / 9.6% | 44.0 / 51.6% | 33.5 / 27.6% | 16.0 / 10.8% | 0.6 / 0.4% |
| Social outings and attractions, home | 1.6 / 1.4% | 31.0 / 45.6% | 39.5 / 36.8% | 22.1 / 14.7% | 5.8 / 1.5% |
| Longer trips | 16.6 / 13.3% | 31.4 / 39.4% | 19.6 / 28.5% | 29.5 / 16.6% | 2.9 / 2.2% |

## Part C: Keeping the table

- **Rows change only with behaviour.** Bug fixes match an existing row and leave this page alone.
- **Row numbers stay.** A new row takes the next number, and a dropped row's is never used again.

## Part D: The other demand docs

| File | Holds |
|---|---|
| [demand-mode.md](demand-mode.md) | How people choose between train, car and walking: what a trip costs them, parking, getting to a station |
| [demand-kernel.md](demand-kernel.md) | How a trip is computed: commutes between squares, station access, routes, loading, crowding |
| [demand-runtime.md](demand-runtime.md) | How the page runs it: the cells, which zones are open, kinds of day, warm-up, clusters |
| [demand-market.md](demand-market.md) | Longer trips in the sim: the world market, a superholiday's lean, the holiday share |
| [demand-views.md](demand-views.md) | Loads by purpose, transfers, the trip explorer |
| [country-data.md](country-data.md) | How tier 0 and each country's own inputs become demand packs |
| [demand-worldwide.md](demand-worldwide.md) | Why a demand rule may not hold somewhere and how to check it |
| [regional.md](regional.md) | Longer trips: how many, between which places, over which borders |
| [zones.md](zones.md) | Commutes and outings across a zone line |
| [data-register.md](data-register.md) | Which data each country uses |
| [../notes/demand-measurements.md](../notes/demand-measurements.md) | Measured costs and accuracy, numbers only |

In plain words, with figures filled in from the code: `wiki/index.md` "People and their trips".
