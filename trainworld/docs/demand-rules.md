# Demand rules

[Back to the spec](../SPEC.md). Who travels, where, when, how and who fits on board. Each rule has a number. The docs behind the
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
- **A demand rule change edits** its row here, its worldwide check and the wiki page that states the rule.

## Part A: Words the rows use

- **Outing**: a trip out and the trip home. **Commute**: the same, to work.
- **Zone**: one of the areas the map is divided into, with its own homes and jobs ([zones.md](zones.md)). **Square**: a 2 km square of a zone.
- **Draw**: how strongly a place attracts trips. A draw that **halves every 5 km** sends half as many people to one of two equal places if it is
  5 km farther. The code stores the distance over which it falls to 37%; the halving distance is 0.69 of that.
- **Shop jobs**: retail and personal services. **Leisure jobs**: food, lodging, arts and recreation.
- **Errands**: shopping, personal business and taking someone somewhere. **Social outings**: visits, meals out, leisure and worship.
- **Place**: a registered zone in the world market. A **market square** is 6 km across.
- **Longer trips** are visits, business and leisure trips of 25 km or more, including within one place.
  **Nearby** and **faraway** are the two overlapping parts of their distance curve.
- **Visitor extra**: extra destination draw from surplus hotel rooms or listed visitor counts. Surplus means above the national norm for the population.
- **Touristiness**: how strongly visits per resident affect the calendar in a market square.
- **Superholiday**: a run of days off people travel home for, with a **going-out day**, **days away** and a **coming-back day**
  ([world.md](world.md) "Calendar").

## Part B: The rules table

One plain sentence per row, max 30 words, max one condition, with its number, in words a player knows. **Source** is the data the number
comes from, or whose call it was and when. **Code** is the file and the name that owns the number: paths are under
`trainworld/sim/src/demand/` unless they start with `sim/`, `app/` or `pipeline/`. **Check** names up to five tests, or `none yet`. Where a rule holds in one country only, the row says so; why a rule may fail somewhere is in
[the worldwide checks](../notes/demand-checks.md).

### Who travels and where to

| # | Rule | Source | Code | Check |
|---|---|---|---|---|
| M1 | A zone's homes send out as many commuters as the zone has jobs, each going to work and home once a weekday. | judgement | `joint_solve.rs` `solve` | `kernel/tests.rs` `region_border_factor` |
| M2 | Commuters leave from where job holders live, or from where everyone lives in countries that don't count job holders at home. | US LODES by home block, Canada's 2021 census | `pipeline/wfh.py` `commuters`; `pipeline/tier0.py` | none yet |
| M3 | In the United States, people living in prisons, nursing homes and other institutions make no trips. | Anita; 2020 census, table P5 | `pipeline/group_quarters.py` `remove` | none yet |
| M4 | People who work from home make no commute, and a national figure for them counts up to 20% of workers. | Anita, 2026-12-12; Eurostat, censuses, ACS | `pipeline/work_from_home.py` `share`, `CAP`; `pipeline/wfh.py` `commuters` | `pipeline/test_work_from_home.py` `test_a_local_figure_wins_and_the_table_is_capped`, `test_no_country_goes_over_the_cap` |
| M5 | In the countries listed for it, half of the people working for themselves or their family work where they live and make no commute. | Anita, 2026-12-18; ILO | `pipeline/work_from_home.py` `local_work`; `pipeline/borders.json` `vulnerable_at_home` | `pipeline/test_work_from_home.py` `test_a_listed_country_places_farm_workers_by_rural_people_and_the_rest_evenly` |
| M6 | A job twice as far draws half the commuters, halved again every 17 km in the US and every 7 km in a country with no figure. | ACS commutes, rounded by Anita; each country's in [data-register.md](data-register.md) "Commuting" | `joint_solve.rs` `solve`; `cross.rs` `commute_reach`; `pipeline/borders.json` `commute_reach_km` | `cross.rs` `commute_reach_prefers_country_then_default` |
| M7 | A square's jobs pull workers at most 20 times harder or weaker than the zone's average, so some far-off jobs stay unfilled. | judgement | `kernel/gravity.rs` `PULL_CAP` | `kernel/tests.rs` `pull_cap_leaves_a_far_job_island_short` |
| M8 | State, province and prefecture lines inside a country don't hold back commutes or outings. | Anita, 2026-12-12 | `cross.rs` `border`; `joint_solve.rs` `solve` | `joint_solve.rs` `default_commute_reach_sets_curves_and_clears_pack_border_factor` |
| M9 | A national border cuts commutes and outings over it to 5% of what they would be, or to the pair's own share, from 0 to 50%. | judgement; published counts for listed pairs | `cross.rs` `border`; `pipeline/borders.json` `national`, `national_default` | `cross.rs` `borders_json_national_factors_and_fi_ru_closed`; `pipeline/test_crossunit_borders.py` `test_national_factors` |
| M10 | Gaza and the West Bank exchange no commutes or outings, and West Jerusalem and Ramallah exchange 20% of what they would with no border. | judgement | `cross.rs` `named_pair`; `pipeline/border_pairs.json` | `cross.rs` `named_pairs_read_either_way_and_name_real_packs` |
| M11 | Commutes and outings under 500 m in a straight line are left out, and no longer trip takes their place. | Anita, 2026-12-09 | `lengths.rs` `MIN_TRIP_KM`; `kernel/gravity.rs` `drop_short` | `everyday/tests.rs` `cutoff_removes_all_modes_without_replacement_and_keeps_boundary`, `cut_trips_are_not_spread_onto_kept_ones`; `lengths.rs` `the_spread_keeps_every_kept_trip_and_none_under_the_cut` |
| M12 | People make as many errands, social outings and medical visits as their country's travel survey counts: 0.58, 0.42 and 0.04 a weekday in the US. | national travel surveys; NHTS 2017 | `pipeline/everyday_rates.py` `block` | none yet |
| M13 | In a country with no travel survey, each person makes the other countries' median: 0.50 errands, 0.29 social outings and 0.04 medical visits a weekday. | median of the surveys | `pipeline/everyday_rates.py` `world` | none yet |
| M14 | Errands, social outings and medical visits together stay between 0.4 and 1.2 a person a weekday in every country. | judgement | `pipeline/everyday_rates.py` `banded` | none yet |
| M15 | Errands go to places by their shop jobs. | US LODES sectors; national counts of jobs by trade | `everyday.rs` `errand_jobs`; `pipeline/enrich_everyday.py` | none yet |
| M16 | Social outings go 46% to where people live, 46% to leisure jobs and 8% to parks, or half and half where no park is mapped. | parks from the American Time Use Survey 2023; the rest judgement | `everyday.rs` `PARK_SHARE`, `social_leisure` | `everyday/tests.rs` `parks_share_the_social_destinations` |
| M17 | Where sector counts fail or are missing, shop and leisure jobs follow mapped places and jobs, with residents also counting for shops. | OpenStreetMap; [Country data](country-data.md#everyday-destinations) | `pipeline/tier0.py` `everyday_fallback` | none yet |
| M18 | A park 100 times larger draws 10 times as many people, and a park with few people living within 2 km draws fewer. | Anita, "by size and by population nearby"; judgement | `pipeline/enrich_parks.py` `DENSITY_HALF`, `NEAR_M` | none yet |
| M19 | A nature reserve not named as a park draws a quarter of what a park its size would. | judgement | `pipeline/enrich_parks.py` `KINDS` | none yet |
| M20 | A destination's draw halves every 0.7 km for errands and social outings, 1 km for school, 1.4 km for medical visits and 2.4 km for university. | share of short trips in travel surveys | `purpose.rs` `TABLE` (`decay_m`) | `purpose.rs` `the_pages_tables_are_these_rows`; `everyday/tests.rs` `outings_weigh_samples_by_their_cells_distance` |
| M21 | One errand or social outing in five goes to a dense centre, where the draw halves every 4.2 km instead. | travel surveys' long trips | `everyday.rs` `CENTRAL_SHARE`, `CENTRAL_DECAY_M` | `everyday/tests.rs` `central_mix_shares`, `central_destinations_reach_a_dense_centre` |
| M22 | Outings thin out from 40 km and end at 80 km, except to big airports. | judgement | `everyday.rs` `local_share` | `everyday/tests.rs` `big_airports_reach_farther_and_small_ones_do_not` |
| M23 | Errands, social outings, school, university, medical and airport trips cross zone lines, and each zone's visitors to attractions stay in it. | judgement; [zones.md](zones.md) 4a | `purpose.rs` `TABLE` (`cross`); `cross.rs` | `purpose.rs` `crossing_lists_are_the_file_format`; `everyday/tests.rs` `kept_share_scales_a_zones_outings` |
| M24 | On a weekday 0.9 trips to school are made for each enrolled pupil, from where children live. | provisional | `purpose.rs` `TABLE` (`rate`); `pipeline/enrich_schools.py` | `everyday/tests.rs` `school_enrollment_sets_budget_and_only_child_cells_supply_homes` |
| M25 | On a weekday 0.8 trips to university are made for each student, from where adults live. | judgement, near UBC's count of 0.83 | `purpose.rs` `TABLE` (`rate`); `pipeline/enrich_universities.py` | `everyday/tests.rs` `university_is_optional_independent_and_conserves_purpose_timing` |
| M26 | Each passenger starting a flight makes one trip to the airport and each one ending a flight makes one from it; passengers changing planes make none. | airport passenger counts; US ticket sample for changes | `pipeline/enrich_airports.py` `main`; `pipeline/tier0.py` | `everyday/tests.rs` `airport_and_medical_purposes_conserve_and_stay_optional` |
| M27 | Airport trips run half to homes, a quarter to jobs and a quarter to leisure jobs, none within 1.5 km of a terminal. | judgement | `everyday.rs` `AIRPORT_RESIDENTS`, `AIRPORT_CLEAR_M` | `everyday/tests.rs` `airport_and_medical_purposes_conserve_and_stay_optional` |
| M28 | The share of people using an airport halves every 14 km from it. | judgement | `purpose.rs` `TABLE` (`decay_m`); `pipeline/enrich_airports.py` `reach_of` | none yet |
| M29 | Airports with over 10 million passengers a year of their own draw from farther, up to three times as far at 30 million, and at most 150 km. | UK airport survey 2023 | `everyday.rs` `air_far`, `AIR_REACH_MAX_M` | `everyday/tests.rs` `big_airports_reach_farther_and_small_ones_do_not` |
| M30 | Annual medical visits total 1,000 per hospital bed, 10,000 per clinic, 4,000 per doctor's practice and 3,000 per dentist, with missing beds beyond 4,000 shared by population. | judgement, near national totals | `pipeline/enrich_medical.py` `VISITS_PER_BED`, `SIZE`, `size_hospitals` | `pipeline/test_enrich_medical.py` `MedicalDraw` |
| M31 | An attraction gets its counted visitors a year, or a share of residents' and tourists' visits by how much people read about it on Wikipedia. | Wikidata; Wikipedia page views | `pipeline/attractions_json.py` `figure`, `budget` | none yet |
| M31a | A famous natural sight's yearly visitors are shared among the hotels within 25 km, a nearer hotel taking more, and go on to the nearest natural sight that people live or work by, or stay at the hotels when there is none; an uncounted sight draws at most 2,000 for each hotel room beyond the usual number, and a group led by an uncounted sight of 6,000 m or more draws nobody. | hotel rooms and counted parks (T-8634); judgement | `pipeline/attractions_json.py` `famous_nature` | `pipeline/test_attractions.py` `FamousNature` |
| M32 | Residents make 6 visits a year each to attractions within 25 km, and no uncounted attraction takes much over 5% of its area's visits. | judgement | `pipeline/attractions_json.py` `OUTINGS`, `POP_KM`, `SHARE_HALF` | none yet |
| M33 | Tourists are a country's yearly arrivals plus one trip for each resident, and each sees about 2 attractions, more in countries that list many. | World Bank arrivals, 2019; judgement | `pipeline/attractions_json.py` `DOMESTIC`, `SEEN`, `SEEN_POWER` | none yet |
| M34 | Where few people read Wikipedia, attractions' estimates count 5 times in mainland China and 2.5 times in South Korea, except for observation towers, big wheels and opera houses. | visitor figures there; Anita; T-2666 | `pipeline/attractions_json.py` `COUNTRY_SCALE`, `NOT_SCALED` | none yet |
| M35 | An attraction draws at most 25 million visits a year, and an area's attractions at most 21 for each resident within 25 km, the mosques of Mecca and Medina, Mesa Verde, Mount Siguniang and famous nature (M31a) excepted. | Anita, 2026-12-18; judgement | `pipeline/attractions_json.py` `MAX_FIGURE`, `AREA_MAX`, `FIGURES` | none yet |
| M36 | Attractions, famous nature (M31a) too, under 100,000 visits a year, or over 3 km from the nearest homes and jobs, draw nobody. | judgement | `pipeline/attractions_json.py` `MIN_VISITORS`; `trip.rs` `ATTRACTION_REACH_M` | none yet |
| M37 | Visits to attractions end at the attraction's own spot and come on top of social outings, half from homes and half from leisure jobs, with a draw that halves every 5 km. | judgement | `everyday.rs`; `purpose.rs` `TABLE` | `everyday/tests.rs` `attractions_keep_their_visits_and_stay_optional` |
| M37a | Zones within 3 km of a sight share its visitors by people and leisure jobs, halving every 5 km, cut at borders (M9, M10; West Jerusalem and Ramallah 50%). | judgement; Anita, 2027-01-01 (Jerusalem) | `pipeline/attraction_shares.py`; `game/attractions.ts` `visitorsFrom` | `pipeline/test_attraction_shares.py`; `game/attractions.test.ts` |
| M38 | Within 1 km of an attraction, leisure jobs over 2,000 in one spot draw no social outings, up to one for each 1,000 visitors a year its zone sends (M37a). | judgement, on Disneyland and the Met | `everyday.rs` `social_leisure`, `STAFF_M`, `STAFF_LUMP`, `STAFF_VISITORS` | `everyday/tests.rs` `attraction_staff_leave_the_social_weight` |

### Calendar

| # | Rule | Source | Code | Check |
|---|---|---|---|---|
| M39 | A day has five periods, by local time at the line's first stop: morning peak 6-10, midday 10-16, evening peak 16-20, evening 20-24 and night 0-6. | judgement | `sim/src/shared/mod.rs` `PERIOD_HOURS` | `sim/src/track/boarding/tests.rs` `a_london_line_runs_on_londons_hours` |
| M40 | A weekday's trips start in each period by the shares in "Weekday shares by period". | judgement on US surveys | `purpose.rs` `TABLE` (`out`, `ret`) | `purpose.rs` `the_pages_tables_are_these_rows`; `everyday/tests.rs` `school_enrollment_sets_budget_and_only_child_cells_supply_homes`, `university_is_optional_independent_and_conserves_purpose_timing` |
| M41 | Commuters, and people on outings to another zone, take transit only between stations they can ride between both ways that day, and go home between the same two. | judgement | `kernel/layout.rs` `rides_back`; `way_back.rs`; `api.rs` `TO_HOME` | `api/way_back_tests.rs` `every_commute_counted_as_transit_rides`; `intercity/way_back_tests.rs` `commutes_and_outings_between_zones_need_a_way_back` |
| M41a | On outings inside a zone the way out and the way home are chosen separately. | judgement | `everyday.rs` | `everyday/tests.rs` `schedules_and_directional_service_are_independent`; `api/way_back_tests.rs` `an_outing_inside_a_zone_rides_where_it_has_no_way_back` |
| M42 | The busiest hour averages 1.4 times the period's hourly load in the peaks, 1.15 at midday, 1.3 in the evening and 1.5 at night. | judgement | `sim/src/shared/mod.rs` `PEAK_HOUR_FACTOR` | `sim/src/track/boarding/tests.rs` `shapes_keep_the_period_total_and_reach_the_busiest_hour` |
| M43 | A new game starts on a Monday, and days 6 and 7 are a Saturday and a Sunday where the country says nothing else. | judgement | `sim/src/track/params.rs` `day_kind_at` | `sim/src/track/boarding/tests.rs` `a_weekend_hour_reads_the_weekend_account` |
| M44 | Each country's own weekend and public holidays set the kind of day, and a public holiday runs as a Sunday unless most people work through it. | [world.md](world.md) "Calendar" | `app/src/game/holidayCalendar.ts` `kindOfIn` | `app/src/game/runningCost.test.ts`; `sim/src/track/boarding/tests.rs` `a_holiday_hour_reads_the_sunday_account_on_its_line_only` |
| M45 | A Saturday or Sunday has a weekday's trips times the rates in "Day rates by purpose". For longer trips Anita chose rates below the NHTS figures of 1.69 and 1.48 (T-8341). A weekday has 1.061 times the stored trips to keep the fitted weekly total of 8.17. | NHTS 2017; US airport checkpoints 2025 | `purpose.rs` `TABLE` (`day_rate`); `days.rs` `day_rate` | `purpose.rs` `the_pages_tables_are_these_rows`; `days.rs` `longer_trips_keep_the_fitted_week_and_holiday_rush`, `day_shares_sum_to_one_and_weekday_is_the_tables` |
| M46 | Weekend trips start in each period by the shares in "Weekend shares by period". | NHTS 2017 | `purpose.rs` `TABLE` (`day_out`, `day_ret`) | `purpose.rs` `the_pages_tables_are_these_rows` |
| M47 | Weekends and public holidays run each line's weekend trains, and a superholiday's days its weekday trains. | [track-and-service.md](track-and-service.md) "Scheduling" | `sim/src/track/boarding.rs` `kind_row` | `sim/src/track/boarding/tests.rs` `a_weekend_hour_reads_the_weekend_account` |
| M48 | Weekend riders choose trains, cars and routes as weekday riders do, so fewer weekend trains crowd them and lose none. | Anita, 2026-11-12, assumed | `days.rs` `load_factor` | none yet |
| M49 | Attractions' weekday visits are set low enough that their busier weekends bring the year to its count. | arithmetic | `everyday.rs` `attraction_visits` | `everyday/tests.rs` `attractions_keep_their_visits_and_stay_optional` |
| M50 | A superholiday's day away is a Sunday with 1.5 times the visits to attractions and 0.7 times errands, social outings, school, university and medical visits. | a game choice, Anita, 2026-10-26 | `purpose.rs` `TABLE` (`away`); `days.rs` `day_rate` | `days.rs` `an_away_day_is_a_scaled_sunday` |
| M51 | On Saturdays, Sundays and days away, longer trips between two places grow by up to 50% for each touristy end on top of the day's rate. | judgement; [demand-market.md](demand-market.md) "A superholiday's lean and the zone pairs" | `purpose.rs` `TABLE` (`day_tour`); `days.rs` `tour_tilt` | `days.rs` `weekends_and_away_days_tilt_the_longer_trips_alone` |
| M52 | Going-out and coming-back days have almost twice a weekday's longer trips (2.0 times the stored trips), more of them toward smaller places going out and away from them coming back. | a game choice, Anita, 2026-10-26; [demand-market.md](demand-market.md) "A superholiday's lean and the zone pairs" | `days.rs` `RUSH_LONGER`, `lean_sign` | `days.rs` `rush_days_are_a_weekday_and_a_sunday_with_the_rush_longer_trips` |
| M53 | A going-out day's trips start at a weekday's hours and a coming-back day's at a Sunday's, and trips other than longer ones are as many as on those days. | judgement | `days.rs` `day_rate`, `share_out`, `share_ret` | `days.rs` `rush_days_are_a_weekday_and_a_sunday_with_the_rush_longer_trips` |
| M54 | The average day is five weekdays, a Saturday and a Sunday over seven, with no superholiday in it. | definition | `days.rs` `AVERAGE` | `days.rs` `the_average_day_is_five_weekdays_a_saturday_and_a_sunday_over_seven` |

For holiday labels and the size and direction of the rush see [Between cities](#between-cities), M180–M185.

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
| Longer trips | 1.40 | 1.30 |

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

### Mode choice

These are local commutes and outings. Times are perceived minutes unless marked real. Transit is the whole
player network, ferries and cable cars included. For trips across zone lines see [Between cities](#between-cities).
For the calculations see [demand-runtime.md](demand-runtime.md#gravity-between-zones).

| # | Rule | Source | Code | Check |
|---|---|---|---|---|
| M55 | Everyone can drive on connected land, with taxis counted as cars and cycling as walking. | Anita T-854 | `kernel.rs` `car_choice` | none yet |
| M56 | People compare walking, driving and transit in perceived minutes, giving transit and walking zero head start. | Anita T-918, T-3888 | `api.rs` `ASC_RAIL` | none yet |
| M57 | Walking takes its share among all three ways, each weighted by exp(−0.10 × perceived minutes). | Anita T-558 | `kernel.rs` `car_choice` | `kernel/tests.rs` `home_parking_and_the_ratio_curve` |
| M58 | Past 60 perceived minutes by car, multiply 0.10 by the square root of 60 divided by those minutes. | T-495 | `kernel.rs` `mode_beta` | none yet |
| M59 | Of the rest, transit takes 1 / (1 + q³), where q is its cost divided by driving's. | Anita T-918 | `kernel.rs` `ratio_share` | `kernel/tests.rs` `home_parking_and_the_ratio_curve` |
| M60 | Multiply the dearer way's share by a factor falling steadily from 1 at triple the cheaper cost to 0 at quadruple. | Anita T-918 | `kernel.rs` `ratio_share` | `kernel/tests.rs` `home_parking_and_the_ratio_curve` |
| M61 | People walk at 6 km/h over 1.3 times the distance around barriers, counting each minute as 1.5, including walks to and from stations. | Anita T-371, T-3888 | `kernel.rs` `walk_min`, `walk_trip_cost`, `w_walk` | `kernel/tests.rs` `walk_constant_is_in_minutes_and_the_walk_cost_is_flat`, `access_and_drive_costs` |
| M62 | Walking the whole way stops at 10 km before the 1.3 detour. | T-558 | `kernel.rs` `WALK_REACH_KM` | `kernel/tests.rs` `walk_constant_is_in_minutes_and_the_walk_cost_is_flat` |
| M63 | Beyond the cost of walking 800 unobstructed metres, 10% skip walking and compare driving with transit over all station pairs. | Anita T-3888 | `kernel.rs` `tier_at`, `tier_choice` | `trip/tests.rs` `a_train_slower_than_walking_gets_no_riders_and_a_quicker_one_all` |
| M64 | People considering walking reject station pairs slower in real minutes than walking the whole way, counting access, waits, rides and walks between platforms or stations. | Anita T-2265 | `kernel/search.rs` `walk_column` | `kernel/tests.rs` `the_walking_rule_reads_the_real_minutes_between_stations` |
| M65 | Reject slower station pairs only when together they carry more than 1% of the total station-pair weight. | T-2307 | `kernel/choice.rs` `in_zone_choice` | `kernel/tests.rs` `the_walking_rule_reads_the_real_minutes_between_stations` |
| M66 | A fare dollar counts as 4.4 minutes divided by the square root of the trip country's GDP per person at market rates over US$90,000. | World Bank, Anita T-2670 | `app/src/game/income.ts` `fareWeight`, `FARE_W_REF`, `FARE_E` | `app/src/game/income.test.ts` `fareWeight` |
| M67 | Each dollar spent on the car counts as 3 minutes. | T-621 | `api.rs` `FARE_MIN_PER_USD` | `kernel/tests.rs` `car_ownership_adds_dollars_per_trip_and_km` |
| M68 | Riders pay one fare on distance travelled, with changes, stop prices, zones, multiples and limits as in the fare rules. | [Fares and the ledgers](track-and-service.md#fares-and-the-ledgers) | `kernel/search.rs` `trip_km` | `api/tests.rs` `fare_distances_follow_each_runs_track_and_base_is_once`, `kernel/tests/stop_fares.rs` `every_reader_charges_every_pair_the_same` |
| M69 | Each new boarding after the first costs the transfer fare, initially zero, except changes within one fare zone run. | T-1801, T-3784 | `kernel.rs` `xfer_fare` | `kernel/tests.rs` `a_change_inside_a_zone_run_pays_no_transfer_fare` |

#### Roads, water and parking

| # | Rule | Source | Code | Check |
|---|---|---|---|---|
| M70 | Walkers use bridges and count crossing water as three times as far. | T-275, T-1164 | `routes.rs` `WATER_COST` | `routes.rs` `walks_go_round_water_and_over_bridges` |
| M71 | Walking and driving, including station access, stay on the same connected land, which ferries and player-built rail bridges never join. An attraction on an island with no homes or jobs is on land of its own. | Anita T-2214, T-8614 | `kernel.rs` `Parts`; `islands.rs` `parts` | `api/islands_tests.rs` `t2256_far_end_parts` |
| M72 | Between separate land parts, transit takes everyone up to triple an imaginary bridge drive's cost, falling linearly to nobody at quadruple. | Anita T-2214 | `kernel.rs` `bound_share` | `intercity/t2216.rs` `island_pairs_ride_by_the_bound_and_every_other_pair_as_before` |
| M73 | People left without a way across, including those turned away for lack of room, stay home and still count in trip totals. | Anita T-2214 | `api/views.rs` `cell_unreach_day` | `api/islands_tests.rs` `t2256_far_end_parts` |
| M74 | A road measures its routed length times 1.3 / 1.210, or 1.3 times straight distance without route data or a road path. | New York T-275 | `kernel.rs` `drive_factor` | none yet |
| M75 | Drivers take local roads for 2 km then main roads for 8 km at each end, dividing short distances evenly, with 110 km/h between. | T-370, T-938 | `kernel.rs` `drive_min_f` | `kernel/tests.rs` `long_drive_slow_only_near_its_ends` |
| M76 | Local and main road speeds fall from 44 and 88 km/h toward 16.5, halfway at 5,000 resident and working commuters combined per land km². | New York T-090, T-938 | `kernel.rs` `place_min_per_km` | `kernel/tests.rs` `long_drive_slow_only_near_its_ends` |
| M77 | Driving costs 1.33 minutes per minute plus US$2.10 per trip and US$0.1365 per road km for ownership. | Anita T-1755 | `kernel.rs` `car_drive`, `car_own_min`, `car_own_km_min` | `kernel/tests.rs` `car_ownership_adds_dollars_per_trip_and_km` |
| M78 | Everyone driving pays 7 minutes to park at the destination, plus its congestion charge. | T-637 | `kernel.rs` `park_parts` | none yet |
| M79 | A paid space adds 15 × ln(d / 3,000) minutes limited to 0–50 before income adjustment, with d jobs per land km². | T-380 | `kernel.rs` `park_parts` | `kernel/tests.rs` `parking_by_land_density` |
| M80 | The fraction parking free is 1 / (1 + d / 8,000), and the two groups choose separately. | T-380 | `kernel.rs` `park_parts`, `car_choice` | `kernel/tests.rs` `parking_by_land_density` |
| M81 | Home parking costs every local driver 40% of the paid space price using residents per land km², in both directions. | Anita T-854 | `kernel.rs` `home_park_at` | `kernel/tests.rs` `home_parking_and_the_ratio_curve` |
| M82 | Below US$35,000 GDP per person, multiply both space prices by the square root of income divided by US$35,000. | T-2278 | `kernel.rs` `park_income_of` | `kernel/tests.rs` `money_power_is_the_fares` |
| M83 | Congestion adds 13.5 minutes south of Manhattan's 60th Street and 35.1 in central London, weighted by the fraction of destination jobs inside. | T-380 | `kernel/gravity.rs` `CORDONS`, `cordon_by_zone` | `kernel/tests.rs` `parking_by_land_density` |
| M84 | Before choosing how to travel, people weigh the entire car cost twice as heavily for school and 1.5 times as heavily for trips to and from an airport. Station access and the drives in M199 stay unchanged. | Anita T-3624, T-8271 | `purpose.rs` `SCHOOL_ROW`, `AIRPORT_ROW`, `car_mul` | `everyday/tests.rs` `airport_trips_favor_rail_over_identical_medical_trips`, `intercity/tests.rs` `school_and_airport_outings_weigh_the_car_more` |

#### Getting to a station

| # | Rule | Source | Code | Check |
|---|---|---|---|---|
| M85 | Riders divide among station pairs in proportion to exp(−scale × total cost), so another useful pair makes transit more attractive. | Anita T-710 | `kernel/choice.rs` `in_zone_choice` | `intercity/tests.rs` `regional_station_pairs_take_the_local_scale` |
| M86 | For trips under 3, 3–7, 7–12 and at least 12 km, the scales per minute are about 0.68, 0.50, 0.37 and 0.29 respectively. | Anita T-710 | `kernel.rs` `band`, `REL_EDGES` | `kernel/tests.rs` `station_choice_scale_follows_the_trip_length` |
| M87 | Each cell keeps the six nearest stations within a 3 km walk before the detour multiplier. | T-090 | `kernel/access.rs` `build_access` | `kernel/tests.rs` `access_matches_a_full_scan` |
| M88 | At most three places among the six go to tram-only stops and bus stations combined. | T-2926, T-4012 | `kernel/access.rs` `TRAM_SLOTS`, `api/service.rs` `tram_stops` | `api/tram_tests.rs` `a_brt_station_takes_a_tram_stops_slot_and_a_waiting_rooms_wait`, `a_street_of_tram_stops_does_not_crowd_out_the_metro` |
| M89 | People can also walk to the two nearest bus stops via routes within 500 m, adding 100 m along the route. | Anita T-4224 | `kernel/access.rs` `BUS_SLOTS`, `BUS_REACH_M`, `BUS_WALK_EXTRA_M` | none yet |
| M90 | Within a square or block, cells share walks by nearest station, nearest bus stop and 15-minute walking band to the station. | Anita T-720 | `kernel/subzones.rs` `build_subzones_on` | none yet |
| M91 | For trips of at least 5 km, people may ride by car, bus, bike or lift at the home end in either direction. | Anita T-371 | `kernel.rs` `ride_min_km` | `api/tests.rs` `trips_home_end_at_stations_people_drive_to` |
| M92 | Within 15 km people consider the cheapest station on each of the six cheapest lines to reach by a ride. | T-389 | `kernel/subzones.rs` `access_options` | `intercity/tests.rs` `rides_keep_a_line_past_the_cheapest` |
| M93 | A ride costs 15 minutes plus 2.66 per driving minute, ownership on that road, home parking and the station cost. | New York T-372, Anita T-916 | `kernel.rs` `ride_w`, `ride_own` | `trip/tests.rs` `ride_parts_add_up` |
| M94 | Drivers choose the cheaper of unlimited station parking at the local average price and a 10-minute drop-off. | T-621 | `kernel.rs` `ride_station_end` | `trip/tests.rs` `ride_parts_add_up` |
| M95 | Park and ride saves 10 perceived minutes on a ride to or from that station. | T-1281 | `sim/src/shared/mod.rs` `PARK_RIDE_MIN` | `kernel/tests.rs` `a_waiting_room_shortens_perceived_waits_and_a_park_and_ride_rides` |
| M96 | Homes beyond every walk can still have station access by ride from their 6 km square. | T-371 | `kernel/subzones.rs` `RIDE_GROUP` | none yet |
| M97 | Transit requires access at both ends totalling at most 80 minutes, counting each driving minute as 1.33 for this limit. | T-090, T-916 | `kernel.rs` `pair_walk_max`, `ride_bound_cost` | `api/tests.rs` `far_rail_stays_within_reach` |

#### Stations and changes

| # | Rule | Source | Code | Check |
|---|---|---|---|---|
| M98 | Stations within 100 m merge in chains for demand, skipping direct joins between consecutive stops on one line. | T-161 | `api/service.rs` `merge_stations`, `network.rs` `Plane::step` | `api/tests.rs` `walking_transfers_and_merged_stations` |
| M99 | Stations sharing an island platform merge even beyond 100 m. | T-5166 | `api/service.rs` `merge_stations` | `api/tests.rs` `island_stations_merge_past_merge_distance` |
| M100 | Stations the player separates never merge or gain a walking connection by proximity. | Anita T-4048 | `api/service.rs` `merge_stations` | `api/tests.rs` `separated_stations_are_never_merged`; `kernel/tests.rs` `separated_stations_take_no_walk` |
| M101 | Consecutive bus stops served by the same lines can count as one stop within 500 m of each other. | Anita T-4158 | `busmerge.rs` `groups`, `MERGE_M`, `network.rs` `Plane::step` | `busmerge/tests.rs` `runs_along_a_line`, `northern_bus_groups_and_walks_use_ground_metres` |
| M102 | Riders can change on foot within 300 m between stations or 150 m for a walk touching a bus stop. | Anita T-4079 | `network.rs` `walk_reach_m`, `Plane::step` | `kernel/tests.rs` `market_walks_on_the_ground`, `a_bus_stops_walks_are_shorter_and_slower_without_a_passage` |
| M103 | Within a complex riders can walk between any two stations regardless of distance. | T-161 | `kernel/layout.rs` `complex_members` | `kernel/tests.rs` `complex_members_are_walking_transfers` |
| M104 | Connecting a bus stop to another stop or station joins their complexes for riders and keeps the stop separate for boarding counts. | Anita T-4083 | `app/src/workers/clockDemand.ts` `joinConnected` | `kernel/tests.rs` `a_bus_stop_connected_to_a_station_walks_at_any_distance` |
| M105 | Each change costs 2 minutes plus waiting and walking between platforms. | Anita T-717 | `kernel.rs` `transfer_min` | `kernel/tests.rs` `a_change_costs_fixed_minutes_and_the_walk_between_platforms` |
| M106 | A building halves the fixed change cost without reducing walks or transfer fares. | Anita T-2276 | `sim/src/shared/mod.rs` `BUILDING_CHANGE` | `kernel/tests.rs` `a_change_in_a_station_building_counts_less` |
| M107 | Changing on one island platform removes the entire fixed change cost, keeping any walk. | T-3978 | `kernel/search.rs` `platform_adj` | `kernel/tests.rs` `island_change_counts_zero_minutes` |
| M108 | People walk between platforms at 1.2 m/s over 1.3 times straight distance, counting each minute as 1.39. | T-717 | `kernel.rs` `xfer_min`, `w_xfer` | `kernel/tests.rs` `a_change_costs_fixed_minutes_and_the_walk_between_platforms` |
| M109 | Through a passage people walk straight at 2 m/s with the same weight. | Anita T-1281 | `sim/src/shared/mod.rs` `PASSAGE_MPS` | `kernel/tests.rs` `a_passage_walks_the_straight_line_faster` |
| M110 | A connection on foot involving a bus stop or bus station without a passage takes one extra real minute. | Anita T-4079 | `network.rs` `connection_min` | `kernel/tests.rs` `a_bus_stops_walks_are_shorter_and_slower_without_a_passage` |
| M111 | A trip can start or end with one connecting walk free of change costs and transfer fares, with no consecutive walks. | Anita T-3718 | `kernel/search.rs` `start_walks` | `kernel/tests.rs` `a_start_walk_never_walks_on` |
| M112 | Each boarding includes at least one stop of riding. | T-1055 | `kernel/search.rs` `build_graph` | `kernel/tests.rs` `a_boarding_rides_at_least_one_stop` |
| M113 | Riders stay aboard through a continuing line end or around a circle without changing, counting the time stopped. | T-6632, T-798 | `kernel/search.rs` `build_graph` | `kernel/tests.rs` `split_line_rides_through_carry_on_end` |
| M114 | Riders never change directly back toward the previous stop, onto the same line toward its next stop or onto another train sharing the last hop's service. | Anita T-575, T-4064 | `kernel/search.rs` `Bar` | `kernel/tests.rs` `lines_on_one_track_and_stops_are_evenly_spaced` |
| M115 | At a repeated stop riders can change onto the same line toward other stops. | Anita T-1268 | `kernel/search.rs` `Bar` | `kernel/tests.rs` `a_lollipop_line_changes_onto_itself_at_its_junction` |
| M116 | After walking to another stop of the same line, riders can reboard only away from the part already ridden. | Anita T-3295 | `kernel/search.rs` `walk_ban` | `kernel/tests.rs` `a_walk_off_a_line_never_rides_it_back`, `a_line_bent_back_near_itself_is_changed_onto_across_the_bend` |
| M117 | First boarding and final disembarking each cost 2 minutes on trains and trams at all levels except street tram stops, 1 minute on cable cars, and zero on other modes. | Anita T-4041, T-8499 | `kernel.rs` `ends_min` | `kernel/tests.rs` `a_train_trip_pays_its_way_in_and_out`, `a_cabin_every_twelve_seconds` |

#### Service and waits

| # | Rule | Source | Code | Check |
|---|---|---|---|---|
| M118 | An ordinary ride and wait count minute for minute, with one line's average wait half the gap between departures. | Anita T-585 | `kernel/search.rs` `board_cost` | `kernel/tests.rs` `a_change_costs_fixed_minutes_and_the_walk_between_platforms` |
| M211 | The time a train stands at a stop beyond its type's normal stop is paid only by the riders who stay aboard. Riders boarding there pay their wait and the normal stop. | T-8680 | `app/src/workers/demandPack.ts` `packService`; `kernel/search.rs` `service_graph`, `RnStep::stay` | `kernel/tests/stop_fares.rs` `a_long_stop_costs_only_those_staying_aboard` |
| M119 | A waiting room, station building or bus station makes each minute waiting for service count as 0.8. | T-1281, T-4012 | `kernel/subzones.rs` `wait_factor` | `kernel/tests.rs` `a_waiting_room_shortens_perceived_waits_and_a_park_and_ride_rides`, `a_change_in_a_station_building_counts_less`; `api/tram_tests.rs` `a_brt_station_takes_a_tram_stops_slot_and_a_waiting_rooms_wait` |
| M120 | Each minute aboard a bus counts as 1.1 and the gap used for choosing buses is at least 4 minutes. | Anita T-4224 | `network.rs` `BUS_RIDE_WEIGHT`, `BUS_MIN_WAIT_MIN` | none yet |
| M121 | With independent lines, 75% take the one getting them there first and the rest the first departure still able to meet the best guaranteed arrival. | Anita T-4041 | `kernel/search.rs` `FIRST_ARRIVAL_SHARE`, `pool_cost` | `kernel/tests.rs` `riders_take_the_line_that_gets_them_there_first` |
| M122 | Train and tram runs between the same two successive platforms within 30 seconds of the fastest form one service for riders disembarking together after equally many stops. | Anita T-4050 | `kernel/search.rs` `even_classes`, `merge_even` | `kernel/tests.rs` `lines_on_one_track_and_stops_are_evenly_spaced` |
| M123 | Within that service riders split by trains per hour, taking dearer trains less often as their extra cost overtakes the wait saved. | Anita T-4250 | `kernel/search.rs` `merge_even` | `kernel/tests.rs` `a_dearer_line_on_one_track_fades_out` |
| M124 | For shared service the average wait is the sum of squared departure gaps divided by twice their sum. | Anita T-4514 | `sim/src/track/span/gaps.rs` `real_wait` | `sim/src/track/span/gaps/tests.rs` `the_wait_is_the_real_gaps`; `kernel/tests.rs` `a_shared_stretch_waits_by_its_real_gaps` |
| M125 | A timetable shift changing that wait by more than 5 seconds since the last calculation triggers another. | T-4514 | `sim/src/track/span/gaps.rs` `MOVE_S` | `sim/src/track/span/gaps/tests.rs` `a_nudge_moves_the_wait_and_only_past_5_s_counts` |
| M126 | People tolerate gaps in service from 30 minutes to 6 hours, with equal shares for equal ratios of waiting times. | Anita T-842 | `sim/src/track/span.rs` `TOL_MIN_S`, `TOL_MAX_S` | `sim/src/track/span.rs` `the_tolerance_ramps_from_half_an_hour_to_six` |
| M127 | Boarding adds −ln(f) / 0.10 minutes for the fraction f with service soon enough, with no boarding at zero. | T-842 | `kernel/search.rs` `rn_span` | `api/tests.rs` `the_service_span_prices_stops_with_no_train_due` |
| M128 | A stop restricted to boarding or disembarking permits only that action, and a passed stop permits neither. | T-3332, T-4013 | `sim/src/shared/mod.rs` `stop_span` | `kernel/tests.rs` `a_passed_stop_boards_and_alights_nobody`, `a_boarding_only_stop_lets_nobody_off` |
| M129 | Ferry fans make up 15% of local outings except airport and medical trips, which have 7.5% like commutes. | Anita T-3892 | `purpose.rs` `fan_share` | `everyday/tests.rs` `ferry_fans_ride_every_purpose`; `api/tests.rs` `commute_fans_are_the_mix_of_two_choices` |
| M130 | Fans count each minute aboard one chosen ferry as 0.1, with ordinary prices and waits. | Anita T-2196 | `kernel/fans.rs` `FAN_RIDE_W` | `everyday/assign.rs` `stop_fares_on_fans_sailings` |

### Capacity and crowding

| # | Rule | Source | Code | Check |
|---|---|---|---|---|
| M131 | An ordinary train car carries 150 riders at rated load and 225 at crush, a metro or rubber-tyred car 160 and 240, and a Standard bus 70 at crush. | Anita T-2186, T-5950, T-8014 | `sim/src/shared/mod.rs` `RATED_PER_CAR`, `CRUSH_PER_CAR`, `BUS_CRUSH`, `sim/src/track/params.rs` `TRAIN`, `METRO`, `RUBBER_TYRED` | none yet |
| M132 | A tram section counts as three quarters of a metro car for seats, rated load and crush. | T-2926 | `sim/src/track/params.rs` `TRAM` | `sim/src/track/boarding/tests.rs` `an_overloaded_line_leaves_people_behind_and_the_queue_clears` |
| M133 | Small, Medium and Large boats carry one, two and eight metro cars' worth of riders respectively. | T-3892 | `sim/src/track/params.rs` `TRAIN_TYPES` | `sim/src/track/wasm/tests/fleet_tests.rs` `t7691_type_rows_hold_todays_values` |
| M134 | A cable car cabin seats ten, its rated load and limit, so crowding adds only a wait for room. | vehicle design | `sim/src/track/params.rs` `CABIN` | `kernel/tests.rs` `a_cabin_every_twelve_seconds` |
| M135 | Crowding starts at the greater of seats and 70% of rated load, measured in the busiest hour. | Anita T-710 | `kernel.rs` `crowd_start` | `kernel/tests.rs` `crowding_starts_near_full` |
| M136 | Above that point each ride minute costs 1 + x(1 + x) minutes, with x the fraction from there to rated load, continuing past 1. | Anita T-710 | `kernel/assign.rs` `crowd_factors` | `kernel/tests.rs` `crowding_starts_near_full` |
| M137 | Bus crowding starts at the greater of seats and 85% of rated load, with x rising by 1 per further 30% of rated load. | T-2922 | `network.rs` `BUS_CROWD_START` | none yet |
| M138 | Riders reconsider their trips for up to three rounds as crowded rides and full trains make other ways more attractive. | T-022 | `app/src/workers/demandLoadModel.ts` `ROUNDS` | none yet |
| M139 | A period settles when changes in segment loads total less than 3% of the previous total. | T-434 | `kernel/stalls.rs` `settled` | `kernel/tests.rs` `crowding_rounds_stop_once_settled` |
| M140 | Full trains add their average extra wait at boarding, up to 60 minutes. | T-188 | `kernel/stalls.rs` `LEFT_WAIT_CAP_MIN`, `left_behind` | `api/tests.rs` `left_behind_waits_grow_with_the_overload` |
| M141 | People join the queue only up to this train's remaining room plus the same room on trains due within 30 minutes. | Anita T-1255 | `sim/src/shared/mod.rs` `WAIT_FOR_ROOM_S` | `api/tests.rs` `riders_are_held_to_the_trains_room` |
| M142 | Riders aboard keep their places and each vehicle takes waiting riders up to crush at the actual scheduled frequency. | T-5901 | `kernel/stalls.rs` `capacity_fit` | `kernel/tests.rs` `a_frequent_bus_is_held_to_its_own_room`; `api/tests.rs` `riders_are_held_to_the_trains_room` |
| M143 | Those turned away drive or walk in the usual proportions where possible, and rides before a refused change still count. | Anita T-1070 | `kernel/stalls.rs` `cap_loads` | none yet |

### Between cities

The market covers longer trips and the commutes and outings that cross zones. For the latter, start with M8–M10,
M23 and local mode choice, then apply M165–M172, M191 and M203–M210 where relevant. A closed
border has a zero starting factor for local trips. For longer trips the directed factors
apply before the two directions are averaged.

| # | Rule | Source | Code | Check |
|---|---|---|---|---|
| M144 | The game counts longer trips by all modes before the network earns its share. | T-377 | `intercity/market.rs` `eachway_with`, `intercity/api.rs` `solved_pairs`, `intercity/pass.rs` `pass_window` | `intercity/tests.rs` `bare_figures_are_the_solved_ones_with_no_rail` |
| M145 | Measure between market squares within a place or when place centres are under 250 km apart, otherwise between place centres. | T-377 | `intercity/market.rs` `both_ways`, `pipeline/market_zones.py` `registry_rule` | `intercity/tests.rs` `world_rows_add_up_and_open_as_the_game_opens_them` |
| M146 | Each way gets the average of the two directed trip counts before calendar changes. | T-377 | `intercity/market.rs` `eachway` | `intercity/tests.rs` `intercity_prunes_symmetric_pairs_after_averaging` |
| M147 | Longer trips build up linearly from zero at 25 km to full strength at 50 km. | NHTS 2017 | `intercity.rs` `ground`, `pipeline/longhaul.json` `onset_km` | none yet |
| M148 | For the income factor, take national output per person at purchasing power parity relative to the US, clamp to 2–100%, then raise to 0.7. | World Bank, T-376 | `pipeline/world_field.py` `floor_income`, `pipeline/market_zones.py` `far_rate`, `pipeline/longhaul.json` `eps` | `intercity/tests.rs` `pipeline_longhaul_and_borders_json_zero_drift_and_fi_ru_closed`, `pipeline/test_market_zones.py` `test_income_floor_before_aggregation` |
| M149 | Nearby trips start at 0.107 per person times the income factor (before M45 applies the weekday factor of 1.061), with destination weight falling as distance to the power −2.37. | NHTS, T-7600 | `intercity.rs` `ground`, `intercity/build.rs` `build_for`, `pipeline/longhaul.json` `R` and `A` | none yet |
| M150 | Residents plus twice the jobs divide each place’s income-weighted population among destinations before visitor extras. | T-377 | `intercity/build.rs` `build_for` | none yet |
| M151 | From 300 to 700 km, nearby trips fade as faraway trips rise, without sending lost nearby trips elsewhere. | T-6732 | `intercity.rs` `tail_on`, `pipeline/longhaul.json` `tail_onset_km` | `pipeline/test_border_fit.py` `test_ground_trips_stop_where_the_far_part_takes_over` |
| M152 | Domestic nearby trips take a factor of 0.9993 before final tuning. | T-7600 | `pipeline/market_zones.py` `registry_rule`, `pipeline/longhaul.json` `domestic` | `intercity/tests.rs` `domestic_levels_move_only_own_residents_domestic_trips` |
| M153 | Faraway trips start at 0.00551 per person (before M45 applies the weekday factor of 1.061) times the income factor, the share living far away and the origin’s regional adjustment. | T-7600 | `pipeline/market_zones.py` `far_rate`, `pipeline/longhaul.json` `far_w` | `pipeline/test_border_fit.py` `test_a_person_makes_the_pot_times_the_share_who_live_far_away` |
| M154 | Faraway resident draw grows with local population density to the power 0.75 and falls with distance to the power 1.4. | T-7600 | `intercity/build.rs` `build_for`, `pipeline/market_zones.py` `far_curve`, `pipeline/longhaul.json` `TH` | none yet |
| M155 | Richer areas send more faraway travellers, with separate regional income adjustments for domestic and foreign trips. | Regional income surveys | `pipeline/market_zones.py` `income_factors` | `pipeline/test_market_zones.py` `test_income_scales_only_the_far_rate` |
| M156 | In China richer areas also attract more domestic faraway travellers without changing each origin’s total or boosting hotel demand. | T-7789 | `pipeline/market_zones.py` `income_draw`, `pipeline/longhaul.json` `rich_draw` | `pipeline/test_market_zones.py` `test_income_draw_preserves_departures_and_total_draw` |
| M157 | Domestic longer trips get a final 20% increase at every distance. | Anita 12-23, 12-27 | `pipeline/market_zones.py` `domestic_rates`, `pipeline/market_zones.py` `registry_rule`, `pipeline/longhaul.json` `domestic_multiplier` | `pipeline/test_market_zones.py` `test_domestic_multiplier_is_on_domestic_trips_only` |
| M158 | Each direction between two countries has its own longer-trip factor fitted to counts or estimates. | T-6845 | `pipeline/border_fit.py` `targets` and `table`, `pipeline/market_zones.py` `registry_rule`, `intercity.rs` `factors` | `intercity/t4632.rs` `directed_border_numbers_scale_only_their_pair` |
| M159 | Nearby trips abroad start at 30% of travel without borders before applying the directed factor. | Anita 12-25 | `intercity.rs` `factors`, `pipeline/longhaul.json` `near_abroad` | `intercity/t4632.rs` `only_neighbors_abroad_keep_their_border_weight` |
| M160 | Foreign neighbours count at reduced weight when sharing nearby trips, so changing the directed factors leaves domestic trips alone. | T-7797 | `pipeline/market_zones.py` `near_open`, `pipeline/market_zones.py` `border_weights` | `intercity/t4632.rs` `only_neighbors_abroad_keep_their_border_weight` |
| M161 | Faraway trips abroad use the world’s population and divide each country’s draw among its destinations. | T-6730 | `pipeline/market_zones.py` `abroad_rates` | `pipeline/test_market_zones.py` `test_abroad_draw_is_redistributed_and_missing_income_uses_nearest` |
| M162 | A closed border starts with zero longer trips unless a hand-set count overrides it. | T-6845 | `pipeline/border_fit.py` `targets` | `pipeline/test_border_fit.py` `test_a_closed_border_is_0_whatever_the_figures_but_the_hand_tables` |
| M163 | Trips abroad gain 7.527% of any shortfall from borderless travel times the square root of the origin’s capped US-relative income. | Anita 12-23 | `pipeline/border_fit.py` `lift_share` | `pipeline/test_border_fit.py` `test_the_lift_share_by_income` |
| M164 | Trips abroad then get a separate 20% increase. | Anita 12-23 | `pipeline/border_fit.py` `at_level` | `pipeline/test_border_fit.py` `test_nothing_comes_after_the_multiplier` |
| M165 | Divide the sandbox setting by the mean directed factor weighted by trips at factor one to scale longer trips both ways, skipping nonpositive means. | T-4632 | `app/src/game/borderMults.ts` `ratioOf`, `app/src/game/marketRule.ts` `borderShare` | `app/src/game/borderMults.test.ts` `ratioOf` |
| M166 | Below a setting of 1, commutes and outings follow that ratio up to their borderless level. | T-4617 | `app/src/game/borderMults.ts` `ratioOf` | `app/src/game/borderMults.test.ts` `ratioOf` |
| M167 | From 1 up, commutes and outings created at a positive factor reach their borderless level. | T-4683 | `app/src/game/borderMults.ts` `ratioOf` | `app/src/game/borderMults.test.ts` `ratioOf` |
| M168 | Opening a border cannot create commutes or outings where the starting border factor was zero. | T-4632 | `app/src/game/borderMults.ts` `ratioOf`, `cross.rs` `border` | `app/src/game/borderMults.test.ts` `ratioOf` |
| M169 | Each specially listed pair of places uses its own starting factor for the limit. | T-4683 | `app/src/game/borderMults.ts` `ratioOf` | `app/src/game/borderMults.test.ts` `ratioOf` |
| M170 | Listed employment centres draw cross-border workers toward published targets from within 150 km without the usual border reduction. | T-4053, T-7559 | `border_slice.rs` `place_border_slices`, `joint_solve.rs` `solve` | `border_slice.rs` `synthetic_hub_inflow_hits_target_and_conserves_workers` |
| M171 | Together these centres take at most half of any supplying square’s workers. | T-4053 | `border_slice.rs` `water_fill`, `pipeline/net_commuting.json` `max_feeder_share` | `border_slice.rs` `cumulative_half_cap_holds_across_two_hubs_sharing_feeder` |
| M172 | By default 1% of workers seek jobs over 50 and up to 150 km away using their home area’s commute rule. | Anita 10-23 | `joint_solve.rs` `LONG_SHARE` | none yet |
| M173 | Each surplus hotel room counts like 50 extra nearby residents and 100 faraway residents, weighted by the domestic guest share. | T-6846 | `pipeline/holiday_places.py` `extras` | `pipeline/test_holidays.py` `test_only_rooms_over_the_usual_number_count` |
| M174 | For visitors from abroad, each surplus room counts like 100 residents times the foreign guest share. | T-6730 | `pipeline/holiday_places.py` `abroad` | none yet |
| M175 | Listed domestic faraway draws and foreign destination shares move 70% from room estimates toward listed figures. | T-6846, T-6730 | `pipeline/market_zones.py` `abroad_rates`, `pipeline/holiday_places.py` `extras`, `pipeline/longhaul.json` `list_strength` | `pipeline/test_holidays.py` `test_a_listed_place_goes_70_percent_faraway_and_the_whole_way_nearby`, `pipeline/test_market_zones.py` `test_abroad_draw_is_redistributed_and_missing_income_uses_nearest` |
| M176 | Nearby draws use the full listed figures of 6.3 million for Jeju and 900,000 for Dalmatia. | Visitor counts | `pipeline/holiday_places.py` `extras`, `pipeline/holiday_places.csv` `nearby` | `pipeline/test_holidays.py` `test_a_listed_place_goes_70_percent_faraway_and_the_whole_way_nearby` |
| M177 | Japan’s 79 listed resort towns count 13 extra nearby residents per average daily visit. | Prefectural surveys, T-3280 | `pipeline/holiday_places.csv` `nearby` | none yet |
| M178 | Resort visitors spread by rooms within 5 km of each listed point, falling back to the point itself. | T-6846 | `pipeline/holiday_places.py` `_part`, `pipeline/holiday_places.csv` `km` | `pipeline/test_holidays.py` `test_a_towns_hotels_leave_only_the_nearby_count`, `test_a_listed_place_goes_70_percent_faraway_and_the_whole_way_nearby` |
| M179 | Within a market square with hotels, the nearby visitor fraction of all longer arrivals goes to rooms regardless of trip label. | T-7840 | `intercity/market.rs` `arriving`, `intercity/build.rs` `build_for` | `intercity/tests.rs` `holiday_visitors_arrive_at_the_hotels` |
| M180 | Holidays include all visitor extras plus 25% of other domestic longer trips and 40% abroad, changing labels only. | T-7842 | `intercity/market.rs` `holiday_share`, `purpose.rs` `HOLIDAY_B` | `intercity/t7842.rs` `a_ways_holiday_share_runs_from_b_to_one` |
| M181 | Touristiness rises logarithmically from zero at 3 annual visits per resident to full at 30, counting attractions and listed resort visits. | T-1374 | `intercity/costs.rs` `touristy`, `intercity/market.rs` `set_tourism` | `intercity/tests.rs` `rush_days_lean_towards_touristy_zones` |
| M182 | Going out, trips toward the smaller place increase by 40% times the difference in sizes divided by their sum. | Anita, T-1373 | `intercity/market.rs` `lean` | none yet |
| M183 | Size is population times the square root of residents per 6 km square. | Anita, T-1373 | `intercity/costs.rs` `lean_size` | none yet |
| M184 | Going out adds 50% times the destination’s advantage in touristiness, with the combined shift capped at 80% either way. | T-1374 | `intercity/market.rs` `rush_lean` | `intercity/tests.rs` `rush_days_lean_towards_touristy_zones` |
| M185 | Coming back reverses the shift between directions, keeping the pair’s total for the rush day unchanged. | T-1373 | `days.rs` `lean_sign`, `intercity/market.rs` `day_weight` | `intercity/tests.rs` `rush_days_lean_towards_smaller_places` |
| M186 | People on longer trips compare transit, driving and flying by inverse eighth powers of perceived costs, without whole-trip walking or the local price cutoff. | Anita 12-07, T-5573 | `intercity.rs` `LONG_POWER`, `intercity.rs` `rail_share` | `intercity/tests.rs` `air_flies_far_pairs_by_place_and_rail_takes_its_share_by_the_curve` |
| M187 | When both alternatives exist, flying competes against driving between places and transit against driving between market squares. | T-378 | `intercity.rs` `alt`, `intercity/market.rs` `corridor_mode_with` | none yet |
| M188 | Between separate lands, travellers keep available flights and otherwise use M72–M73. | T-2216 | `intercity/market.rs` `zone_rule`, `intercity.rs` `bounded` | `intercity/t2216.rs` `island_pairs_ride_by_the_bound_and_every_other_pair_as_before` |
| M189 | Three equal population groups make longer trips in proportion to their relative incomes raised to 0.7. | World Bank, T-1431 | `app/src/game/income.ts` `incomeGroups` | `app/src/game/income.test.ts` `incomeGroups` |
| M190 | Every mode’s dollars count at 40% of the departure country’s fare weight divided by the square root of the group’s relative income. | US DOT, T-1521 | `app/src/game/income.ts` `GROUP_E`, `app/src/game/income.ts` `LONG_TRIP_MONEY` | `app/src/game/income.test.ts` `incomeGroups` |
| M191 | All market trips search routes at 40% of the local fare weight, including commutes and outings. | Anita option A, T-3239 | `app/src/game/income.ts` `marketFareWeight` | `app/src/game/income.test.ts` `marketFareWeight` |
| M192 | A longer drive starts with 15 minutes plus travel at 85 km/h over 1.25 times straight distance. | T-276 | `intercity/costs.rs` `drive_min` | `intercity/costs.rs` `a_longer_trip_costs_what_the_rules_say` |
| M193 | Mapped routes adjust time and road distance separately for places up to 1,500 km apart. | T-279 | `pipeline/market_drives.py` `MAX_KM`, `intercity/market.rs` `zone_ratios` | none yet |
| M194 | Two occupants split destination parking, ferry and crossing fares, and running costs at the two countries’ average fuel and distance toll rate, with no ownership charge. | NHTS, T-1521 | `intercity/costs.rs` `LONG_OCCUPANCY`, `routed_car` and `crossing_cost`, `intercity/drives.rs` `ferry_cost`, `intercity.rs` `pair_ways` | `intercity/costs.rs` `a_longer_trip_costs_what_the_rules_say`, `intercity/tests.rs` `a_rows_car_cost_sets_the_pairs` |
| M195 | A mapped car ferry adds 90 minutes plus sailing at 30 km/h and costs $80 plus $0.50 per km per car. | Anita 11-04, T-2424 | `intercity/drives.rs` `ferry_cost` | `intercity/costs.rs` `a_longer_trip_costs_what_the_rules_say` |
| M196 | Driving between Great Britain (excluding Northern Ireland) and elsewhere adds 60 minutes and $150 per car. | T-712 | `intercity/costs.rs` `CHANNEL` and `crossing_cost` | `intercity/costs.rs` `a_longer_trip_costs_what_the_rules_say` |
| M197 | Driving between Hokkaido (Japan north of 41.4°) and elsewhere adds 240 minutes and $170 per car. | T-712 | `intercity/costs.rs` `TSUGARU` and `crossing_cost` | `intercity/costs.rs` `a_longer_trip_costs_what_the_rules_say` |
| M198 | Flying requires airports at both ends and place centres at least 250 km apart. | T-378 | `intercity.rs` `pair_ways`, `intercity.rs` `pair_trip_rule` | `intercity/tests.rs` `air_flies_far_pairs_by_place_and_rail_takes_its_share_by_the_curve` |
| M199 | The fastest airport combination adds both drives, 135 terminal minutes, 25 waiting and 30 minutes plus flying at 750 km/h. | T-378, T-1564, T-1430 | `intercity/costs.rs` `air_cost` | `intercity/costs.rs` `a_longer_trip_costs_what_the_rules_say` |
| M200 | An indirect flight adds 60 minutes. | T-378 | `intercity/costs.rs` `AIR_NO_DIRECT_MIN` | `intercity/costs.rs` `a_longer_trip_costs_what_the_rules_say` |
| M201 | Flying costs $100 plus $0.05 per kilometre between place centres worldwide. | T-1521 | `intercity/costs.rs` `AIR_FARE_USD` and `AIR_USD_PER_KM` | `intercity/costs.rs` `a_longer_trip_costs_what_the_rules_say` |
| M202 | On longer trips the first wait takes the least of half the departure gap, 5 minutes plus one sixth of it, and 30 minutes. | Anita, T-1430 | `kernel/search.rs` `planned_board_cost` | `kernel/tests.rs` `an_inter_city_start_waits_the_planned_wait` |
| M203 | Only the first boarding of a longer trip uses the planned wait without a service tolerance penalty, while changes, commutes and outings use ordinary waits. | T-1430, T-4041 | `kernel/search.rs` `planned_board_cost`, `intercity/pass.rs` `pass_window` | `kernel/tests.rs` `an_inter_city_start_waits_the_planned_wait` |
| M204 | Across zones, commutes and outings use local walking and transit shares without rejecting slower station pairs or favouring ferries. | T-4721, T-918 | `intercity/costs.rs` `rail_share` | `intercity/tests.rs` `outings_across_a_line_choose_as_commutes_do` |
| M205 | These drives use local street speeds over 1.25 times straight distance adjusted by routed road length, with average destination parking and crossing charges but no home parking (M81). | T-4721 | `intercity/costs.rs` `LineTrip::new` and `local_drive`, `intercity/build.rs` `zone_streets` | `intercity/tests.rs` `commutes_and_outings_across_a_zone_line_take_the_local_car` |
| M206 | Commutes and outings allow station rides only at home from 5 km, while longer trips allow drop-offs at the far end too. | T-373 | `kernel.rs` `ride_min_km`, `intercity/costs.rs` `LineTrip`, `intercity/setup.rs` `set_access` | none yet |
| M207 | Each end keeps up to eight stations, starting with the six strongest and reserving two for the longest uncovered train lines. | T-6875 | `intercity/api.rs` `access_list` | `intercity/tests.rs` `access_lists_keep_a_station_per_line` |
| M208 | For station rides within 15 km, keep the four cheapest lines and reserve two more slots for the longest uncovered train lines. | T-6875 | `kernel/subzones.rs` `access_options`, `kernel.rs` `ride_max_m` | `intercity/tests.rs` `rides_keep_a_line_past_the_cheapest` |
| M209 | Only lines running trains qualify for reserved places, and ordinary ranking fills unused places. | T-6875 | `kernel/subzones.rs` `LineSlots` | `intercity/tests.rs` `access_lists_keep_a_station_per_line` |
| M210 | Beyond 60 perceived driving minutes, multiply the unsoftened station choice scale (0.33 per minute from 12 km) by the square root of 60 over driving minutes. | T-710, T-495 | `kernel.rs` `band_unsoftened`, `kernel.rs` `soften` | `kernel/tests.rs` `station_choice_scale_follows_the_trip_length` |

## Part C: Keeping the table

- **Rows change only with behaviour.** Bug fixes match an existing row and leave this page alone.
- **Row numbers stay.** A new row takes the next number, and a dropped row's is never used again.
- **What nothing tests.** `node trainworld/checks/demand-rules.mjs` counts the rows a test names, only code names or nothing names, and lists names and
  numbers that lead nowhere. It is a list to look at, not a gate.

## Part D: The other demand docs

| File | Holds |
|---|---|
| [demand-runtime.md](demand-runtime.md) | Cells, calendar, workers, clusters, gravity, access, search, fares, choice and loading |
| [demand-market.md](demand-market.md) | Longer trips in the sim: the world market, a superholiday's lean, the holiday share |
| [demand-views.md](demand-views.md) | Loads by purpose, transfers, the trip explorer |
| [country-data.md](country-data.md) | How tier 0 and each country's own inputs become demand packs |
| [Worldwide checks](../notes/demand-checks.md) | Evidence by rule, including [longer trips](../notes/demand-checks.md#between-cities) |
| [zones.md](zones.md) | Commutes and outings across a zone line |
| [data-register.md](data-register.md) | Which data each country uses |
| [../notes/demand-measurements.md](../notes/demand-measurements.md) | Measured costs and accuracy, numbers only |

In plain words, with figures filled in from the code: `wiki/index.md` "People and their trips".
