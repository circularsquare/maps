# Checking demand around the world

Use the [rule numbers](../docs/demand-rules.md) to find what could go wrong in another city.
Keep the evidence and a way to check each change here. Real cities are loose checks. Aim for
Anita's two ceiling tests. See [measurements](demand-measurements.md), [country inputs](../docs/country-data.md),
the [data register](../docs/data-register.md) and [Between cities](#between-cities) for longer trips.

## Homes and commutes

- **M2–M5.** A register may leave prisoners at home or move them to the institution. Population grids
  inherit that choice. Check census definitions, small-area institutional counts and a large prison's
  grid population against capacity. Where types are missing try OSM prison and nursing-home outlines
  and capacities. Family care and low incarceration reduce the effect. See T-234.
- **M1, M6–M7.** Compare reach against observed flows between packs. Registers can put scattered jobs
  at headquarters. Building volume can exaggerate differences between neighbouring towns and draw
  workers implausibly far. Check jobs at the pull cap (`gravity.pull.held`), especially outside sparse
  proxy areas and islands. Compare census commutes over 50 km with both layers together. Commuter
  belts may exceed the fixed long share, remote areas fall short. Crossing a prefecture (Japan's
  1.6%) is only a proxy for distance. See T-043 and T-1000.
- **M8–M11.** Look for barriers in regional flows, including city-states like Berlin and Vienna.
  Check the survey share below 500 m and whether mode totals omit short walks by time or distance.

## Everyday trips

- **M12–M14, M20.** Compare survey rates and rail shares by purpose. Check ages, weekdays, chains,
  short walks and medical coding. A median dominated by richer countries may overshoot Lagos or
  Mumbai. Check the fraction under 2 km (roughly half in New York and London), especially in
  car-built suburbs. Survey means vary more. See T-509 and T-637.
- **M15–M17, M21.** Suppression, rounding, wholesale or head offices in retail, proxy jobs and uneven
  mapping can all distort destinations. Compare shopping by zone with São Paulo OD 2017. Squaring
  attraction magnifies false centres, while many weak centres disperse the tail. Inspect the leading
  zones and compare the survey share beyond 5 km (T-1092). US ATUS 2023 puts only 23% of leisure
  outings in others' homes. Check elsewhere allowing for neighbourhood leisure missing from job counts.
- **M18–M19.** Compare outdoor shares across climates, cultures and seasons using location diaries
  such as HETUS. Check local OSM park, common and recreation tags and translations of English
  reserve names. Dense cities saturate the population weight quickly. Test size and surrounding
  population against ticket or mobile counts in one city per country (T-196).

## Schools, airports, medical visits and attractions

- **M24–M25.** Compare school registers with estimated OSM enrolment where US NCES and IPEDS
  stop. Check unusually large campuses for noisy origins as the sample limit covers a wider area
  (Runtime “Which packs a worker holds”).
- **M22–M23, M26–M29.** OurAirports alone cannot supply traffic. Check staffing against published
  counts (roughly 500–1,300 per million passengers). The reach ramp rests on UK CAA 2023, where
  few airports serve many people. Even Birmingham at 12 million drew about 10% from 80–150 km.
  Compare terminating passengers' origins by distance at Logan or Incheon (T-3502).
- **M30.** Floor area barely beats equal hospital sizes (T-387). Point hospitals range from small
  private facilities in Mumbai and Lagos to major New York hospitals. National rates age and miss
  regional referral centres. Compare beds by hospital with a register such as Brazil's CNES.
- **M31–M38.** Check top draws against tourism board visits. Sparse Wikipedia editions hide places,
  international fame inflates others and a count may cover a whole institution or exceed the usable
  limit. China and Korea rely on just 18 and seven observations. Local caps can halve remote resort
  visits. Domestic travel varies with wealth, tourists cross borders and leisure jobs imperfectly
  locate hotels. Check staff cutoffs beyond Disneyland and the Met (T-1935, T-263).

## Calendar

- **M39–M49, M54.** Compare hourly departures and national surveys by day and purpose with US
  profiles. Allow for siestas, school hours and late evenings. England's NTS 0504b agrees broadly on
  weekend totals. Check legal weekends against six-day work, Saturday school and Sunday shop closures.
  Weekday route choices matter most on very crowded networks. Separate clustered holidays.
- **M50–M53.** Compare the holiday list and rail counts over long breaks. Migrant cities can empty
  far more than at US Thanksgiving. Check direction against birthplace by province of residence.
  Migration history can outweigh distance and city size. Compare tourist zones with official
  destinations, especially where Wikipedia misses readers, beaches, ski resorts and lakes (T-1373, T-1374).

## Mode choice

- **M55–M60.** A ratio can undervalue half an hour saved on a three-hour trip. Compare rail shares by
  length. Slow drives also affect walk sensitivity (UK WebTAG damping). Habit and bus competition
  may depress predicted rail use in Japan or inflate it in London. Check real station entries and
  census shares by area before considering a local factor (T-495, T-636, T-918).
- **M61–M65, M70.** Compare walk shares by distance and census walks to work across climates,
  street designs, safety and ages. Try short refused trips in the explorer. Cycling or a short bus
  may beat the assumed walk. Motorways, yards, gates, hills and stairs can obstruct just one side.
  Probe crossings as in T-275 with `pack_walk --probe`. Water sources vary, bridge foot tags can
  omit paths on trunk roads, bridges can falsely connect islands and pedestrian ferries are missing.

### Islands no road reaches

**M71–M73.** Check population off the main land part against known car-free islands. Road ferries
in Scandinavia, the Philippines and Indonesia can keep a car option that the model removes.
Private bridges and tracks over dams can falsely connect land. Compare strait trips with ferry
counts. Gravity ignores water and Vashon drew about three times its ferry's riders (T-2207, T-2214,
T-2216). Check market ferry tags separately.

### Driving and parking

- **M55, M74–M77, M81.** Density misses income, ownership, bicycles, motorbike taxis and minibuses.
  Compare core and suburban census shares. New York's fit can miss motorway detours, old grids,
  omitted tracks and thin residential mapping. Check commute-weighted route factors, median road
  snap (US 94–213 m), car commute times and market ferry lines and pairs for missing or misleading
  car tags. Compare 50–130 km door-to-door trips on congested roads, two-lane highways and in wide
  dense cores. Compare published speeds with ceiling `drive` output (T-090, T-295, T-1147).
- **M78–M83.** Compare centre and secondary-centre day prices relative to wages, informal kerb
  spaces and surveys of free workplace parking. Check local cordons such as Stockholm and Singapore
  against coverage. Price slope and free share are the sensitive assumptions.
- **M84.** Check school modes in NHTS or England's NTS. Independent pupils and school buses reduce
  parental driving, as does low car ownership (T-3624). Compare airport train shares with passenger
  surveys that exclude transfers (T-4244, T-8271). Check airports without a direct train too, since
  people can walk to nearby stations. Station counts alone can include staff.

### Access and station choice

- **M85–M86.** Slow rail and long access can make choices too sharp for the actual duration.
  Compare explorer shares on unequal routes and station entries with counts (T-710).
- **M87–M97.** New York access weights can miss bus and shared taxi waits, cheap cycling, unavailable
  cars and fewer lifts for shopping. For longer trips check cheap pickups against rental cars or
  long destination walks. Compare home ride shares (`Subzones::ride`) with Metrolinx or NTS.
  Sparse stations concentrate selected riders on nearer cells more than dense networks do (T-1920).
- **M88, M117, M132.** Compare entrance-to-platform times across depths and lift provision.
  Mixed traffic and unreliable signals make street trams less attractive, while the stop limit
  matters most in tram cities. Check boardings per route-km in Zurich, Melbourne and Toronto.

### Money, waiting and capacity

- **M66–M69.** Compare fares to incomes and survey elasticities. Local trips miss within-country
  inequality and keep car money fixed. Income groups there would take about 2.4 times the solve
  time (T-1431). The income exponent is at the low end of evidence (T-2668).
  Short metro fares vary from half to twice the defaults. Check 50–150 km fares and high-speed
  premiums per km, including low-cost services. A 1.5 premium beside a local line cut fast riders
  to a third in T-3310. For longer trips check surveys by income band. National quintiles mix years
  and urban and rural incomes, and between-country rates may misstate differences within countries.
- **M105, M118–M125.** Check express and local counts where timetables coordinate at junctions or
  riders lack live departures. Check entries on frequent lines. Planned waits at home feel shorter,
  exposed or unreliable waits longer. Studies often weight platform waits at 1.5–2.5 and changes
  at 5–15 minutes including some walking and waiting.
- **M42, M131–M143.** Compare operator crush capacities, peak loads, daily totals and platform
  queues or refusals (London, Hong Kong). Tokyo can reach twice rated load, London nearer 1.3.
  Crowding may hurt from the last seat or much later. Check residual peak changes after assignment
  in Mumbai against a few percent in New York. Local peaks differ from US timing. Riders can shift
  to the shoulders or ride backwards to board upstream. Routine queues, security lines and rare
  missed trains change patience (T-2147, T-1070).

## Network and stations

- **M98–M104.** Large hubs have longer underground links. Separated neighbours may still be walkable.
  Merging loses trips inside a group, especially on short or Auto bus lines (about 1% of riders).
  Dense bus networks exaggerate possible connections at ordinary station spacing.
- **M105–M110.** Compare published platform, passage and single-roof transfer times (TfL, Tokyo,
  Berlin Hbf). Levels, stairs, signage, gates and crowds slow even covered walks. Cutting platform
  walks under a building swung a parallel New York line by 83%. Kerbside changes can be quicker
  than station changes. Bus savings and island platforms are design choices with no separate
  survey target (T-2220, T-3978, T-4079).
- **M95, M119.** Compare nearby stations with and without park and ride, allowing for ownership
  and alternative parking. Shelter matters more in harsh climates.
- **M126–M128.** Compare late evening and night shares on lines ending early. US peak profiles
  and tolerance may miss clock-face, rural, long-distance or after-midnight service where riders
  plan ahead. Relative costs already soften long trips' penalties.
- **M89, M120.** Compare bus riders per route-km on similar networks. Traffic can erase assumed
  bus-lane speeds, informal or separate fares weaken feeders, and car ownership and block size
  change how far people walk to buses.
- **M129–M130, M133.** Compare weekday harbour riders at similar headways and Sunday against weekday.
  Free, separate and integrated fares coexist, vessels vary enormously and the model keeps a water
  walk alongside the boat. Sightseeing can outweigh a direct train, a plain shuttle may attract few
  fans and a circular cruise may serve no destination.

## Between cities

- **M144–M164.** Domestic levels fit national surveys at 100–300 and over 300 km
  (T-7600). Compare both bands again and check each direction against border counts in
  the [data register](../docs/data-register.md). One factor per direction can leave
  neighbouring large cities low. Differences between Kontur and pack census populations
  shift nearby pairs even after jobs redistribute destinations within a pack.
- **M9–M10, M170–M172.** Compare Basel, Geneva and Luxembourg with published cross-border
  worker totals. Isolated cities 50–150 km apart can exchange no commuters without a chain
  joining their packs. Check census flows between packs. Tiny units like French communes
  and Japanese municipalities need coarser statistical groups.
- **M173–M181.** OSM coverage varies. Japanese prefectures may count a person twice for
  two visits. Compare station riders on a drawn line at Hakone-Yumoto and Atami.
- **M186.** Anita chose the power on 2026-12-07 after comparing powers 3–10 on ten
  published corridors (notes/T-5573-stage1.md). Lower powers gave flights too much of
  New York–Washington. Each trial used a lone line. Even at 120 km/h no power took
  New York–Philadelphia much past 40% between station areas given access, wait and fare.
  Repeat on real networks and compare two lengths per country with MLIT's Inter-Regional
  Travel Survey, Eurostat or NEC FUTURE to check both level and slope.
- **M188.** See [Islands no road reaches](#islands-no-road-reaches). No car ferry links
  separate landmasses. No flights within a place (Naha–Ishigaki needs a boat), coach,
  induced travel or congestion on routed drives.
- **M189–M191.** US DOT 2016 guidance valued an hour at $14.10 locally, $20.40 intercity by
  road and $47.20 by air or high-speed rail. Examples recorded before 2026-12-29 (T-1431,
  T-3239, not recalculated) put the poorest third at 0.35–0.49 of mean income and richest
  at 1.6–1.9. A local curve dollar cost 51 perceived minutes in Indian units, 4.38 in a US
  start and 6.96 in a Japan start after dividing by the start country's scale. The groups'
  trip-weighted factor was about 0.40, the rationale for sharing route search. Check
  choices between slow and high-speed lines, especially for cross-zone commuters.
- **M192–M197.** Check pump prices (one day's snapshot) and national toll estimates
  (sample routes). Speeds, occupancy and ownership differ. GRIP4's 2018 release misses
  newer motorways and free flow runs 10–13% fast in dense corridors. Compare drives
  between major places with OSRM. Øresund, Great Belt and Honshu–Shikoku have no separate
  crossing fee. New rail tunnels carrying no cars need manual treatment like the Channel
  and Tsugaru. Slow water across gaps up to 24 km can beat short ferries (roughly under
  21 km), and the road around Kii Channel or Ise Bay can win.
- **M198–M201.** One economy fare keeps prices predictable (Anita). Starting rail fares
  undercut real long-distance trains, so raising fares brings aircraft into contention.
  US fares can be twice Japan's or Europe's, India has low-cost flights and some routes
  receive subsidies. US security can take longer than in Japan. Check the passenger
  threshold and air versus rail shares on major corridors with MLIT, Eurostat air O-D
  counts and DB1B.
- **M202–M203.** Anita accepted a two-hour gap (T-1411). That gives 25 minutes at entry,
  versus 15 hourly. Booking days ahead, daily trains and unreliable service can make
  even the cap optimistic. Check published shares with gaps of two hours or more.
- **M204–M206.** Compare walking into a zone against census commutes. Mixed lengths
  collapse into one walk and straight paths can cross barriers and water in the Pearl
  River delta. Where the factor is positive, even a strait can admit outings. Check
  Guangzhou–Foshan, where about 25–30% of arrivals within 3 km came across the line
  (T-1163).
- **M207–M210.** Separate termini in London or Paris can crowd out a shorter ferry or
  regional line. Compare the explorer's served share on major pairs with the share in
  station reach. Sampling (T-780, T-2641) moved rural Japanese stations by about a
  quarter of market riders and some lines of 1,000–3,000 daily riders by 2–5%.
