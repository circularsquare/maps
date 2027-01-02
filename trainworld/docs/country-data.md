# Country data for demand packs

See the [data register](data-register.md) for sources and [Adding a country](adding-a-country.md) for the build steps.
Every country takes its national commute reach ([Commuting](data-register.md#commuting)).
See [Gravity between zones](demand-runtime.md#gravity-between-zones) and the [worldwide checks](../notes/demand-checks.md).

## Tier 0

The adapter for countries with no small-area census inputs, with a country's own inputs in place
of its proxies where it has them. See `pipeline/tier0.py`.

### Population

- **Population** is GHSL GHS-POP (100 m) scaled to district totals; areas built up after the GHSL
  epoch come out short, so use the latest epoch and the
  newest district totals for fast-growing cities. GHS-POP spreads each of GHSL's own census units
  over its residential volume (GHS-BUILT-V total less NRES), so people per residential m³ is flat
  inside a unit and steps at its edge where those units are old and coarse (China). Each
  100 m pixel's people per residential m³ is held within 2x of its neighbourhood's (a 2 km
  Gaussian; `POP_BOUND`, `POP_BOUND_SIGMA_M`), then the people are scaled back to GHS-POP's
  total over the pack; a pixel with no residential volume keeps GHS-POP's figure. Where GHSL's
  units are sound this moves almost nothing (notes/T-1150.md). A country's census by small area is
  spread by this bounded figure too. A cell centred on the sea just off the outline (stilt villages,
  a shore clipped tighter than GHSL's coast) gives its people and building volumes to the nearest
  cell centred on land when that one is in the pack and within 1 km (`GATHER_KM`).
  Packs with unbounded GHS-POP keep it until their `<id>.tier0_signals.npz` is deleted and the pack rebuilt.
- **Population by small area**: GHSL scaled to district totals is already close at the game's
  2 km scale (London against Census 2021 by LSOA), so finer census counts (tier0's `population`
  hook) matter little for commuting. **District totals matter in old dense centres**.

### Work from home

One worldwide rule: commuters are jobs x (1 - the pack's share) at both
ends, the national share stored once per country in `pipeline/work_from_home.json` and read by `work_from_home.share`
for the build and every re-solve alike. Order: a local figure in the config (`wfh`: each planned US row's ACS 2019-23 over
its counties, Sao Paulo's OD 2017, Mumbai's B-28) wins; else the country's entry, at most 0.20; else 0.
Hand-built US packs use ACS by tract and industry. See also [Canada](#canada) and [Japan](#japan).
An entry is Eurostat LFS lfsa_ehomp, 2025, employed 15-64, as days at home: 0.6 x "usually" + 0.2 x
"sometimes" (judgements), for 34 European countries and Turkey (France 0.115, Germany 0.101, Italy 0.027,
Netherlands 0.150, Finland 0.165, Turkey 0.033); Britain from ONS 2022-23 (0.27, capped to 0.20);
New Zealand 0.177 (census 2023) and Brazil 0.079 (PNAD 2024). The cap holds the table only: a
local figure above it stays. Canada's plan rows and Australia have 0 (their 2021 censuses were in lockdown).

**Farm and family workers**: for a country listed in `borders.json` `vulnerable_at_home`, that
fraction (0.5) of ILO's vulnerable employment share (own-account and family workers, World Bank SL.EMP.VULN.ZS)
works where it lives and is added to the share. Its farm workers go by where
rural people live, the rest (shopkeepers, traders, drivers) evenly: with farm = the farm share of
jobs (World Bank SL.AGR.EMPL.ZS), at most the vulnerable share, a pack takes fraction x (farm x its rural share / the
country's + vulnerable - farm), so the country's total stays fraction x vulnerable.
Every farm worker counts as vulnerable, a simplification; with no farm figure all of it is even.

Rural is by a density cut per country: over the res-8 cells (about 0.74 km2) of its built
packs that take the share, the least dense are rural until they hold its rural share (World Bank SP.RUR.TOTL.ZS,
each country's own definition), a cell at the cut in part.
One fixed cut fails where villages are dense (Bangladesh, Java, Bihar). A country with no rural
figure takes the figure evenly, as does a country's first build. A pack's whole share is at most
0.9 (`MAX_SHARE`; what it cuts off is not given to other packs) and is rounded to 0.001. Per pack, not per cell:
a solved pack is put at its share by one factor. Their other trips stay (errand and leisure places are sized by
jobs, not commuters). A local figure counts every worker
who does not travel, so it takes none on top. A country is added when its next solve is prepared.
A pack takes the share, or a change to its rule, at its next re-solve (`work_from_home.py`, [world-run.md](world-run.md));
where every pack of a country has one share, that leaves its distance shares as they were.

### Jobs

- **Jobs** are a proxy: population x the World Bank employment rate, spread 30% by GHSL
  non-residential volume weighted by height^2, 50% by OSM job places, 20% by population
  (the best joint fit on Toronto's census and London's BRES). The height in that weight stops at 40 m (`HEIGHT_CAP_M`):
  above it a cell's weight grows with its volume alone, since GHSL's mean height on a
  100 m pixel with one tower or hangar on little floor (Berlin's Treptowers, 70 m) otherwise gave
  that cell a city's share. OSM industrial, commercial and retail land counts one job
  place per 5,000 m², one area's weight capped at 1 km² (`land_cap_km2`) and spread over a 0.003
  degree (~330 m) grid inside it (`land_spread_deg`), in every build; a config may set
  either to 0 or another value. Industrial land (`landuse=industrial`) counts at a quarter, and so does
  the GHSL non-residential volume on it, by the share of each cell it covers (`INDUSTRIAL_JOBS` 0.25):
  refineries, tank farms and ports drawn one polygon per plant overdrew; the factor applies before the caps,
  and a pack picks it up once its OSM jobs and signal caches are remade.
  Where the jobs come from the proxy alone, one OSM place starts with at most 0.75% of all jobs
  (`PLACE_JOBS_CAP`). Each place then counts **1 + D / 10,000** times as much. D is the first
  blend's jobs per km² nearby, smoothed once with a 2 km Gaussian before the cell cap.
  The OSM part scales back to its share after the place cap. One resolution 9 cell takes at most
  500 x the square root of the jobs in thousands (`CELL_JOBS_K`) through the two building parts.
  The jobs the caps leave over go to the population part. A country with workplace counts by small area (England's
  BRES by LSOA; New Zealand's employees by SA2, with the World Bank's jobs a resident they leave out added by the proxy)
  replaces the total and the proxy only spreads each area's count (tier0's `jobs`
  hook). Why it may not carry over: an old mid-rise centre with a large commuter shed defeats it.
  The total is the residents' rate, so a pack
  that draws commuters from beyond its edge is short. Where much work is informal
  or at home (Mumbai), buildings miss it, so the population share rises: in a planned city it is
  the country's ILO vulnerable employment share held to 0.2-0.5, the other two shares moving with
  it to 0.2 and 0.3 at the top (a national figure with farming in it, so it overstates a
  middle-income city's informal work); where industry is
  large, industrial land overdraws. Check:
  the proxy's core against any published central job count.
- **Where workers live** is population x one rate (no source by residence), so student and
  retiree areas send too many commuters.

### Schools

- **Schools** are OSM sites sized by the square root of site area with pupils from the national
  share aged 0-14 x 0.9 (OSM's school polygons are uneven, and site area is a weak guide to pupils:
  London's came out far more misplaced than Toronto's).
  Public and private alike. One site holds at most 3,000 pupils (`SCHOOL_SITE_MAX`, about a large
  secondary school) and the sites in one pack cell 6,000 together (`SCHOOL_CELL_MAX`: a campus
  mapped as several schools), the excess going to the other sites in proportion; where OSM maps too few
  schools for that, the pupils no site
  can hold go to school where they live, in proportion to children.
  Why it may not carry over: a city whose schools OSM barely maps gets mostly local school trips,
  which is right for primary pupils and short for secondary ones. A country register with pupils
  and coordinates (England's GIAS) replaces the sites and sizes (tier0's `schools` hook).

### Universities

Planned US zones use the same IPEDS 2023 counts and merger shares as hand-built US packs
([data register](data-register.md), Universities). Each site contributes only its own share inside
the zone. Spread it across the largest OSM university or college outline containing its address
as described below. If no outline covers it or no sample reaches a pack cell, use the address
cell or the nearest cell within 500 m. Log and omit colleges beyond that reach. Stop if no eligible
students could be placed, or if coverage falls below 95% and the missing colleges number more than
both one and 5% of the sites. A zone with no eligible sites has no university destinations.

For two-year and mostly two-year colleges (IPEDS `C21BASIC` 1–14 or 23) with one address and no
merger split, share the count over two or more same-named campuses in that zone if one is over
2 km from the address. The longest distinct national name wins, including aliases and sourced
former names in `university_former_names.csv`. Exclude non-campus sites and outlines holding
another college's address. Count nested sites once. Share by area with the usual size limit
for branches. The main campus holds the address, or is the largest within 2 km, or the largest
if none is near. It takes the remainder.

Scale official counts together if 0.8 outings per student would exceed 0.08 outings per resident,
unless the zone's plan row relaxes `university_rate`. Homes keep their weights for ages 15 and over.

The worldwide estimate, including Puerto Rico, uses OSM campuses with Wikidata student counts, which few OSM campuses carry,
so most are sized by area. The education cache keeps university and college ways even when
they form part of a larger relation, since a member may hold the only Wikidata link.
A relation split between two extracts is in neither one's read: `pipeline/split_campuses.csv` holds eight of the
nine known ones (the ninth's parts carry its id), and a pack's fresh read takes its row when it has no campus with that Wikidata id.

A campus item with no count takes its institution's (part of, parent
organisation, occupant or operator), and a campus with
no count whose name holds a counted institution's Wikidata label takes that one's (two words or
four CJK characters at least, a label no sister institution's name also holds, within 500 km of
one of its tagged sites: Ming Chuan's untagged Taipei campus); of several, the smallest count.
Use the largest of the institution's own cached figure and all figures reported for it as a
parent across its sites. Share that count over its campuses inside registered pack outlines (`campus_pools.py`,
from each pack's education cache), by area, every campus but the main one (its own tagged site,
else its biggest) at most 1,872 x hectares^0.31 and the rest on the main, so no count is placed
twice and a branch takes a branch's share. A counted
member's count comes off its parents' (a system's count holds its universities': the Texas A&M
System's is used up, so Galveston, linked only to the system, takes none).

Sites named as open, distance or online universities or their study centres (in the main languages and by short
names: IGNOU, NOUN, UNED, 空中大學, 开放大学), research centres, or university farms and forests
are left out, and so is every site of an institution whose Wikidata label names it an open
university (IGNOU, CNEA's Centro Atómico Ezeiza, Yilan's experimental forest).
A site with no count whose point lies in a bigger site's outline is a building of that campus:
of the outer site's institution, or left out when the outer one has none (its land is already
there); an uncounted outline drawn around a counted site is that site's.

Every site has a cap from how counted campuses' students go with their area (1,872 x hectares^0.31): a count is cut to 14
times that and to 100,000 and then caps its sites, so a whole system's count on one campus
can't stand; a site sized by area takes at most 5.4 times that and 50,000.

The total is population x the national tertiary students a resident
(UNESCO enrolment via the World Bank, SE.TER.ENRL over SP.POP.TOTL; Taiwan, which the World
Bank leaves out, from its Ministry of Education: 1,094,829 students in school year 2023-24 over
23,400,220 people, 0.0468, `country_rules.NATIONAL_TERTIARY`), and the counts and
areas only spread it (counts alone sized London at several times its students), none past its
cap. With no national figure or no site weight, the sites keep their weights up to their caps.
Students no site can take study near home, by adults, as schools' do. Why it may not carry over:
students gather in university cities, so a national rate undercounts a city with
many campuses and overcounts one with few. Check: London against HESA.

A campus OSM maps as an outline has its students spread over the cells
under it, half by GHSL non-residential volume and half by area (`CAMPUS_BUILT_SHARE`);
a point, or an outline too small to hold a res-11 cell centre, stays in its one cell. Packs pick
this up when their OSM education cache is made again (a row's rebuild deletes it).

### Everyday trips

For M12–M14, `pipeline/everyday_rates.py` stores weekday outings per resident of all ages.
Scale age-limited rates by the eligible age share. Count shopping, personal business and escorting
as errands, visits, meals out, exercise and worship as social outings, and health care separately.
Exclude work and business. Count legs home under the activity left, then halve each purpose's legs.
Where home is a separate purpose, multiply outbound legs by (1 + home legs / all non-home legs)
before halving.

Fill each missing rate with the median of surveys reporting it (errands 0.497, social 0.291,
medical 0.044). Only the US, Brazil and Japan supply medical rates. The Korean errand input
already deducts 0.04 for medical visits. British, French and German errands deduct 0.044.
Apply M14 to the sum, scaling all three together and
rounding to three decimals. The pack's `everyday` block supplies rates only. M20 sets distance.

### Everyday destinations

For M15–M17, the US sectors are in the [data register](data-register.md#the-united-states-sources).
Elsewhere the city's `everyday` hook can apply small-area sector shares to cell jobs.
Exclude head offices in Japan and SIC 94 in England. In `tier0.everyday_pack` the two draws scale
to 15% and 8% of pack jobs respectively. These are relative weights.

Test each sector separately before scaling. Completeness c is OSM places per thousand residents
divided by 5 for errands or 3 for leisure, capped at 1.

- Accept 8–20% of jobs for errands (see [Mexico](#mexico) for its wider range), 4–15% for leisure.
- At c ≥ 0.30, reject a source if at least 5% of its jobs lie in 2 km squares each holding over
  three times both its population share and its share of places (add one place per occupied square).
  A source judged elsewhere, as on Tokyo for Japan, keeps only the first test locally.
- For missing or rejected sectors (including Toronto errands), `everyday_fallback` gives each
  square a base of 75% job share and 25% resident share for errands, job share alone for leisure.
  Normalise base^(1 − c/2) × (places + 1)^(c/2) across squares. Within each square distribute
  by mapped places, falling back in order to jobs, residents and equal shares.

### Airports

`enrich_airports.airports_in` takes scheduled OurAirports airports and those listed by identifier
in `airport_passengers.csv` even without scheduled service. Each covering zone owns the airport
(including Cádiz for Gibraltar). Outside all outlines take the nearest zone in its country within
1 km. See the [data register](data-register.md) and [Canada](#canada) for hand-built packs.

In tier 0 a city's `boardings` wins. Otherwise compare published counts with Wikidata P3872.
Use whole years of total traffic from Wikidata, preferring the newest from 2016 outside 2020–22,
else the newest available. Between sources take the newer year, breaking ties with the lower count.
Halve two-way passengers for boardings. Skip airports without counts. For the share starting there
use the city's `od_share`, then `HUB_OD_SHARE`, then cached US DB1B with at least 50 sampled
passengers, else 1.

Multiply boardings by that share and divide by 366 for daily outings. Split by footprint among
passenger terminals within 4 km, using the airport point if none. Keep sites that snap to a cell
within 3 km and warn if none do.

`tier0.airports` keeps the fraction of weighted GHSL population inside the pack. Weight by
exp(−distance / decay) and apply the national factor outside the pack where Natural Earth identifies
another country. The population window extends 60 km
past the pack box or farther for larger airports. Only above the base decay does this calculation
cut off at the airport's reach. Save the remaining weight and outings with each placed airport's
decay and reach for [trips across zone lines](zones.md#4a-everyday-outings-across-a-zone-line-t-1163).

**Staff.** At the jobs step, proxy packs move ordinary jobs onto land within 3 km of each airport
to meet `AIRPORT_STAFF` (94,000 Incheon, 60,000 Hong Kong), else 800 per million two-way passengers.
Keep higher counts, skip guests and leave workplace data alone. Draw proportionally from outside
airport land within the pack (within the district for Hong Kong and Singapore), only if enough jobs
remain. The light pass skips this step.

### Medical

For M30, `enrich_medical.py` prefers OSM hospital beds. Otherwise use 0.5755 × √(floor m²),
limited to 20–1,500 beds, or 47 without area. Take the greater of building floor area (footprints
times levels, assuming 5.75 levels without levels or height) and 1.625 times site area.
`hospital_beds.json` pools estimates from well-tagged packs, with New York held out.

Scale to pack population times the latest national World Bank bed rate (SH.MED.BEDS.ZS per
thousand, world rate if missing). Cap each hospital at the greater of 1,500 beds and 5% of the
target, never above 4,000. Redistribute excess proportionally while uncapped hospitals remain.
Of the beds still unallocated, allow up to 4,000 (one maximum-sized hospital) for care outside
the pack. Share visits for the rest, 1,000 a bed, among cells by residents. This can put more
outings under the 500 m cutoff (M11), lowering the number counted. Only with no mapped visit
weight and no such spread use jobs, or population if the jobs array is absent.

### Holiday places

For M173–M179, `pipeline/hotel_rooms.py` supplies OpenStreetMap rooms and country norms
and guest shares to `holiday_places.py`. Without a country rate there is no room surplus.
Use `holiday_places.csv` overrides and allocate by rooms, falling back to the listed point.
The 83 Japanese 5 km entries represent 79 resort names (Nikko three times, Toyooka and
Unzen twice each). Their `nearby` already includes the daily conversion from annual visits
and M177's factor. Exclude their rooms from the surrounding place's nearby estimate only.
In the market pack `hol` stores [square index, faraway extra, nearby extra, annual visits].
`hol_sq` records rooms by 600 m site. After rooms or lists change run `market_zones.py --holidays`
before rebuilding rows. See [The world market](demand-market.md#the-world-market) for the
field corrections and [The holiday share](demand-market.md#the-holiday-share) for labels.

### Road inputs

For [Routed drives](demand-market.md#routed-drives), `pipeline/market_drives.py` finds
least-cost paths between places on one landmass on a 1/60 degree grid. GRIP4 density
in metres per km² sets speed in km/h. Take 110 from 25 of highway, otherwise 85 from 25
of highway plus primary, 55 from 100 of any road, else 20. Except at highway speed divide
by `1 + max(GEDTM30 slope in degrees − 3, 0)/6`. Wikidata fixed links count as land.
Natural Earth corrects missing OSM ocean (at least three cells across, e.g. upper Plata).
Water within 12 km of shore costs 6 km/h. Fit minutes as `24 + 1.252 × path minutes`
and road km as `1.107 × path km`.

Through 400 km test square deviations toward the partner centre. Require finite time and
length, at least 5 km to that centre, the same ferry count and at least 5 km of water on
either the square's or the place centre's straight line. Keep a correction when either
time or length ratio relative to the centres has absolute rounded `64 ln(ratio)` at least
3 by default (`zone_q`, clipped to ±127).

For drives inside a pack, each gravity zone holds `zone_high` and `zone_mountain`: the shares of high hills and of
mountains (the map's classes, `data/terrain-world-v2`) in the 2 km square round its people-weighted middle, u8, share
x 255, both left out where all are flat. A market zone holds the people-weighted mean over its sites.

For OSM `route=ferry` take the first set of `motorcar`, `motor_vehicle`, `vehicle`.
Accept yes, designated, permissive, destination or customers. Without those tags require
at least 50 km and absent or accepted `access`. Price M195 against going around and slow
water crossings. M196 uses GB except west of 5.4°W and south of 55.4°N. Northern Ireland
shares Ireland's landmass. Borders add no road toll and North Korea's roads remain open.

`countryIncome.json` `car` is recorded from GlobalPetrolPrices gasoline on 2026-10-19
(subregional median for gaps) at 8.5 litres/100 km plus distance
tolls in Japan, China, Korea, Taiwan, France, Italy, Portugal, Greece, Croatia, Serbia,
North Macedonia, Turkey, India, Mexico and Brazil. Exclude vignettes and isolated toll
corridors elsewhere (US, Spain, Poland). The original national fuel assumptions have
not all been verified. `carUsdPerKm` falls back to the US then $0.15, a missing row
`cu` directly to $0.15. Upkeep is outside the traveller's immediate spending.

### Competing flights

Separate from [airport outings](#airports), `market_zones.py` selects scheduled large
or medium OurAirports airports with IATA codes within 150 km of the place centre.
Use offline FR24 routes, matching missing codes within 5 km (BER/SXF). Keep the eight
largest with at least a million annual passengers, or large airports if passenger data
is absent. A route carrying at least 50,000 annually marks direct service to the partner
place. Flights in M198–M201 have no player construction, drawn service or capacity limit.
Without flight frequencies, M199 uses the planned train wait for a departure every two hours.

## Australia

World plan rows, `pipeline/australia.py`. Tier 0 with one national upgrade, for every row.

- **Population**: the 2021 census by SA1 (200-800 people), GHSL inside each, as Canada's DAs.
- **Jobs**: tier 0's proxy. The 2021 census's place of work and journey to work were counted in the
  Sydney, Melbourne and Canberra lockdowns (August 2021), with home workers coded at home, so they would
  empty the city centres; the flows are also behind TableBuilder's account.
- **Work from home** 0, as tier 0.

## Brazil

Sao Paulo, `pipeline/brazil.py`. Tier 0 with census tracts and a household travel survey.

- **Units, population**: IBGE's 2022 census tracts with their people (the "malha com atributos"
  GeoPackage, one per state, open); the pack's municipalities by code, the outline their tracts
  dissolved (GHSL alone runs low in the fast-growing western suburbs).
- **Jobs, work from home: a household travel survey** (the Metro's OD 2017 microdata), the
  rule for any city with one: workers by survey zone of their first job, scaled from the survey's
  population to the census's, spread inside each zone by the proxy; work from home is the share of
  workers whose job is at home (9.1%, local figure so sao takes no `vulnerable_at_home` share on top).
  Plan rows take PNAD 2024 work from home (7.9%) plus `vulnerable_at_home` 0.5. Other Brazilian metros have published OD
  surveys (the odbr R package gathers them); IBGE's census has no workplace table by small area.
- **Jobs of the plan rows** (every row but sao): RAIS's active jobs by establishment (MTE, 2025). A
  firm's jobs sit at its CEP's work addresses in IBGE's CNEFE 2022 (schools, health, farms, other non-dwellings; a CEP
  with none at its dwellings), else at its CEP prefix's (five digits) in its municipio, else at the municipio's.
  Public bodies' jobs (natureza 1xxx, empresas publicas, economia mista) and those of firms working at clients' sites
  (CNAE 78, 8011, 8111, 8121) are spread over their municipio by the proxy, public ones scaled to PNAD Continua's
  public employees by state. Each CEP, prefix or municipio shares
  jobs across addresses on both sides of the outline. The row keeps only the inside share, calculated over
  all municipio addresses for public and clients' site jobs. Then jobs by the proxy bring the row up to
  its people at work, PNAD's rate by state (0.38 Maranhao to 0.54 Santa Catarina) x its people: informal work,
  own-account work and employers. A row whose formal jobs pass that keeps them.
- **Everyday rates** are Brazil's from the OD 2017 microdata before the [0.4 floor](#everyday-trips):
  errands 0.106, social 0.057, medical 0.044 outings a resident; the decay lengths are the
  worldwide set.
- **Names**: OSM `name` is Portuguese; no `latin_names`.

## Canada

Toronto, `pipeline/canada.py`. What Canada's data changed, rule by rule (sources in notes/T-277.md,
the substitution table in [adding-a-city-by-hand.md](adding-a-city-by-hand.md#outside-the-us) "Outside the US"):

- **Institutions** are not taken off homes: Canada publishes people in collective dwellings only
  for larger areas, not by dissemination area. Its incarceration rate is about a fifth of the
  US's, so the error is smaller than in a US pack; a big care home or prison stays a home.
- **Job locations** come from the census's workers by census tract of work, not an employer
  register. The 2021 census was taken in a lockdown (35.6% of the Toronto CMA's workers at home,
  counted at home): their jobs are put back at workplaces by employment income band, and "no
  fixed workplace" workers added in proportion. Downtown Toronto is probably still under its
  pre-pandemic job count; for today's commuting with 24.7% at home it is plausible. Tract totals are not
  reweighted by OSM offices.
- **Work from home** is one share for the whole pack (Labour Force Survey, May 2024, Toronto CMA
  24.7%), applied as "the same fraction of 2021's at-home workers commutes again" at both ends,
  Hamilton and Oshawa included (28.3% and 27.3% at home in 2021; their own current share is
  probably a little lower).
- **Everyday destinations** use [validated](#everyday-destinations) sectors by census tract of work (98-10-0492-01, NAICS 44-45
  and 81, 71 and 72), with the lockdown caveat of the jobs above.
- **Job places within a tract** are 80% OSM job places (with industrial, commercial and retail land at one
  place per 5,000 m², judgement) and 20% population.
- **Airports** have no connecting share from a national source (no DB1B): Pearson takes 0.75 by
  judgement, the share of the US hubs DB1B measures (Dulles 0.74), the others 1.
- **Schools and universities** come from provincial files (Ontario's), so each province needs its
  own; part-time college students are not counted.
- **Borders**: Ontario is one region with no factor; the pack does not reach the US border.
- **Plan rows**: population by dissemination area, everyday destinations by census tract (`canada.plan_hooks`).

## China

Shanghai, `pipeline/china.py`. Tier 0 with district totals.

- **Shanghai districts**: OSM admin_level 6 relations, clipped to land by the OSM coastline (Chinese district
  lines run far out to sea). Relations that do not assemble are rebuilt from their admin_level 8
  units or as the province's remainder. geoBoundaries' China ADM2 is too coarse (1:4M, 2017).
- **Population**: the 2020 census by township: helper1m's China table, the ASPECT 100 m
  grid (built on 40,718 townships' 2020 counts) summed over 2018 township outlines and scaled to
  the census counties, copied to `data/raw/tier0/china_townships/townships.fgb`, then scaled
  so each province, prefecture and district in `pipeline/china_totals.csv` sums to its
  newest year-end resident total: a township takes the factor of the longest row holding its county
  code, a row's factor being its total minus its child rows' over the 2020 count of the townships
  no child covers (`china.newest_factors`; `china.py totals` checks the table). Each township's
  count is spread inside it by GHSL's residential volume (total less NRES; tier 0's bounded GHSL
  where a township has none); a township the outline cuts brings the share
  of its GHSL people inside; cells in no township keep GHSL's people at the pack's census-to-GHSL
  ratio. Shanghai and every planned mainland row take the townships (`china.township_population`,
  `china.plan_hooks`).
- **Shanghai jobs**: the 2023 economic census, persons employed in legal-person units by district (each
  province's bulletin no. 1 has the table), the proxy inside each. Individual businesses are left
  out of that table. The proxy alone has London's old-core shortfall and overdraws the industrial
  outer districts.
- **Work from home**: 0.
- **Airports**: CAAC's yearly airport bulletin (passengers / 2), alongside Wikidata under the [Airport](#airports) rule
  (`pipeline/airport_passengers.csv`, the 2025 bulletin).
- **Names**: OSM `name:en`, then `name:zh-Latn-pinyin`, for places; the Chinese name stays a search alias.
- **OSM is thinner** (few job places and medical sites):
  the worldwide [medical rule](#medical)
  shares visits by population where the bed shortfall exceeds one maximum-sized hospital.
  It can miss rural gaps where mapped hospitals cluster in one part of a pack.

## France

Paris, `pipeline/france.py`. Tier 0 with two INSEE upgrades.

- **Jobs**: INSEE's census flows (Mobilités professionnelles 2022, every flow, Paris by
  arrondissement) summed by commune of work, spread inside each commune by tier 0's blend. The
  census counts teleworkers at their usual workplace, so no lockdown correction. Communes are the
  finest unit published; inside Paris an arrondissement is 0.9-16 km². Tier 0's proxy alone falls
  well short in Paris's core, if less than in London's.
- **Population**: the legal population by commune (geo.api.gouv.fr serves the latest), GHSL
  inside each commune. Filosofi's 200 m squares would refine it.
- **Work from home**: France's national share (tier 0's rule above). Ile-de-France works at home
  more than France as a whole; not modelled.
- **Schools**: tier 0's OSM sites.

## Germany

Berlin, `pipeline/germany.py`. Tier 0 with three national upgrades.

- **Units**: whole Kreise and their Gemeinden from BKG's VG250-EW (land parts), which also carries
  each Gemeinde's population (the Länder's figure on the Zensus 2022 base). Berlin and Hamburg are
  one Gemeinde each.
- **Population**: the Zensus 2022 100 m grid (residents per square, every square in one 153 MB CSV),
  scaled to each Gemeinde's current population.
- **Jobs**: the Länder's Pendlerrechnung (Pendleratlas): everyone employed, by Gemeinde of work
  (in-commuters plus those working where they live), so civil servants and the self-employed are
  in, unlike the BA's insured employees. Spread by tier 0's blend inside each Gemeinde, so inside
  Berlin the jobs have the proxy's shape.
- **Work from home**: Germany's national share (tier 0's rule above).
- **Schools and universities**: tier 0 (schools are per Land in Germany). Berlin holds more than
  its share of Germany's students, so the national tertiary rate likely leaves it short.
- **OSM is rich** in job places, schools and medical sites.

## India

Mumbai, `pipeline/india.py`. Tier 0 with sub-district totals.

- **Units**: OSM boundary relations by name, districts at admin_level 5 and talukas at 6. OSM's lines
  between neighbouring talukas need not follow the 2011 ones (Kalyan, Bhiwandi, Ulhasnagar and
  Ambarnath): where GHSL's share of a unit is far off its census share but a group's sum agrees,
  the group is scaled as one (`india.GROUPS`). SHRUG's PC11 polygons are non-commercial: checks only.
- **Population**: the latest census is 2011. Its Primary Census Abstract by sub-district (one
  workbook a district on censusindia.gov.in/nada), grown to 2020 by each district's 2001-2011
  growth (table A-2), GHSL inside each (GHSL alone has the island city high and the fast-growing
  suburbs low).
- **Jobs**: no workplace table; the proxy with population 0.5 of the blend (`job_blend`) for
  informal and home-based work. It puts Greater Mumbai's share of jobs below its share of workers
  and overdraws port and industrial talukas.
- **Work from home**: Census 2011 table B-28's 'no travel' share of other workers
  (20.1% in Mumbai's districts; local figure, so Mumbai takes no `vulnerable_at_home` share on top).
  The plan rows take `vulnerable_at_home` 0.5.
- **Airports**: the operator's yearly total via the press (passengers / 2) through `boardings` for Mumbai.
  AAI's FY 2025-26 table for India follows the [Airport](#airports) rule.
- **Names**: OSM `name` is usually already Latin in Maharashtra.
- **OSM is thin**: few school sites for the pupils, one hospital with beds (the rest sized by the
  [Medical](#medical) rule), long drive detours between near zones (creeks and hills).

## Japan

Tokyo, `pipeline/japan.py`. Tier 0 with Japan's national inputs, written to serve every Japanese pack (research/japan.md).

- **Units**: whole prefectures, dissolved from KSJ N03 municipalities (designated cities by ward,
  the census's unit); in Hokkaido, subprefectures (N03's 振興局 names, `japan.SUBPREFECTURES`), and
  a single municipality where the flows say it belongs (Otaru with Sapporo). N03 draws every pier and rock apart; parts under about 0.02 km² are dropped
  from the outline, and land of no municipality only where it touches one (Tokyo Bay's landfill).
  Tokyo holds its Izu Islands, and of Ogasawara only the Bonin Islands (`japan.BONIN`).
  The non-city zones also leave out the Russian-administered southern Kurils
  and uninhabited parts under 5 km² more than 50 km from other land. Wards redrawn since the 2020
  census (Hamamatsu, 2024) are read as their whole city on both sides (`japan.CITY_OF_WARD`).
- **Population**: the 2020 census 500 m mesh, each mesh spread over its cells by GHSL; a mesh the
  outline cuts on land keeps its share of land inside. Suppressed meshes are already counted in
  their neighbour, so the mesh totals are the census's.
- **Jobs**: the 2021 economic census 500 m mesh (persons employed, government included), spread
  inside each mesh by tier 0's proxy and scaled per municipality to the 2020 census's employed
  people by place of work (the economic census counts dispatched and multiple jobholders and no
  farms).
- **Commute reach**: set against MLIT's travel survey by straight-line distance band (notes/T-5548.md H, J).
- **Work from home**, per cell: the census's share working at home in the cell's municipality of
  work (table 4; shopkeepers and farmers work at home in the
  suburbs, office workers do not), then MLIT's 2024 telework survey share of the region's
  employed, judged at 2 days in 5, on the rest: Greater Tokyo 0.15 (37.5%), Keihanshin 0.098
  (Kinki's 24.4%), Chukyo 0.078 (19.6%), every other pack 0.0672 (16.8% outside the three).
- **Commutes between packs**: Japan's packs are one joint commute gravity ([zones.md](zones.md#4-commutes-between-zones)), each
  pair across packs on the home pack's curve, cut at 150 km, with no cut at the lines between packs
  (`commute_reach_km`).
  Prefecture lines inside a pack take no factor. Why it may not carry over: a
  symmetric crow-flies gravity misses one-way pulls (Shiga into Kyoto and Osaka) and mountain ranges.
- **Schools**: KSJ P29 points (no pupil counts); each 500 m mesh's children 0-14 x 0.9 go to the
  nearest elementary, junior high, compulsory or secondary school. Universities stay tier 0 (where
  no campus has a Wikidata count, as in Fukuoka, the national total is split by campus area).
- **Names**: OSM's `name:en`, else romaji from a kana reading (`japan.kana_romaji`, Hepburn with
  long vowels written short, so ASCII like every other name), else from the kanji's reading in a
  dictionary (`japan.kanji_romaji`, UniDic through fugashi), else kanji. The dictionary takes the analysis with most of the name in
  proper nouns, reads a split-off first 上 下 東 西 南 北 中 新 元 小 as in place names, a final 町
  as cho, ケ between kanji as ga, and writes a block as "N-chome". The kanji stays as a search alias.
- **Rail constant**: none, as everywhere. Japan's cycling to stations and its trains'
  share of commuting are not in the time and money the choice reads, so
  the packs' rail falls short of the counts where habit carries it. Check: Tokyo's and Sendai's
  station entries against the model's level.

## Mexico

World plan rows, `pipeline/mexico.py`. Tier 0 with national inputs.

- **Population**: the 2020 census. Urban AGEBs with their people, and rural localities
  from ITER as points, each over the cells nearer it than any other within 2 km; GHSL inside each. The units
  add up to the census exactly.
- **Jobs**: DENUE's units at their points, each at its employee band's size (`DENUE_BAND`), plus the jobs DENUE leaves
  out (farm work, street trade, domestic work: tier 0's World Bank jobs a resident less DENUE's national
  workers a resident, the gap at least 0) over the row's people by tier 0's proxy; the country's total is tier 0's.
- **Everyday destinations**: DENUE's workers in SCIAN 46 and 81 for errands, 71 and 72 for leisure.
  The [errand share](#everyday-destinations) may run from 0.08 to 0.30 (`EVERYDAY_LEVEL`).
- **Work from home**: as tier 0.

## Nigeria

Lagos, `pipeline/nigeria.py`. Tier 0, the data-poor test.

- **Units**: OSM local government areas (admin_level 6), every one in the config's states plus named
  ones beyond. Holes in the dissolved outline are lagoon no LGA covers, so they are filled.
- **Population**: GHSL E2020 unscaled. The last census is 2006 and the state's own figures are not
  credible; UN WUP and Africapolis bracket GHSL within about 10%, so scaling would only move it
  inside that range. GHSL lags the fast fringe (Ikorodu): use the latest epoch once the game moves
  past 2020.
- **Jobs**: the proxy with population 0.5 of the blend (as Mumbai). **Where OSM maps few places,
  land use dominates the OSM signal**, and one big industrial area would be one huge job lump at
  its centroid (the Dangote refinery). See [Jobs](#jobs).
  Markets (Balogun, Alaba, Oshodi) get almost nothing from buildings or OSM; their jobs come
  only from the population share.
- **Everyday destinations**: OSM maps very few errand and leisure places, so the destinations rest
  almost wholly on jobs and residents ([Everyday destinations](#everyday-destinations)).
- **Work from home**: `vulnerable_at_home` 0.5 (farm share in `data-register.md`);
  Lagos takes the share on rebuild. Informal work near home is also in the population share of the jobs blend.
- **Universities**: the World Bank's tertiary rate is from 2011 (0.0088 a resident).
- **Airports**: FAAN's 2024 report via Daily Trust for Murtala Muhammed (7,140,313 passengers / 2).
- **Medical**: no OSM hospital carries beds; all are sized by the [Medical](#medical) rule, to Nigeria's
  World Bank figure of 2004.

## South Korea

Seoul, `pipeline/korea.py`. Tier 0 with one national upgrade.

- **Units**: si-gun-gu, with the non-autonomous gu of the large si, as OSM relations matched by
  Korean name inside their province. OSM follows boundary changes within months (Incheon's July
  2026 gu), so a table from an earlier year needs its units mapped onto today's.
- **Population**: on rebuild, KOSTAT's 2025 census by si, gun and gu from citypopulation.de
  (`country_rules.ADMIN_TOTALS_CONFIGS`, `KR`). Until then Seoul keeps the Ministry of the Interior and Safety's
  November 2020 resident registration count by si-gun-gu (monthly, open CSV, down to eup-myeon-dong).
  Registered foreigners are left out of that count. GHSL is far off in the new towns of the 2010s and high in old dense districts:
  district totals matter here.
- **Jobs**: tier 0's proxy (the Census on Establishments by si-gun-gu is on KOSIS only, behind a
  key or the interactive site).
- **Work from home**: South Korea has no entry, so 0.
- **Universities**: Wikidata has student counts for few sites; the national tertiary rate scales
  the total, so only the spread by site area is weak.
