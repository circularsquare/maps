# Demand assumptions to recheck for cities around the world

Anita's list (2026-10-12): every demand rule must hold up worldwide, so for a city with a very
different density pattern, commute culture, car ownership or income. Each entry names the rule (the
doc linked beside it or in its section's heading holds it; a rule with no other home is here in full), why it might
not carry over, and what would check it; a task that adds or changes a
demand rule updates its entry. Demand is simple on purpose (Anita, 2026-10-17, T-636): no fitted
calibration, Anita's two ceiling tests the targets, real cities loose checks. The measurements
behind the entries are in the notes each cites and in notes/demand-measurements.md.

Which sources each country has, which are used, and which procedure its packs follow:
[data-register.md](data-register.md). The sections below hold the rules those sources feed.

## The first country outside the US: Canada (Toronto, T-277, 2026-10-13)

What Canada's data changed, rule by rule (sources in notes/T-277.md, the adapter in
`pipeline/canada.py`, the substitution table in docs/adding-a-city-by-hand.md "Outside the US"):

- **Institutions** are not taken off homes: Canada publishes people in collective dwellings only
  for larger areas, not by dissemination area. Its incarceration rate is about a fifth of the
  US's, so the error is smaller than in a US pack; a big care home or prison stays a home.
- **Job locations** come from the census's workers by census tract of work, not an employer
  register. The 2021 census was taken in a lockdown (35.6% of the Toronto CMA's workers at home,
  counted at home): their jobs are put back at workplaces by employment income band, and "no
  fixed workplace" workers added in proportion. Downtown Toronto is probably still under its
  pre-pandemic job count; for today's commuting with 24.7% at home it is plausible. Not
  reweighted by OSM offices (T-277).
- **Work from home** is one share for the whole pack (Labour Force Survey, May 2024, Toronto CMA
  24.7%), applied as "the same fraction of 2021's at-home workers commutes again" at both ends,
  Hamilton and Oshawa included (28.3% and 27.3% at home in 2021; their own current share is
  probably a little lower). US packs use ACS by tract and industry.
- **Curve**: Canada's national reach (see `data-register.md` "Commuting").
- **Everyday destinations** are jobs by sector by census tract of work (98-10-0492-01, NAICS 44-45
  and 81, 71 and 72; T-453), with the lockdown caveat of the jobs above.
- **Job places within a tract** are 80% OSM job places (with commercial and industrial land at one
  place per 5,000 m², judgement) and 20% population.
- **Airports** have no connecting share from a national source (no DB1B): Pearson takes 0.75 by
  judgement, the share of the US hubs DB1B measures (Dulles 0.74), the others 1.
- **Schools and universities** come from provincial files (Ontario's), so each province needs its
  own; part-time college students are not counted.
- **Borders**: Ontario is one region with no factor; the pack does not reach the US border.

## Tier 0: global sources only (`pipeline/tier0.py`, T-287, 2026-10-14)

The adapter for countries with no small-area census inputs, with a country's own inputs in place
of its proxies where it has them. Measured by building Toronto from tier 0 against the real pack
(notes/T-287.md has every table; London's in notes/T-288.md and T-360):

- **Population** is GHSL GHS-POP (100 m) scaled to district totals; areas built up after the GHSL
  epoch come out short (Toronto's newest municipalities 15-27%), so use the latest epoch and the
  newest district totals for fast-growing cities. GHS-POP spreads each of GHSL's own census units
  over its residential volume (GHS-BUILT-V total less NRES), so people per residential m³ is flat
  inside a unit and steps at its edge, 10-30x where those units are old and coarse (China). Each
  100 m pixel's people per residential m³ is held within 2x of its neighbourhood's (a 2 km
  Gaussian; `POP_BOUND`, `POP_BOUND_SIGMA_M`, T-1150), then the people are scaled back to GHS-POP's
  total over the pack; a pixel with no residential volume keeps GHS-POP's figure. Where GHSL's
  units are sound this moves almost nothing (notes/T-1150.md). A country's census by small area is
  spread by this bounded figure too. A cell centred on the sea just off the outline (stilt villages,
  a shore clipped tighter than GHSL's coast) gives its people and building volumes to the nearest
  cell centred on land when that one is in the pack and within 1 km (`GATHER_KM`, T-2099).
  Packs built before T-1150 keep the unbounded GHS-POP until their `<id>.tier0_signals.npz` is
  deleted and the pack rebuilt.
- **Work from home** (T-6307, her 12-12), one worldwide rule: commuters are jobs x (1 - the country's share) at both
  ends, the share stored once per country in `pipeline/work_from_home.json` and read by `work_from_home.share(cfg)`
  for the build and every re-solve alike. Order: a local figure in the config (`wfh`: each US row's ACS 2019-23 over
  its counties, Sao Paulo's OD 2017, Mumbai's B-28; Toronto and Japan per cell) wins; else the country's entry, at most
  0.20; else 0. An entry is Eurostat LFS lfsa_ehomp, 2025, employed 15-64, as days at home: 0.6 x "usually" + 0.2 x
  "sometimes" (judgements, T-289), for 34 European countries and Turkey (France 0.115, Germany 0.101, Italy 0.027,
  Netherlands 0.150, Finland 0.165, Turkey 0.033); Britain from ONS 2022-23 (0.27, capped to 0.20, so England's metros
  go from 0.27 to 0.20); New Zealand 0.177 (census 2023) and Brazil 0.079 (PNAD 2024). The cap holds the table only: a
  local figure above it stays. Canada's other rows and Australia have 0 (their 2021 censuses were in lockdown).
  **Farm and family workers** (T-7041, her 12-18): for a country listed in `borders.json` `vulnerable_at_home`, that
  fraction (0.5) of ILO's vulnerable employment share (own-account and family workers, World Bank SL.EMP.VULN.ZS:
  Cambodia 0.52, Mexico 0.25, India 0.72) works where it lives and is added to the share. Its farm workers go by where
  rural people live, the rest (shopkeepers, traders, drivers) evenly (T-7440, her 12-22): with farm = the farm share of
  jobs (World Bank SL.AGR.EMPL.ZS), at most the vulnerable share, a pack takes fraction x (farm x its rural share / the
  country's + vulnerable - farm), so the country's total stays fraction x vulnerable (Peru 0.475 vulnerable, 0.231
  farm). Every farm worker counts as vulnerable, a simplification; with no farm figure all of it is even.
  Rural is by a density cut per country: over the res-8 cells (about 0.74 km2) of its built
  packs that take the share, the least dense are rural until they hold its rural share (World Bank SP.RUR.TOTL.ZS,
  each country's own definition), a cell at the cut in part (Cambodia 59% rural, cut about 1,200 a km2; Mexico 20%,
  about 940). One fixed cut fails where villages are dense (Bangladesh, Java, Bihar). A country with no rural
  figure takes the figure evenly, as does a country's first build. A pack's whole share is at most
  0.9 (`MAX_SHARE`; what it cuts off is not given to other packs) and is rounded to 0.001. Per pack, not per cell:
  a solved pack is put at its share by one factor. Their other trips stay (errand and leisure places are sized by
  jobs, not commuters). A local figure counts every worker
  who does not travel, so it takes none on top. Only countries solved after T-7041 are listed (a country is added
  when its next solve is prepared); the rest keep their commutes. A pack
  built or solved before takes the share, or a change to its rule, at its next re-solve (`work_from_home.py`, docs/world-run.md); where every pack of a
  country has one share, that leaves its distance shares as they were.
- **Jobs** are a proxy: population x the World Bank employment rate, spread 30% by GHSL
  non-residential volume weighted by height^2, 50% by OSM job places, 20% by population (T-360,
  the best joint fit on Toronto's census and London's BRES). The height in that weight stops at 40 m (`HEIGHT_CAP_M`,
  T-573): above it a cell's weight grows with its volume alone, since GHSL's mean height on a
  100 m pixel with one tower or hangar on little floor (Berlin's Treptowers, 70 m) otherwise gave
  that cell a city's share. OSM industrial, commercial and retail land counts one job
  place per 5,000 m², one area's weight capped at 1 km² (`land_cap_km2`) and spread over a 0.003
  degree (~330 m) grid inside it (`land_spread_deg`), in every build (T-460); a config may set
  either to 0 or another value. Industrial land (`landuse=industrial`) counts at a quarter, and so does
  the GHSL non-residential volume on it, by the share of each cell it covers (`INDUSTRIAL_JOBS` 0.25,
  T-3376): refineries, tank farms and ports drawn one polygon per plant overdrew (Jurong Island about
  102,000 jobs against 26,000 published, about 39,000 with it); the factor applies before the caps,
  and a pack picks it up once its OSM jobs and signal caches are remade. Where the jobs are this proxy alone (T-583), one OSM place takes at
  most 0.75% of all jobs and one cell at most 500 x the square root of the jobs in thousands
  (`PLACE_JOBS_CAP`, `CELL_JOBS_K`) through the two building parts; the jobs the caps leave over go
  to the population part, and the pack's jobs source says how many. Only packs where OSM and GHSL
  are thin reach them. A country with workplace counts by small area (England's
  BRES by LSOA; New Zealand's employees by SA2, with the World Bank's jobs a resident they leave out added by the proxy) replaces the total and the proxy only spreads each area's count (tier0's `jobs`
  hook). Why it may not carry over: an old mid-rise centre with a large commuter shed defeats it
  (London's proxy gives Westminster and the City a third of their BRES jobs, and no blend fixes it
  without wrecking Toronto, whose centre is towers). The total is the residents' rate, so a pack
  that draws commuters from beyond its edge is short (London -19%). Where much work is informal
  or at home (Mumbai), buildings miss it, so the population share rises: in a planned city it is
  the country's ILO vulnerable employment share held to 0.2-0.5, the other two shares moving with
  it to 0.2 and 0.3 at the top (T-537; a national figure with farming in it, so it overstates a
  middle-income city's informal work); where industry is
  large, industrial land overdraws (Brampton +40%). Check, for the next big old centre (Paris):
  the proxy's core against any published central job count.
- **Where workers live** is population x one rate (no source by residence), so student and
  retiree areas send too many commuters.
- **Curve**: the country's national reach, which every country has. See "Commutes between zones".
- **Schools** are OSM sites sized by the square root of site area with pupils from the national
  share aged 0-14 (OSM's school polygons are uneven, and site area is a weak guide to pupils:
  London's came out far more misplaced than Toronto's). Public and private alike. One site holds at most 3,000 pupils (`SCHOOL_SITE_MAX`, T-574, about a large
  secondary school) and the sites in one pack cell 6,000 together (`SCHOOL_CELL_MAX`: a campus
  mapped as several schools), the excess going to the other sites in proportion; where OSM maps too few
  schools for that (Lagos 861 sites for 5.0M pupils, Mumbai 803 for 6.2M), the pupils no site
  can hold go to school where they live, in proportion to children.
  Why it may not carry over: a city whose schools OSM barely maps gets mostly local school trips,
  which is right for primary pupils and short for secondary ones. A country register with pupils
  and coordinates (England's GIAS) replaces the sites and sizes (tier0's `schools` hook).
- **Population by small area**: GHSL scaled to district totals is already close at the game's
  2 km scale (London against Census 2021 by LSOA), so finer census counts (tier0's `population`
  hook) matter little for commuting. **District totals matter in old dense centres**: GHSL put
  12-19% too many people in London's central boroughs before scaling (T-288).
- **Universities** are OSM campuses with Wikidata student counts, which few OSM campuses carry,
  so most are sized by area. The education cache keeps university and college ways even when
  they form part of a larger relation, since a member may hold the only Wikidata link.
  A relation split between two extracts is in neither one's read: `pipeline/split_campuses.csv` holds eight of the
  nine known ones (the ninth's parts carry its id), and a pack's fresh read takes its row when it has no campus with that Wikidata id (T-7837).
  A campus item with no count takes its institution's (part of, parent
  organisation, occupant or operator: UBC Vancouver's is UBC's 71,201; T-3216), and a campus with
  no count whose name holds a counted institution's Wikidata label takes that one's (two words or
  four CJK characters at least, a label no sister institution's name also holds, within 500 km of
  one of its tagged sites: Ming Chuan's untagged Taipei campus); of several, the smallest count.
  Use the largest of the institution's own cached figure and all figures reported for it as a
  parent across its sites. Share that count over its campuses inside registered pack outlines (`campus_pools.py`,
  from each pack's education cache, T-3273), by area, every campus but the main one (its own tagged site,
  else its biggest) at most 1,872 x hectares^0.31 and the rest on the main, so no count is placed
  twice and a branch takes a branch's share (UBC Okanagan 8,625, Vancouver 62,342). A counted
  member's count comes off its parents' (a system's count holds its universities': the Texas A&M
  System's is used up, so Galveston, linked only to the system, takes none). Sites named as open,
  distance or online universities or their study centres (in the main languages and by short
  names: IGNOU, NOUN, UNED, 空中大學, 开放大学), research centres, or university farms and forests
  are left out, and so is every site of an institution whose Wikidata label names it an open
  university (IGNOU, CNEA's Centro Atómico Ezeiza, Yilan's experimental forest; T-3226, T-3273).
  A site with no count whose point lies in a bigger site's outline is a building of that campus:
  of the outer site's institution, or left out when the outer one has none (its land is already
  there); an uncounted outline drawn around a counted site is that site's (IU Indianapolis's
  "Lecture Hall", 0.4 ha, had 7,318 students as a campus of its own; T-3275). Every site has a cap from how
  counted campuses' students go with their area (1,872 x hectares^0.31): a count is cut to 14
  times that and to 100,000 and then caps its sites, so a whole system's count on one campus
  (UNAM's 360,883 on CU) or a scaled-up count (IIT Bombay's 176,000) can't stand; a site sized
  by area takes at most 5.4 times that and 50,000. The total is population x the national tertiary students a resident
  (UNESCO enrolment via the World Bank, SE.TER.ENRL over SP.POP.TOTL; T-288; Taiwan, which the World
  Bank leaves out, from its Ministry of Education: 1,094,829 students in school year 2023-24 over
  23,400,220 people, 0.0468, `tier0.NATIONAL_TERTIARY`, T-3274), and the counts and
  areas only spread it (counts alone sized London at several times its students), none past its
  cap; students no site can take study near home, by adults, as schools' do. Why it may not
  carry over: students gather in university cities, so a national rate undercounts a city with
  many campuses (Toronto -20% against Ontario's files) and overcounts one with few. Check: London
  against HESA (T-382). A campus OSM maps as an outline has its students spread over the cells
  under it, half by GHSL non-residential volume and half by area (`CAMPUS_BUILT_SHARE`; T-3214:
  one cell under the outline's inner point put all of UBC's 45,000 2.2 km from its bus exchange);
  a point, or an outline too small to hold a res-11 cell centre, stays in its one cell. Packs pick
  this up when their OSM education cache is made again (a row's rebuild deletes it).
- **Airports**: patronage from Wikidata (it matched StatCan's for Toronto's three airports).

## France (Paris, `pipeline/france.py`, T-289, 2026-10-15)

Tier 0 with two INSEE upgrades; notes/T-289.md has the tables.

- **Jobs**: INSEE's census flows (Mobilités professionnelles 2022, every flow, Paris by
  arrondissement) summed by commune of work, spread inside each commune by tier 0's blend. The
  census counts teleworkers at their usual workplace, so no lockdown correction. Communes are the
  finest unit published; inside Paris an arrondissement is 0.9-16 km². Tier 0's proxy alone falls
  well short in Paris's core, if less than in London's.
- **Population**: the legal population by commune (geo.api.gouv.fr serves the latest), GHSL
  inside each commune. Filosofi's 200 m squares would refine it (T-384).
- **Curve**: France's national reach (see `data-register.md` "Commuting").
- **Work from home**: France's national share (tier 0's rule above). Ile-de-France works at home
  more than France as a whole; not modelled.
- **Schools**: tier 0's OSM sites; the ministry's files with pupils are T-385.

## China (Shanghai, `pipeline/china.py`, T-291, 2026-10-15)

Tier 0 with district totals; notes/T-291.md has the tables.

- **Districts**: OSM admin_level 6 relations, clipped to land by the OSM coastline (Chinese district
  lines run far out to sea). Relations that do not assemble are rebuilt from their admin_level 8
  units or as the province's remainder. geoBoundaries' China ADM2 is too coarse (1:4M, 2017).
- **Population**: the 2020 census by township (T-1150): helper1m's China table, the ASPECT 100 m
  grid (built on 40,718 townships' 2020 counts) summed over 2018 township outlines and scaled to
  the census counties, copied to `data/raw/tier0/china_townships/townships.fgb`, then scaled
  (T-4044) so each province, prefecture and district in `pipeline/china_totals.csv` sums to its
  newest year-end resident total: a township takes the factor of the longest row holding its county
  code, a row's factor being its total minus its child rows' over the 2020 count of the townships
  no child covers (`china.newest_factors`; `china.py totals` checks the table). Each township's
  count is spread inside it by GHSL's residential volume (total less NRES; tier 0's bounded GHSL
  where a township has none); a township the outline cuts brings the share
  of its GHSL people inside; cells in no township keep GHSL's people at the pack's census-to-GHSL
  ratio. Shanghai and every planned mainland metro row take the townships (`china.township_population`,
  `china.plan_hooks`); the countryside zones stay on GHSL alone.
  GHSL has about a quarter too many people in Shanghai and puts them in blocks by its own older
  units, which district totals cannot fix. Packs built before T-1150 keep the district or GHSL
  figures until rebuilt (notes/T-1150.md "Rebuild").
- **Jobs**: the 2023 economic census, persons employed in legal-person units by district (each
  province's bulletin no. 1 has the table), the proxy inside each. Individual businesses are left
  out of that table. The proxy alone has London's old-core shortfall and overdraws the industrial
  outer districts.
- **Curve**: China's national reach (see `data-register.md` "Commuting").
- **Work from home**: 0.
- **Airports**: CAAC's yearly airport bulletin (passengers / 2) in place of Wikidata, for every
  Chinese zone (`pipeline/airport_passengers.csv`, the 2025 bulletin; T-2896).
- **Names**: OSM `name:en`, then `name:zh-Latn-pinyin`, for places (two thirds of Shanghai's have
  one); the Chinese name stays a search alias.
- **OSM is thinner** (one hospital with beds, few job places and medical sites for 25M people):
  medical and everyday destinations are likely short; not checked.

## India (Mumbai, `pipeline/india.py`, T-292, 2026-10-15)

Tier 0 with sub-district totals; notes/T-292.md has the tables.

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
  and overdraws port and industrial talukas (T-388 would add the economic census).
- **Curve**: India's national reach (see `data-register.md` "Commuting").
- **Work from home**: Census 2011 table B-28's 'no travel' share of other workers (20.1% in Mumbai's districts; local figure, so Mumbai takes no `vulnerable_at_home` share on top). The plan rows take `vulnerable_at_home` 0.5 (T-6992, T-7041).
- **Airports**: the operator's yearly total via the press (passengers / 2) through `boardings`.
- **Names**: OSM `name` is usually already Latin in Maharashtra.
- **OSM is thin**: few school sites for the pupils, one hospital with beds (the rest sized by the
  "Medical" rule below), long drive detours between near zones (creeks and hills).

## Nigeria (Lagos, `pipeline/nigeria.py`, T-459, 2026-10-16)

Tier 0 from global sources alone, the data-poor test; notes/T-459.md has the tables.

- **Units**: OSM local government areas (admin_level 6), every one in the config's states plus named
  ones beyond. Holes in the dissolved outline are lagoon no LGA covers, so they are filled.
- **Population**: GHSL E2020 unscaled. The last census is 2006 and the state's own figures are not
  credible; UN WUP and Africapolis bracket GHSL within about 10%, so scaling would only move it
  inside that range. GHSL lags the fast fringe (Ikorodu): use the latest epoch once the game moves
  past 2020.
- **Jobs**: the proxy with population 0.5 of the blend (as Mumbai). **Where OSM maps few places,
  land use dominates the OSM signal**, and one big industrial area would be one huge job lump at
  its centroid (the Dangote refinery). The tier 0 default for every city (T-460) caps one area's
  weight at 1 km² and spreads it over a 0.003 degree grid (~330 m) inside it, as in "Tier 0"
  above. Markets (Balogun, Alaba, Oshodi) get almost nothing from buildings or OSM; their jobs come
  only from the population share.
- **Everyday destinations**: OSM maps very few errand and leisure places, so the destinations rest
  almost wholly on jobs and residents (completeness 0.02, "Everyday destinations" below).
- **Curve**: Nigeria's national reach (see `data-register.md` "Commuting").
- **Work from home**: `vulnerable_at_home` 0.5 (farm share in `data-register.md`); Lagos had no neighbour in its solve unit and kept its old curve and no stay-home share until rebuilt. Informal work near home is also in the population share of the jobs blend.
- **Universities**: the World Bank's tertiary rate is from 2011 (0.0088 a resident).
- **Medical**: no OSM hospital carries beds; all are sized by the "Medical" rule below, to Nigeria's
  World Bank figure of 2004.

## Brazil (Sao Paulo, `pipeline/brazil.py`, T-458, 2026-10-16)

Tier 0 with census tracts and a household travel survey; notes/T-458.md has the tables.

- **Units, population**: IBGE's 2022 census tracts with their people (the "malha com atributos"
  GeoPackage, one per state, open); the pack's municipalities by code, the outline their tracts
  dissolved (GHSL alone runs low in the fast-growing western suburbs).
- **Jobs, work from home: a household travel survey** (the Metro's OD 2017 microdata), the
  rule for any city with one: workers by survey zone of their first job, scaled from the survey's
  population to the census's, spread inside each zone by the proxy; work from home is the share of
  workers whose job is at home (9.1%, local figure so sao takes no `vulnerable_at_home` share on top); the curve is Brazil's national reach (see `data-register.md` "Commuting"). Plan rows take PNAD 2024 work from home (7.9%) plus `vulnerable_at_home` 0.5. Other Brazilian metros have published OD
  surveys (the odbr R package gathers them); IBGE's census has no workplace table by small area.
- **Jobs of the plan rows** (T-3747; every row but sao): RAIS's active jobs by establishment (MTE, 2025). A
  firm's jobs sit at its CEP's work addresses in IBGE's CNEFE 2022 (schools, health, farms, other non-dwellings; a CEP
  with none at its dwellings), else at its CEP prefix's (five digits) in its municipio, else at the municipio's.
  Public bodies' jobs (natureza 1xxx, empresas publicas, economia mista) and those of firms working at clients' sites
  (CNAE 78, 8011, 8111, 8121) are spread over their municipio by the proxy, public ones scaled to PNAD Continua's
  public employees by state (Brasilia's RAIS holds 2.9 times its own). Each CEP, prefix or municipio shares
  jobs across addresses on both sides of the outline. The row keeps only the inside share, calculated over
  all municipio addresses for public and clients' site jobs. Then jobs by the proxy bring the row up to
  its people at work, PNAD's rate by state (0.38 Maranhao to 0.54 Santa Catarina) x its people: informal work,
  own-account work and employers. A row whose formal jobs pass that keeps them.
- **Everyday rates** (T-509) are Brazil's from the OD 2017 microdata, raised to the 0.4 floor (T-7217) ("Everyday trip rates"
  below): errands 0.106, social 0.057, medical 0.044 outings a resident; the decay lengths are the
  worldwide set (T-637).
- **Names**: OSM `name` is Portuguese; no `latin_names`.

## Germany (Berlin, `pipeline/germany.py`, T-290, 2026-10-15)

Tier 0 with three national upgrades; notes/T-290.md has the tables.

- **Units**: whole Kreise and their Gemeinden from BKG's VG250-EW (land parts), which also carries
  each Gemeinde's population (the Länder's figure on the Zensus 2022 base). Berlin and Hamburg are
  one Gemeinde each.
- **Population**: the Zensus 2022 100 m grid (residents per square, every square in one 153 MB CSV),
  scaled to each Gemeinde's current population.
- **Jobs**: the Länder's Pendlerrechnung (Pendleratlas): everyone employed, by Gemeinde of work
  (in-commuters plus those working where they live), so civil servants and the self-employed are
  in, unlike the BA's insured employees. Spread by tier 0's blend inside each Gemeinde, so inside
  Berlin the jobs have the proxy's shape.
- **Curve**: Germany's national reach (see `data-register.md` "Commuting").
- **Work from home**: Germany's national share (tier 0's rule above).
- **Schools and universities**: tier 0 (schools are per Land in Germany). Berlin holds more than
  its share of Germany's students, so the national tertiary rate likely leaves it short (no
  figure checked).
- **OSM is rich** in job places, schools and medical sites.

## South Korea (Seoul, `pipeline/korea.py`, T-457, 2026-10-16)

Tier 0 with one national upgrade; notes/T-457.md has the sources.

- **Units**: si-gun-gu, with the non-autonomous gu of the large si, as OSM relations matched by
  Korean name inside their province. OSM follows boundary changes within months (Incheon's July
  2026 gu), so a table from an earlier year needs its units mapped onto today's.
- **Population**: the Ministry of the Interior and Safety's resident registration count by
  si-gun-gu (monthly, open CSV, down to eup-myeon-dong), the census month's. Registered foreigners
  are left out. GHSL is far off in the new towns of the 2010s and high in old dense districts:
  district totals matter here.
- **Jobs**: tier 0's proxy (the Census on Establishments by si-gun-gu is on KOSIS only, behind a
  key or the interactive site).
- **Curve**: Korea's national reach (see `data-register.md` "Commuting").
- **Work from home**: South Korea has no entry (telework is uncommon; no figure checked), so 0.
- **Universities**: Wikidata has student counts for few sites; the national tertiary rate scales
  the total, so only the spread by site area is weak.

## Australia (world plan rows, `pipeline/australia.py`, T-1857, 2026-10-30)

Tier 0 with one national upgrade, for every row; notes/T-1857.md has the sources.

- **Population**: the 2021 census by SA1 (200-800 people), GHSL inside each, as Canada's DAs.
- **Jobs**: tier 0's proxy. The 2021 census's place of work and journey to work were counted in the
  Sydney, Melbourne and Canberra lockdowns (August 2021), with home workers coded at home, so they would
  empty the city centres; the flows are also behind TableBuilder's account.
- **Curve**: Australia's national reach (see `data-register.md` "Commuting"); **work from home** 0, as tier 0.

## Mexico (world plan rows, `pipeline/mexico.py`, T-2080, T-2081, 2026-11-05)

Tier 0 with two national upgrades, for every row once its build takes the module (T-2436); notes/T-2080.md
has the sources and checks.

- **Population**: the 2020 census. Urban AGEBs (median 0.25 km2) with their people, and rural localities
  from ITER as points, each over the cells nearer it than any other within 2 km; GHSL inside each. The units
  add up to the census exactly; GHSL runs 10-15% under it in the big cities.
- **Jobs**: DENUE's units at their points, each at its employee band's mean size, plus the jobs DENUE leaves
  out (farm work, street trade, domestic work: tier 0's World Bank jobs a resident less DENUE's national
  workers a resident, 0.151) over the row's people by tier 0's proxy; the country's total is tier 0's.
- **Curve**, **work from home** and everyday destinations: as tier 0.

## Japan (Tokyo, `pipeline/japan.py`, T-420, 2026-10-15)

Tier 0 with Japan's national inputs, written to serve every Japanese pack (research/japan.md);
notes/T-420.md has the tables.

- **Units**: whole prefectures, dissolved from KSJ N03 municipalities (designated cities by ward,
  the census's unit); in Hokkaido, subprefectures (N03's 振興局 names, `japan.SUBPREFECTURES`), and
  a single municipality where the flows say it belongs (Otaru with Sapporo). N03 draws every pier and rock apart; parts under about 0.02 km² are dropped
  from the outline, and land of no municipality only where it touches one (Tokyo Bay's landfill).
  Tokyo holds its Izu Islands, and of Ogasawara only the Bonin Islands (`japan.BONIN`, T-4405).
  The 38 non-city zones (T-420 stage 3) also leave out the Russian-administered southern Kurils
  and uninhabited parts under 5 km² more than 50 km from other land. Wards redrawn since the 2020
  census (Hamamatsu, 2024) are read as their whole city on both sides (`japan.CITY_OF_WARD`).
- **Population**: the 2020 census 500 m mesh, each mesh spread over its cells by GHSL; a mesh the
  outline cuts on land keeps its share of land inside. Suppressed meshes are already counted in
  their neighbour, so the mesh totals are the census's (Greater Tokyo within 0.01%).
- **Jobs**: the 2021 economic census 500 m mesh (persons employed, government included), spread
  inside each mesh by tier 0's proxy and scaled per municipality to the 2020 census's employed
  people by place of work (the economic census counts dispatched and multiple jobholders and no
  farms).
- **Curve**: one for every Japanese pack, d^-1.0 exp(-d/R) with no flat near end
  (`borders.json commute_reach_km`, T-5548 B, Anita 2026-12-09; see `data-register.md` "Commuting"), set against MLIT's travel survey by
  straight-line distance band (notes/T-5548.md H, J).
- **Work from home**, per cell: the census's share working at home in the cell's municipality of
  work (table 4; 0.5% in Chiyoda, 21% in Suginami: shopkeepers and farmers work at home in the
  suburbs, office workers do not, T-465), then MLIT's 2024 telework survey share of the region's
  employed, judged at 2 days in 5, on the rest: Greater Tokyo 0.15 (37.5%), Keihanshin 0.098
  (Kinki's 24.4%), Chukyo 0.078 (19.6%), every other pack 0.067 (16.8% outside the three).
- **Commutes between packs**: Japan's packs are one joint commute gravity (docs/zones.md 4), each
  pair across packs on the home pack's curve, cut at 150 km, with no cut at the lines between packs
  (`commute_reach_km`, T-5548). With the curve above the solve sends
  1.72x the 2020 census's commuters between packs (less telework; notes/T-5548.md J), shipped so.
  Prefecture lines inside a pack take no factor. Why it may not carry over: a
  symmetric crow-flies gravity misses one-way pulls (Shiga into Kyoto and Osaka) and mountain ranges.
- **Schools**: KSJ P29 points (no pupil counts); each 500 m mesh's children 0-14 x 0.9 go to the
  nearest elementary, junior high, compulsory or secondary school. Universities stay tier 0 (where
  no campus has a Wikidata count, as in Fukuoka, the national total is split by campus area).
- **Names**: OSM's `name:en`, else romaji from a kana reading (`japan.kana_romaji`, Hepburn with
  long vowels written short, so ASCII like every other name), else from the kanji's reading in a
  dictionary (`japan.kanji_romaji`, UniDic through fugashi), else kanji. The dictionary takes the analysis with most of the name in
  proper nouns, reads a split-off first 上 下 東 西 南 北 中 新 元 小 as in place names, a final 町
  as cho, ケ between kanji as ga, and writes a block as "N-chome"; about one name in four or five
  it gives is misread (against `name:en`, T-426). The kanji stays as a search alias.
- **Rail constant**: none (T-636), as everywhere. Japan's cycling to stations and its trains'
  share of commuting (Tokyo's 2020 census 52%) are not in the time and money the choice reads, so
  the packs' rail falls short of the counts where habit carries it. Check: Tokyo's and Sendai's
  station entries against the model's level.

## Homes ([demand-rules.md](demand-rules.md) M2 to M5)

- **People in institutions are not homes** (T-234). Why it may not carry over: censuses differ in
  where they count these people. Some count prisoners at their home address, not the prison
  (several US states now reallocate them for redistricting, though the 2020 PL file does not);
  register-based censuses (the Nordic countries, the Netherlands) count people at their
  registered address, which for long-stay inmates may be the institution or the old home; some
  publish institutional population only for large areas or not by type. Where no small-area
  figure exists, a global fallback is OSM `amenity=prison` and `amenity=nursing_home` polygons
  with a capacity estimate, and a population grid (GHSL, WorldPop) that spreads census totals by
  built-up area will put prisoners and residents of big care homes wherever the census put them,
  usually the institution's district. Elsewhere, where nursing homes are rare (most of Asia and
  Africa, where the old live with family), the rule matters less; where incarceration is far
  lower (Europe, Japan), prisons matter less too. Check, per country: does its census or register
  count prisoners at the prison, and is there an institutional population by small area; for one
  big prison per country, compare the population grid's cells over it with its capacity.

## Commute flows ([demand-kernel.md](demand-kernel.md) 4.4)

- **Distance curve shape.** Builds use d^-1 exp(-d/R km), with R from the country's
  `commute_reach_km` or `commute_reach_default_km` in `borders.json` (each country's reach and
  source is in [data-register.md](data-register.md) "Commuting"). Check the reach against observed flows
  between packs where available.
- **Older packs.** Readers use the curve in the pack header. Packs that had a flat end keep it
  until their next solve. In those packs a job in the home square weighs as much as one in
  the next square, f(d) = f(max(d, 2 km)). National reach curves have no flat end.
- **No trips under 500 m** (T-5980). Why it may not carry over: travel surveys differ on
  counting short walks (some drop trips under a few hundred metres or a few minutes, some count
  every one), so a survey's mode shares may already hold or leave out what this cuts. Check: a
  survey's share of trips under 0.5 km, and whether its mode shares include them.
- **Border factor.** Commutes are cut at national borders only ("Commutes between zones" below), never
  at a region's or a state's.
  Check: for each new country, whether its regional
  borders show any measurable effect in its flow data, and whether a city-state (Berlin, Vienna,
  Mexico City) shows one too.
- **Doubly constrained balancing, with a pull cap** (T-1000). Holds where job counts are reliable
  and most workers commute within the pack. Where jobs data is a proxy (GHSL, tier 0's
  building volume) a cluster of towns can have far more jobs than workers next to one with far
  fewer, and without the cap the balance sent workers hundreds of km between them (Golmud, Lhasa).
  Check, for a new country: the share of jobs held at the
  cap (`gravity.pull.held`), high only in thin, proxy-job country and on islands.
- **Long commutes, a set rate** (T-1000). 1% of every zone's workers commute to jobs 50-150 km
  away, a judgement for "low" (Japan's census has 1.6% of commuters crossing a prefecture line).
  Why it may not carry over: belts of commuter towns 50-100 km out (the Northeast Corridor,
  London's home counties) commute more than that, and the balanced layer carries some of theirs;
  remote country less. Check: the share of a country's commuters over 50 km against its census.
- **Job locations from registers.** LODES places jobs at the reporting establishment; head-office
  lumps (T-043) exist in other countries' registers too, and many countries have no workplace
  data at all (the GHSL proxy would replace it).

## Mode choice ([demand-mode.md](demand-mode.md) 4.3)

### The curve, islands, damping and propensity

- **The ratio curve** (T-918). Why it may not carry over:
  where trips are long and slow everywhere (India, Lagos), a ratio judges a 30 minute saving on a 3
  hour trip as worth little, which may undersell a fast intercity line there; the power 3 is
  Anita's choice for play, set against her two ceiling tests, not fitted to any survey. Check: a
  country's rail share by trip length against its travel survey, short and long trips apart.
- **The long-trip power** (T-5573, [regional.md](regional.md) 5.1 "Mode choice"). Longer trips split among
  rail, the car and the plane by the ratio curve written for any number of modes, steeper: each weighs
  1 / (perceived cost)^8 (`LONG_POWER`). Power 8 was Anita's pick (2026-12-07) from powers 3 to 10
  measured on ten published corridors (notes/T-5573-stage1.md): lower powers gave the plane too much of
  New York - Washington. No fade: a mode 4 times dearer keeps a sliver, unlike the city curve.
  Why it may not carry over: one power for all
  lengths and countries, set on a lone line per corridor; no power lifts a 120 km/h line between
  New York and Philadelphia past about 40% between the stations' areas (access, wait and fare hold
  it there). Check: the same corridors on the real network, and a country's long-trip survey by
  distance (MLIT's Inter-Regional Travel Survey, Eurostat, NEC FUTURE), at two lengths, so the slope as well
  as the level is seen.
- **Islands no road reaches** (T-2214, T-2216; demand-mode.md "Between two land parts", regional.md 5.1
  for places and zones on two landmasses).
  Why it may not carry over: where road ferries are part of
  the road network (Sweden's vägfärjor, Norway's riksvei ferries, the Philippines' RoRo routes,
  Indonesia's ASDP crossings) an island keeps a real car the model takes away, and a player's
  boat there fills with drivers who in fact cross by car; OSM ways a car can use but the public
  cannot reach still join (a private bridge, a service track over a dam); the gravity sends trips
  across water as if it were land, so a busy strait's island draws too many (Vashon about 3 times
  its ferry's riders, notes/T-2207.md 3). Check: per country, the people on parts other than the
  first against its known car-free islands, and an island's trips
  across against its ferry's riders.
- **Cost damping** (T-495). It shapes walking's share only: rail against the car is the ratio curve's, longer
  trips the long-trip power's. The form and power follow UK WebTAG's cost damping and long-distance mode choice studies. Why it may not carry over: the car's minutes
  are the US car's (speed, fuel, occupancy), so where long drives are slower (India, Lagos) a
  trip's scale falls further than its distance warrants. Check: a country's walk shares by distance, as
  "Walking the whole way" below.
- **Rail propensity** (T-636). None: `asc_rail` is 0 everywhere; Anita chose a sensible and
  clear model over fitting the real cities.
  Why it may not carry over: with no constant, habit, income, bus competition and what the car is
  good for show up only where time and money show them; countries where rail is the norm beyond
  its minutes (Japan, Switzerland) will look low, and where bus riders crowd the train (Seoul,
  London) high. Check: a new country's station entries against the model's level, and its census
  rail share by area where it has one; a country constant only where a real network's counts show
  a gap the worldwide value cannot close.

### Driving and parking

- **Driving alternative and parking at home** (T-854).
  Everyone can drive; drive times and costs are the US car's, and the car stands for every way of
  getting about but rail and walking. Parking at the home end needs only the pack's `pop`, so it is one rule
  in every country, with no car-ownership data anywhere. Why it may not carry over: density
  cannot see income, so a dense poor district where few own cars (Lagos, Mumbai) drives as much as a
  dense rich one, and a city of minibuses, motorbike taxis or bicycles is priced as if those riders
  drove; car ownership's real spread between countries (Paris's 65% of households without a car
  against Houston's few) shows only through density. Check: a city's rail share by area against its
  census mode share where it has one (T-509), dense cores against suburbs.
- **Routed drives** (T-275; between places T-279, T-2424, [regional.md](regional.md) 5.1). Why it
  may not carry over: the scale ties every city to New York's speed fit; shortest-distance routes
  undercount more where drivers keep to a sparse motorway grid (Los Angeles, Houston) and less in
  old street grids (European centres); OSM's classification differs by country (rural roads
  tagged `track` are not in the drive graph), and residential
  coverage is thin in parts of Africa and Asia, where the nearest road joined can be kilometres
  off. Ferries that carry cars (Hong Kong, Istanbul, Seattle, the Baltic) are not roads locally, so
  a city across a strait has only its bridges and tunnels; between places a car ferry counts only
  where OSM tags it for cars, and a ferry so tagged where few cars really sail (or one left untagged)
  shifts the pair. Check: per new country, the
  commute-weighted factor the pipeline reports and the median snapping distance (US packs:
  94-213 m); a city's ACS-like car commute times against the model's, as T-090 did; the market
  drives' log of car ferry lines and pairs with a ferry.
- **Long drives** (T-370, T-938).
  Why it may not carry over: 110 km/h assumes a motorway between the ends (US, Canada, western Europe); where long
  roads are two-lane or congested end to end (much of India, Indonesia, Lagos) the middle is far
  slower, and a sprawling metro whose dense core is wider than 10 km (Mexico City, Jakarta) is
  slow for longer. Check: a few typical door-to-door drives of 50-130 km per new country against the
  model's (notes/T-295.md has the US, Toronto and London ones), and the city's published average
  driving speed against the ceiling harness's `drive` output (notes/T-1147.md).
- **Parking** (T-380, T-372, T-440; by income T-2278, T-2677).
  Why it may not carry over: prices relative to wages differ (Tokyo, Hong Kong and Singapore
  dearer; much of the US Sun Belt, Africa and South Asia cheaper, with informal kerb parking),
  and free parking at work is commoner in North America than in Europe or East Asia; the 15 and
  the 8,000 are the first country knobs. Other cordons (Stockholm, Gothenburg, Singapore's ERP,
  Milan's Area C, Durham) join the list (`kernel::CORDONS`) when a pack covers them. Check: a day's parking price in
  a city's main and secondary centres against the rule, and a free-parking-at-work survey where
  one exists.
- **Driving to school** (T-3624, Anita 2026-11-18: "about twice", one factor and nothing else). A
  school trip's car counts twice in mode choice, everything a driver pays (the drive, ownership,
  parking at both ends) times `purpose::SCHOOL_ROW.car_mul` 2: pupils don't drive, a parent drives them
  and makes the trip too. It is read wherever the car is weighed for a school trip: the everyday
  layer's choice against rail and walking, its share walking with no rail, the trip explorer, and
  the outings across zone lines (`intercity/pass.rs`; their walking share with no rail is made by
  `bin/cross_everyday.rs` with the factor). University is its
  own purpose and keeps 1; commutes, the longer trips and the drive to a station keep 1 too.
  Why it may not carry
  over: where pupils travel alone young (Japan, much of Europe) or by school bus (the US, where
  "walking" also stands for that bus), the driving parent is rarer than this; where few households
  have a car the factor matters little. Check: a country's travel survey mode shares for school trips
  (NHTS, England's NTS) against the model's school shares.

### Walking and riding to a station

- **Routed walks** (T-275, T-1164). Why it may not
  carry over: the water mask is OSM's everywhere but Toronto (StatCan's); OSM's `foot=` tagging
  on bridges is good in Europe and patchy elsewhere, and trunk bridges are assumed to have no
  footway unless `foot=yes`, which drops real footways in countries that tag them on the road
  itself; walking ferries (Istanbul, Hong Kong's Star Ferry, Venice) are no walk; a bridge
  passing over an island joins the island (Roosevelt Island over the Queensboro Bridge).
  Barriers other than water (motorways, rail yards, gated estates, rivers in deep cuttings) are
  not barriers. Check: the probes in notes/T-275.md for a few crossings per city
  (`pack_walk --probe`).
- **Walking and riding to a station** (T-371, T-389; between zones regional.md 5.3). Nothing in it is per
  country: drive speeds come from density, parking from job
  density, and nobody lacks the ride for want of a car. Why it may not carry over: `p_ride` stands
  for getting the car out and walking from the car park, a North American picture; where the ride
  is mostly a bus, a share-auto or a motorbike taxi (Mumbai, Jakarta, Lagos) its fixed cost
  includes a wait and should be larger, and where cycling is the usual way to the station (the
  Netherlands, Japan) the ride is cheaper and shorter than here. The work or activity end walks
  only; errands of 5 km or more ride like commutes, though a lift or taxi to the shops may be
  rarer than one to work. The regional layer uses the same rides:
  commutes between zones at the home end, inter-city trips at both ends with only a drop-off
  (`d_drop`) at the far end, which stands for a taxi or a pick-up; where taxis are cheap and common
  (much of Asia and Latin America) the far end is easier than this, and where long trips end at a
  rental car or a long walk it is harder. The
  weights are fitted on New York only (T-372). Check: the share of rail riders
  reaching the station by car or bus per sampler city (UK NTS for London, Metrolinx surveys for
  Toronto) against the model's home-end ride share (rail trips at the ride access entries, `Subzones::ride`).
- **Where a selection's train riders are drawn** (T-1920, demand-kernel.md step 5, `flows`).
  Why it may not carry over: where stations are dense (Tokyo,
  Paris) nearly every cell is in reach and nothing moves; where stations are far apart a far
  subzone's riders gather on its cells nearer the station, more than in New York.
- **Walking the whole way** (T-558, T-636, T-3888, demand-mode.md "Walking"). Why it may not carry over: walking tolerance
  differs by climate, culture, street design and safety, and the share who can't walk far with age
  (people 65+ are 29% of Japan, 3% of Nigeria). Check: a country's travel survey walk shares by
  distance (NHTS, England's NTS, France's EMP, Japan's person-trip surveys) and its census
  walk-to-work share.
- **The boarding cost** (T-3888, T-3910, T-4041). One number for every place. Why it may not carry over: the
  depth of stations (Moscow's or Kyiv's
  deep stations take minutes of escalator, a street-level light rail none), lifts and escalators. Check: station
  access times from a travel survey or an
  operator's published entrance-to-platform times.
- **Trams** (T-2926). A tram line is a rail line: it boards as any line does (the boarding cost's 2 and 2
  not at a stop on the street), each tram section counts as three quarters of a rail car in seats, rated and crush loads,
  and a cell keeps at most 3 stops served only by tram lines among its 6 nearest stations, so a street of
  close stops does not crowd out the metro a short walk away. A stop a metro or rail line also serves is
  an ordinary station. All three are one number for every place, for commutes, everyday trips and the market
  (longer trips, and commutes and outings across a zone line) alike (T-3909, T-3919). Why they may not carry over: where
  trams run in mixed traffic with long waits at signals or are unreliable, the missing boarding penalty
  makes them too attractive; where trams are the main mode (Melbourne, Zurich) a cap of 3 undercounts
  how many tram stops people choose among. Check: a city's tram boardings per route-km against its
  published ridership (Melbourne, Zurich, Toronto streetcars).

### Value of time, income and crowding

- **Value of time and fare sensitivity** (T-1277, T-1521, T-2670). A fare dollar costs 4.4 x
  (GDP per head / $90,000)^-0.5 perceived minutes, by the country the trip starts in. The 0.5 at market
  rates is the low end of the evidence (notes/T-2668.md); Anita prefers
  the gentler scaling ("seems like a good compromise"). Why it may not carry over: incomes differ within a
  country as much as between (a Mumbai suburb against Bandra), which the local layers ignore, and
  their car's money should scale too. Check: a country's transit fares against its
  income, and its fare elasticity where a survey publishes one.
- **Starting fares** (T-1906, T-2670, [track-and-service.md](track-and-service.md) "Fares and the ledgers"). Simple on
  purpose (Anita): one straight line times each country's income scale; real short
  metro fares sit at 0.5-2x these. Check: a country's published fare at 50-150 km against it (notes/T-1521.md).
- **High-speed fares** (T-1626, T-3338, track-and-service.md "Fares and the ledgers"). The default multiplier sits under the real premium (about 1.5)
  because beside a parallel local line 1.5 left a high-speed line a third of the riders 1.0 did
  (notes/T-3310.md). Why it may not carry
  over: where high-speed rail is priced near conventional rail (Spain's Avlo and other low-cost
  services) the default overcharges. Check: a country's high-speed fare a km against its ordinary one.
- **A line's own fare multiple** (T-3567, T-3578, track-and-service.md "Fares and the ledgers"). Mode choice, station choice, the market's income groups and
  the trip explorer read it in each station pair's cost (`trip_base_mul`): where riders split between lines the pair takes the
  frequency-weighted mean of each branch's largest, exact on a single route and a little under the riders'
  mean where a split follows a line with a multiple. Choosing between routes inside a strategy does not see
  it. Income takes what the multiples add past one base (`base_extra`, below 0 under 1) into the network's
  pool of base fares, shared between lines with each line's weights and its cap of bases a boarding times
  its own multiple, and never below 0: a line at 0 takes no base. Which line's multiple set a trip's
  base is not traced; the pool's network-wide shares stand in.
- **Income groups on longer trips** (T-1431, regional.md 5.1). Not in the local layers: there it would cost
  about 2.4 times the solve time (notes/T-1431.md). Why it may not carry over: a quintile table is a national average (cities
  are richer than the countryside), survey years differ by decades, and the trip rate by income
  within a country is taken from the one between countries. Check: a country's long-distance
  travel survey by income band.
- **Which line riders take** (T-4041, T-4050, T-4250, demand-kernel.md step 4). Why it may not carry over:
  elsewhere real timetables also space lines that share only a
  platform or meet at a junction, and where riders check a live departure board or an app they
  know the next train, which this rule assumes they act on. Check: the split between an express and a local on
  a corridor with published line counts.
- **Waiting and crowding penalties** (the wait and the change in demand-kernel.md step 4, the crowding curve in step 7).
  A wait counts as plain minutes, half the headway, with no
  weight (Anita, T-585), where the literature (mostly US and European) weighs a platform wait
  1.5-2.5 times a minute aboard and a long wait at home before a known departure less. The
  crowding penalty's shape is from that literature too, but it starts only at 70% of a car's rated
  load of 160 (Anita, T-710, kept by T-2186; the literature starts it where the seats run out, 44
  a car); riders in Tokyo or Mumbai tolerate crowding very differently. A change costs a
  fixed 2 perceived minutes beyond its wait and walk (Anita, T-717), where the literature puts
  5-15 perceived minutes on one, wait and walk often included. Why it may not carry over: where trains are
  sparse and timetabled (rural lines; the market's inter-city trips have a planned wait, T-1430) riders plan for the departure and the half
  headway overstates the wait, while on unreliable or exposed platforms a minute feels longer.
  Check: station entries against the counts, where a wait weight shows up as too much or too
  little pull to frequent lines.
- **Route choice by relative difference** (T-710, demand-mode.md "Access and
  egress"). Set by judgement, not fitted. Why it may not carry over: the trip's length comes
  from the straight line at an assumed rail speed, so a country with slow rail (or long access, as
  where riders ride to stations) has longer real trips than the rule assumes and gets a choice
  slightly too sharp. Check: the trip explorer's share on the clearly faster route of a few
  trips with unequal options, and station entries against the counts.
- **Crowding rounds** (T-434, demand-kernel.md step 7). At most three. Measured on New York and Tokyo-sized grids, where the
  peaks still move a few percent at round three; a far more crowded network (Mumbai) may need a fourth peak round.
- **Riders left behind** (T-188, demand-kernel.md step 7; T-575, step 4). Nobody rides a full line the other way to
  board upstream, though Tokyo riders do (gyaku-nori). Why it may
  not carry over: crush loads differ (Tokyo's worst lines run at twice the rated load, 320 a car,
  and Mumbai packs more, pushers included, so "full" comes later; London and Chinese metros reach
  only about 1.3 times theirs, notes/T-2147.md; many European systems run emptier); where riders are
  routinely left behind (Mumbai suburban, Lagos, Chinese metros with
  queue control at the station entrance) they plan for it, and the perceived weight of that wait
  may be lower, while elsewhere one missed train feels much worse than its minutes; the peak
  shape within a period is US commute timing. Check: published crush capacities per car for the
  country's stock, and left-behind or platform-queue surveys where they exist (London's and Hong
  Kong's operators publish some).
- **The trains' room, as a queue** (T-1070, T-1255, demand-kernel.md step 7). Why it may not
  carry over: where a line runs past 150% for real (Tokyo's worst lines at 200%, Mumbai's peaks,
  with pushers) the cap holds rail lower than it is; where
  riders shift their trips to the peak's shoulders rather than queue, the shape overstates the
  queue; and patience on a platform differs by place (Indian and Chinese metros queue long at
  security and gates already). Check: peak-hour line loads against the operator's stated
  capacity, platform-queue or left-behind surveys (London's and Hong Kong's operators publish
  some), and whether the busiest lines' daily riders come out near their published counts.

## Other purposes

### Everyday trips

- **Everyday trip rates and distance scales** (T-509, `pipeline/everyday_rates.py`, the
  pack's `everyday` block). Each country's weekday outings a resident
  from its national travel survey: legs by purpose, the leg home under the activity it leaves,
  halved (surveys with a "return home" purpose spread those trips over the purposes first),
  errands = shopping, personal business and escorting, social = leisure, visits, meals out and
  exercise, business left out. A country with no survey in that file takes the median,
  0.497 / 0.291 / 0.044 (errands / social / medical). Every country's total is held to 0.4-1.2 outings a day, all
  purposes scaled alike (T-7217). The distance scales are one worldwide set (T-637;
  [demand-rules.md](demand-rules.md) M20), set for the share of trips
  under 2 km, not the mean, since surveys agree on that share (about half of everyday trips in New
  York and London alike). Why the rates may not carry over: surveys
  differ in what they count (short walks, trip chains, ages 5 or 6 and up, a weekday or the whole
  week), medical is split out only in the US, Brazil and Japan (elsewhere 0.044 is taken out of
  errands), and poorer countries' surveys (Sao Paulo 2.0 trips a resident) run far below rich
  ones', so the median is a rich-country default for Lagos or Mumbai. Why the scales may not: a
  city where errands are a long drive (US exurbs, car-built new towns) has fewer short trips than
  New York or London. Check: a new country's national survey by purpose and its share of
  everyday trips under 2 km, and its rail share by purpose against the game's everyday rail
  share.
- **Central destinations** (T-1092, demand-rules.md M21). Why it may not carry over: the density weight
  squares the attraction, so an error in the attraction proxy (tier 0's blend of jobs and OSM
  places, an estimated jobs lump) is amplified in where long trips end; and a polycentric city
  with weak centres gets its tail spread over many small ones. Check: a country's survey share of
  everyday trips over 5 km, and which zones take the most central trips (notes/T-1092.md) for a lump that is not a real centre.
- **Everyday samples** (T-397, T-1874, T-5953, demand-runtime.md "Which packs a worker holds"). A method with no data of its own, so it carries over as
  it is. Why it may not: a site far bigger than New York's largest campuses still has 100 homes,
  each standing for a wider area.
- **Social destinations** are population, leisure jobs and parks (46 / 46 / 8%, T-196). ATUS 2023
  puts only 23% of US leisure outings at someone else's home against the model's 46% population
  draw (the population draw also stands for neighbourhood leisure LODES misses), worth a look
  with any non-US survey.
- **Everyday destinations** (T-453, T-456). Errands are drawn by jobs in
  retail and personal services, leisure by jobs in food, accommodation, arts and recreation (LODES
  CNS07 + CNS19 and CNS17 + CNS18), as relative weights scaled to 15% and 8% of the pack's jobs.
  - *Where a country publishes jobs by sector by small area* (the config's `everyday` hook): a
    cell's jobs x its unit's sector share. Head-office units are left out (Japan), as are professional
    bodies' offices (England's SIC 94).
  - *A source is used only if plausible*: its total 8-20% of the pack's jobs for
    errands, 4-15% for leisure; and under 5% of it in 2 km zones holding over 3 times their share
    of both residents and the purpose's OSM places (+1 a zone), skipped where OSM is under 30%
    complete. A country's source is judged on its
    best-mapped metro (Japan's on Tokyo) and its sparser packs run only the level test, since
    their OSM misses roadside malls and resort hotels. Toronto's retail and other services fail
    it (suburban business parks with retail jobs), so Toronto's errands use the fallback.
  - *Elsewhere*: per purpose, c =
    min(1, OSM places per 1,000 residents / R), R = 5 errands, 3 leisure; each 2 km zone's base =
    0.75 x its share of jobs + 0.25 x its share of residents for errands (jobs alone for leisure);
    weight = base^(1 - c/2) x (OSM places + 1)^(c/2), normalised; inside a zone by OSM places,
    else jobs. Thin OSM leaves the base; complete OSM gives the geometric mean.
  - Why it may not carry over: small-area counts are rounded or suppressed; a sector table can mix
    wholesale or head offices into retail (the check catches the big cases); the fallback's base
    is the jobs proxy where a country has no workplace counts, and its OSM half follows mapping
    effort. Check: a household travel survey's shopping destinations by zone (Sao Paulo's OD 2017).
- **Parks** (T-196, demand-rules.md M18, M19). Why it may not carry over: the outdoor share depends on
  climate and culture (Nordic and Australian cities likely more, hot or very dense ones less, and
  ATUS is a year's average with no season); the reserve rule reads English names ("Park",
  "Recreation Area"), so other languages need their own words or the quarter for every reserve;
  OSM tagging differs by country (UK commons and recreation grounds are counted, but whether a
  country maps its urban parks as `leisure=park` at all needs a look); the half-point of 2,000
  residents per km² is absolute (about a US inner suburb), so in dense cities (Mumbai, Dhaka,
  Seoul) almost every park saturates and only size separates them, which is probably right.
  The size exponent 0.5 and the 2 km reach are
  judgement, not fitted. Check: a national time-use survey with a location code (the UK and most
  of the EU have HETUS-style diaries) for the share; park visit counts (mobile-phone or ticketed
  parks) in one city per country for the size and population terms.

### School, airport, medical and attractions

- **School and university.** NCES and IPEDS are US-only. Abroad: national school registers where
  they exist, OSM school and university points with an enrolment estimate otherwise.
- **Airport** (T-142, T-2896): FAA enplanements are US-only; OurAirports is global but needs a
  passenger figure. Outside the hand-built US and Ontario packs the figure is a published count where
  `pipeline/airport_passengers.csv` has one (national tables for China, India and Turkey; an operator's
  or statistics office's newer year where Wikidata's is old, T-4657), else Wikidata's patronage (P3872): whole
  years only (no month or
  part-of-traffic figures), the newest year outside 2020-22 from 2016 on, else the newest. The newer
  of the two wins; one year in both takes the lower (her rule, 2026-11-12: at or a bit under
  published figures, never over). Passengers / 2 are boardings. An airport in that table is
  taken even where OurAirports has no scheduled service. An airport belongs to the zone whose outline covers
  it, else (T-6245) to the nearest zone of its own country within 1 km, so a few hundred metres of coast drop
  none and a foreign airport just outside stays out. Gibraltar's is Cádiz's, whose outline holds Gibraltar
  ([zones.md](zones.md) 2, "Guests"). Its terminals snap to a cell within 3 km;
  one that places nothing is warned of in the build log. The O&D share (passengers not connecting)
  is the city's config, else `enrich_airports.HUB_OD_SHARE` (1 minus the published transfer share,
  rounded down), else DB1B for a US airport, else 1.
- **Airport staff** (T-4657, Anita 2026-11-28). Where tier 0 spreads jobs across a pack or within a district (`district_jobs`),
  each airport's land (the points within 3 km of its OurAirports point) is topped up to its staff:
  a published count in `enrich_airports.AIRPORT_STAFF` (Incheon 94,000, Hong Kong 60,000), else 800
  a million passengers both ways (published counts run 500-1,300). The jobs come from the rest of the
  pack or, in Hong Kong and Singapore, from other cells in the airport's district. Its share stays fixed.
  An airport that already has more jobs keeps them. Staff are ordinary
  commuters. Other packs with workplace counts (LODES, BRES, INSEE, the Pendleratlas, DENUE, Japan's census
  mesh, Shanghai's census) have them already and are left alone, as are airports on a guest's land
  (Gibraltar's), whose published jobs count them. It is in tier 0's jobs step, so a pack gets
  it when it is built again (a world run's row, a hand pack's `build_city.py`); the light pass does
  not reach it.
- **Airport trips across zone lines** (T-2896). The pack keeps its share
  of each airport's outings (GHSL people x exp(-d / 20 km) inside its boundary); the rest, the
  people outside it, go to the neighbouring packs through `cross_everyday` ([zones.md](zones.md) 4a). Unbuilt
  land and sea keep
  their share out (never handed to the built packs). People in another country (Natural Earth's
  outlines) count at the border factor the draw gives them (`borders.json`; T-3501), so the pack
  keeps what its neighbours cannot take: Hong Kong's people in Shenzhen weigh 0.05. A pack whose header has no
  country takes the registry's in the draw.
- **Big airports reach farther** (T-3502; everyday.rs `air_far`). An airport's O&D
  passengers a year over 10M, kept between 1 and 3, multiply its 20 km decay and its 80 km reach,
  the reach at most 150 km and faded over its last 40 km (40-80 km at 10M and under): 20M
  is 40 km and 150 km, 30M and over 60 km and 150 km. Its size is its terminal cells' outings (cells
  within 4 km together) plus its sites' `outside_outings`, x 732; tier0's pack share and
  `cross_everyday`'s draw take the same decay and reach (each site's `decay_m`, `reach_m`; a site
  without them keeps 20 and 80 km), so trips from cities in other zones (Suzhou to Pudong) come
  with the next airports step and cross_everyday; until then a pack holds only its own 80-150 km.
  Set on the CAA's 2023 survey of terminating
  passengers by county and region against the rule on GHSL people (notes/T-3502.md). Why it may not
  carry over: all of it is the UK, where few airports serve many people; the 10-30M ramp is
  judgement, and Birmingham (12M, about 10% from 80-150 km) stays under it. Check: an airport
  survey of where passengers start, outside the UK (Massport's Logan survey, Incheon's).
- **Medical** (T-142, T-387; `enrich_medical.py`, numbers in `pipeline/hospital_beds.json`). OSM
  hospitals, clinics, doctors and dentists everywhere; a hospital draws 1,000 visits a year a bed.
  Beds are OSM's `beds` where tagged; else 0.5755 x the square root of the site's floor area in m²
  (its buildings' footprint x levels, 5.75 levels where a building has neither levels nor height,
  or 1.625 m² of floor per m² of site where the site's area gives more), between 20 and 1,500; else,
  for a hospital mapped as a point, 47. Those numbers pool the packs where OSM tags beds well
  (`pooled_from` in that file), New York held out to check them.
  Every pack's hospitals are then scaled together to the World Bank's hospital beds per 1,000
  people (SH.MED.BEDS.ZS, the country's latest year; the world figure where the country has none,
  as for Taiwan) times the pack's population, and no site keeps more than 5% of the pack's beds or
  1,500, whichever is more, and never over 4,000 (the excess goes to the others in proportion).
  The scale sets hospitals against clinics and doctors; the shape only shares beds among
  hospitals. A pack with no OSM facility at all (rural Chinese counties, T-897) spreads its visits
  by jobs, so the purpose stays. Why it may not carry over: floor area is a weak guide, little better than giving
  every hospital the same size (notes/T-387.md); point hospitals are small private ones in Mumbai and Lagos but large ones in New York;
  some countries' latest World Bank year is old (Nigeria 2004, 0.5); and a national rate
  undercounts a city that holds its region's referral hospitals. Check: a national register of
  beds by hospital where one is open (Brazil's CNES, T-506).
- **Attractions** (T-263, `pipeline/attractions_json.py`, demand-rules.md M31 to M38). Global
  constants, except where a country's people hardly read Wikipedia: residents' outings and tourists'
  views in mainland China times 5 (blocked there) and South Korea times 2.5 (Namuwiki), observation
  towers excepted (T-1935; Anita: per-country attraction factors are fine). Why it may not
  carry over: the country factors rest on few figures (China 18, Korea 7), and another country
  where Wikipedia is little read would need its own; views follow fame abroad as well as visits, so a
  famous place with no figure runs high (the Oriental Pearl Tower 5.5M against about 3.4M, Delhi's
  Red Fort 7.4M); the staff rule's 2,000 and 1,000 are judgement, set on Disneyland and the Met; domestic
  tourism is one trip a person everywhere, rich or poor; a country's tourists see only its own places
  (a Belgian day trip to Paris counts at Belgium's places); the area limit cuts a resort far from town
  under its counts (Walt Disney World's parks to about half); a figure can be a whole institution's or a
  slip (the build estimates any above 25M); a country whose places have few editions (Nigeria,
  Brazil) gets few attractions. Hotels are not in the packs, so leisure jobs stand for where
  visitors stay. Check: a national tourism board's visitor table for a country's top places,
  against the file's figures.

### Timing, weekends and superholidays ([demand-rules.md](demand-rules.md) "Calendar")

- **Trip timing.** Period shares and departure profiles come from US data (ACS B08302, NHTS).
  Work hours, siesta patterns, school hours and late evenings differ by country.
- **Weekends** (T-260, T-262). England's NTS 0504b gives nearly the
  same as NHTS for the weekend as a whole, so the shape holds at least for rich car-owning countries. Why
  it may not carry over: the weekend is not Saturday and Sunday everywhere, so each country's legal
  weekend days decide which days run on these rates, its day of rest on Sunday's
  ([world.md](world.md) "Calendar"), but six-day working
  weeks in parts of Asia and Africa are not in a legal calendar; where Saturday work and
  school are common (Japan's and Korea's Saturday schools until recently, retail and informal work
  everywhere) weekend work and school run higher; where shops close on Sundays (Germany, Austria,
  parts of Switzerland) Sunday shopping collapses further than the US Sunday's 1.05 while
  Saturday's rises; and where public holidays cluster (Golden Week, Chuseok, Chinese New
  Year) the long-distance factor is a holiday matter, not a weekend one (below).
  The weekend also keeps the weekday's
  crowded route choices, which matters more where weekday crowding is extreme (Tokyo, Mumbai), but
  runs its own trains (T-3521). Check: each new country's national travel survey by day of week and purpose (most publish it:
  MiD Germany, ENTD France, the Japanese person trip surveys, the Korean household travel survey),
  and its legal weekend days.
- **Superholidays' days away** (T-264, world.md "Calendar"). One strength everywhere, a game choice (Anita,
  2026-10-26), not a measurement. Why it may not carry over: how many leave town differs (China's and
  Vietnam's migrant cities empty far more than New York at Thanksgiving), and where a holiday's
  name is not in the list (a national day off that people travel on) nothing happens. Check: a
  country's rail ridership over its long holiday, and whether its big holiday is in the list.
- **Superholidays' going-out and coming-back days** (T-1373, [demand-market.md](demand-market.md) "A superholiday's
  lean"). Population and density alone, from any country's
  zones; no birthplace table (Anita, 2026-10-26: home trips by population with a boost towards
  rural areas, small towns and smaller cities).
  Why it may not carry over: where people go home is a country's migration history, not its
  sizes (Shenzhen's go to Hunan and Guangxi, not its neighbours; a country whose cities grew from
  their own countryside has its home trips short), and one strength everywhere overstates a
  Thanksgiving next to a Spring Festival. Check: a census table of birthplace against residence
  by province or state, where a country's flows look wrong in play.
- **Weekend, holiday and superholiday trips to touristy places** (T-1374, T-5958, demand-market.md "A superholiday's
  lean"). Why it may not
  carry over: attractions.json shares a budget by
  Wikipedia page views, so a place few read about reads as untouristy (mainland China, where
  Wikipedia is blocked, reads low); beaches, ski resorts and most lakes are not attractions there
  at all. Check: a country's top destinations by its tourism statistics against the zones that
  come out touristy.

## Network and stations ([demand-kernel.md](demand-kernel.md) 4.4)

- **Station merge and walking transfer distances** (100 m merge, 300 m walks). Fine for US
  stations; very large hubs (Shinjuku, Châtelet) have transfers over much longer underground walks.
  A bus stop's walks reach 150 m (`network::BUS_WALK_M`, T-4079, Anita 2026-11-23: at 300 m a dense
  bus network's connections looked "kinda silly / web-like"), against 300 m between stations.
  Merged bus stops' lie: a ride between two stops of one group is lost, which
  shows on short lines with close stops and on Auto lines (stops 400 m apart), about 1% of their riders.
  Two stations the player kept apart (T-4048) have a lie too: riders could still walk the
  street between them, and two stations on either side of the split that the distance rule did not link
  (100-300 m apart) still are a walk.
- **Complexes as transfer points** (T-161, T-197, T-717, step 4). Set by judgement to agree with the existing walks, not
  fitted. Why it may not carry over: in deep, crowded hubs (Shinjuku, Châtelet, Moscow's linked stations,
  London's Bank) a long interchange is slower than 1.2 m/s on the straight line x 1.3 (stairs,
  escalators, crowds, levels the plan view does not see), and riders weigh it more heavily. A
  change across a platform costs its wait and the fixed 2, as in a cross-platform design (Hong
  Kong, Singapore); riders elsewhere may dislike changing more than that (the literature's 5-15
  perceived minutes a change). Check: published
  interchange times for a few big hubs (London's TfL interchange walk times, Tokyo station transfer
  guides) against what the rule gives for the same platforms.
- **Passages** (T-1281). A change between two stations the player joined by a passage walks the
  straight line between the platforms' centres at 2 m/s (moving walkways, no detour), weighted
  1.39 like any transfer walk, with the boarding's wait and the fixed 2 perceived minutes. Set by
  judgement (Anita's yes, 2026-10-25), not fitted. Why it may not carry over: real long passages
  (Paris's Chatelet, Tokyo's Otemachi, Hong Kong's Central-Hong Kong walkway) have stairs, gates
  and crowds that slow them below 2 m/s, and riders dislike them more than their minutes say.
  Check: a few published passage times against the rule.
- **Bus connections without a passage** (T-4079, Anita 2026-11-23: "raw connections lose 1
  minute"). A change on foot touching a bus stop or a bus station, through no passage, takes 1 real
  minute more than its walk (`network::CONNECTION_MIN`, in the walk edge, so the walking rule counts it
  too), so a passage there saves that minute; train-to-train walks are unchanged. A judgement figure,
  the size of a station building's saving. Why it may not carry over: a kerbside change between two
  bus stops can be quicker than a station's, with no stairs or gates. Check: none needed; it is the
  player's to buy away.
- **Bus stop connections** (T-4083, Anita 2026-11-24: free, no upkeep). A bus stop the player connected to a
  station or another bus stop (a kept stop's connections, up to 1 km) is in that station's complex in the
  snapshot (`clockDemand.joinConnected`): riders change on foot between them at any distance, the walk plus
  `CONNECTION_MIN`. Such a place is never folded into a run of merged bus stops (`busmerge::unmerge_connected`),
  whose walks reach only 150 m. A kept stop joining two stations makes them one complex for demand, not for the
  app's complexes, as station links through a third station do.
- **Changes inside a station building** (T-2220, T-2276, step 4). The walk between
  platforms and any transfer fare are unchanged (with the walk cut too, a building that left one
  line's platforms outside swung a parallel line 83% on New York). Flat judgement figures the
  player buys; they read nothing local. Why it may not carry over: some real hubs are slow to
  change in however big their roof (Shinjuku, Chatelet, Penn Station's levels), where signage,
  stairs and crowds, not the roof, decide the time. Check: published interchange times inside a few
  big single-roof stations (Berlin Hbf, Tokyo, Grand Central) against the rule's.
- **Island platform changes** (T-3978, T-5166, step 4). Flat judgement figure; reads nothing local. Check:
  none needed beyond the kernel test and ceiling tests unchanged.
- **Station upgrades in demand** (T-1281). A park and ride takes 10
  perceived minutes off a ride's fixed 15 to or from that station; a waiting room counts the
  half-headway wait there at 0.8 of its minutes, in route choice as in mode choice. Why they may not carry over: the
  value of a car park depends on car ownership and parking elsewhere (in a city where few drive
  it does little, which the ride's other costs already show); the shelter discount stands for
  seats, heat and cover, worth more in harsh climates. Check: rail shares at a city's park and
  ride stations against nearby ones without.
- **No train slower than walking** (T-1059, T-2265, T-2307; step 5). A rule of sense rather than a fitted
  number, and it holds anywhere: nobody takes a train that takes longer than walking there. What can differ by place: straight lines stand for both walks, so where
  streets are far from straight on one side only (a station across a motorway or rail yard, a gated
  campus, hill towns with long stairs) the rule can keep or refuse a pair a real rider would not;
  and where walking stands for cycling or a short bus (Amsterdam, Tokyo's suburbs) the real
  alternative is quicker than the walk, so the rule is if anything kind to the train. Everyday
  outings across a zone line have no such check (the regional layer has no walks to compare).
  Check: in a city's trip explorer, a few short trips beside a station that the rule refuses.
- **The service span** (T-842, step 4). Anita's range, 2026-10-21; the shape
  and the median of 1.7 h are judgement, not fitted. Why it may not carry
  over: the arrival shape it weighs riders by is the US one per period (the busiest-hour factors),
  and where people plan around a timetable (long-distance and rural lines, Swiss or Japanese
  regional clock-face service, a country whose last trains run past midnight) the tolerance is
  longer than a turn-up-and-go rider's; on long trips the cost ratio (4.3) already makes the
  extra minutes weigh less. Check: night and late-evening rail shares on a real network with
  service ending early (a commuter line without evening trains) against the model's.
- **Bus corridors** (T-1464, T-3856, T-4224; reach in step 2, boarding, ride weight and least wait in step 4; the bus's
  run time in [track-and-service.md](track-and-service.md) 6.7). Judgement
  figures, not fitted. Why they may not carry over: bus speeds
  run from about 10 km/h in dense Asian and African centres to 25-30 in North American suburbs, and
  the model gives every dense centre a bus lane's speed (Seoul's median lanes, Anita 2026-11-09), so
  buses where traffic holds them up in reality are faster here than real ones;
  where buses are informal or fares flat and separate (minibus taxis, many Latin American cities),
  the one fare curve and the free change to rail overstate the feeder; a 500 m corridor is long
  where people with cars will not walk that far to a bus, and short where blocks are huge. Check: a
  city's bus ridership per route-km against the model's on a similar drawn network.
- **Ferries as lines** (T-2195, T-3892, step 4; speeds and sizes in track-and-service.md 6.8 and 6.9, the ferry
  multiples in its "Fares and the ledgers"). Why it may not
  carry over: real ferries are priced every which way (Staten Island's is free, NYC Ferry's and
  Sydney's apart from the metro, Istanbul's the metro's), so one curve and one multiple stand for all
  of them; a real boat holds 150 to 4,500 riders; demand's walks over water (three times a metre on
  land, standing for small ferries and bikes) stay, so a water crossing has its walk beside the
  player's ferry. Check: a drawn harbour ferry's weekday riders against the real one's at a similar
  headway (Staten Island about 70,000 a weekday before 2020 at a boat every 15-30 minutes).
- **Ferry fans** (T-2196, T-3892, demand-mode.md "Ferry fans"). Why it holds: harbour ferries carry visitors and
  day-trippers beside their commuters wherever they run, and the ride is the outing as much as the way there.
  Why it may not carry over: where a ferry is a plain commuter crossing with nothing to see (a short
  river shuttle) the fans overstate its weekend riders; a sightseeing cruise that goes nowhere is no
  trip at all here; a long scenic crossing could draw fans past a direct train beside it, bounded by
  the share. Check: a harbour ferry's Sunday riders against its weekday's, where the operator
  publishes both.

## Intercity ([regional.md](regional.md) 5.1)

- **The world market's long trips** (T-377, T-7600). Both the ground and the faraway
  levels fit country totals at 100-300 and over 300 km (notes/T-7600-plan.md).
  Each directed country pair has a number fitted to travel counts
  ([data-register.md](data-register.md) "Trips abroad by border").
  Check country totals against national travel surveys and cross-border counts.
  A single number for a country pair can leave trips between large neighbouring cities low.
- **Trips within one zone** (T-3509, Anita 2026-11-18: "yes, all trips within should count"). The
  market's trips between two 6 km zones of one zone, its longer trips (25 km and more apart) and the
  long commutes that stay in their own zone (T-1000), count in that zone's Trips within, so in its
  train share and goals, with its local trips; its bubbles count them at both ends as its trips with
  other places (ui-demand-views.md "Local trip bubbles"). Before a game's first line there is no market, and
  the figure is the local trips alone.
- **Holiday places** (T-6846). Coverage depends on OpenStreetMap hotels. Japan's 79 listed resort
  towns draw nearby trips from reported visits, which prefectures count differently. Some
  count a person twice for two visits. Check a resort station's riders against the game's
  on a drawn line (Hakone-Yumoto, Atami).
- **Attraction inside a pack** (T-377). Before holiday extras, `population + 2 x jobs` is rescaled to the pack's people, so
  a pack counts as many people as the world field around it, its jobs only moving where in it trips
  end. Where Kontur and a pack's census differ the pack's near pairs move by the gap.
- **A zone's stations** (T-6875, 5.2 and 5.3). Why it may not carry over: a zone with more than two
  uncovered long train lines each from its own separate terminus (London or Paris style) keeps the
  two longest and can still crowd out a shorter ferry or regional line. Check: the trip explorer's
  served share on a country's main inter-city pairs, against the share of trips with a station in
  reach.
- **An inter-city trip's planned wait** (T-1430). Set by reasoning on Anita's call ("a 2 hour wait
  is fine"), not fitted (notes/T-1411.md). Why it may not carry over: where long-distance trains
  need booking days ahead, or run once a day, a 30 minute cap undersells the cost of a sparse
  timetable; where trains are late often, arriving early costs more. Check: rail's share on
  corridors served every 2 hours or less often against published shares.
- **No car between landmasses** (T-377, T-2216). A ferry is no link; "Islands no road reaches" above has why it may
  not carry over.
- **Air door to door** (T-378, T-1564, T-1521). The fare is one simple rule on purpose (Anita: predictable for the
  player). The starting rail curve sits under real long-distance rail fares,
  so a player who raises long fares to real levels meets the plane.
  Why it may not carry over: fares (the US pays about twice Japan and
  Europe; low-cost India, subsidised routes), airport times (US security is slower than a Japanese
  domestic flight), and a single 1M-passenger floor. Check: each country's air and rail share on
  its big corridors (MLIT for Japan, Eurostat's air O-D counts, DB1B).
- **Cars carried over water** (T-712). Toll bridges (Øresund, the Great Belt, Honshu-Shikoku) stay free like every toll
  road (T-270). Why it may not carry over: each crossing (the Channel, the Tsugaru Strait) is named by hand; a new
  fixed link that carries no cars (a rail tunnel) needs its own entry.
- **The longer trip's car** (T-276, T-279, T-1521). A car's running cost a km is per country (`countryIncome.json` `car`):
  pump price, plus the motorway toll where tolls go by
  distance on most of the network (Japan, China, Korea, Taiwan, France, Italy, Portugal, Greece,
  Croatia, Serbia, North Macedonia, Turkey, India, Mexico, Brazil); vignettes and the few tolled
  corridors elsewhere (the US, Spain, Poland) count nothing. Upkeep is left out: riders weigh what
  they pay on the trip. Why it may not carry over: a pump price is one day's, tolls are national
  rates on sample routes, and motorway speeds, occupancy and car ownership vary by country too; GRIP4's roads are
  its 2018 release's, so newer motorways are missing, and free flow runs 10-13% fast against traffic in dense
  corridors. Check: a fuel price and toll regime per country; a few routed
  drives between its biggest places against OSRM's.
- **Commutes between zones** (T-276, T-4721, [zones.md](zones.md) 4; their car and walk in regional.md 5.1). Their car, and the outings', is the local car
  from each end's density, so it carries over as the local car does; they walk under the local walk reach. Why that may
  not carry over: a straight line over water or a barrier between the zones walks more than it should,
  as the outings' does. Check: the walking share of the commutes into a zone from across its line, against its census.
  Overseas packs follow their pack country's commute reach.
  National borders default to 0.05, Europe's open-area land borders 0.10 except Italy–Slovenia (0.05),
  India–Nepal 0.07, closed borders 0;
  pairs with their own number (Mexico-US 0.08) and the reasons are in `pipeline/borders.json` `national`.
  Check cross-border flows against
  published worker counts, especially around Basel, Geneva and Luxembourg.
  - **Cross-border job-magnet hubs** (`pipeline/net_commuting.json`, `sim/src/demand/border_slice.rs`,
    `bin/joint_gravity.rs`): where the border factor can't reach a published cross-border worker count
    (into Luxembourg, Switzerland, Hong Kong and Macau; from Hungary and Slovakia into Austria, Sweden
    into Denmark, Czechia and Poland into Germany; Austria's row into St. Gallen also counts its commuters
    to Liechtenstein, a guest there; Monaco, a guest in Nice, has no row), a fixed border-commuter
    slice, one row per receiving zone, places each row's one-way count from feeder zones in `from_country` within `cut_km` (150 km),
    weighted by `o_g x f_home(d) x jobs_j` with no border damping. Cumulative outflow per feeder zone
    across all hub rows is capped at `max_feeder_share` (0.5) of its workers by water-filling; any 6 km
    home square with no slice pair at or above `--min` returns its workers to `ob` before `kappa` and
    Furness balancing so worker conservation holds and every pack's balanced layer stays square. The rows
    into Austria, Denmark and Germany come on top of what the border factor gives by itself, so their
    `workers` is the total aimed at minus that share. Solve-only
    for now (hub city panels and parking stay at their proxy counts until a pack rebuild). Each sliced
    cross-country pack pair records its blended creation factor in `slice_named`, which `market_zones.py`
    merges into `registry.market.national.named` so sandbox open borders hold sliced pairs near 1x instead
    of 20x while closed borders still scale them to 0.
  - **Which packs share a gravity** (T-539, zones.md 4 "Groups form themselves"). Why it may not carry over: two cities 50-150 km apart
    with nothing between them exchange no one. Check the country's census commuting flows between the packs
    when one is fitted.
- **Everyday outings across zone lines** (T-1163, T-1175, zones.md 4a). It uses
  only what every pack already has (its everyday attractions and rates), so it carries over as the
  everyday layer does. Why it may not carry over: a pair
  mixing short and long walks is only close to its one walk; walks across a line are straight lines (no pack's water
  routes span two packs), so a line along a river (much of the Pearl River delta) walks more than it
  should; where a zone line is also a hard barrier (a closed border, a sea strait between packs) the
  draw still crosses it at the national factor or 1. Check: on a line through one built-up area,
  about 25-30% of the arrivals at places within 3 km of the line come from the other side
  (Guangzhou - Foshan, notes/T-1163.md).
- **Zones** (T-276, T-719, T-788, zones.md 2). The unit they are built from differs in size by country, and where
  admin-2 units are tiny
  (French communes, Japanese municipalities) a coarser statistical unit is needed.
- **Zone pairs in chunks** (T-780, T-2641). Why it may
  not carry over: a station fed by few small pairs (a rural stop on a long-distance line) shows the
  sampling most, by a quarter or so of its market riders on Japan; a far city's stations get their
  long-distance riders in lumps, a few small lines (1,000-3,000 riders a day) move 2-5%.
