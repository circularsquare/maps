[Back to the spec](../SPEC.md)

# Zones (T-276)

Anita's decisions behind it (2026-10-13): option 2 of `research/intercity-review.md` (retune the
regional market and add commutes between cities) inside a world divided into zones.

## 1. What a zone is

The world is divided into **zones**, and every place is in exactly one zone or in dead space.

- A **city zone** is a metro area: a world plan row (world-run.md "The world plan") or a hand-drawn extent
  (the nine Northeast city packs, Toronto).
- A **non-city zone** (countryside zone) is land around city zones that is not part of any metro:
  the rest of a covered country (section 2), or in the US the counties between city zones.
- **Dead space** is everything else: countries not covered yet, and very empty units inside
  covered ones. Nothing there makes or attracts a trip in any layer, so a line through it carries
  only riders going through.

Both kinds of zone are the same thing in the code: a **pack** in the registry
(`app/src/game/registry.json`, its `cities` list), built by the same pipeline from the same
national sources, with the same cells (H3 resolution 9), the same local demand layer and the same
bubbles. They differ only in how their extent is chosen and a `kind` in the registry (`"city"`, the
default, or `"zone"`). So everything a city has, a non-city zone has too: it opens when it is viewed
or reached by a station, has a city inspector, a boundary line, a place list, its own bubbles, and a
place in the regional market. Anita: "so these are basically cities i guess. theyre like. non urban
areas."

Why one kind of pack rather than a coarse second model: everything that works for cities (bubbles,
selection, the trip explorer, loading, reach, saves) works for non-city zones with no new code
paths, and a zone can become a city zone later by redrawing extents, not by switching model. The
cost of fine cells in thin country is small: cells exist only where people or jobs are.

## 2. How non-city zones are built

**Unit.** A non-city zone is one **county-sized statistical unit**: a US county, a NUTS-3 region in
Europe, a Korean si, gun or gu; elsewhere the country's second-level unit of 100k-1M people, or the
plan's own units where those are municipalities (Canada's census subdivisions).
One unit per zone, so zone lines are lines that every national dataset already uses; a unit of
under 100,000 people joins the neighbouring non-city zone it travels with most (below). A
unit belongs to a city zone (and so is not a non-city zone) when that city's pack lists it.

**Guests** (Anita, 2026-12-22, T-7495). A country of under 100,000 people with a land neighbour is no zone of its own: it is a guest in
the zone beside it, city or not (one with no land neighbour is a zone of its own). Monaco is in Nice, Liechtenstein in St. Gallen, Gibraltar in Cádiz, San Marino in
Ravenna and Andorra in Lleida. The zone's outline takes in the guest's land, the guest's published people and jobs
(`pipeline/guests.csv`) lie on exactly that land, and the host's own cells get what they would without it.
Everything else (rates, commute reach, borders, money, the zone's name) treats the land as the host's. To add one:
its lines in `guests.csv`, its `unit_sources` entry (kind `geoBoundaries as drawn`: Natural Earth's outlines of
places this small are wrong) and its units and extract on the host's plan row.

**Boundary file.** A zone's drawn boundary is its units dissolved. In the US the units are TIGER/Line
2020 counties, which include the water inside each county out to the state and county lines at sea
(T-352), so an outline and the outside shade run straight offshore instead of hugging the coast.
Neighbouring zones share exact simplified borders, so their boundaries do not overlap.

**Sea off the coast** [T-1145, `pipeline/zone_water.py`]. Boundary files elsewhere stop at the
shore, so the coarse outlines (`packs/outlines.json`) add the sea: every coastal zone's outline takes
the sea within 5 km of its land (`REACH_M`), and sea that the zones' land and reach close in is taken
whole up to 3,000 km² (`BAY_KM2`: Tokyo Bay inside the Uraga channel, Osaka Bay, the basins between
the Seto islands), unless land no zone holds borders most of it. Where reaches meet, each piece of sea
goes to the zone with the nearest land (a Voronoi split over points every 250 m along the outlines),
national borders at sea included; land no zone holds keeps the sea nearest it. The sea is OSM's
coastline water polygons; lakes and rivers inland are not added. In the US, where counties already
reach 3 nautical miles out, little changes. Only the coarse outlines and the shades take the sea:
packs, cells and water masks do not.

**Which units are modelled (the extent).** A unit not in any city zone is modelled when it
**touches two different city zones**: it lies between them. Today that is Worcester MA (Windham,
New London and Litchfield CT went into Hartford's pack, T-1113). Countries planned whole (below)
leave no such gaps. Everything not modelled is dead space. **Japan is modelled
whole** (research/japan.md decision 2): every prefecture outside the metro packs is a zone, and in
Hokkaido each subprefecture is a unit under the 100,000 rule (Hiyama joins Oshima; Rumoi and Soya
join Kamikawa; Hidaka joins Tokachi; Nemuro joins Okhotsk; Shiribeshi less Otaru joins Iburi), 38
zones from `pipeline/japan_zones.json` (T-420 stage 3). Their outlines leave out the
Russian-administered southern Kurils and uninhabited islets more than 50 km from other land.
Tokyo's islands are in Greater Tokyo's pack (T-4405, Anita 12-07): the Izu Islands whole, and of
Ogasawara village only the Bonin Islands (Chichijima, Hahajima, Mukojima; `japan.BONIN`).

**Whole countries** (Anita, 2026-10-19, T-719; built for Spain, T-723) are covered by zone rows in
the world plan (`world_plan.py zones --countries ES`), built by the runner like metro rows. Every
unit of the plan's unit level (NUTS-3 in Europe) that no plan row holds and no pack holds half of is
a candidate. A unit under **20 people a km²** stays dead space unless it holds 0.8 of the
zone floor (400,000 on the land curve; `DEAD_KEEP`, T-903: Bergen, Trondheim, Oulu, Inverness), or it is a **gap**
(Anita, 2026-11-12, T-3287: blocs whole, so long lines through them feel good). In the countries of
`world_plan.GAP_FILL` (Spain, Portugal, France, Romania, Bosnia, Greece, Croatia, Albania, Austria, the
Baltics) a dead unit is a gap when the straight line between two towns of **50,000** (Natural Earth's
populated places) lying in built land, at most **300 km** apart, runs **15 km** or more over it; when it
holds such a town and touches built land; or when built land holds **75%** of its land border and land is
at least a fifth of its whole border (no islands); picks count as built land and the tests run again until
none is new (`pipeline/gap_fill.py`). Gaps are zoned as any free unit; a gap zone under 50,000 joins the
built zone it borders longest, which is set planned and rebuilt (Fokida and Evrytania into Evvoia's,
Gjirokastër into Fier's). Everywhere, a unit with no residents (GHS-POP at 1 km) or dead by density or reach
that shares **half** its land border (coast not counted) with one metro row joins that row, in rounds so one
reaching the metro only through another follows it (`metro_fill`, T-3375: Singapore's Tuas and Pioneer, Konya's
Tuzlukçu); a built row it joins is set planned and rebuilt; an island joins nothing. Norway, Sweden and Finland have no density floor (`MIN_DENSITY`: north
Scandinavia whole, Anita 2026-11-12); only Jan Mayen is dead there. Units **under 100,000** join a
zone of their own region (NUTS-2; elsewhere the first-level unit), smallest first: the one they
travel with most (the longest border breaking ties) among those it would not make a ring with
(T-1191; any, when all would), or for an island the most populous zone of
the region within 150 km (so small islands join their province's largest: La Gomera, La Palma and
El Hierro Tenerife, Fuerteventura Gran Canaria, Menorca Mallorca). A small unit with neither stays
its own zone (Ceuta, Melilla). **Zones hold at least a floor that falls with the zone's own land**
(Anita, 2026-12-17, T-6927; before, a flat 0.5M, T-788): 1.5M at no land, 1M at a third of Lebanon's
10,450 km², 0.8M at Lebanon's, 0.5M at 5 times that, 0.4M at 25 times (`zone_size`:
324,000 + 1,176,000 / (1 + km² / 2,579)^0.601, within 4% of each), read as the zone grows. China, Taiwan and
India keep a flat 1M with a 2.5M cap (their `ZONE_RULES`). A zone holds 100,000 once it covers **100,000 km²**
(Anita, 2026-10-24: the floor relaxed for very big
regions; `BIG_ZONE_KM2`, T-1140). Countries planned since then keep merging within the region until
each zone gets there, within a cap of **3 times the floor of the joined land** (a flat rule's own cap),
by the **merge rule** (Anita, 2026-10-24, T-1140). The curve applies to countries planned for the first time
and to a `--replan` she asks for; a zone row built, gated or shipped keeps its units in every other run (her 12-17:
no existing country is regrouped for this). The dead-keep stays 400,000 people on the curve. The rule:
- A zone under the floor joins a neighbour only if that neighbour is its **biggest travel partner
  or gets at least half** as much travel as the biggest one, counting every zone around it, whatever
  its region, and dead space as one more area (T-1191: else a zone ringed by dead space has its one
  far neighbour as its biggest partner). Metro rows and packs, which no zone joins, never count as the
  biggest (her 12-17: a zone beside Beirut joins its biggest countryside partner).
- Failing that, a neighbour where the joined zone stays **compact**: it fills at least **75%** of
  its convex hull, or is no more than 0.05 less compact than the bigger part already was (a county
  added on the edge of a coast), and **not across mountains** (Anita, 2026-11-29, T-4687): the
  joined zone's people average no more than **0.30** more ground detour from their people centre
  than the flatter part's people have from theirs (`MOUNTAIN_RISE`, `ground_detour.py`: ground km
  over flat km, steep land counted at market_drives' slope penalty, highways and water flat). So
  Yilan stays apart from Taiwan's east coast, and Canete from Huancayo across the Andes.
  **Two cities never join by shape alone** (T-1191): when both zones
  hold the centroid of a GHSL urban centre of **100,000** or more (`CITY_POP`; **200,000** in China,
  a fifth of its former flat floor as 100,000 is of 0.5M, T-1189), only the partner test can join them, so a
  city's zone just under the floor stays a zone (Saskatoon's, which would otherwise take Regina's
  240 km away).
- A partner always comes before a join by shape alone; among either, the neighbour whose people
  centre is nearest its own, so zones gather round their own towns. With none within the cap, the
  smallest that passes, unless the zone holds 80% of its own floor.
- A zone under 80% of its floor whose own region has no neighbour that passes joins another
  region's that does (Kootenai ID with Spokane), as when its region has no zone left (a small
  region, or Osttirol cut off from Tirol).
- If nothing passes, the zone stays as it is, under the floor (planned afresh, Whatcom WA would stop
  at Skagit, Island and San Juan, 0.48M: 87% of its travel goes to Seattle's metro and almost none
  east of the Cascades).

**Travel** is commuting both ways between units: the country's commuting table where one is on disk
(`world_plan.COMMUTE_FLOWS`: the US's ACS 2016-2020 county flows); elsewhere a gravity estimate the
same everywhere (`world_plan.gravity_flows`): GHSL people on 20 km cells, people × people ×
d^-0.8 e^(-d/30 km) over pairs within 200 km. A zone of 100,000 or more crosses water only within
10 km, and islands and enclaves that can join nothing stay as they are (the Isle of Wight, Åland).
Rows built before the floor keep their size: Spain, Italy, France, Portugal and Greece, and T-788's
first wave (Germany, the UK, Ireland and the Benelux at 0.1-1.2M); rows built before the merge rule
(every country zoned by 2026-10-24) keep their groups until Anita asks for their replan (T-1189):
`zones --countries CN --replan` regroups a country's built zone rows too (never a `held` one, T-774), their
packs then counted as free land; a row drawn by hand (`source.hand_edit`, plan_edit) keeps its units in any zones run,
as a built row does, unless `--redo-hand` (T-2300); a new zone with an old row's exact units keeps its id, order, status and gate
relaxations. Any other new row takes an id no save can name: not in the plan, the registry, data/packs, the committed
registry or zone-successors.json's keys (`world_plan.retired_ids`, T-3764), else old saves would open in it. Any other new zone (in any zones rerun, not only `--replan`) inherits each relaxation of a
check about the ground or the country's data (`world_plan.CARRY_RELAX`: drive_factor_median,
water_points_in_water, university_rate, and mean_commute_km when the new zone has at least as many units
as the old row) that an old row sharing at least one of its units held, with the reason of the old row
sharing the most units, marked "carried by a replan from <id>" (T-1307). Relaxations about a row's
own figures (pop_vs_plan, top_zone_jobs_share, the browser's test line, a named station on land) are
not carried; the gate decides them afresh.
A European country's units outside Europe (France's
overseas départements) are not zoned as that country's; territories geoBoundaries lists apart (Guadeloupe, Martinique,
French Guiana, the Caribbean Netherlands) are zoned as countries of their own (`world_plan.NE_INSIDE`, T-3762). A zone row has `kind` "zone", is named after its most populous unit (before
any "/"; a zone holding a GHSL urban centre of 100,000 people, `CENTRE_NAME_MIN`, after the biggest one, T-1995: Newcastle, not
Lake Macquarie, unless the unit's name already is the centre's, its FUA's or its bracketed one, or unless no GHS-FUA holding the centre has a name like the centre's, T-4689: UCDB names Bangladesh's countryside blobs for small towns in them, Kazipur and Afamolla; a unit holding the centre gives way to it, as Trabzon's central district Ortahisar does), and has its origin at the densest square km of the unit it is named after (T-1762; Korea's grouped zones: of the zone). A unit's name loses its kind: Turkey's "merkez", "merkezi" and "District" ("Aksaray merkez"), Thailand's "Mueang", Bangladesh's "Sadar", the Philippines' "City of" and "City" ("Tarlac City" where its province has the name). In a replan (T-5057) a row that keeps its units keeps its name, and a new row led by the unit an old zone's shown name belonged to (its unit named alike, else the one holding its origin) takes that name (zone-names.json's, else the plan's), unless an urban centre of another name names it; its id still comes from the planner's own name.
Three rules after the merge, in every country (T-1984):
- **Cities over 1M by census are metros** (before the merge, T-5058): in countries with census totals
  (`world_plan.census_isos`), any urban centre (or FUA in Europe / `FUA_COUNTRIES`) holding 1M+ people on
  the census-scaled grid whose peak is not already inside a kept row or pack is promoted to a planned metro
  row (with its units assigned by `UNIT_SHARE` and `bridge_metro`, and grown by `metro_fill`, `metro_belts`
  and `metro_remnants`) so it has no zone size cap.
- **A city is not cut**: where zones each holding a fifth of the people of a GHS-FUA's main urban
  centre split it (the FUA over **1M**, its units, half their people in it, holding 1M of the free
  people; in census countries the 2015 FUA pre-filter relaxes to 0.2x so census-over-1M cities are not
  skipped), those zones are one, over the cap if need be, named after the centre with its origin at the
  densest square km of the FUA's units; while the zone is over the cap, its biggest piece outside the
  FUA's units holding 50,000 is shed (`FUA_WHOLE`: Adelaide 1.47M, without Port Pirie's countryside,
  0.10M). A shed piece under the floor then regroups by the merge rule, never into a reunited city, and its
  travel with that city does not count against a partner (T-1994: Nanyang's Zhenping County joins Neixiang;
  Longgang's Fuding stays alone, 0.47M, since every join wraps Longgang). The
  Red River and Mekong deltas' big FUAs are countryside round smaller centres and stay in several zones.
- **No far towns**: a unit, not its zone's most populous, with 1,000 people in pieces over **100 km**
  from the rest of the zone is dead space (`SCATTER_KM`: geoBoundaries' "Unincorporated NT" put Yulara,
  Nhulunbuy and Alyangula in Darwin's zone), when those pieces hold at least half its people (`FAR_SHARE`:
  Kota Ternate keeps its Batang Dua islands, 1% of its people).
- **No tiny zones**: a zone under **50,000** people is dead space (`ZONE_ALONE_MIN`; `ALONE_MIN` for a
  country's own figure): such zones parked on their own figures (Muong Nhe, Con Dao, Whyalla). A zone of
  **10,000** or more that touches no unit of its region by land but dead space, so can join nothing, stays a
  zone (`CUT_OFF_MIN`, T-1999: Vieques with Culebra, Nantucket, Aland, Ceuta, Gorazde, Trebinje).

**One piece of land** (T-3012, every country, metros and zones): two units are one piece when they lie within **500 m**
(`TOUCH_M`) or within 50 km with less than 30% of the line between them over other units' or packs' land, counted on the
line's stretch off their own zone's land (water or dead space between: islands, archipelagos; T-5059: a unit ringed by
another zone, Tigaon by Delhi's, is apart however much of a line to a far unit of its zone runs over that zone); a unit's
own exclaves stay with it. A metro's units (`assign`) in more than one piece
are bridged by the free units touching two pieces with **25%** of their people in the metro's area (`BRIDGE_SHARE`, the
biggest first; Mansoura takes Sinbillawin), else the piece with fewer people goes back to the free units. A zone in more than
one piece (after the packs are cut out and after the corridor split below, `mend_zones`) sends each smaller piece whole to the zone it touches longest that stays
within the cap, else makes it a zone of its own. `checks/split_zones.py` lists what is left, in the built rows.
A replan of the metros keeps zone rows as
they are. Countryside zones use their country's commute reach (section 4) and global sources only, unless their
country's zone rule names its module (the US, below; China's zones take the `china` module, so their
people are the 2020 census by township, scaled to the newest published totals (`china_totals.csv`, T-4044), as its metros', T-1185). Which countries are covered, and with how many zones:
docs/data-register.md.
**Korea and Canada** (T-1191, `ZONE_RULES`) take the US's floor, cap and no-exclaves rule with no
density floor, and one rule each. Korea's plan units are eup, myeon and dong (its metro rows' grain),
so its zones take them **by si, gun and gu** (`group_level`, geoBoundaries ADM2): the free units of
one parent that touch or lie within 10 km across water are one unit for the merge rule, so a zone is
whole si, gun and gu less what a metro or Seoul's pack holds. Ulleung and Ongjin's islands, small
with no zone within 10 km, are dead space. **Malaysia** (T-1738) zones its mukim the same way, by
district, with the floor, cap and no-exclaves rule and no density floor (T-8162: the interiors of Pahang, Perak,
Sabah and Sarawak are zones of their own, some under 200,000 people; 478 km2 of islets and slivers are left out); its geoBoundaries ADM3 joins same-named mukim of different states into one
feature, so `world_plan.GB_SPLIT_FAR` makes each part over 50 km away a unit of its own. **Norway** (T-4364):
GISCO's NUTS file draws Hvaler's islets into Buskerud and Færder's into Telemark, so `world_plan.NUTS_STRAY` gives a
listed unit's parts over 20 km from its biggest part to the unit named (Østfold, Vestfold); a distance rule alone would
also move Trøndelag's Frøya skerries. **Macau** (T-4364): Natural Earth's outline predates the reclamations (NAPE, east
Taipa, Cotai), so `world_plan.NE_REPLACE` takes OSM's Macau relation's land as Macau's and cuts it out of every other
country's, China's units and Zhuhai's zone included. **Indonesia**
(T-1738) zones its kabupaten with the floor, cap and no-exclaves rule and a density floor of **10** a km2
(Kalimantan's river towns are zones; its far interior and Papua's southern swamps dead space). **Canada zones its cities and the corridors
between**: a census subdivision whose own centre has fewer than **100,000** people within **150 km**
(GHS-POP, the US's included) is dead space (`reach`), which leaves out the north, Labrador, the
territories and the empty land between distant cities; and two zones whose people centres lie more
than **150 km** apart never join (`join_km`: across dead space, any two zones' facing edges make
them travel partners, Regina and Saskatoon's); a unit under 100,000 still joins its biggest partner
however far, or small towns would stand as zones of 10,000-50,000. **A corridor** (T-3287, Anita 2026-11-12: "the
south rim of northwest ontario ... whatever paths people would most likely take between east and west coast"):
`world_plan.CORRIDORS` names a route (Highway 17 and the CP line, Kenora - Thunder Bay - the Lake Superior shore -
Sault Ste. Marie - Sudbury) and the dead subdivisions it crosses; each is cut along the strip within **40 km** of
the route (the strip's part a unit `<id>~r`, the same in the plan and in builds through `state_units`) and the
strip's units are let through the reach test, so the line east to west crosses no dead space. Canada's units are the plan's census subdivisions
(`plan_units`; read afresh, Natural Earth's land would give the Great Lakes to the shore units).
notes/T-1191.md. **Australia** takes Canada's rule on geoBoundaries LGAs, read afresh, with its zones on the
`australia` module (census people by SA1); the interior, the north-west and Cape York are dead space. Sydney's metro
holds all of Greater Sydney, set by hand in the plan (T-1857). **New Zealand** (T-1738) zones its geoBoundaries wards by
territorial authority (`group_level`) with no density floor and Canada's `join_km` at **250** km: four big zones round
Hamilton, Wellington, Christchurch and Dunedin, and Northland; only the Chatham Islands are dead space.
**Morocco, Algeria, Tunisia and Egypt** (T-2897) take Canada's rule with no density floor and cities of 0.5M kept whole,
reach measured from each unit's people centre instead of its centroid (`reach_from_people`: a desert province's centroid
can lie hundreds of km from its one town, which left Dakhla, Marsa Matruh and Tindouf dead space). **Iraq and Iran**
(T-3763) take the same rule, Iran's bakhsh grouped by county (`group_level`); Iran's plan people are its 2016 census's by
county (GHS-POP gave counties split off a city the city's whole count), as in every country with census totals
(`admin_totals`, `world_plan.census_isos`, T-2296).
**No ring zones** (Anita, 2026-10-23, T-1087: zones keep together areas that mostly commute within
themselves, "kinda like voronoi"). Of the joins the merge rule allows, one that makes a zone
**wrap** another zone, a metro row or a built pack is refused: A wraps B when at least **0.5** of B's
area lies inside A's convex hull and A holds at least **0.5** of B's border with zones, metros and
packs (coast, dead space and other countries do not count). A zone with no join within the cap, or
whose every join would wrap, stays as it is once it holds 80% of its floor; a smaller one joins
anyway. Then each zone still wrapping something first sheds an arm: its units by direction from the
wrapped area's people centre, the fewest people at one end of that circle, under **100,000** and **10%**
of the zone's, whose loss leaves the rest in one piece and no longer wrapping (T-1375: Whistler and
Pemberton, which wrapped the Fraser Valley zone around Vancouver). The arm goes to the row it wrapped
when it touches it, travels with it most and the two wrap nothing new (that row is rebuilt), else to a
zone it touches whose union with it wraps nothing, else stands alone when it holds the country's
smallest zone (50,000); with none of these, no arm is shed. Otherwise the zone is cut in two across it
(split where the halves hold about the same people and each is in one piece, by land or across its
own water joins) and the halves regroup by the same rule, except that a half whose every join would
wrap stays as it is, under the floor if need be (rejoining would
rebuild the ring); three rounds at most. A single unit wrapping a zone takes it when both fit under
the cap. A replan regroups only
planned rows (with `--replan`, every zone row of the country). notes/T-1087.md.
**Commuter belts** (Anita, 2026-10-23, T-1088: "we can let metros take neighboring counties but it
doesnt have to be a hard rule"). Where a country's commuting between units is on disk
(`world_plan.COMMUTE_FLOWS`: the US's ACS 2016-2020 county flows), a metro row not yet built takes
each free unit sending at least **25%** of its resident workers into it, when that metro is where it
sends most, the unit touches the metro by land (or touches a unit joining it) and the metro stays
under its cap; a unit it cannot take is grouped into zones as usual. The zones step adds the belts
(`zones --countries`, recorded in the plan's `belt` source and the country's `belts`), so a metro
replan is followed by a zones replan. Built metros keep their extents.
**Built cities are not fixed** (Anita, 2026-10-20): the belt step leaves them alone, but a whole-country rebuild may
still cut down or grow a metro built earlier when that makes the country's zones fit together better.
**Remnants** (orchestrator, 2026-10-24, T-1191, under "built cities are not fixed"). Where there is no
commuting table, an unbuilt metro row takes the remnants around it before zoning, in two steps:
first the rest of any city it mostly holds (with `group_level`, a si, gun or gu of which the row has
at least half the people: Gwangsan-gu's rest with Gwangju), repeated so a piece beyond can follow;
then each free unit under **100,000** whose biggest gravity travel partner is the row as it then
stands (every other unit, metro, pack and dead space as one area counted), judged once so the row
does not reach on from unit to unit. Each joins only when it touches the row by land (an island:
within 10 km across water) and the grown row wraps nothing it did not wrap before (the wrap test
below). A unit with half its people in the GHSL functional urban area of another city (the FUA's
biggest urban centre, of **100,000** or more, outside the row) never joins this way (T-1239: Mission
stays with Abbotsford). Built metros and packs never grow this way; the log notes each unit that would join one.
Recorded in the row's `remnants` source and the country's `remnants`. notes/T-1191.md.
**China and Taiwan** (Anita, 2026-10-22, T-897) have their own rules (`world_plan.ZONE_RULES`):
zones of at least **1M** (cap 2.5M) from geoBoundaries counties merged within their province, no
dead space by density, and **no exclaves**: a zone's parts touch by land or across at most 10 km of
water (another region's zone across water only for a zone under 80% of the floor, as by land; T-1015),
and island zones of one region join within 50 km (Penghu, Kinmen). Hong Kong, Macau and Taiwan are countries of their
own, never in a Chinese zone. Units follow the de facto lines (`world_plan.DE_FACTO`: Arunachal
Pradesh is India's, Aksai Chin China's). Chinese rows solve their joint commutes by province
(`solve_region`; Beijing, Tianjin and Hebei as one, Shanghai with Jiangsu), each held against its
neighbours as countries are (section 7). notes/T-897.md.
**The US and Puerto Rico** (T-1004, T-1015) take Census 2020 counties as units (Puerto Rico's
municipios; GEOIDs, the state as region; `world_plan.census_units`). Their metro rows are planned
alone (`world_plan.py metros --countries US`, `FUA_COUNTRIES`), by Europe's rule: a GHS-FUA over 1M
people, from US counties only (none lent to a Mexican or Canadian metro, none of theirs taken), with
Riverside and Imperial counties a metro row by hand (`METRO_EDITS`) and San Diego and San Francisco
named for their cities rather than GHSL's Tijuana and San Jose (`METRO_NAMES`); a replan of the
other metros keeps them. Zones (`zones --countries US,PR`) follow China's rules, at the land-curve floor
since T-6927 (built rows keep their size), within their state. In Alaska only the road and rail belt is zoned (Anchorage,
Matanuska-Susitna, Kenai Peninsula, Fairbanks North Star, Denali, Southeast Fairbanks, Chugach,
Copper River; `zoned_only`), the rest dead space; Guam, the Northern Marianas and American Samoa are not
zoned. The US Virgin Islands are zoned as a country of their own on geoBoundaries (T-3762), with no module. Every US and Puerto Rico row, zones included, takes the `usa`
module (archetype A; Puerto Rico C, population only). US rows solve their joint commutes by Census
division, Delaware, Maryland and DC with the Northeast (`SOLVE_REGIONS`); Puerto Rico is its own
country. A zone named after a county name another zone has carries its state ("Jefferson County, KY").
notes/T-1004.md.
**Ukraine** (Anita, 2026-11-04, T-2344: "we can do de facto borders. crimea to russia if its drawable, and probably
not draw the other contested areas") is zoned on geoBoundaries' village and town councils by their old raion, as
Korea's. Crimea and Sevastopol go with Russia: a unit `de_facto` gives another side becomes that side's unit
(`world_plan.DE_FACTO_TAKE`, ids kept), so Russia's zones step zones them (three zones, split by hand: Simferopol,
Sevastopol, Kerch). Ukraine's borders with Russia and Belarus take a factor of 0 (closed to crossings). Land held by Russia elsewhere is left
out (`LEFT_OUT`): a council with over half its area inside ISW and AEI's assessed line of control of 2026-09-29 is
not zoned, one with less is zoned whole. The line only picks whole units (its terms are not an open licence); no
edge of it is drawn or shipped. The Donetsk metro row stays held. notes/T-2344.md.

**North Korea** (Anita, 2026-11-12, T-3287) is zoned on geoBoundaries ADM2 counties with Korea's rule (no density
floor, `contiguous`, the state's units), `fua_whole` 0.3M keeping Sariwon one zone; its own realm; the border with
South Korea closed (factor 0), China's the default.

**Israel and Palestine** (Anita, 2026-11-10, T-2964) split on the Green Line as COD-AB PSE draws it, East Jerusalem with
Palestine and the Golan with Israel. OSM's relations there are Israel's (its Jerusalem District holds East Jerusalem), so
the line bounds every built outline of the two (`world_plan.LINES`, `osm_units.line_cut`): Israel's lose the file's
land, Palestine's keep only it. Israel's people are CBS's 2022 census by statistical area inside the line, Palestine's
PCBS's governorates, the settlements cut out at 0 people. Gaza's row is held. The IL-PS border factor is 0.01.
notes/T-2964.md.

**Mercer County (Trenton) is part of New York's city zone**, not a non-city zone (Anita leaned
this way). Reasons: it is in the New York combined statistical area; LODES holds 175,000 jobs
between Mercer and New York's counties against 88,000 with Philadelphia's; and as a zone of
387,000 people pinched between two big packs, most of its commuting would cross a zone line. A
county between two city zones whose commuting runs mostly to one of them may join it this way; the
choice is made per county when a city's extent is drawn, as extents always have been (pragmatic,
no study). Its place in the market (id 2, "Trenton") stays in the registry with no zone, because
place ids are never renumbered.

**Data.** The same national sources as the country's city zones, at the same grain: in the US 2020
census blocks less institutions (T-234), LODES WAC and RAC, NCES, IPEDS, FAA, OSM. Where a country
has no small-area jobs (tier 0, docs/data-register.md "Jobs"), population from Kontur (H3 resolution 8,
global, each hexagon spread over its seven resolution 9 children) or the national census, and jobs
from the GHSL non-residential built-up layer (T-012). A country's non-city zones are built by that
country's city adapter (Toronto's for Canada, T-277) with `kind: "zone"`.

### Names

A non-city zone is named after its unit ("Worcester County" in the US, the census
subdivision's name in Canada); a merged zone after its most populous unit, or the biggest urban centre in it (`world_plan.centre_name`). A zone of grouped units
(Korea) is named after the group holding its densest square km, without "-si" or "-gun"; a group
that is a gu takes its metropolitan city's name ("Ulsan"). That is the registry's
name, which every join rewrites; the game shows its own (T-825, `app/src/game/zoneNames.ts`):

- **One short name.** A city zone shows its biggest city ("Rotterdam", not GHSL's "Rotterdam [The
  Hague]"), or a metro name only where that is clearly what people call the whole zone ("Ruhr",
  "Kansai"; not "Rhine-Main" for Frankfurt, which people call Frankfurt). A countryside zone keeps
  its unit's name (a county, department, prefecture, province) unless that name is a statistical
  label nobody uses or a compound: NUTS groupings ("Overig Groningen", "Essex Thames Gateway", Ireland's
  "South-West"), Poland's adjectival subregions ("Lubelski"), "X and Y" or "X, Y" merges, and a
  unit that holds a much bigger city than its name says ("Aargau" holding Basel). Those show their
  biggest city, or a well-known name for the whole ("Dodecanese", "Cyclades", "Teesside"). English
  exonyms where English uses one (Florence, Venice, Geneva, Corfu). A US zone whose shown name another
  zone has, or a planned row will have, carries its state ("Columbus, GA", "Rome, GA"), as US county
  names in the plan do ("Polk County, FL"); a Chinese one carries its province, the smaller zone only
  ("Taizhou, Jiangsu" beside Taizhou; "Wei County, Hebei"). A county whose name is one syllable is "Wei County";
  a county zone takes its prefecture city's name only where the zone is that city ("Jiuquan", "Zhangye").
- **A zone shows** its hand-set name, else the name in `app/src/game/zone-shown.json`, else the
  registry's. `pipeline/zone_aliases.py` writes that file by this rule; no reader cleans a name itself.
  - A registry name with no word for a kind of authority only drops a bracketed part ("[The Hague]"), a
    trailing parenthesis ("Halle (Saale)") and NUTS's " CC" ("Devon CC").
  - The words are district, rayon (raion, rajon), okrug, municipality, municipal, resort town, "city of",
    "town of", governorate and oblast. County, parish, borough, Kreis and "X City" stay: somewhere each is
    the everyday name (Kern County, Batangas City).
  - A zone with such a word takes the name of its main city: the city or town in its place list with the
    most people for its distance from the zone's centre (people / (10 km + distance)), by its own name if
    that is in Latin letters, else its first other name that is. With no such town it keeps its own name
    without those words (T-8027).
  - A written name stays while that city or town is still in the list, so new populations alone never
    rename a zone; delete its line to have it worked out again.
  - No two zones of a country get the same name: a hand-set name, or a registry name shown as it is, wins
    over a written one, and between written ones the zone with more local trips. The other shows its
    registry name, and the script asks for a hand-set one.
- **Hand-set names** live in `app/src/game/zone-names.json` (zone id to `name` and extra `aliases`),
  which no pipeline step writes. They are for what the rule can't know: statistical areas, spellings,
  English names and clashes. A newly joined country's zones need a look against "One short name" (China's
  checked 2026-11-16, T-847: no two Chinese zones show the same name).
- **Achievement records** keep a city's name as text, so one finds its city by the shown name, the
  registry name or a hand-set alias (a corridor's record holds station names: shown names only).
- **Aliases** are every other name search finds a zone by: the hand-set ones, the registry's name
  and its parts, and the six biggest cities and towns (20,000 people or more) in the zone's place list with
  their OSM other names (`app/src/game/zone-aliases.json`, written by `pipeline/zone_aliases.py`
  from `data/packs/<id>.places.json`; run by `world_run.py solve`). Both the map search and the
  new game sheet match aliases ignoring case and accents, show the zone's own name with "matched
  The Hague" beside it, and rank a match through an alias with one through the name, the name
  first among equals.

## 3. How the demand layers split the work

By purpose and by zone, with no seam a commuter can see:

| Trips | Layer | Notes |
|---|---|---|
| Commutes with both ends in one zone | the zone's local layer | the joint commute gravity's within-zone part (section 4) |
| Commutes crossing a zone line | the regional layer, purpose "commute" | the same gravity's cross-zone part, at the market's 6 km zones; commute timing, weekday-heavy |
| Everyday outings, school, university, airport, medical | the zone's local layer, inside the zone | each zone's budget times its kept share by purpose (T-1175, section 4a) |
| Everyday outings crossing a zone line | the regional layer, each its own purpose | errands, social, school, university and medical drawn over the neighbouring zones too (section 4a); everyday timing, walking, rail or the car |
| Longer trips (visits, business, leisure) | the regional layer, purpose "longer trips" | the retuned market (section 5), within and between zones, a share leaving the map |
| Anything starting or ending in dead space | none | except the market's trips that leave the map, counted as leaving and not routed |

A non-city zone's local layer is the same as a city's: commutes and everyday purposes inside it,
"local-ish" only in that its trips are longer and its cells thinner.

### Totals by purpose

In each period every purpose has one row of four numbers: trips, by rail, walking, no way [T-5993]. Rows are in
`PURPOSE_KEYS` order for a city (`cityParts`: the commutes' summary, then `kind_totals`), the market (`part_summary`)
and each place's outings (`everyday_place_legs`). Every total is a sum of rows, and another kind of day multiplies each
row by its own purpose's factor first. The market's own no-way column is 0: those trips are counted by corridor and by place.

## 4. Commutes between zones

**One commute gravity for every zone together.** The local gravity (doubly constrained, 2 km zones,
f(d) = d^-1 exp(-d / R km), R the country's commute reach) is solved offline once over every zone pack's gravity zones at once,
by a native bin (`joint_gravity`) with the kernel's own code. Every home's commuters are shared
over every job in reach, in its own zone or another, so moving a zone line moves no commuter.

- **Within one pack** a pair uses the pack's own decay table and border factor, exactly as the pack
  does at runtime (with thin country's 4 km blocks too, docs/demand-runtime.md "Gravity between zones", T-852). Across
  packs a block stands at the middle of its four squares. Every pack the solve balances takes
  its country's reach as a curve with no flat near end and ships it in its gravity block; a fixed neighbour keeps its own.
- **Across packs** a pair uses the great-circle distance between the two gravity zones' centres,
  cut at 150 km (beyond it the decay is under a thousandth of a 10 km pair's, and LODES's long
  links are mostly head-office addresses, notes/T-268.md), and a **border factor per region pair**:
  a hand-listed pair of the two regions' packs (`pipeline/border_pairs.json`, T-2984: Gaza and the West Bank
  packs 0, the Jerusalem halves 0.2), else the factor of the pack that holds both regions (for solved packs
  this is now 1, written into the header; fixed packs keep their header's). Otherwise every country takes
  1 between its packs (every country has a commute reach in `commute_reach_km` or `commute_reach_default_km` 10 km).
  National borders take a factor per country pair
  (US-Canada 0.05 for now, judgement from Windsor-Detroit's few thousand cross-border commuters
  against a gravity that would send several times more; fitted when a zone pair across the border
  is built). A sandbox's border multiplier scales a pair's commutes by the ratio it scales the long trips by, held
  where the factor reaches 1, over a hand-listed pair of packs' own factor where it has one (T-4617, T-4683;
  docs/regional.md 5.1 "A border table").
- The solve gives each pack new balancing factors (`row`, `col` in its gravity block) and the
  within-pack trip totals of each gravity zone (`home_trips`, `work_trips`), so the pack's runtime
  rebuilds exactly the within-zone part. A pack's cells count commuters from those totals rather
  than from the pack's total trips over its people (which assumed every commute stays in the pack).
- The cross-pack part is spread from gravity zones to the market's 6 km zones by each gravity zone's
  homes (at the home end) and jobs (at the work end) in each, and shipped in the market pack as a
  list of home zone, work zone and commuters a day. When a newer neighbour unit's solve overwrites
  some cross-pack pairs of a home pack `h` (`market_zones.Groups`), those other-unit pairs are
  rescaled by `(K_h - O_h) / N_h` (using `h`'s own solve's post-`keep_pairs` cross-pack total `K_h`,
  guarded to `[0.5, 2]`, else left unscaled and flagged stale) so `h`'s total out-commuters stay
  consistent with its own balanced within-pack trips; `pair_files.stale_units()` flags any solve
  unit whose latest joint file disagrees with `intercity.solve_units()`.
- **Long commutes are set, not emergent** (T-1000, Anita 2026-10-23). 1% of every gravity zone's
  workers (`joint_gravity` `LONG_SHARE`) commute to jobs 50-150 km from home (`LONG_KM`; 50 km is
  about where a daily commute becomes a trip between towns, 150 km the cut), shared over the jobs
  in that ring by jobs times the home pack's curve and border factors, in its own pack or another,
  and not balanced, so no job-rich oasis draws more of them. They join the list above, a pair whose
  work zone is in the home's own pack included, kept apart from the balanced pairs when pairs under
  1 a day are dropped. The balance takes the rest: each such zone keeps 99% of its workers and each
  pack's jobs are scaled to its homes' total, so the balanced shares by pair do not move. The
  balance itself has the pull cap (docs/demand-runtime.md "Gravity between zones"): a zone's jobs pull at most 20 times
  harder or more weakly than its pack's mean, its pack's other zones filled at one ratio so the
  pack's net exchange stays nil.
- **The balance** (T-297) is solved per group of packs joined by any pair within the cut (groups
  share no commuter). Each group runs Furness steps with Anderson mixing of the last 12 steps, until
  every column inside the pull band meets its pack's fill of its jobs to 1e-8 relative (its homes
  exactly), about 40 steps; a group of thin packs held hard at the band takes several hundred. The tolerance is
  tight because weakly joined packs and regions leave slow modes: a looser residual leaves factors
  percents off (notes/T-297.md).
- **Groups form themselves** (T-539, `intercity.py --group auto [ids]`): two registered packs are in
  one group when their outlines (`<id>.boundary.geojson`) come within 50 km of each other, chained,
  across national borders too; a pack with no neighbour that close stands alone and is not solved.
  Within a group the 150 km cut still applies. Every group runs `joint_gravity --packs`
  (distances in a conic at the packs' mean origin; at most 300 steps, the best kept), the
  Northeast's 13 hand-built packs too since T-1014 (solve region "northeast", their hand-made
  rows' `intercity.SOLVE_REGION_PACKS`), and
  writes its cross-pack commutes, by 6 km square of each pack's own frame, to
  `data/built/pairs/<first member>.joint_commutes.json` (Japan's 45 packs: `tyo`), which `market_zones.py`
  writes into each zone's market pack; an older file holding any of the same packs is removed.
  Japan's balance stops at about 8e-4, all of it in Okinawa's outlying islands, a block joined to
  little else (notes/T-463.md). A tier 0 pack's single region is its own, and its header names its
  country. A group's solve grows with its zone pairs (within packs plus across within the cut):
  each Furness step sums every pair twice, about 100M pairs a second a thread, so Japan's 0.5
  billion pairs take about 25 minutes on one thread and the Northeast's 0.2 billion 4 minutes.
- **A group is solved one country or solve region at a time** (T-786, T-781). In countries split
  by `SOLVE_REGIONS`, each region's packs in the group form one solve unit. Indonesia uses the
  lead unit's province to group Java with Bali, Sumatra with the Riau and Bangka-Belitung Islands,
  Kalimantan on Borneo, and the east (Nusa Tenggara, Sulawesi, Maluku and Papua).
  The group's packs in other countries or solve regions within the
  150 km cut take part held at their factors as they stand (`joint_gravity --fixed`): their
  zones are in the unit's sums across the cut, but are neither balanced nor written. The unit's
  file (named for the first member and, in a split group, its country or solve region) lists its
  packs as `solved` and holds every commute with an end in them. Each pair of packs takes its commutes
  from the newest file covering it, none from a file older than one solving either pack (an old
  file's pairs could name an earlier row of the same id, T-1758), and a file a newer one covers
  whole is removed. `market_zones.py <ids>` parses only the files with pairs starting in those
  packs, picked from `data/built/pairs/pair_files.index.json` (each file's solved packs, packs, time and
  home packs, kept while its size and modified time hold; T-1976). A country's
  join so costs its own solve only, however long the chain of covered countries; a neighbour's
  own commutes and factors stay as its last solve left them until it is solved again. National
  borders use the pair's factor in `borders.json`, including 0.10 on open European land borders
  except Italy–Slovenia, which keeps the default 0.05.
  A fixed neighbour's rows are not rebalanced, so one whose factors predate the pull cap (no
  `gravity.pull` block) can pour workers into capped zones across the line that its own solve had
  held near zero; solving that neighbour again with the cap takes the flow back (notes/T-1000.md).
  A fixed neighbour solved before the flat near end keeps its own curve for its homes' pairs
  across the line; nearly all those pairs are 2 km or more apart, where the two curves agree.
  A solve region in `intercity.SOLVE_ALONE` (Xinjiang, T-998) holds no neighbours: its commutes
  with them come from their solves. `intercity.py` refuses one solve over 400,000 zones (about six Japans).

**Checking.** Nothing is fitted per pack: the curve is the country's commute reach (`borders.json`). LODES OD 2023 is the check, not an input: commuters
between each pair of zones against LODES's jobs between the same counties (the table in
notes/T-268.md: Baltimore - Washington 414k, Boston - Providence 222k, New Haven - New York 134k,
Hartford - New Haven 129k ...), aiming for the right order, not a fit. Every country's
figures are read on the fit board (docs/world-run.md "Commute fit board").

**At runtime** (the regional layer, `intercity.rs`). Commute pairs are built only between zones a
station serves, as the market's pairs are. Each period carries C(h, w) x the share of trips to work
leaving then, from h to w, and C(h, w) x the share of trips home, on the same station pairs
reversed: the local layer's 70/12/6/4/8 and 2/18/58/16/6. Mode choice is the local commute's: walking within 10 km
of the zones' centres (T-4721), then a logit at 0.10 per perceived minute, the local car's drive (each end's street speeds from its
sites' density, regional.md 5.1, T-4721) weighted 1.33 plus parking at the work end (5 minutes
plus the work zone's parking, the local rule's mean over drivers, `site_park` job-weighted over the 6 km zone), against
the best rail strategy with its walks, waits, transfers and fares, with the local commute's rail
constant (`asc_rail`, 0; demand-rules.md "Mode choice"), as the longer trips' is. A Saturday has 0.37 of a
weekday's commutes and a Sunday 0.24, with the weekend's work timing (purpose.rs `WORK_ROW`). Their loads join the
work purpose's (T-158), so the purpose filter's "Work" shows them.

## 4a. Everyday outings across a zone line (T-1163)

Near a line through one built-up area (Guangzhou and Foshan) a place draws its errands and visits
from both sides, so the everyday draw does not stop at the line.

- **Offline, per joint solve unit** (`bin/cross_everyday.rs`, `demand::cross`; pipeline/
  cross_everyday.py, run by `intercity.py` after each unit's commute solve). Each 2 km zone of the
  unit's members draws its errands, social outings and medical visits (and each school's and
  university's site its students' homes) by the everyday layer's own rule (attraction x
  exp(-d / scale), a fifth of errands and social to dense centres at 6 km), over its own pack's zones
  and every other loaded pack's (the unit's fixed neighbours included) whose centres are within 80 km
  (where `local_share` reaches nothing). Social's three parts are each scaled to their pack's people,
  so packs compare. Inside a country a line takes no factor; a national border takes the commutes'
  national factor (`borders.json`), which a sandbox's border multiplier scales as it scales the commutes (T-4617).
  Attractions keep each site's own total and do not cross.
- **Airports** (T-2896) keep their pack share in the pack (`airport_trips`, unchanged by this step).
  The rest, each airport's outings of the people outside its pack (the header's `airport.sites`:
  `outside_outings`, and `outside_weight`, the [weighted GHSL population](country-data.md#airports) outside), is drawn over
  every other loaded pack's cells within the airport's reach (80 km; a big airport's the site's
  `reach_m`, up to 150 km, T-3502), none within 1.5 km of the airport, each weighed as
  the everyday layer weighs an airport's ends (half residents, a quarter jobs, a quarter leisure
  jobs, scaled to the pack's people) x exp(-d / decay) (20 km, or the site's `decay_m`) x the border
  factor. A cell gets `outside_outings` x its weight / the larger of `outside_weight` and the cells'
  sum, so where the neighbours are unbuilt or sea their share is dropped; then the fade over the
  reach's last 40 km. The airport is the
  draw's end (kind 4 joins school and university in the file's `site_kinds`). A pack built before
  T-2896 has no `sites` and sends none. For a missing header country, `CrossPack::new` takes
  the registry country, defaulting to US.
- **Kept share.** The share of each zone's draw that stays in its own pack, by purpose, goes into
  the pack (and its res-9 copy) as per-zone arrays `everyday_kept_<purpose>`; the everyday layer
  multiplies a sample's budget by its fixed end's zone's share, so nobody makes more trips. A pack
  without them (or with them for another zone count) keeps everything.
- **The rest** (times `local_share`) is listed by pair of 6 km squares and purpose, each zone's
  outings spread over its cells' squares, with each pair's share walking the whole way with no rail
  worked out between sampled cells (six a side) as the everyday layer's `no_rail` does, on straight
  walks. Pairs under 1 a day are dropped, their outings spread over their square's other pairs.
  The unit's file is `data/built/pairs/<unit>.cross_everyday.json`; `market_zones.py` puts each pack's pairs
  (from the newest file that drew from it) into the home end's market pack (`everyday_home`,
  `_place`, `_zone`, `_kind`, `_trips`, `_walk`).
- **At runtime** (the regional layer) the pairs are built as the commutes are, only between zones a
  station serves on one track network. Each period carries each pair's outings x its purpose's
  outward share home to activity and x its return share back (`purpose::OUTWARD`, `RETURN`). The
  home end walks, or rides from 5 km (the commutes' access); the activity end walks, by attraction.
  The choice is the commutes' (section 4), with the commutes' car to the activity zone at the
  purpose's weight. The pair's walk is the one walk whose share with no rail, less the tenth who
  never walk far (demand-rules.md "Mode choice"), is the pack's share. Their
  loads join each purpose's in the purpose filter; their legs, rail and walking join the market's
  summary, by purpose.
- **In selections and the trip explorer** (T-1229). A bubble selection's blocks (`selection_all_day` / `selection_rail_day`, after
  the commutes') hold them by purpose (errands, social, school, university, airport, medical) and
  far zone: legs a day, rail legs and walking legs, a residents' end by people and an activity end by
  attraction; an airport's end instead by its terminals' share selected, by their airport legs
  (T-3500); the all-mode legs come from the market alone, the rail and the walkers rail takes
  from each network. `market_trip` adds them to its answer (head slots 19 to 21: legs, rail, walking)
  and their rail riders to its station pairs and routes. A station's far-end lists already counted
  their rail riders with the other regional trips. The city's own counts by purpose stay its local
  legs, shrunk by the kept share; the pairs are counted in the market's, and in the zone figures and
  bubbles of both their zones (T-3503, ui-demand-views.md "Local trip bubbles").

## 5. The world market (longer trips)

Every zone is a place of one world market (T-377; the rule in [regional.md](regional.md) 5.1):

- **Ground sums over the world field** (T-375). Each pack carries its 6 km zones' ground sums.
  Each row pass updates the faraway rates for all places ([regional.md](regional.md) 5.1).
- **The trip rate, the onset and the curve** for ground trips come from NHTS 2017.
  Country-pair numbers come from `pipeline/border_fit.py`.
- **Near and far**: places under 250 km apart (centre to centre) pair 6 km zone to 6 km zone; farther
  ones place to place, spread inside each end.
- **The car pays more than time.** Running cost per km and the local layer's parking at the
  destination, each split over the car's occupants (two on a long trip, NHTS), at the game's value
  of time (3 perceived minutes a dollar). No tolls (T-270); no car between landmasses.
- Everyday outings still taper by the complement of the market's onset, so the two layers meet
  without a gap or a double count.

## 6. On the map

**Over a non-city zone** it is the focused zone, exactly as a city is focused: the zone holding the
view's centre. Its bubbles are drawn as a city's are, and the top bar names it. A centre outside
every boundary still belongs to the nearest zone when it is within 40 km of that zone's boundary
(T-318; about the market's onset). Before the boundaries near it have loaded
the rule is 120 km from a zone's centre, past the biggest metro's far edge. A jump to a zone's registry centre
(the Cities tab, a search pick, a game's home or start) keeps that zone focused while the view stays at the spot, even
when the centre sits just past its own outline or inside a neighbour's (T-4684).

**Over dead space**, farther than that from every zone (London while it has no pack), the view
belongs to no zone. The top bar shows no name and "–" for the split. Nothing is loaded or solved
for the view (no pack, not even the market), no "Loading data" card or status shows, the clock is
not held, and the focused zone stays where it was. A built station that reaches a zone still loads
that zone. A network whose stations reach no zone is still solved, with no pack, so its lines
show their figures, nobody on them (T-845). One helper answers it, `placeAt` in `game/zones.ts`, kept in `viewedZone`
(`game/cities.ts`).

**Realms** [T-975, T-1006; `game/realms.ts`, `map/realmOverlay.ts`, `pipeline/realms.py`,
notes/T-975.md]: zones are grouped into country-sized realms, a hand list in
`app/src/game/realms.json` (each an id, a name and its countries, or for a country split between
realms its first-level units: China in seven, Russia in two, the US in four by Census region with
Delaware, Maryland and DC in the south, and Puerto Rico a realm of its own; Indonesia in five by island
group and Malaysia in two, with Borneo one realm across Brunei, Sabah, Sarawak and Kalimantan, T-1738; France and the
Netherlands split by lon/lat box, their Caribbean parts in the Caribbean realm and French Guiana in Guianas with Guyana
and Suriname, T-3762). Players see only a realm's
name; the code word is "realm" because "region" already means a zone in the code.
`pipeline/realms.py` (run by the join) writes each registry row's `realm` (its country's; in a split
country the realm whose land holds its centre) and `packs/realms.geojson`, each realm's land
(Natural Earth admin 0 cut along geoBoundaries ADM1 or the Census states), which only that
assignment uses: the app reads no realm shapes. A realm is **shown** while the game has a station, a bus stop or
track in it (blueprint or built; a station in its zone by the coarse outlines, "A place's zone" below,
else the zone with the nearest centre; track in the zones it crosses, "Track" below), it holds the start zone, or the player showed it this session (its circle, a click on its land, a
search pick of a city or place in it, or the view resting 0.4 s at zoom 10 or closer with its centre
on its land after a move [T-1151, `AUTO_SHOW_ZOOM`]); a click is not saved, so a reload hides a realm again unless
the game has built there. A game started on the map (no start zone) shows every realm while it has
no station or track [T-1133], so the player sees where a game can start; its first station or track
ends that, leaving the realms the rule above shows (that "all shown" is not the player showing them).
What is not shown is one shade over the whole world, land and water
alike, left out over the clear shapes stored with the coarse outlines (`shapes` in `packs/outlines/<realm>.json`,
fetched per shown realm [T-984], with `packs/outlines.json` as fallback or when many realms open at once; [T-5907]):
each realm's zones as one, the sea off each coast included ("Sea off the coast" above), its holes filled and grown
50 m into the realms next to it but not into the sea, and the dead space that realms enclose between them, clear once all of those are shown. So its edge follows
the zone outlines, two hidden realms meeting have no edge, and a hidden realm inside shown ones is still shaded (`inactive` in `game/shadeTable.ts`: 11% of the
outside shade's colour, 22.5% black in the dark theme, drawn over the outside shade: half way from
the outside shade alone to the double shade it was). When the
shown realms change, the circles and cities change at once and the shade keeps its old shape until
the new shapes' triangles are ready, swapped in one frame. Each hidden
realm has a circle at the centre of its zone nearest the mean of its zones' centres, and with the
select tool its land has a hover naming it with "Click to load" [T-1151] (checked against registry zone boxes
when the hidden realm's outline has not been fetched yet). Its zones are
dead space for the view: no bubbles, labels, outlines, loading greys or bars, no name in the top
bar, and no pack, boundary or water mask fetched for viewing. Demand, the market and money never
read it, so every figure is the same whatever is shown; a selection's far ends still draw over a
dark realm. Before the first game's stations are read (from its save as it loads, T-1539), and when outlines are missing, every zone shows; a
zone with no realm always shows.

**Track** [T-1047, `game/trackZones.ts`]: a zone is crossed by track when a point of the track's
drawn line, tested every 1 km, lies in its coarse outline (a bridge or pier over the sea is in the
zone whose sea holds it, as a station there is). A zone built track crosses is in play as
one a station reaches, for all the player sees: it joins the opened list, its realm is shown, and its
figures are worked out. Blueprint track that is not switched off shows its realms only, as a
blueprint station does. With no station within reach none of its people can board, so a solve would
give it the figures it has with no rail (T-149): it joins no solve, and opens bare in the auxiliary
worker instead, once the load in hand is done, one zone at a time, nearest the view first and after
any zone opening for the view. It then closes as a spare zone does, its figures still shown. A
station built within its reach makes it a reached zone like any other.

**The opened list** [T-729, T-801, T-1047]: each game's save header keeps `opened`, the zones it has
started in, a station has reached or its built track crosses, in order. Zoomed out, a zone not in it
is a dot (T-976); nothing reads it for loading. A save without it loads as any other.

**Zoomed out, nothing loads for the view** [T-871]: the viewed zone's pack and the zones' exact
outlines load only above zoom 7.5 (`ZONE_LOAD_ZOOM`, `game/zones.ts`), one level out from where a
zone's own bubbles show (8.5). Further out the overview's one bubble per zone needs no pack (a zone
not open shows the registry's local trips), outlines are the coarse ones, and only zones a station
reaches are open, with their markets, so demand figures are the same at every zoom. A viewed zone
left behind closes as any pack does (T-301: after a minute, or at once past two spare). A zone the selection is
about (a city picked, T-4533) is the one exception: it opens with its market, so the city view has its trips.

**Nearby zones** are drawn too: every zone whose boundary is on screen (at most
three, nearest first) shows its own bubbles beside the focused zone's, so a zone line is not a cliff
in the bubbles. A click on a nearby zone's bubble focuses that zone and selects the bubble.

Bubbles need a zone's results: an opened zone on screen is opened (its pack downloaded) like a viewed city.
With no station within reach (T-325) it opens **bare**, in the auxiliary demand worker only: its
bubbles and city figures come from a no-rail pass there (all walking and driving, exactly what a
solve would give it), and no solve covers it or is started for it. A click on its bubble draws the
far end as a solved zone's does (T-336): local trips from the auxiliary worker, longer trips and
commutes between zones from the solving workers, which open the zone's market for the selection
(T-801). A new game opens the
viewed city bare from the start (T-351); a saved game's viewed city opens in every worker, since
its pack downloads before the network's reach is known (docs/demand-runtime.md "Bare zones").
A station built within reach downloads the pack again and opens it in every worker; the next solve
waits for it and covers it from then on, and its bare figures serve until a shown solve does.
Detail: [demand-runtime.md](demand-runtime.md), "Bare zones".

**Zoomed far out** (8.5 and below) a zone not opened is a dot, left out near a bigger zone's mark so
dense realms are not crowded (T-1133, ui-demand-views.md "Zoomed far out"). Every opened zone is one bubble, as if it were one place: its trips a
day at homes (Homes) or at destinations (Destinations) in every layer, local trips, commutes
between zones and longer trips, coloured by train share, sized against the busiest zone whose
centre is on screen (New York's local trips would otherwise dwarf every other zone). An opened zone not loaded in this session has no rail and its
totals come from a small summary written by the pipeline (`data/packs/zones.json`: each zone's
trips a day by purpose with no rail). A click on one selects the zone and draws one bubble per
other zone for the commutes and longer trips between them, as T-186 does for cities.

**Selection, the inspector and loading.** A non-city zone's city inspector is a city's. Search finds
zones by name or alias (section 2, "Names"). Loading treats a zone as a city: opened when viewed or reached, its files fetched on
demand. **Startup must not fetch every zone's files.** Each registry entry carries a `box` (west,
south, east, north round its boundary and water mask; `pipeline/zone_boxes.py`), so where a zone is
is known without its files (T-302, T-400):

- **Water masks** (clock worker): a zone's mask is fetched when the view comes within 20 km of its box
  (only the zone under the centre when the view is over 400 km wide), and for every zone whose box,
  widened by 2 km, a loaded network's track meets; the network then opens over those masks (read from
  the save's nodes and curve points before the load, so it is derived once; a zone only the drawn
  curves reach still costs a second opening; T-737). A load waits at most 20 s for its masks, and never twice for
  one (T-4072): a mask later than that is installed when it lands, reworking only the track in its box, and until
  then that track is priced as on land; a failed one under loaded track is fetched again (2 s, doubling to 30 s). A
  preview or an edit that makes track (a route, new PIs, a node moved) is first worked out, and if
  its geometry comes within 2 km of a zone whose mask is not in, it waits for the mask and is worked
  out again, so ground over water is never accepted because a mask was late. A mask that cannot be
  fetched is reported, and the edit is worked out without it.
- **The world's coarse water** (clock worker, T-1285): `packs/world.water` (`pipeline/world_water.py`,
  about 0.6 MB, published with the packs) holds the sea (OSM's coastline water polygons) and large
  lakes (Natural Earth 1:10m) for the whole world in cells of 1/60 degree, a cell water when half of
  it is. It decides wherever no installed pack mask covers the point (inside a pack's raster the pack
  decides, land or water). Fetched once at start; previews, edits and loads wait for it as for a
  zone's mask. Without it (a 404) the sea outside the zones is land.
- **Terrain classes** (clock worker, T-1270, T-2901): worldwide, not by zone: one gzip file per degree block of land,
  `packs/terrain-world/<la>_<lo>.terrain` and `index.bin` (a fixed prefix on R2 once published, `tools/deploy.py --terrain-world`;
  unzipped by the worker; 19,341 files, 0.7 GB; a mean of 36 KB). The worker fetches the blocks the track model asks for
  (whatever it prices) and the ones the view reaches (the view's own, near its centre only when it is over 400 km
  wide); nothing waits for them except Construct and a game being opened (track-and-service.md 6.4). A block `index.bin` does
  not list is sea, known flat; one it lists that cannot be had is a failure, retried, never read as flat.
- **Street speeds** (clock worker, T-1577): for a bus's speed, a zone's own pack is asked for ranges of its `.bin`
  (people and jobs per cell, the cell's zone, the zones' squares and land) whenever its mask is for the view or an
  edit, and where a bus route is drawn or loaded (a game's load: its bus routes' zones only, T-3686, read from the save and
  put in before the network, so the load's one settle times its buses on them, T-4193); nothing but a load waits for it. When it lands only the bus lines whose pace along the road it moves are timed again (all of them for
  the first speeds of a game), and the clock worker sends a state only if one was [T-4155, T-4585: timing a line again
  settles the network, which can move other lines, so a zone viewed after a load moved the network with no edit]. A pack without those arrays
  leaves its buses at the top speed (track-and-service.md 6.7).
- **Outlines**: one source and line layer hold the outlines of the zones whose boxes meet the view,
  fetched as the view comes near them at zoom 5 to 10.5 (they fade out at 10.5); a zone's footprint
  is read when it is focused or near the view, its clear shape made when it is focused.
- **Place lists**: a first search or the station tool fetches those of the zones whose boxes lie
  within 30 km of the view's centre (else the nearest zone's); a search of three or more letters with
  fewer than five results fetches the next four nearest zones' lists, until it has enough or all are
  in. A station named after a place fetches the lists of the zones within 6 km of it.
- **Boundaries** for the focus rule and the demand pool's reach test (T-404): a place asked about
  (the view's centre, a station, a search hit) fetches the boundaries of the zones whose boxes lie
  within 40 km of it (`ZONE_REACH_M`), and the zones beside the view those whose boxes meet the
  screen; a network's stations fetch those whose boxes lie within 4.5 km of one (`REACH_M`).
  Until all of a place's candidates are in, it is placed as "A place's zone" below says, so its
  zone never flips as boundaries arrive one by one. A place no box comes within 40 km of is dead
  space at once, with nothing fetched.
- **A place's zone** without exact boundaries (T-1265, `cityWithin` in `game/cities.ts`, the lookup
  in `map/coarseOutlines.ts`): the zone whose coarse outline holds it, else the one whose coarse
  outline is nearest within 40 km, else (dead space, or before `outlines.json` is in) the nearest
  zone whose centre is within 120 km. It names a save's cities in the saves panel, a station's realm,
  a line's country for holidays and the start before boundaries load. The clock worker reads its own
  copy of the outlines for a save's cities and its lines' countries. Local time alone keeps the centre rule, as the track model
  has it (world.md "Local time"). A nearest centre alone put Yuen Long in Shenzhen.

**Start tiers** [T-2690; `pipeline/start_difficulty.py`, `app/src/game/start-difficulty.json`,
`game/startDifficulty.ts`]: every registry entry is an easy, medium or hard start. Its score is the
weekday trip legs a km² (every purpose but attractions, walking included, no rail) with both ends
within 10 km of its centre, times its country's fare scale over the US's to the power 0.2 (fares
follow income, construction does not). The centre is a metro's OSM city or town of its name nearest
the registry centre within 40 km whose 10 km circle holds at least half the people of the registry
centre's (its own pack's; T-3621), else the registry centre; each pack the circle reaches counts its
own trips, and trips between packs are left out. The well-known starts (every metro built as a city,
the suggested starts and zones with over 1.5M people in the circle, 465) are cut 26.7% easy, 60% medium and
13.3% hard (thirds with medium widened by 80% of its count, a fifth of that taken from easy and three fifths
from hard: Anita, 2026-11-07, T-2748): easy from 12,178, medium from 4,140 (2026-11-23). The new game sheet's search names each result's tier, and the
zoomed-out map colours unopened zones' dots by it until the first line is set up
(ui-windows.md "The new game sheet", ui-demand-views.md "Zoomed far out"). Rerun the script after
packs change; `--tiers` re-cuts in seconds.

## 7. Other countries and borders

Every rule above is per country: the unit (US county, Canadian census division, NUTS-3), the data
adapters, the border factors. The joint commute gravity spans countries: a pair across the US-Canada border takes the national border factor, and
the market's longer trips use each country pair's directed numbers (regional.md 5.1). A world with separate clusters of zones (the Northeast, Toronto, London, Tokyo)
needs nothing special: the commute gravity has no pairs between them, the market's longer trips
between them are place to place, and clusters merge only through track (T-362 decision 6).

## 8. Performance

- **Opening.** A countryside zone is a pack the size of a small city, opened only when viewed or
  reached, like a city; commute packs open from shipped factors.
- **A zone's market pack** is opened only once the zone is reached or selected, or a station lies
  within 30 km of its box, never for viewing alone (T-396, T-377, T-801; demand-runtime.md), so the
  market a worker holds grows with what is reached, not with the registry or the pan. Its pairs are built only between zones a station serves, so a solve's pair loop grows
  with the network's reach; pairs to every other place come from the market rows (one row per
  zone, about 0.9 KB, `game/market-rows.json`), which every solving worker holds once a market pack opens.
  Cross-zone commute pairs add a second pass over served pairs to the market's per-period work.
- **The joint gravity** is offline only (`joint_gravity`); a runtime edit never reruns it.
- **Startup** must not grow with the number of zones beyond the registry index (T-776): a zone adds
  about 310 bytes to the bundled `registry.json` (what the map, the zoomed-out bubbles, the new game
  sheet's search and the save header need before it opens) and about 0.9 KB to the market rows,
  which the page downloads only with the first market pack; its files are fetched
  on demand (section 6). A mask installed under drawn track reworks the water and price of only
  the track within its box; the others' are kept as they were (T-1039). A zone opened only for its bubbles opens bare in the auxiliary worker
  (T-325), its everyday layer once rather than in every solving worker.
- **Closing** (T-301; demand-runtime.md "Which cities are open"). A zone nobody views, sees beside the view
  or reaches closes after 60 s, or at once beyond two such zones, so a long pan holds a few zones'
  packs at a time, not every zone it passed.

