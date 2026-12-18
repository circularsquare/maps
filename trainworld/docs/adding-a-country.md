# Adding a country

The procedure for a country new to the game: whole-country cover from the world plan, a low-fidelity
first pass on global sources, run by `pipeline/world_run.py` (T-1975, notes/T-1975.md has the pitfalls
it is built from). Fix this file wherever the next country finds it wrong.

Reference, read only the section you need: what the runner does, its flags, locks, gate, solve and faults,
the world plan's rule and what a plan row's config is, `docs/world-run.md`; the zone rules, `docs/zones.md` 2;
a hand-made pack or a country module, the inputs table and the worked examples,
`docs/adding-a-city-by-hand.md`; gate thresholds, notes/T-538.md. Rules that apply: CLAUDE.md "Working
here" (general sources only, zones about 0.4-1.5M by land, no calibration beyond the gate) and "Agent working
rules".

Every command runs from the maps root; Python is `venv\Scripts\python.exe -I`. Logs, pictures and check
output go in `artifacts/trainworld/`. `<kit>` is your own scratchpad folder; `<tw>` is `trainworld`;
`<tc>` is `<tw>\tools\country`, the standing scripts every country uses, each with a `--help`:

| Script | Does |
|---|---|
| `setup_sim.py <kit> [make\|check\|refresh\|remove]` | HEAD's `sim/` in `<kit>\simroot\sim`, with `data`, `app` and `pipeline` junctions to this tree's (what the sim's `include_str!` reads outside `sim/`) |
| `backup.py <task> <stage> <CC,CC\|all> [--dry]` | the shared files and the countries' packs, to `data/work/pre-<task>/<stage>/` |
| `restore.py <task> <stage> [--go]` | puts a backup back (lists without `--go`) |
| `setbuilt.py <ids> [<check> "<reason>"] [--dry]` | relaxes one gate check on plan rows, or (with no check) stamps `built_sha`/`built_on` onto legacy parked rows whose pack is on disk (parked rows keep their pack and re-gate directly on `build T-### <ids>`, T-5931); `--hold "<reason>"` / `--unhold` holds or unholds planned/parked rows |
| `stale.py [--cmd <file>]` | market packs naming a place with no pack; writes the .cmd that rewrites them |
| `<tw>\checks\market_check.py [--save f] [--against f] [--cells]` (in `checks`, not `<tc>`) | every registered market pack read: array lengths, commute and outing indexes, zones against the file's own sites (and cells); run before and after a solve, about 2 minutes, exit 1 on any problem |
| `start_hidden.ps1 <cmd>` | starts a .cmd detached, no window; prints its PID and its children |
| `waitany.ps1 <pid,pid>` | waits for any of the PIDs to exit |

## 0. Start (10 minutes)

- Take the task line (`taking, <date>`), start `notes/T-###.md` from the template at the end.
- Read: this file, then the country's row in data-register.md (grep the country's name in every table;
  never read the register whole). Not other countries' notes: their lessons are in this file.
- `git status`; `world_run.py status` (no run claims your country's rows; no solve holds `packs`).

Done when: the task is taken and the notes file exists.

## 1. Sources (10 minutes; one hour at most)

Take the first that holds; never take a source from memory.

1. **Global sources only (archetype D)**: the default. No country module; zones and metros on tier 0.
2. **A population hook**, only if all hold: the national census (2015 or later, not a lockdown year for
   anything about work) gives people by small area (about 5 km² or finer in towns) with polygons, from an
   open endpoint with no account; a hook of the same shape exists to copy (`canada.py`'s dissemination
   areas, `australia.py`'s SA1s); it is written and tried in an hour. Try it on one metro and one zone in
   a scratch tree (docs/world-run.md "A scratch tree") and read its census-against-GHSL line before the run.
3. **Census totals by unit** where the census gives people by district or finer in a file with a code that
   joins a polygon file's (COD-PS beside COD-AB, USCB's HDX geodatabases, an office's own geography
   service): one `ADMIN_TOTALS_CONFIGS` entry in `pipeline/country_rules.py` (imported as `admin_totals.CONFIGS`), no code; `admin_totals.py check <ISO2>`
   must pass (codes unique, every unit a total, parents' sums exact) and `dry <ISO2>` shows each zone's
   people before and after; after the rebuild, `shipped <ISO2>` reads the packs back unit by unit (the units the
   outlines hold whole sit near 1.00x their total: Azerbaijan 44 of 44 within 0.80-1.25x). A count older than about 2015 takes mode "shares" (GHSL's people per state
   or province, spread by the census shares). A config may cover part of a country (`only`, a code regex: Pakistan's
   Balochistan) or a file with no parent rows (`parent` None, `national_total` the published figure and how near the
   units must come: New Zealand's SA2s). A config whose units also have workplace counts takes a `jobs` entry (New Zealand's employees by SA2): the pack's jobs are those counts spread by tier 0's proxy inside each unit, plus the World Bank's jobs a resident the table lacks, spread over the pack (`admin_totals.py jobs <ISO2>` shows it on built packs; `check` reads the table's join). Configs: ID, PH, KH, NZ, IN, TR, CO, EG, LA, IR, PK, AZ, UZ, IQ, KW, QA, MA, RU, TH, KG, VN, PE, CL, SA, OM, KR. Where the census comes by settlement with points and no unit polygons carry its codes, sum the settlements into OSM's admin relations by point (Russia, `tools/country/russia_census.py`). Switch a country on with `"module": "admin_totals"`
   in its `ZONE_RULES` row and ARCHETYPE C; a built row takes it only when rebuilt (status planned, which clears its
   signal cache), and its `pop_vs_plan` is relaxed with the census figure. The plan zones on the same totals: the
   planner's 1 km pixels in every country whose rows take the module are scaled unit by unit to the config's totals
   (`world_plan.census_isos`, `Pop.plan_people`; T-3763, T-2296), so a zone's plan people are what its pack will hold
   (Turkey's GHSL had 0.84M in Adana's four urban ilce against the register's 2.01M). Zones already built change only
   when the country is replanned (`zones --replan`).
4. Everything else (jobs by small area, commute flows, travel surveys, schools): not in the first pass.

National figures, every archetype: call `tier0.worldbank(<ISO2>)` and `tier0.tertiary_share(<ISO2>)` for each country
before the run. A tertiary share of None parks every zone with a campus on `university_rate`: find a national count
for `country_rules.NATIONAL_TERTIARY` (Bolivia's, T-3620), or relax those rows after the gate as Venezuela's (T-3399).
   Record what you found in the register (N, G or ?) and file a P3 task for anything usable.

An official server that refuses scripts: look for a mirror for 15 minutes, then put the URL in the notes
for Anita and go on with D.

Done when: the country has a row in every register table (or is added to the shared D row) with its
archetype.

## 2. Plan dry run (20-30 minutes)

    <tw>\pipeline\world_run.py step world_plan zones --countries XX --out <kit>\xx.json > artifacts\trainworld\t###-dry.log 2>&1

Pick the zone rule from what the dry run shows (`country_rules.ZONE_RULES`, docs/zones.md 2; all per-country tables live in `pipeline/country_rules.py`):

| The dry run shows | Rule |
|---|---|
| zones of whole towns and their countryside | the default (the land curve: floor 0.4-1.5M falling with the zone's land, cap 3x; a rebuilt country keeps its built zones, only a new country or `--replan` takes it) |
| most of the land empty, towns of 50,000+ inside dead space or zones over 100,000 km² | `reach` as Canada and Australia |
| plan units finer than counties (zones of 100+ units, zones named after a village) | `group_level` as Korea |
| islands | `contiguous` (10 km of water at most between units) |
| most land settled, but river or coast towns of 50,000+ dead under the 20 a km2 floor | `min_density` 10, as Indonesia's Kalimantan and Papua |
| huge desert or mountain units, each round one town of 50,000-130,000, dead under the floor (Mexico's north: 6.9M people) | `min_density` 0, as `MEX` |
| settled land at 10-20 a km2 round a roadless interior (Brazil: the default left 30.6M dead; no floor made 29 Amazon zones over 100,000 km2; `join_km` 150 left 72 interior zones under 0.5M) | `reach` without `join_km`, as `BRA` |
| a thin country of coast and valley towns, units finer than districts (New Zealand's wards) | `min_density` 0, `group_level` 1, `join_km` long enough to keep the big towns' zones apart (250 km), as `NZL` |
| settled coasts and valleys round a desert, a desert unit's one town far from its centroid and dead under `reach` (Dakhla, Marsa Matruh), towns 400 km apart joined (Laayoune and Guelmim) | `reach` with `reach_from_people` and `join_km` 150, as `MAR` |

A rule change means a second dry run. Read the merge log (`zones.<ISO>.merges` in the dry plan).

Rule keys a new country may need (T-2294, T-2295):
- **`plan_units`** whenever the country gets a `ZONE_RULES` entry and its metro rows are already in the plan: an entry
  makes the planner read units afresh, and a country in NUTS 2024 but planned on geoBoundaries (Turkey) then gets NUTS-3
  provinces, which its metro rows' unit ids are not.
- **`fua_whole`** (people) when the dry run cuts a city of 0.5-1M between zones (Turkey 0.5M: Diyarbakir, Kayseri,
  Sanliurfa, Kocaeli; Mexico 0.3M: Zacatecas and Guadalupe); `FUA_WHOLE`'s 1M default only joins bigger ones. Look for
  two zones whose origins lie a few km apart.
- **`beyond_europe`** for a European country reaching past `EUROPE_BOX` (Russia east of 45 E), else those units are
  left out of the zones ("outside Europe, left out" in the log).
- Metro rows planned before the country had an `ARCHETYPE` entry keep archetype D and no module: give them the
  zones' module by hand under the plan lock before the run.
- **No `plan_units` for a country with no metro row** (Oman, Lesotho, Eswatini): it has no units in the plan state,
  so its zones read geoBoundaries afresh anyway, and with `plan_units` every build fails "plan units not in
  geoBoundaries" (T-2697).
- **`plan_units` left off** where the plan state lost many units and the metro rows' unit ids are the same geoBoundaries
  file's shapeIDs (Iran: 199 of 2,772 lost, Bandar Abbas among them, T-3763): the zones read the file afresh and the
  metro rows keep their units. The same where the state's units predate a gap fill the zones need (Lebanon: the
  state's units give its whole coastal sliver to Tyre, T-6853).
- **Units the plan state lost**: the state predates T-2695, so it lacks a unit whose point lay outside the simplified
  first-level coast (Buenos Aires's comunas, Guaruja, Zhoushan's islands, Egypt's Port Suez). Its readers (`state_units`
  for builds, `plan_zones` for zones) take those units from the file again (`world_plan.state_lost`, T-3660), so a
  `plan_units` country needs no state patch; a unit mostly on another country's land stays out. A built zone
  does not take them on its own: `checks/state_gaps.py <ISO3>` lists geoBoundaries units no row names and the zones
  did not leave dead, with their people outside every pack. Run it on the dry plan and again after the solve. Any found
  with 10,000+ go to the row holding their longest border within their first-level unit, under the plan lock, as
  notes/T-2702.md did; smaller ones join a row rebuilt anyway.

**Units drawn around the others** (Egypt's 14 "Zemam Out", each governorate's desert: GHSL's valley-edge villages fell
into them, making desert zones of village strips and rings round the valley zones): name them in `country_rules.ABSORB`,
which splits them among the units they wrap (T-2965). Metro rows naming them lose those units by hand under the plan
lock before the dry run, or the zones step stops on a missing unit.

**People where GHSL has them wrong.** Zones that are not cities but hold a city's people (Cambodia's
Trapeang Prasat, 1.19M in forest villages, T-1738): compare the biggest rural rows' plan people with any census
figure for their districts (citypopulation.de is enough for a look). GHS-POP can put 3-10x the census in a
district (1 km pixels of 20,000-48,000 in villages; Colombia's Tiquisio 192,229 in one pixel, T-2712;
`checks/ghsl_blobs.py <ISO3>` flags zone origins on such a pixel). Such rows are held (`setbuilt.py <ids> --hold "<reason>"`)
with a task, the rest of the country built. GHSL can be as wrong the other way (Muslim Mindanao, 0.1-0.55x the
census): a row under about a third of its census is held too, the rest shipped low with a task. Compare by zone where
the census has small areas (the Philippines' barangays, T-1738 13), else by province. Hold them on the live plan before
the run: a row held after its gate is still registered, its group still includes it, and the market step then
fails on it (Indonesia's yai). Where the wrong units share a zone with right ones, holding the row holds those too: give
the country census totals instead (section 1.3), which the plan zones on as well. A census
with a permanent (de jure) and an existing (de facto) column takes the existing one: Azerbaijan's permanent column
counts the people displaced round Karabakh at home, and GHS-POP had spread them over the ruins (Kalbajar 104,510 against
0 existing, T-3764). Phantom pixels inside districts whose totals hold (Afghanistan's 20,000-84,000 a pixel in district
centres, against COD-PS 0.6-1.8) are left.

**Land another side holds.** De facto lines are `country_rules.DE_FACTO` (real lines of control) and `country_rules.LEFT_OUT` (a polygon
file; units mostly inside it are not zoned): occupied Ukraine, Abkhazia and South Ossetia (Natural Earth 4.1.0's
breakaway polygons, T-3764). List each unit's share inside the polygons before the dry run: a unit the file fills a
missing city into can pass a share of 0.5 (Gori, 51% with Tskhinvali, so Georgia's share is 0.8). Say in the report that
this is Anita's to overturn.

Done when: the dry plan's rows look like the country's towns and countryside, with about the people they have.

## 3. Preflight (on the dry plan; fix before any build)

Each item checked and ticked in the notes. Items 1-5 and 8-10 in one call, from the maps root:

    venv\Scripts\python.exe trainworld\checks\country_preflight.py XX <kit>\xx.json [--png <kit>\xx.png]

It prints a FLAG line for each fault, NOTE lines for the run, and the picture's path (default
`artifacts\trainworld\preflight\<ISO>.png`: the rows, flagged ones in red, far parts circled, other countries'
packs in grey); exit 1 when anything is flagged. Open the picture, fix every FLAG, dry run again.

1. **Origins** (FLAG origin): none of the country's zones over 25 km from the unit it leads with (grouped
   zones are not checked: their origin is in the group they are named after). Over: on the live plan (section 4),
   `checks/zone_new_origins.py <ids> --apply` moves the row's origin to its lead unit's densest pixel. An origin
   inside its unit but off the town (a village or an outskirt: Konya, Erzurum, Veliky Novgorod, Tobolsk parked on
   the browser check with 0 riders) is FLAG off town: no GHS-UCDB urban centre of the row within 3 km of the origin,
   or no pixel within 3 km of it holding a tenth of the row's densest. Set it to the town's centre by hand (status
   planned, rebuilt). For a built row the origin is the pack's frame and stays; its registry `center` (where a jump
   lands, the start) moves to the OSM city or town of its name with `checks/town_centres.py --apply` (T-3661). Where lead units are named in another script (Russia's "городской округ" city okrugs),
   the zone is named after the first Latin-script unit, often a district beside the city: name it after its lead
   city in zone-names.json.
2. **Scattered units** (FLAG scattered): no row with towns (1,000 people) in parts over 100 km from all its
   others. The planner already makes such a unit dead space when it is not its zone's most populous
   (`world_plan.far_towns`, T-1984: "Unincorporated NT"); far islets with next to no one are a NOTE. Fix:
   the far unit to dead space. But when the flagged units are ordinary small units with parts hundreds of km
   apart (Malaysia's mukim: Pulai in Johor Bahru and in Kelantan), the geoBoundaries file has dissolved
   same-named units into one feature: add the country to `country_rules.GB_SPLIT_FAR` (each far cluster its own
   unit, T-1738) and dry run again. A unit's own islands holding under half its people (Gresik's Bawean) are a
   NOTE and stay: the planner keeps them too (`far_towns`, `FAR_SHARE`), and OSM's relation holds them anyway, so
   never split real islands.
3. **Lone tiny zones** (FLAG lone): a zone under 50,000 people parks on its own values. The planner makes
   them dead space in every country (`world_plan.ZONE_ALONE_MIN`, T-1984); a FLAG means a country figure
   in `ALONE_MIN` let one through.
4. **Cut cities** (FLAG cut city): the main urban centre of a GHS-FUA over 1M split between rows, two each
   holding a fifth of it. The planner joins such zones over the cap (`world_plan.FUA_WHOLE`, T-1984:
   Adelaide); a FLAG left is a metro row against a zone, or a suburb in another FUA (Sydney's Campbelltown
   was): one zone or the metro takes it, patched under the plan lock as T-1857 did (notes/T-1857.md); record
   in DECISIONS.md.
5. **Borders** (NOTE borders): the built countries within 50 km. The default factor is the national 0.05
   (`pipeline/borders.json`); a dense crossing (Singapore and Johor Bahru) needs a pair factor, a border closed to
   crossings (Ukraine with Russia and Belarus) a pair factor of 0.
6. **Machine**: smoke 20 of 20 on your own Vite (`checks/smoke.mjs`; a FAIL here is a stale WASM or
   another agent's edit, and every browser check would park); your Vite's port free; disk
   free at least 15 GB plus twice the biggest extract; nobody else's run or solve writing
   `data/packs`; cores claimed (`cores.py claim`).
7. **Sim copy**: `<tc>\setup_sim.py <kit>` (HEAD's sim/ in `<kit>\simroot\sim`, with `data`, `app` and `pipeline`
   junctions: the list is `JUNCTIONS` in setup_sim.py, one place for make, check and remove; a new
   outside-sim read goes there); `setup_sim.py <kit> check` OK. It prints `TW_SIM_DIR` and `TW_CARGO_TARGET_DIR`: both go in
   every .cmd. `setup_sim.py <kit> refresh` after sim/ is committed again.
8. **Reused ids** (NOTE reused id): the runner clears a planned row's old per-id caches itself (T-1743, T-1986);
   only a cache it does not list (`row_caches.ROW_CACHES`) needs deleting manually.

9. **Phantom people** (FLAG phantom): a unit with a 1 km GHSL pixel of 20,000 or more that is a spike (its
   eight neighbours average under a fifth of it) in no urban centre, or in one first urban in 2020 or later:
   villages GHSL piles people on (Cambodia's north-west, T-2000). Pixels alone also flag some real dense small
   towns (Turkey, the Philippines): compare each flagged unit with a census and hold the row (or give the
   country census totals) where GHSL is over about 3 times it.
10. **Cut names** (FLAG cut name): a row named or led by a unit whose name is the length a geoBoundaries file
   cuts its names at (Russia's ADM2 at 26, Canada's and Cambodia's with a "*"): the source holds no full name,
   so name the zone in zone-names.json.

Done when: all ten ticked.

## 4. Write the plan, back up (15 minutes)

    <tw>\pipeline\world_run.py step world_plan zones --countries XX > artifacts\trainworld\t###-zones.log 2>&1

The live rows must match the dry run's (ids may differ if another country took some). Several countries go in one call
(`--countries MA,DZ,TN,EG`): dry runs made one country at a time each pick the same free ids (T-2897), so patches and
names drafted on them are keyed by unit or name, not id. Apply item 1-4
patches if they were made on the dry plan. `world_run.py build T-### XX --dry` lists the
runner's regions and extracts. A row given a whole continent (`europe`) lies a little outside its country's extract
(Georgia's covered 99.1-99.4% of two rows, border slivers): set its extracts to the country's by hand under the plan
lock (T-3764). Then `<tc>\backup.py T### pre XX,<neighbours>` (`--dry` counts first; it refuses a country with no packs, so with no
built neighbour either there is nothing to back up before the solve).

Done when: the plan holds the rows and the backup exists.

## 5. Run, detached, one wait

Write `<kit>\run.cmd`:

    @echo off
    cd /d C:\Users\anita\projects\maps
    set PYTHONIOENCODING=utf-8
    set TW_SIM_DIR=<kit>\simroot\sim
    set TW_CARGO_TARGET_DIR=<kit>\simroot\sim\target
    set PATH=%USERPROFILE%\.cargo\bin;%PATH%
    venv\Scripts\python.exe -I trainworld\pipeline\world_run.py build T-### XX --jobs N > artifacts\trainworld\t###-run.log 2>&1

with N the cores granted. Regions over 100 rows: `set TW_QUIET_S=3600` in the .cmd. One run takes the whole
country, a metro over 20M included: the gate checks such a zone in a browser session of its own, and stops a
stuck session after 10 minutes (T-2040). Start it with
`powershell -File <tc>\start_hidden.ps1 <kit>\run.cmd`; it prints the cmd's PID and, three seconds
later, its children (the cmd's own python.exe child is venv's launcher, alive as long as the run: `cores.py claim
... --pid` and the wait take that one).

**Before waiting**, write in the notes: batch id (the log's first lines), log path, cmd and python PIDs,
liveness (`Get-Process -Id <pid>`, `world_run.py status`), restart (repeat the same command to reuse built
and gated rows, or name individual ids for a smaller retry), stop
(`world_run.py stop <batch>`). Run `setup_sim.py <kit> check` before every start: the kit's junctions once vanished
minutes after a start, and every build then failed compiling the sim (T-3764).

**Wait** with one background command, `powershell -File <tc>\waitany.ps1 <python pid>`
(Bash with `run_in_background`), then end your turn or do this task's desk work (register row, names
draft). Never poll: no reading the log, no `status`, no foreground sleeps while it runs. Each wake reloads
your whole context.

For several countries, use one `build` and log per country, then one `solve` for all.

The browser check serves one frozen copy of app/ per batch (T-2298), so app/ and WASM landings
need no hold. Coordinate writes to data/packs from the first register or retire through the solve
as described in [world-run.md](world-run.md).

## 6. Parks: one relax run

Read the batch report and `world_run.py status`. For each parked row:

| Reason | Do |
|---|---|
| `drive_factor_median` over 3.0 on a zone (it WARNs from 2.0 and fails only above 3.0; a metro fails above 2.0, T-1985) | open the row's routes: hills, gorges or islands (Yuanyang, Yunnan, 3.13), relax naming the ground; else a routing fault, leave parked and file a task |
| `water_points_in_water` at 0.9 or more, the dry points in seasonal wetland | relax, naming the wetland |
| `top_zone_jobs_share` over 0.35 (it fails only there) | a small island or a lone town whose centre holds its jobs (Marigot, Goražde): relax naming it. A top cell off the town's centre (a GHSL blob, a jobs table joined to one place): leave parked, file a task |
| `mean_commute_km` on a zone over 20,000 km² | relax |
| `pop_vs_plan` on a row with a census hook | relax with the census figure |
| `pop_vs_plan` low on a zone beside a metro, the zone's origin inside the metro's outline | OSM's district relation gave part of the geoBoundaries unit to the metro: measure where its people went (the unit against both outlines, 100 m GHSL); if in the metro's pack, relax, and move the origin into the zone's own outline (Iraq's Tel Keppe, T-3763) |
| `jobs_per_resident` under 0.25 on every row of a country | the World Bank's employment figure is low (Palestine 0.208, Iraq 0.225): relax all, naming it |
| `browser` failing only "no page errors", every row checked in the same few minutes | the app changed under the gate's Vite (a landing, a WASM rebuild): rerun, no relax |
| `browser` failing only "no page errors" on the rerun too, on a few rows | open a gated neighbour with `play.mjs`, listen to the console (the args, not the text) and pan to the row: an error that fires there whatever the pack (round Loikaw, MapLibre's worker: "Cannot use 'in' operator to search for 'imageName' in undefined", T-1738) is relaxed naming it, with a task for the error |
| `browser` failing "page.waitForFunction: Timeout" on a rerun too | the row's centre lies in another zone (a border town: Dajabon by Ouanaminthe; a metro's edge: Pucarani's densest pixel on El Alto's), so the zone never becomes the active city: move the origin to the zone's own town (status planned, rebuilt) |
| `university_rate` near 0 in a country with no tertiary figure (section 1) | relax, naming the missing figure |
| `browser` (few riders, a purpose missing) | open `world_run/<batch>/gate/<id>-line.png`. The line leaves the town or crosses a border: move the origin (section 3 item 1), never relax. Otherwise relax with what the picture shows |
| `register failed ... invalid commute between zones` | `<tc>\stale.py --cmd <kit>\fix.cmd`, start the .cmd as in 5 and wait, then `stale.py` again: 0 |
| a build step error | an old cache (ZeroDivisionError in `osm_signal_line`): delete it. "Failed to open dataset": memory, rerun with fewer jobs. "park location coverage below 85%" now means 2.0 or more of park draw off the cells (T-1738): look at the build log's omitted places. Else a code fault: leave parked, file a task |
| anything else | leave parked, file a task with the reason |

Relax with `<tc>\setbuilt.py <ids> <check> "<reason>"` (`--dry` first shows
what it would change; parked rows keep their pack and re-gate without rebuilding, T-5931), all at once, then one rerun (`build T-### <ids>`, detached, one wait as in
5). A row that parks again stays parked with a task.

Done when: every row is gated, dead space, or parked with a filed task.

## 7. Solve (once)

Only while no other run or solve writes `data/packs`. Claim at least 6
cores (a solve on 2 timed out). A country whose built packs sum over 400,000 gravity zones (each pack's `zones` in
`data/packs/<id>.json`; Brazil's 177 rows held 934,191) is refused by the solve and every row parks: before the solve,
give it `country_rules.SOLVE_REGIONS` (first-level units to regions of at most about 300,000, twin cities inside one),
a hand-built pack its entry in `intercity.SOLVE_REGION_PACKS`, and each row its `solve_region` under the plan lock. `<tc>\backup.py T### prejoin XX,<neighbours>`, then a `solve.cmd` as the
.cmd in 5:

    <tw>\pipeline\world_run.py solve T-### XX[,YY] --jobs N > artifacts\trainworld\t###-join.log 2>&1

Liveness, restart (the same command) and the wait as in 5. The solve writes outlines, realms, aliases and a
freeze itself. A unit that fails restores itself; `<tc>\restore.py T### prejoin --go` undoes the whole solve.

Done when: `world_run.py status` shows the country's gated rows shipped.

## 8. After (done when every line holds)

- `world_run.py status`: the country's rows shipped, dead space, or parked with a task each.
- `<tc>\stale.py`: 0 market packs name a freed place.
- `checks\zone_origins.py`: none of the country's rows over 25 km (a grouped zone's origin is measured from the union of
  its own units, so only an origin outside every unit of the row is listed),
  and no "centre outside its outline" line for the country's zones (a jump there lands in another zone, or none).
- Load check on the biggest metro and one rural zone: `ROWS=<kit>\rows.json node <tw>\checks\city-browser.mjs`
  (rows from `world_run/<batch>/gate/<id>.row.json`) on your Vite: PASS, and the `-line.png` opened: the
  line runs through the town.
- `<tw>\checks\build_inputs.py`: no FLAG (the files a production build copies, and a routed-drive place for every
  zone). The solve routes the new zones' drives itself (`join.drives.log`); terrain needs no step (the world's blocks,
  T-2901). After a "routed drives not rebuilt" problem in the solve's report: `<tw>\pipeline\world_run.py step
  market_drives build --jobs N`.
- Start tiers: a start missing from `app/src/game/start-difficulty.json` shows as hard, so after the solve run
  `venv\Scripts\python.exe trainworld\pipeline\start_difficulty.py --fresh --jobs N` (claim N cores; about 20 minutes)
  and check the country's big cities are not all hard (docs/zones.md "Start tiers").
- Smoke 22 of 22 on your Vite; the real save's rail trips within 0.1% of the figure in your brief, or the
  difference explained.
- Names: a zone holding an urban centre of 100,000 is named after it by the planner (UCDB's name for the centre, which
  can be a town in it, so only where a GHS-FUA of that name holds the centre); zones named after a rural unit that hold a smaller town take the town's name in
  `app/src/game/zone-names.json`, the unit's name as an alias; the country's line in
  `app/src/game/realms.json`. Write the names once the live plan is in (section 4), before the run: the gate's row
  files take the shown name, and a load check on a row file from before a rename waits for the old name in the top
  bar and fails after 10 minutes (the Philippines' Passi).
- Leaderboards: run `node trainworld/tools/country_table.mjs` to update shonei-server's `trainworld_countries.json`,
  `trainworld_regions.json` and `trainworld_continents.json` (and note the server needs a redeploy; without this, the
  new country's cities do not count on its country, region or continent leaderboards).
- Docs: the register row (packs, archetype, extract dates); DECISIONS.md for relaxations of a new kind and
  hand patches; demand-worldwide.md only if a rule changed; ARCHIVE line; task off TASKS.md.
- Clean: the backups deleted, the kit's sim copy removed with `<tc>\setup_sim.py <kit> remove` (it takes
  the junctions off with rmdir before the copy), cores released.

## 9. When to stop and hand back

- Your context is past about 200k and a wait of an hour or more is next: write the state in the notes
  (batch, PIDs, log, restart, next step) and hand back; a fresh agent takes the next stage.
- A fault in shared pipeline code needing more than a small fix, or a third of the rows parked on one
  reason: stop the run with `world_run.py stop <batch>`, file the task, hand back.
- A solve unit's solve passing two hours, or a choice reaching past this country (a new kind of data, a rule other
  countries would follow): hand back with the question. Rail facts, zone shapes and names are yours to decide.

## Notes template

    # T-###: <country> (<date>)
    Agent <name>. Kit: <full scratchpad path>.
    ## Sources        archetype, hook if any, what was found or ruled out
    ## Plan           rule, rows (metros, zones, dead space), patches and why, preflight ticks
    ## Runs           per run: .cmd, batch, log, PIDs, liveness, restart; result (gated, parked with reasons)
    ## Join           the same; shipped
    ## Checks         the section 8 lines with their figures
