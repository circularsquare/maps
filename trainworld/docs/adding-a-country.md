# Adding a country

How a country new to the game gets built: whole-country cover from the world plan, on global sources, run through the
rebuild queue. Fix this file wherever the next country finds it wrong.

Read only the section you need of: `docs/world-run.md` (the runner, its gate, solve and faults, what a plan row holds),
`docs/zones.md` 2 (the zone rules), `docs/adding-a-city-by-hand.md` (a hand-made pack or a country module).

Commands run from the maps root with `venv\Scripts\python.exe -I`; `admin_totals.py` and `fit_board.py` need it without
`-I`. `<tw>` is `trainworld`, `<tc>` is `<tw>\tools\country`, `<kit>` your own folder in `artifacts\trainworld\scratch\`,
where logs and pictures go too. Read a script's source to learn it, never `--help`.

**What you change, and how it reaches master**

| What | How |
|---|---|
| `pipeline/country_rules.py` (zone rules, census totals, tertiary figures, solve regions, de facto lines), a `tools/country` census script, any other code | an agent tree, landed before section 4. While a queue job runs, landings of `pipeline/` code are refused |
| `pipeline/world_plan.json` | on master, by the zones step and the scripts below, or a scratch script holding the `plan` lock (`shared_lock.held`). A row whose units you change by hand gets `source.hand_edit`, or a later zones run undoes it |
| `pipeline/borders.json` | on master, by the world-data orchestrator, with no queue job running |
| `app/src/game/zone-names.json`, `realms.json` | the main checkout's working copy, by the world-data orchestrator, before the build. Don't commit them: the next freeze copies them and `run_commit.py sync` puts them on master. Landings that touch them are refused |
| registry, market rows and other game json | never by hand: the run writes them, the sync commits them |

## 0. Start

- Take the task line and start `notes/T-###.md` from the template at the end.
- Grep the country's name in `docs/data-register.md` (never read it whole) and in `notes/zone-fixes-by-country.md`.
- Several small neighbours go in one task, and countries sharing an OSM extract (Senegal and the Gambia) always do. Use a
  new task for each batch: the queue keeps one backup per task and won't replace an old one.

## 1. Sources (an hour at most)

Take the first that holds; never take a source from memory.

1. **Census totals by unit**, where a census or an official estimate gives people by district or finer, in a file with a
   code that joins a polygon file's (COD-PS with COD-AB, USCB's geodatabases on HDX, the statistics office's own): one
   entry in `country_rules.ADMIN_TOTALS_CONFIGS`, `"module": "admin_totals"` in the country's `ZONE_RULES` row, and
   ARCHETYPE C. Copy the entry nearest in shape; `admin_totals.py`'s docstring has the keys.
   - A count from before about 2015 takes mode "shares": GHSL's people per state, spread by the census shares.
   - A census with a permanent and a present (de facto) column takes the present one.
   - `admin_totals.py check <ISO2>` must pass, and `ghsl <ISO2>` compares each unit with GHSL. `dry` and `jobs` work
     only on rows that have been built before.
2. **Global sources only** (archetype D): no entry, no code.

A finer population hook, jobs by small area, commute flows and schools are not in the first pass: record what you find in
the register and file a P3 task for anything usable. If an official server refuses scripts, look for a mirror for 15
minutes, then put the URL in the report for Anita and go on.

**National figures.** From a scratch script with `pipeline` on its path, call `tier0.worldbank(<ISO2>)` and
`tier0.tertiary_share(<ISO2>)`. A tertiary share of None parks every zone with a campus: find a national student count for
`country_rules.NATIONAL_TERTIARY`.

Done when: the source is chosen, with what was ruled out, in the notes.

## 2. Plan dry run

    <tw>\pipeline\world_run.py step world_plan zones --countries XX --out <kit>\xx.json > <kit>\dry.log 2>&1

Run it from the tree that holds your `country_rules.py` edits. Read the merge log (`zones.<ISO>.merges` in the dry plan)
and pick the rule; a rule change means another dry run.

| The dry run shows | `ZONE_RULES` entry |
|---|---|
| zones of whole towns and their countryside | none: the default |
| most of the land empty, with towns of 50,000+ in dead space or zones over 100,000 km² | `reach`, as Canada and Australia |
| the same, round a roadless interior with settled land at 10-20 people a km² | `reach` without `join_km`, as `BRA` |
| settled coasts and valleys round a desert, a desert unit's one town far from its middle, or towns 400 km apart joined | `reach` with `reach_from_people` and `join_km` 150, as `MAR` |
| huge desert or mountain units, each round one town of 50,000-130,000, dead | `min_density` 0, as `MEX` |
| most land settled, but river or coast towns of 50,000+ dead | `min_density` 10, as Indonesia's Kalimantan |
| plan units much finer than districts (zones of 100+ units, or named after a village) | `group_level`, as Korea |
| a thin country of coast and valley towns on such units | `min_density` 0, `group_level` 1 and a long `join_km`, as `NZL` |
| islands | `contiguous` |
| a city of 0.5-1M cut between zones (two origins a few km apart) | `fua_whole` in people, as Turkey |

- **`plan_units`**: set it when the country gets a `ZONE_RULES` entry and already has metro rows in the plan. Leave it off
  when it has no metro row (every build would fail with "plan units not in geoBoundaries"), or when the plan state lost
  many of its units and the metro rows' unit ids are the current geoBoundaries file's, as Iran.
- A metro row planned before the country had an `ARCHETYPE` entry keeps D and no module: give it the zones' archetype and
  module on the live plan (section 4).
- `checks/state_gaps.py <ISO3> --plan <kit>\xx.json` lists units in no row and not dead. One with 10,000+ people joins the
  row it shares the longest border with, in its own first-level unit.
- A unit drawn as the leftover land round others (a governorate's desert): name it in `country_rules.ABSORB`.

**Very small countries.** Zones never join across a national border.
- Under 100,000 people with a land neighbour: a guest in the neighbour's zone, and the neighbour's zone is rebuilt
  (`docs/zones.md` 2, "Guests").
- 100,000 or more: zones of its own, one for the whole country if need be, even under the usual zone floor.
- Under 100,000 with no land neighbour: a zone of its own. Under 10,000 it needs its figure in `country_rules.ALONE_MIN`.

**People where GHSL has them wrong.** It can put several times the census in villages, or a third of it in a real district.
Compare the biggest countryside rows with a census (citypopulation.de is enough for a look) and run
`checks/ghsl_blobs.py <ISO3>`. Where GHSL is over 3 times the census, or under a third of it, give the country census
totals (section 1). With no census to use, hold those rows on the live plan before the build
(`<tc>\setbuilt.py <ids> --hold "<reason>"`), file a task and build the rest.

**Land another side holds.** `country_rules.DE_FACTO` has the real lines of control and `LEFT_OUT` the land that is not
zoned. List each unit's share inside the polygons before the dry run, and say in the report that the choice is Anita's to
overturn.

Done when: the dry rows look like the country's towns and countryside, with about the people they have.

## 3. Preflight

    <tw>\checks\country_preflight.py XX <kit>\xx.json --png <kit>\xx.png > <kit>\preflight.log 2>&1

Open the picture, fix every FLAG, and run it again. What is left goes in the notes with its reason.

| Flag | Fix |
|---|---|
| no reach | its `commute_reach_km` in borders.json (section 4) |
| farm share (at or over the listed share of jobs) | its `vulnerable_at_home` in borders.json (section 4) |
| no realm | its line in `realms.json` (section 4) |
| no student figure | a national count in `country_rules.NATIONAL_TERTIARY` (section 1) |
| any of these with "isn't cached" | `<tw>\pipeline\netget.py XX`, then run the preflight again |
| origin (over 25 km from the lead unit) | on the live plan, `checks/zone_new_origins.py <ids> --apply` |
| off town (a village or an outskirt) | set the origin to the town's centre by hand on the live plan |
| scattered (parts over 100 km apart) | the far unit to dead space. Ordinary small units with parts far apart mean the file merged units of the same name: add the country to `country_rules.GB_SPLIT_FAR`. A unit's own real islands stay |
| lone (a zone under 50,000) | take out the `ALONE_MIN` figure that let it through, unless it is an island country |
| cut city (a city over 1M split between rows) | one row takes it, patched on the live plan |
| phantom (a 1 km pixel of 20,000+ in a village) | compare with a census, as in section 2; some are real dense towns |
| cut name | name the zone in zone-names.json |

NOTE lines need no fix, but the borders one lists the built countries within 50 km, which section 4 asks about.

Done when: every FLAG is fixed, listed for section 4, or explained.

## 4. Before the build

In this order:

1. **Land the code**: `country_rules.py` and any census script. The zones step and the build read master's.
2. **Live plan**, from the main checkout: the dry run's command without `--out`, all the batch's countries in one call
   (`--countries SN,GM`). The rows must match the dry run's. Ids may differ, so key your patches by unit or name. Then
   apply the section 2 and 3 patches, and run the preflight on `trainworld\pipeline\world_plan.json`.
3. **Extracts**: `world_run.py build T-### XX --dry` lists the rows and their OSM extracts. A row given a whole continent
   gets its country's extract by hand.
4. **Names and realm** (who and how: the table at the top). A zone named after a rural unit takes its town's name, with the
   unit's name as an alias. A unit named with its kind of authority ("District", "Okrug") gets its town's name by itself
   after the solve (`zone-shown.json`, zones.md "Names"); set one by hand only where that rule can't know it. Give the
   country a line in `realms.json`. The browser check waits for the shown name, so
   a rename after the build makes it fail.
5. **`pipeline/borders.json`.** Each value goes in the task's note with its reason. The rules are in
   `docs/orchestrator-world.md` "Choosing world work" (commute reach; farm and family workers).
   - `commute_reach_km`: from a census or survey of how far people commute; with none, by analogy with a measured
     neighbour of similar income, naming it.
   - `vulnerable_at_home`: list the country if the preflight flags its farm share.
   - `national`: 0 for each land border closed to people, keyed with the two codes in alphabetical order. An open
     border needs no entry.

Done when: the live rows are right, and the note holds the reach, the farm share and every land border, each with its reason.

## 5. Build, through the queue

Builds and solves are jobs for `<tw>\tools\rebuildq.py`, never started by hand. The runner claims the cores, freezes
`sim/`, backs up `data/packs` and tells the orchestrator when a job ends, so make no sim copy and no backup yourself, and
leave `TW_SIM_DIR` unset.

Start with a small job of one or two rows that carry the riskiest step (the census totals, a hand-patched unit), then
the whole country:

    {"id": "t1234-sn-build", "task": "T-1234", "what": "Senegal and the Gambia built", "kind": "rebuild",
     "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "build", "T-1234", "SN,GM", "--jobs", "{cores}"],
     "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": true, "need_gb": 5, "est_min": 90}

- Save it as `<kit>\job.json`, then `rebuildq.py add <kit>\job.json` and `rebuildq.py check`. Fields are explained at the
  top of the script; past jobs are in `git log -p -- trainworld/notes/rebuildq.json`.
- The task must be open and not marked "taking", or the job never starts. So write the state in the notes, hand back,
  and let the orchestrator clear the mark.
- **The orchestrator starts the runner** if it isn't running (`rebuildq.py status` says).
- Log: `artifacts\trainworld\rebuildq\<id>-<stamp>.log`. Stop: `world_run.py stop <job id>`. Run again after a fix:
  `rebuildq.py again <id> --why "<diagnosis>"`, which reuses what was built.

Done when: the job has ended and its report is read.

## 6. Parks: one relax run

Read the log's report and `world_run.py status`. A run fault stops the run and leaves rows `built`: fix the cause and run
the job again, with no relaxing. Three or more rows failing the browser check the same way is a run fault too. For
each parked row:

| Reason | Do |
|---|---|
| `browser`: few riders, or a purpose missing | open `data\work\world_run\<batch>\gate\<id>-line.png`. The line leaves the town or crosses a border: move the origin. Else relax with what the picture shows |
| `browser`: "page.waitForFunction: Timeout" on a rerun too | the centre lies in another zone: move the origin to the zone's own town |
| `browser`: only "no page errors", on a rerun too | open a gated neighbour and pan to the row. An error that fires there whatever the pack is relaxed naming it, with a task for the error |
| `drive_factor_median` | open the routes: hills, gorges or islands are relaxed naming the ground. Else a routing fault: leave parked, file a task |
| `water_points_in_water` at 0.9 or more, the dry points in seasonal wetland | relax, naming the wetland |
| `top_zone_jobs_share` | a small island or lone town whose centre holds its jobs: relax. A top cell off the town's centre: leave parked, file a task |
| `mean_commute_km` on a zone over 20,000 km² | relax |
| `pop_vs_plan` on a row with census totals whose plan people are still GHSL's | relax with the census figure |
| `pop_vs_plan` low, beside a metro | see whether the metro's pack holds the missing people. If so relax, and move the origin inside the zone's own outline |
| `plan_unit_people_in_pack` | the pack was built without that unit: build the row again. Where the next pack was meant to hold the unit's people, relax, naming it |
| `jobs_per_resident` low on every row | the World Bank's figure for the country is low: relax all, naming it |
| `university_rate` near 0 with no national student figure to be found | relax, naming the missing figure |
| anything else | leave parked, file a task with the reason |

A row marked FAILED is a build step's error, not a park. Memory ("Failed to open dataset"): run again. Park draw left off
the cells: look at the build log's omitted places. Otherwise a code fault: file a task.

Relax all at once with `<tc>\setbuilt.py <ids> <check> "<reason>"` (`--dry` first), then one more build job naming those
ids: they are gated again without rebuilding. A row whose origin you move is set back to status `planned` in the same
edit, which rebuilds it. A row that parks again stays parked, with a task.

Done when: every row is gated, dead space, held, or parked with a task.

## 7. Solve

A second queue job, the one in 5 with `"solve"` for `"build"` and `need_gb` 3, added once the build has gated rows
(`solve` picks from the registry). One job for the whole batch.

- `rebuildq.py check` prints the zone count. A solve over 400,000 gravity zones is refused: split the country in
  `country_rules.SOLVE_REGIONS` (regions of up to about 300,000, twin cities in one), land it, and set each row's `solve_region` on
  the plan.
- `world_run.py solve T-### XX --dry` shows the solve units. They should hold only this batch's countries.
- A reach changed after the build needs a new solve and no rebuild.

Done when: `world_run.py status` shows the gated rows shipped.

## 8. After

1. **Fit board** (http://localhost:8800/twfit/). The solve measures its own countries: write down trips a person, the
   share over 10 km and commuters between zones, each against its range (`docs/world-run.md` "Commute fit board"). Which
   misses the orchestrator accepts without asking (`fit_board.py yes XX`) and which go to Anita is in
   `docs/orchestrator-world.md` "Before a region's run". Until a miss is accepted the country is held, and no freeze
   that has it can be published. If the reach was a guess, look at it first. Taking a new country out again has no
   standing command, so that goes to the orchestrator.
2. After the new country's market rows are in, run `pipeline/border_fit.py` and then
   `pipeline/market_zones.py --rows` again. The first pass supplies places to fit, the second applies their border numbers.
   `<tc>\stale.py`: 0 market packs name a freed place. `checks\market_check.py`: no problem.
3. `checks\zone_origins.py`: none of the country's rows, and no "centre outside its outline". Fix a wrong centre for that
   row alone; `checks/town_centres.py --apply` rewrites the whole world's.
4. With census totals, `admin_totals.py shipped <ISO2>`: units held whole sit near 1.00x.
5. `checks\build_inputs.py`: no FLAG. `checks/state_gaps.py <ISO3>`: nothing new.
6. Look at the biggest metro and one rural zone: `<id>-line.png` from the gate, or for a row it didn't sample,
   `checks\pack_gate.py <id> --browser-only --out <kit>\gate` with BASE set to a Vite. The line runs through the town.
7. **Start tiers**: `<tw>\pipeline\start_difficulty.py --fresh --jobs N` (claim N cores, or a queue job). Without
   it every start in the country shows as hard; its big cities should not all be.
8. **Leaderboards**: `node trainworld/tools/country_table.mjs` updates shonei-server's tables. Tell the trainworld
   orchestrator the server needs a deploy.
9. **Docs**: the register row, `DECISIONS.md` for a new kind of relaxation or hand patch, a changelog item
   (`tools/changelog.py add`), the entries used up in `notes/zone-fixes-by-country.md`.
10. **Hotels** ([Holiday places](country-data.md#holiday-places)): `attractions_osm.py run` reads the new extracts, `hotel_rooms.py` makes
    the rooms again, `market_zones.py --holidays --workers N` puts them in every zone file (about 20 minutes on 4 cores)
    and `--rows` redoes the rows. Several countries can share one go. Until then the country's places get no extra people
    from hotel rooms, and `market_zones.py` names it.
11. **Clean**: your tree, kit and raw downloads. The queue removes its own backups.

## 9. When to stop and hand back

- A queue job is about to run: write the job id and the next step in the notes and hand back. Never wait on a run.
- A fault in shared pipeline code that needs more than a small fix, or a third of the rows parked on one reason.
- A choice that reaches past this country: a new kind of data, or a rule other countries would follow. Zone shapes, names
  and rail facts are yours to decide.

## Notes template

    # T-###: <country> (<date>)
    Agent, tree, kit path.
    ## Sources     archetype, figures, what was ruled out
    ## Plan        rule, rows, dead space, patches and why, preflight flags left
    ## Borders     reach, farm share, each land border: value, reason, source
    ## Runs        per job: id, log, result (gated, parked with reasons, shipped)
    ## Checks      the section 8 lines with their figures
