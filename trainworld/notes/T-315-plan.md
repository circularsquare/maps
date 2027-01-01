# T-315 plan: official student counts in France and Germany

2027-01-01, read at master ebe7e9721. Nothing in the game was changed. This replaces the US plan, which is done (git 04869cc75 has it). Scripts and tables: `../artifacts/trainworld/scratch/plan-t315/`. "Measured" = from the files and today's packs; "estimate" says so.

**Worth doing.** Today 45% of France's students (1.17M of 2.58M) and 32% of Germany's (1.00M of 3.15M) are in a town that officially has fewer. Paris has 111,000 and should have 405,000. Both files are good enough, and no further download is needed.

## 1. What the files hold (measured)

**France** (22,317 rows, rentree 2025): one row per component and year of study.
- The total is 3,059,745, of which 7,057 abroad. Both match the published figures. Women + men give the same total, and no row is double.
- 7,961 components in France, each in one commune. All have a commune code. 172,168 students in France (5.6%) have no point.
- Lycees: 352,238 students in BTS and preparatory classes. The count column already leaves out preparatory students who are also enrolled at a university.

**Germany** (55 sheets, winter 2025/26): **sheet `csv-21311-12` has counts per university and per site.** `sources.md` could not confirm this; it is now settled.
- 498 institution rows, 689 sites once the split ones are taken apart (288 site rows, 840,991 students). Site rows add up to their institution in every case, institutions to 2,864,160, the published total.
- Sites in one Kreis are one row. TU Munich is four rows: Munich 24,023, Garching 22,526, Weihenstephan 4,505, Straubing 1,238.
- No address, no point and no town code. The town is in the name, in many spellings ("U Frankfurt a.M.", "TU München in Garching").
- Sheet `csv-21311-11` has distance students per state (275,131 in all), not per university.

**Other German sources: not needed.** Hochschulkompass could only add street addresses, its size is unknown, and a search excerpt of its page says personal use only. State files (Saxony 0.28 MB, Bavaria about 288 kB, Lower Saxony unknown; licences not checked) repeat what this file has.

## 2. How students are placed today

- **US (the model):** `usa.plan_hooks` gives `enrich_universities.university_inputs`. Each college's official in-person count goes on the largest OSM campus outline that holds its address, else on the address's cell. The total is the official one, held to 0.08 outings a resident unless the plan row relaxes it. 236 of 237 US packs have it; Onslow (T-8259) is left.
- **France and Germany:** `tier0.estimated_universities`. The total is people x the national share of students, so every zone gets the same share (3.8-3.9%), and OSM campuses share it by Wikidata count or by area. That is the fault: a student city gets no more than a rural zone, and a big lawn beats a law school.

Ten largest differences by town (measured; France by commune, Paris and Lyon whole):

| France | Today | Official | | Germany | Today | Official |
|---|---:|---:|---|---|---:|---:|
| Paris | 110,672 | 404,917 | | Munich | 56,770 | 110,589 |
| Lyon | 19,680 | 130,670 | | Cologne | 49,967 | 94,978 |
| Toulouse | 43,400 | 115,762 | | Berlin | 166,885 | 202,558 |
| Lille | 5,052 | 59,725 | | Bielefeld | 13,162 | 37,752 |
| Montpellier | 37,044 | 85,582 | | Erfurt | 32,482 | 10,496 |
| Bures-sur-Yvette | 47,470 | 211 | | Karlsruhe | 17,190 | 37,531 |
| Nanterre | 10,499 | 51,642 | | Muenster | 39,345 | 59,214 |
| Strasbourg | 22,625 | 63,739 | | Pforzheim | 25,309 | 5,771 |
| Angers | 9,074 | 46,403 | | Aachen | 39,184 | 57,110 |
| Jouy-en-Josas | 38,486 | 4,641 | | Goettingen | 17,105 | 33,562 |

German official figures are without the distance universities (section 4). For the US the run of 12-29 removed the differences (largest then: Miami 351,317 to 188,127, Dallas 439,734 to 252,403, Seattle 249,838 to 111,676). All towns: `fr_towns.csv`, `de_towns.csv`; all zones: `fr_packs.csv`, `de_packs.csv`.

## 3. Simplest model

**Invariant: every student in a country's official file is at exactly one place row, or belongs to a named school that is left out; the two add up to the published total.**

- A country supplies records: school, students, lat, lon. Everything after that is the US code: outline, nearest cell within 500 m, the 95% stop, the limit, the audit.
- One small committed table, `pipeline/university_places.csv`, holds what the files don't: `country, site, lat, lon, share, left_out, source`. The key is the file's own component code (France) or state + site name (Germany). Shares of a site add up to 1. Counts stay in the raw files, never in the table.
- Nothing simpler works: official counts used only as weights would still be scaled to the national share, and Germany has no points at all.
- Track rules: 0 added, 0 removed. No goal touched, no save conversion. Stops and waypoints: not concerned.

## 4. The join

**France, in this order:**
1. A row in `university_places.csv` wins.
2. The file's point, when it is in its commune or within 500 m of it: 2,832,072 students.
3. Otherwise the commune code wins. A point over 500 m outside its commune (132 components, 48,448 students) is taken as an old address: emlyon, 10,682, is coded Lyon 7e and its point is 6.6 km away. Together with the missing points that is 220,616 students:
   - 45,224: over the same school's other components in that commune, by students;
   - 150,517: over the commune's other components, by students;
   - 24,875 (271 components): the commune's largest OSM campus, else its centre.
4. The 26 such components of 1,000 students or more (57,843) get a hand row from OSM campuses on disk: Toulouse law 9,068, Rennes science 4,984, Avignon ICPSN 4,039, emlyon, the two in Champs-sur-Marne whose points are 26 km off.

- **Schools that teach in several towns:** the file already splits most (Arts et Metiers has nine rows). Sciences Po (12,540, all Paris 7e) and ESCP (11,228, Paris 11e) are whole at the head address. I know they have other campuses, but neither file has the split, so they stay until someone gives a sourced share.
- **Medical faculties** sit at one address though students are in hospitals (Paris Cite 18,023 in Paris 6e). Kept as the file has it.
- **Distance learners:** leave out the two named institutes, Paris 1's (4,464) and Paris 8's (3,626). The file has no column for the rest.
- **Lycees are kept and not counted twice.** School pupils are people aged 0-14 x 0.9 shared over school sites, so no lycee enrolment is in them. If T-385 ever brings real pupil counts, it must leave out students after the baccalaureat.
- **Communes:** `france.communes(deps)`. Not every departement's file is on disk (14, and the arrondissements of Paris, Lyon and Marseille), and the light pass never downloads. So the landing works out the rows that need a commune's shape once (the 132 wrong points and the 271 alone in their commune), from the OSM outlines on disk, into the table. A build reads only the CSV and the table: row, else point, else the commune's other components, else it stops and names the component.

**Germany:** all 689 sites get rows in the table.
- Town: my script finds it for all of them from the name, with about 50 corrected by hand (`de_town2.csv`). Gemeinde shapes are on disk (VG250).
- Point: the OSM campus of that name in that Gemeinde, several rows with `campus_pools.allot` shares when it has several. A name match finds 78% of students today. By hand: the rest of the 264 largest sites (90% of students), Aachen, Mainz, Giessen, Kiel, Freiburg, Bielefeld and Karlsruhe first. Smaller unmatched sites: the town's largest campus, else its centre. 11 sites (6,654) have no campus in their town.
- **Left out, 240,892 students in 12 institutions:** FernUni Hagen 68,447, IU Erfurt 108,463, HFH 13,577, Euro-FH 11,320, SRH Fernhochschule 9,679, AKAD 6,813, DIPLOMA 6,486, DHfPG Saarbruecken 5,886, APOLLON 5,076, Wilhelm Buechner 3,892, Allensbach 668, Tomorrow 585. Each state's sum stays under its distance total in `csv-21311-11`, except Thuringia: 87,676 distance students, so about 20,800 of IU Erfurt's are booked as in person. I leave them out too: IU has 3,385 in Berlin, and 20,800 would triple Erfurt. Another 55,000 distance students (estimate) stay in, unnamed.

## 5. Zones and trips

- **129 zones:** France 55 (54 plan rows and `par`), Germany 74 (73 and `ber`). Cayenne, Saint-Laurent, Les Abymes and Fort-de-France have no country module and stay as they are (25,587 official students). Reunion is not in the game. Monaco's own students are in no file, so Nice's zone counts only France's.
- Students in these zones: France 2.55M to 2.98M, Germany 3.15M to 2.62M.

| Zone | Students today | Official | Trips to university a day | Of which at new places | Zone's trips |
|---|---:|---:|---:|---:|---:|
| Paris | 485,977 | 838,578 | 389,000 to 671,000 | +474,000, -192,000 | +1.6% |
| Lyon | 74,659 | 191,467 (held from 193,136) | 60,000 to 153,000 | +111,000, -16,000 | +3.6% |
| Berlin | 208,991 | 250,295 | 167,000 to 200,000 | +99,000, -66,000 | +0.4% |
| Munich | 107,129 | 151,515 | 86,000 to 121,000 | +63,000, -27,000 | +0.8% |

Estimates: 0.8 trips a student, places compared in hexagons about 2.5 km across; Berlin and Munich with the automatic name match. The last column counts the way home too.

- **The limit** holds only Lyon, by 0.9%. No relaxation needed.
- **The gate's lower limit** (0.001 outings a resident) would fail Weilheim-Schongau (525 students) and Westerwaldkreis (453). Both really have few. Set `university_rate` on the two rows with `tools/country/setbuilt.py` before the run.

## 6. Places that change

- `enrich_universities.py`: split `university_inputs` into the IPEDS reading and a shared `place_records` (cells, outlines, 95% stop, metadata, audit). New `official_places(country)` reads the table. New `missing_files(cfg)` says which input files a zone's source lacks.
- `france.py`: new `university_sites`. `germany.py`: new `university_sites`. Each returns records and left-out schools, and stops when the sum is not the published total. Both `plan_hooks` gain `universities`.
- `build_city.py` `CITIES`: the same key for `par` and `ber`, which are not built from plan hooks.
- `plan_config.py` `global_config`: `relax_university_rate` once for every row; its line in `usa.plan_hooks` goes.
- `light_pass.py` `Run.preflight`: asks `missing_files` in place of its own IPEDS list. Otherwise every French zone is checked for the American files only.
- `tier0.py` `university_destinations`: the pack's text says campuses are spread half by built volume even when the zone has no signals file, and 1 of 237 US packs has one. Say what was done.

**Readers** (grep): `university_inputs` enrich_universities.py:245,310, usa.py:304,306, test_university_sources.py:68,101,105,112,124,134,189; `cfg["universities"]` tier0.py:1807-1808, light_pass.py:173, test_light_pass_airports.py:111; `FILES` light_pass.py:174; `relax_university_rate` tier0.py:1814, usa.py:307. Owner of each: `enrich_universities.py`, the flag's: `plan_config.py`. The array's readers (cross.rs:183, everyday.rs:1214, merge_cells.py:95, pack_gate.py:602, read_pack.py:467) don't change.

## Deletes
- The relax line in `usa.plan_hooks` and the IPEDS list in `light_pass.preflight`.
- The worldwide estimate stays for other countries, and a French or German read that fails never falls back to it.

## 7. Landings

| | What | Builder | Minutes (estimate) |
|---|---|---|---|
| A, T-315 | Shared placing, France, its table rows, preflight, docs, credits | Sonnet | 80-90 |
| B, new task | Germany: reader and 689 places | Opus: a wrong town survives quietly | 90 |
| C, world data | Data run for 129 zones | world data | about 60 of computer time at 4 cores |

- **When:** A and B can be built and reviewed in trees now. Both touch `pipeline/`, so they land after world data's batch 8. C then joins the one light pass world data already plans after batch 8 and 0.6.
- **C** is the US recipe (`next-data-run.md` section 7): `light_pass.py run --ids <127 ids> --with par,ber --through "tier0 {id} --universities"`, then cross, market, trips, start tiers, gate, freeze. World data checks that `--with` reaches `par` and `ber` in every step; I read only the preflight. No map files, no commute solve, no download. Two regions are redrawn (`par-fr` 55 zones, `ber-de` 74). First on copies: lyo, mie, mun, wei.
- No edit-time work and no derived state: the pack array, header and audit come from one allocation.

## Production files
- `trainworld/pipeline/enrich_universities.py#university_inputs#place_records#official_places#missing_files` (last three new)
- `trainworld/pipeline/france.py#university_sites#plan_hooks` (first new), `trainworld/pipeline/build_city.py#CITIES`
- `trainworld/pipeline/plan_config.py#global_config`, `trainworld/pipeline/usa.py#plan_hooks`
- `trainworld/pipeline/light_pass.py#Run.preflight`, `trainworld/pipeline/tier0.py#university_destinations`
- `trainworld/pipeline/university_places.csv` (new), `trainworld/pipeline/test_university_sources.py#UniversitySources`
- `trainworld/docs/country-data.md`, `trainworld/docs/data-register.md`, `trainworld/tools/opensource/files/NOTICE.md`
- Landing B: `trainworld/pipeline/germany.py#university_sites#plan_hooks` (first new), and the CSV, build_city, tests, docs and NOTICE again

## 8. Checks and pass marks

Tests (copy the fixtures in `test_university_sources.py`): a point far outside its commune loses to the table; a component with no point and no row stops by name; shares add up to 1; a left-out school is in the audit and not in the pack; a wrong total stops; the US result is the same array as before the split.

- **Reader, whole country:** France placed + left out = 3,052,688 (left out 8,090). Germany = 2,864,160 (left out 240,892). Exact.
- **Table:** every key is in the file, none twice; every German site has rows; every point is in its own commune or Gemeinde, or within 500 m.
- **Zones:** Paris, Lyon, Berlin and Munich within 1% of section 5.
- **After the run:** in at least 45 of the 50 largest student towns the pack is within 5% of the file (Paris, Lyon and Marseille whole), and each of the others is explained; only `university_enrollment` and the trips drawn from it differ; no new gate FAIL. Students in towns that officially have fewer: under 3% (45% and 32% today).
- **Stop** and report if a total is off or the US array changes. Done command: `C:/Users/anita/projects/maps/venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline`, then `node trainworld/checks/gates.mjs`.

## 9. Credits

Both licences allow a public game and sharing the data, and ask for the source. Add to `NOTICE.md` and, at the release, to the about page (`website/pages/projects/abouttrainsworld.md`, another repo):
- "Ministère de l'Enseignement supérieur, de la Recherche et de l'Espace (SIES), effectifs d'étudiants par établissement, updated 12 October 2026 (Licence Ouverte 2.0). Adapted."
- "© Statistisches Bundesamt (Destatis), 2026, Statistik der Studierenden, Wintersemester 2025/2026 (dl-de/by-2-0, https://www.govdata.de/dl-de/by-2-0). Data changed." with a link to the report's page in `sources.md`.

## What the player will see
Universities in France and Germany get trips by their real size. Lines through central Paris, Lyon, Toulouse, Lille, Munich and Cologne gain riders; stations by big empty campuses (Bures-sur-Yvette, Jouy-en-Josas, Pforzheim) lose them. Changelog, with the run: "French and German universities now use official student counts". No other text.

## Not asked for
Nothing visible.

VERDICT: simplest
