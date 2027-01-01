# T-315 plan: official student counts in France and Germany

2027-01-01, read at master ebe7e9721. Nothing in the game was changed. This replaces the US plan, which is done (git 04869cc75 has it). Scripts and tables: `../artifacts/trainworld/scratch/plan-t315/`. "Measured" = from the files and today's packs; "estimate" says so. Reworked the same day with the check's four gaps. **Two tasks: T-315 is France and the shared code (section 4), T-8734 is Germany (section 5), after it.**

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

German official figures are without the distance universities (section 5). For the US the run of 12-29 removed the differences (largest then: Miami 351,317 to 188,127, Dallas 439,734 to 252,403, Seattle 249,838 to 111,676). All towns: `fr_towns.csv`, `de_towns.csv`; all zones: `fr_packs.csv`, `de_packs.csv`.

## 3. Simplest model (both tasks)

**Invariant: every student in a country's official file is at exactly one place, or in a named group that is left out; the two add up to the published total.**

- A country supplies records: id, name, lat, lon, students. Everything after that is the US code: outline, nearest cell within 500 m, the 95% stop, the limit, the audit.
- One small committed table, `pipeline/university_places.csv`, holds what the files don't: `country, site, lat, lon, share, left_out, source`. `country` is FRA or DEU; `site` is the file's component code (France) or state + site name (Germany). Shares of a site add up to 1. A row without lat and lon says only that the file's point is wrong. Counts stay in the raw files, never in the table.
- Nothing simpler works: official counts used only as weights would still be scaled to the national share, and Germany has no points at all.
- Track rules: 0 added, 0 removed. No goal touched, no save conversion, no edit-time work, no derived state. Stops and waypoints: not concerned.

## 4. T-315: France and the shared code

**Who is placed.** Check the whole file's total first (3,059,745), then take out, in this order:
- abroad: 7,057 by `dep_id` = `D999`, and 927 at six campuses booked under their French school's commune (`left_out` rows: emlyon Shanghai 365, EM Normandie Dublin 168 and Dubai 86, Y Schools Yaounde 177 and Douala 50, ESSCA Budapest 81). A component's id starts with its departement, or abroad with a country code. By that test and by a search for foreign places in the names, these six are all;
- overseas, `com_code` starting 97 or 98: 64,941 in 304 components. 25,587 of them are in Cayenne, Saint-Laurent, Les Abymes and Fort-de-France, which have no country module and keep the estimate; the rest are in no zone. They must go before any place is looked up: many have no point, and one would stop every French build;
- four distance schools, 9,036 (`left_out` rows): Paris 1's `0755443J` (4,464), Paris 8's `0932292L` (3,626), STUDI `0756369R` (639) and ENACO `0597229M` (307). Names are cut at 30 characters, so I searched for the cut forms too (DISTA, FOA, EAD, e-learning, en ligne, numerique and others). A school is left out only when its name says so: Skill and You (72) and Icademie (54) probably teach at a distance and stay in.

**Placed: 2,977,784 students in metropolitan France.** Each component takes the first that fits:
1. its row in the table, when the row has a point;
2. the file's point, when the table has no row for it;
3. otherwise its students are added to the same school's (`id_etablissement`) other components in that commune, by their students; if it has none there, to all the commune's other components, by their students. Only components placed by 1 or 2 receive. With none of those either, stop and name the component.

**When the file's point is wrong.** The point stands, also when it is outside the commune the file names: that is often the right place with the next town's label. It is wrong in two cases only:
- **A campus of the school's own name is on the map in its commune, and none of its name is at the point:** the campus wins.
- **It is over 10 km outside its commune.** Up to 9.75 km these points are across the same city or in the next town; from 10.9 km on they are in another city. Its students then join the others in the commune (rule 3). With no other school there, the point stands. A file point is never replaced by a place picked inside the commune.

**The French rows are made: copy `../artifacts/trainworld/scratch/plan-t315/university_places.csv` as it is** (249 rows, by `make_places.py`; the first version had 338). Run through the builder's reader, it leaves no component unplaced; rule 3 takes 132,241 students.
- **The 125 points over 500 m outside their commune (47,771 students), gone through one by one:** 91 stand (27,097 students; 73 are in the next commune or within 300 m of another school), 27 move to their own campus (19,242: emlyon 10,682, five parts of Gustave Eiffel, Burgundy School of Business, NEOMA, CESI in three cities and others), 7 over 10 km out join their commune's schools (1,432). INSEEC in Paris and Grenoble's management institute lose their hand rows: the file's point is right.
- 4 large schools without a point go by hand on their own campus (16,440): Toulouse law, Rennes science, Tarbes engineering, Ecole de Communication Visuelle.
- 201 components without a point and alone in their commune (10,037): its largest OSM campus (50), else its most populated cell (151). The first version took any point inside the commune, and 19 of those (786 students) were over 500 m from every cell and would have been dropped. None is now.
- 10 are left out: six abroad, four distance.
- Still dropped, and logged: six country lycees (515 students) whose own file point is over 500 m from every cell.

**Against the ministry's own sums by commune** (without those left out): Paris, Lyon, Marseille, Strasbourg exact or within 0.05%, Toulouse +0.1%, Montpellier +0.3%, Rennes -0.2%, Nantes -0.8%, Lille +1.4%, Nanterre -17.8%. Single districts differ more, where a point stands across the line (Lyon 6e +25%, Lyon 3e -12%, Paris 10e +16%). 45 of the 50 largest towns are within 5%. The other five have schools just over the line: Nanterre, Caen (its health faculty is 39 m outside), Roubaix (EDHEC, 56 m), Saint-Martin-d'Heres (two parts of the university in the next towns) and Orsay (74 m).

**Settled, nothing to look up:**
- Paris, Lyon and Marseille are by arrondissement in the file, as in `france.communes`. A build needs no commune shapes: they were used only to make the table. The 18 metropolitan communes that my first pass had no shape for are resolved, and the 5 points in them are good.
- Sciences Po (12,540, Paris 7e), ESCP (11,228, Paris 11e) and the medical faculties (Paris Cite 18,023 in Paris 6e) stay whole at the file's address. It splits most other schools itself.
- Lycees are kept and not counted twice: school pupils are people aged 0-14 x 0.9. If T-385 ever brings real pupil counts, it must leave out students after the baccalaureat.

**Code:**
- `enrich_universities.py`, new `place_records(records, excluded, about, index, cell_count, spread_at=None, *, groups=None, nres_of=None)`: the loop, 95% stop, metadata and audit of `university_inputs`, returning the same four values. It reads only `id`, `name`, `lat`, `lon`, `enrollment`; other fields pass through to the audit. Snaps are keyed by `id`. `about` is the country's own `label` ("IPEDS"), `coverage`, `year`, `limitations`, `sources`, `source_sha256`. `groups` (several campuses of one college) is passed only by the US.
- `university_inputs` stays the US reader: it sets `id` to the `unitid`, calls `place_records`, and adds `merged_campus_sites` and `exclusively_online_excluded` to the metadata itself.
- New `official_places(country)`: the table's rows by site; stops on a site listed twice or shares that don't add up to 1.
- New `official_inputs(sites, boundary, index, cell_count, spread_at=None, **_)`: calls `sites()` for records, left-out groups and `about`, keeps the records the boundary covers, and calls `place_records`.
- `france.py`: new `university_sites()` (the rules above), `UNIVERSITY_FILES` (`students-fr-2025/effectifs-2025.csv` under `b.RAW`; `;` separated, utf-8-sig, all text; students in `effectifhdccpge`, one row per year of study, point in `geo` as "lat, lon") and `university_inputs(*a, **k)`, which calls `official_inputs(university_sites, ...)`. Import `enrich_universities` inside the function, as `usa.plan_hooks` does.
- **Two config keys**, in `france.plan_hooks` and in `build_city.CITIES["par"]` (there through `__import__("france")`, as its other keys): `universities`, and `university_files`, a callable giving the input paths. `usa.plan_hooks` gets `university_files` for its three IPEDS zips.
- `light_pass.py` `Run.preflight`: reports every path of `university_files` that is missing, in place of its own IPEDS list. Without this a French zone is checked for the American files only.
- `tier0.py` `university_destinations`: the pack's text says campuses are spread half by built volume even when the zone has no signals file, and 1 of 237 US packs has one. Say "by area" when `nres_of` is empty.
- **`relax_university_rate` stays where it is, in `usa.plan_hooks`.** The first version moved it to `plan_config.py`, which would have broken `test_official_rate_limit`. No French or German zone needs it, so nothing moves. `docs/country-data.md` says "a US zone's plan row" there.
- Docs: `country-data.md` Universities and France; `data-register.md` France's row in the Destinations table and the Universities paragraph. Credit: France's line of section 9 in `NOTICE.md`. `country-data.md` and the coverage text in `france.py` say distance-learning schools and campuses abroad are left out, and give the rule for wrong points.

**Tests** in `test_university_sources.py`, the class headed `# docs/country-data.md, Universities`, fixtures as there: a row without a point overrides the file's point; a component with nothing in its commune stops by name, and an overseas one doesn't; shares that don't add up stop; a left-out school is in the audit and not in the pack; a wrong total stops. The existing US tests pass unchanged.

**Pass marks:** placed 2,977,784 + distance 9,036 + overseas 64,941 + abroad 7,984 = 3,059,745, exact. Paris, Lyon within 1% of section 6. On `mia`, `university_inputs` before and after the split gives the same array. **Every placed component is in exactly one French zone** (`tier0.pack_outline`, a one-off script in your scratch folder): `boundary.covers` drops a point outside every zone without a word, so this is the only place it would show. With the new table all 6,098 places are (checked with the builder's reader).

**Readers** (grep): `university_inputs` enrich_universities.py:245,310, usa.py:304,306, test_university_sources.py:68,101,105,112,124,134,189; `cfg["universities"]` tier0.py:1807-1808, light_pass.py:173, test_light_pass_airports.py:111 (sets no `university_files`, so read it with `.get`); `FILES` light_pass.py:174. The array's readers (cross.rs:183, everyday.rs:1214, merge_cells.py:95, pack_gate.py:602, read_pack.py:467) don't change, and no other trip or fitted figure uses it.

**Deletes:** the IPEDS list in `light_pass.preflight`. The worldwide estimate stays for other countries; a French or German read that fails never falls back to it.

## Production files
T-315 only. T-8734's are in section 5, as a list without a heading, because the launch tool refuses a plan with two blocks.
- `trainworld/pipeline/enrich_universities.py#university_inputs#place_records#official_places#official_inputs` (last three new)
- `trainworld/pipeline/france.py#university_sites#university_inputs#plan_hooks` (first two new), `trainworld/pipeline/build_city.py#CITIES`
- `trainworld/pipeline/usa.py#plan_hooks`, `trainworld/pipeline/light_pass.py#Run.preflight`, `trainworld/pipeline/tier0.py#university_destinations`
- `trainworld/pipeline/university_places.csv` (new), `trainworld/pipeline/test_university_sources.py#PlannedUniversities`
- `trainworld/docs/country-data.md`, `trainworld/docs/data-register.md`, `trainworld/tools/opensource/files/NOTICE.md`

## 5. T-8734: Germany (after T-315)

All 689 sites get rows in the table; the reader only matches them to the sheet.
- **Town:** `de_town2.csv` has one for all, from the name, about 50 corrected by hand. Gemeinde shapes are on disk (VG250). **The check found two in the wrong town of the same name, now corrected there:** Biberach (2,228) is Biberach an der Riss, and Geislingen (2,141) is Geislingen an der Steige. The cause: a short town name that fits exactly beat the longer real one.
- **Audit the towns before placing anything:** every site whose town shares its first word with another Gemeinde in that state (I find 10: these two were wrong, the other 8 are right), every site whose name holds several towns (11, all right), and every site with no OSM campus in its town (now 9, 2,285 students; a missing campus is how both errors showed).
- **Point:** the OSM campus of that name in that Gemeinde, several rows with `campus_pools.allot` shares when it has several. A name match finds 78% of students today. By hand: the rest of the 264 largest sites (90% of students), Aachen, Mainz, Giessen, Kiel, Freiburg, Bielefeld and Karlsruhe first. Smaller unmatched sites: the town's largest campus, else its most populated cell.
- **Left out, 240,892 students in 12 institutions** (`left_out` rows): FernUni Hagen 68,447, IU Erfurt 108,463, HFH 13,577, Euro-FH 11,320, SRH Fernhochschule 9,679, AKAD 6,813, DIPLOMA 6,486, DHfPG Saarbruecken 5,886, APOLLON 5,076, Wilhelm Buechner 3,892, Allensbach 668, Tomorrow 585. Each state's sum stays under its distance total in `csv-21311-11`, except Thuringia: 87,676 distance students, so about 20,800 of IU Erfurt's are booked as in person. I leave them out too: IU has 3,385 in Berlin, and 20,800 would triple Erfurt. Another 55,000 distance students (estimate) stay in, unnamed.
- **The two faults the French table had:** I looked for both. Names in this sheet are not cut, every one with "Fern" in it is among the 12, and no site name is abroad. The sheet has no points, so none can be thrown away. Check again when building: list every private school with over 1,000 students at one site and say why it is in or out. IST Duesseldorf (5,371) and Steinbeis in Magdeburg (3,484) may teach mostly at a distance, which neither name says; they stay in unless a source settles it. Where a site has no campus on the map, use the town's most populated cell, as in France, never just a point inside the town.
- **Code:** `germany.py` gets `university_sites`, `UNIVERSITY_FILES`, `university_inputs` and the two keys, as France; `ber` in `CITIES` the same. Docs, credit and a test of the sheet reader (split institutions counted once) as in section 4.
- **Pass marks:** placed 2,623,268 + left out 240,892 = 2,864,160, exact. Every site in the sheet has rows and every row a site; every point is in its own Gemeinde or within 500 m. Every site is in exactly one German zone (true of all 689 town centres today; test the points). Berlin and Munich within 1% of section 6.

**Files of T-8734**, for `brief.py --files`: `trainworld/pipeline/germany.py#university_sites#university_inputs#plan_hooks,trainworld/pipeline/build_city.py#CITIES,trainworld/pipeline/university_places.csv,trainworld/pipeline/test_university_sources.py,trainworld/docs/country-data.md,trainworld/docs/data-register.md,trainworld/tools/opensource/files/NOTICE.md`

## 6. Zones and trips

- **129 zones:** France 55 (54 plan rows and `par`), Germany 74 (73 and `ber`). Cayenne, Saint-Laurent, Les Abymes and Fort-de-France have no country module and stay as they are (25,587 official students). Reunion is not in the game. Monaco's own students are in no file, so Nice's zone counts only France's.
- Students in these zones: France 2.55M to 2.98M, Germany 3.15M to 2.62M.

| Zone | Students today | Official | Trips to university a day | Of which at new places | Zone's trips |
|---|---:|---:|---:|---:|---:|
| Paris | 485,977 | 837,939 | 389,000 to 670,000 | +474,000, -192,000 | +1.6% |
| Lyon | 74,659 | 191,467 (held from 192,740) | 60,000 to 153,000 | +111,000, -16,000 | +3.6% |
| Berlin | 208,991 | 250,295 | 167,000 to 200,000 | +99,000, -66,000 | +0.4% |
| Munich | 107,129 | 151,515 | 86,000 to 121,000 | +63,000, -27,000 | +0.8% |

Estimates: 0.8 trips a student, places compared in hexagons about 2.5 km across; Berlin and Munich with the automatic name match. The last column counts the way home too.

- **The limit** holds only Lyon, by 0.7%. No relaxation needed.
- **The gate's lower limit** (0.001 outings a resident) would fail Weilheim-Schongau (525 students) and Westerwaldkreis (453). Both really have few. Set `university_rate` on the two rows with `tools/country/setbuilt.py` before the run. World data does this as part of C.

## 7. Landings

| | What | Builder | Minutes (estimate) |
|---|---|---|---|
| A, T-315 | Shared placing, France, its table rows, preflight, docs, credit | Sonnet | 70-80 |
| B, T-8734 | Germany: reader and 689 places | Opus: a wrong town survives quietly | 90 |
| C, world data | Data run for 129 zones | world data | about 60 of computer time at 4 cores |

- **When:** A, then B, can be built and reviewed in trees now. Both touch `pipeline/`, so they land after world data's batch 8. C then joins the one light pass world data already plans after batch 8 and 0.6. C can run for France alone if B is late.
- **C** is the US recipe (`next-data-run.md` section 7): `light_pass.py run --ids <127 ids> --with par,ber --through "tier0 {id} --universities"`, then cross, market, trips, start tiers, gate, freeze. `--with` reaches `par` and `ber` in all of these. No map files, no commute solve, no download. Two regions are redrawn (`par-fr` 55 zones, `ber-de` 74). First on copies: lyo, mie, mun, wei.

## 8. Checks

- **A and B:** the pass marks in their sections. **Stop** and report if a total is off or the US array changes. Done command: `C:/Users/anita/projects/maps/venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline`, then `node trainworld/checks/gates.mjs`.
- **C, after the run:** the audits of the 55 French zones add up to 2,977,784 students before the limit, those of the 74 German to 2,623,268, and no site is in two zones. In at least 45 of the 50 largest student towns the pack is within 5% of the file (Paris, Lyon and Marseille whole), and each of the others is explained. Only `university_enrollment` and the trips drawn from it differ; no new gate FAIL. Students in towns that officially have fewer: under 3% (45% and 32% today).

## 9. Credits

Both licences allow a public game and sharing the data, and ask for the source. Add to `NOTICE.md` and, at the release, to the about page (`website/pages/projects/abouttrainsworld.md`, another repo):
- "Ministère de l'Enseignement supérieur, de la Recherche et de l'Espace (SIES), effectifs d'étudiants par établissement, updated 12 October 2026 (Licence Ouverte 2.0). Adapted."
- "© Statistisches Bundesamt (Destatis), 2026, Statistik der Studierenden, Wintersemester 2025/2026 (dl-de/by-2-0, https://www.govdata.de/dl-de/by-2-0). Data changed." with a link to the report's page in `sources.md`.

## What the player will see
Universities in France and Germany get trips by their real size. Lines through central Paris, Lyon, Toulouse, Lille, Munich and Cologne gain riders; stations by big empty campuses (Bures-sur-Yvette, Jouy-en-Josas, Pforzheim) lose them. Changelog, with the run: "French and German universities now use official student counts". No other text.

## Not asked for
Nothing visible.

VERDICT: simplest
