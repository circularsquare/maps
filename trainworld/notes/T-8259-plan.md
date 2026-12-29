# T-8259 plan: university and hospital updates work on every zone

**Call made mid-build, 12-29 10:03 (orchestrator, answering t8259's question 1):** Yes to both. (1) Mark that fixture's row relaxed through the plan config, so its expected 500 stays, and test the cap on its own: one zone held at the limit, one relaxed row kept above it. Name the changed setup in your report. (2) Yes, use worker_copy.copy inside the guarded copies script for the pack files, writing only to your scratch folder, never to the main folder's data. Question: "Existing test_official_destinations_keep_planned_origins_and_schools expects 500 students for 1000 residents, exceeding the cap (100). I propose marking that fixture relaxed via the plan config so the expectation remains unchanged and testing the cap separately. Is that OK? Also confirm using worker_copy.copy in the guarded copies script for each pack file instead of individual shell invocations."

**Call made mid-build, 12-29 10:04 (orchestrator, to t8259):** One more airport row for airport_passengers.csv, same terms as the other two: BO,SLVR,VVI,SLVR,Viru Viru,4000000,2025,"Bolivia's public works ministry, 2026-02-19: about 4 million a year (https://www.oopp.gob.bo/nota_prensa/viru-viru-moviliza-4-millones-de-pasajeros-por-ano-naabol-apuesta-por-el-hub-para-dinamizar-la-economia/); fits the civil aviation authority's 2025 totals". Check the ident and the name against OurAirports as the file does for others.

**Call made mid-build, 12-29 10:08 (orchestrator, to t8259):** For your last rebase: T-6852 (tree t6852e) lands before you and shortens three comments in tier0.py and enrich_universities.py. Take its wording in tier0.py. In the enrich_universities.py header keep its pointer to docs/data-register.md, and make sure header and doc state the new rule (a two-year college's count is shared over its same-named campuses). No answer needed.

**Call made mid-build, 12-29 10:17 (orchestrator, answering t8259's question 2):** Yes to all. 10,888 is right for phy: T-1258 leaves one 4,000-bed hospital for care outside the zone on purpose, so the plan's 14,888 was wrong. Change nothing there. Cerro Coso left out and named is as intended; a branch off the map whose students stay with the college's other campuses is right too. Report both with the 500 m reason and say the cause beyond that isn't proven. Question: "Copies: phy with no hospital has 14,888 national beds but 10,888 spread because size_hospitals always subtracts cap_max_beds 4000. Plan says 14,888 spread. I recommend keeping existing T-1258 formula and reporting actual unless you want a new zero-hospital rule. Also Cerro Coso omitted and a McLennan branch off map with all its students retained. Can only attribute these to 500m on merged packs, no fine copies to prove floor cause. OK?"

**Call made mid-build, 12-29 10:20 (orchestrator, answering t8259's question 3):** Yes, both: point TW at the test's temp tree in setUp, no expectation changes, and read the solved lists with pair_files.files on built_dirs.pairs(TW). If an existing expectation then differs because the temp tree has no pair files, stop and tell me which one. Name the setup change in your report. Question: "Existing LightPassTests mocks REG and MAPS but not TW, so the market test reads 634 MB of real pair files twice. I propose pointing TW to its temp tree in setUp (no expectation changes) so no test touches live pairs, then using pair_files.files on built_dirs.pairs(TW) for the existing solved-list index. Do you approve this extra fixture setup change?"

**Call made mid-build, 12-29 10:41 (orchestrator, to t8259):** Reviewed by Neon: no fault in the code, one test missing. In test_university_sources.py add the neighbouring refusal: two of three colleges out of reach, so placed > 0 but under 95% and more than max(1, 5%) of colleges left out, still raises 'university location coverage below 95%'. Run that test file and the gates, no rebase, and report in 5 lines.

**Call made mid-build, 12-29 10:52 (orchestrator, to t8259):** Two more rows for airport_passengers.csv, same terms as the others, idents checked against OurAirports (stop on a mismatch): Avalon (YMAV, AVV), 1250000, 2026, source 'operator: 1.25 million a year, Avalon Airport aviation manager, 2026-07-22 (https://www.melbourne.org.au/news/avalon-airport-melbourne-building-victorias-gateway-for-growth); BITRE leaves Avalon out as confidential'. Sunshine Coast (YBSU, MCY), 1728391, 2025, source 'BITRE Airport traffic data 1985 to 2025, calendar years'. No airport pass. If you have already finished, I add them at the landing.

## Settled by world data (2026-12-29), wins over the text below

- A college's count is shared over its campuses only when the official file classes it as two-year or mostly two-year (321 colleges, about 563,000 students moved). A university keeps its count at its address: its outlying land (RELLIS, Sugar Land, South Boulder) holds far fewer students than its area says.
- The small table of former names (Dallas College) is data beside the counts, with a source for each line, not a list in code.
- The 0.08 limit: as planned, held unless the row is relaxed; the answer to a-2026-12-29-32 is a data edit before the run.


World data, 2026-12-29. One landing, one builder, pipeline files (and one line of `checks/pack_gate.py`). Why and the run after it: `next-data-run.md`. Figures below were worked out in memory from
master's packs and caches: `artifacts/trainworld/scratch/nextrun/` (`share2.py`, `tab.log`).

## Rules
1. **A step may run in place on a merged pack with no fine (resolution 9) copy only if it replaces one destination array and places points, outlines or people by cell.** Today: airports. Added: universities alone, medical. A zone with a copy keeps undo, step, merge. Every other step stays refused.
2. **A step on a shipped pack reads the shipped outline and downloads nothing.**
3. **A zone named in a pass that the pass can't do stops it before the first write**, with every such zone and its reason.
4. **After trips across zones are redrawn, market files are made for every zone of the regions redrawn.**
5. **A college's official count is shared over the campuses that carry its name**, by area, when it has one address and one of them lies over 2 km from it. The total stays the official count.
6. **A college off the map** goes to the nearest cell within 500 m (as medical, `SNAP_M`); beyond that it is left out and named in the log, and the zone goes on.
7. **Official students are held to the gate's 0.08 outings a resident, unless the zone's plan row relaxes `university_rate`.**

## What to build
1. `merge_cells.py`: `_airports_only_template` becomes one table of steps allowed in place (`tier0 {id} --airports`, `tier0 {id} --universities`, `enrich_medical {id}`; exact match), read by `through` and `light_pass`. `packio.py`: the `merged_ok` question in `tier0.airports` (merged, and no copy in its own tree) becomes one helper the three steps call.
2. `tier0.py`: new flag `--universities`. Take the university half of `education_osm` into a function both use; the flag replaces only `university_enrollment`, `header["university"]` and the audit. Schools, children and `university_adults` stay. `index` comes from `air.cell_index`. `campus_spread` gets a row for a split parent through `air._pick_cell` at the sample cell's centre (today a list reaches `np.asarray` and fails). On a pack that isn't merged `cell_index` equals today's dict: no change.
3. `enrich_medical.py`: `main(city, dry=False, boundary=None)`. The command line passes `tier0.pack_outline(city)` inside `netget.cached_only`; `build_city`, `canada`, `enrich_all` and `tier0.finish` keep building theirs. `index` from `air.cell_index`, `merged_ok` as in 1.
4. `light_pass.py`: `id_lists` takes whether the step may run in place. With `--ids`, a zone is refused for: no fine copy and a step not in the table; a stale copy (`merge_cells.stale`); no outline; no education cache, IPEDS file or medical cache the step reads. The check runs before `backup`, and only when `through` is among the steps left. Without `--ids` the count of omitted zones is printed as now.
5. `light_pass.market`: the ids are the `solved` lists of every `data/built/pairs/*.cross_everyday.json` that holds a named zone (a superset is harmless, and a restart needs no extra record). `gate` keeps the named ones.
6. `enrich_universities.university_inputs`: rules 5 and 6. The 95% stop stays for a real lookup fault: it fires when nothing was placed, or under 95% with more than max(1, 5%) of the colleges left out (the medical rule, `enrich_medical.py:272`).
7. Rule 7 in the shared university function: when `cfg["universities"]` gave the count and `cfg["plan_row"]` has no `gate_relax["university_rate"]`, scale all students so that 0.8 x students / people is at most the limit, and print before and after. The number moves to one pipeline constant that `pack_gate.THRESHOLDS` reads; its value stays 0.08. 0.8 is the sim's outings a student (`purpose.rs:202`).

## Rule 5 in detail
- **Names** are compared folded (`campus_pools._fold`), without punctuation or a leading "the", "&" as "and", "St" as "Saint". The college's names: the official name, that without "-Main Campus", "System" or "District", and its official aliases (IPEDS `IALIAS`) of two words and 12 letters or more.
- **A campus belongs to the college with the longest name it holds at word boundaries, among all colleges in the national file** (`campus_pools._Names`); a name two colleges share belongs to neither. So "Miami Dade College Kendall Campus" is Miami Dade's: "Miami" alone is one word and never a name, and "Miami University" is not in it. "University of Houston - Clear Lake" is its own college, not Houston's.
- **Not a campus** when the rest of the name says farm, field, extension, research, laboratory, office, outreach, recreation, greenhouse, institute, observatory, airport, mail services, adult education or community college (without this, a field station got 11,070 of Mississippi's students and Oklahoma's airport 12,032), or `tier0.not_campus`. A campus inside a bigger one of the same college counts once.
- **Shares**: `campus_pools.allot`, already used for the rest of the world: by area, each campus but the main one at most the usual size for its area. Plain area would give Southern California's 72 ha health campus 21,584 of 41,087; `allot` gives 7,046. The main campus is the one holding the address, else the largest within 2 km, else the largest.
- **No sharing** when the only campus found is far from the address (Commonwealth University of Pennsylvania's 9,389 would all move 102 km), or for a merger the file already splits (`merged_sites`).
- **Former names**: Dallas College's campuses still carry their pre-2020 names on the map, and the file lists no alias. One small table entry (Eastfield, Cedar Valley, El Centro, North Lake, Mountain View, Brookhaven, Richland College). Without it Richland gets 22,769 of 24,128.
- **Only inside the zone that holds the address.** Ivy Tech's 42,353 stay in Indianapolis though 15 campuses lie in 7 other zones. Not in this task.
- Size: 485 colleges, 3.18M students, 814,000 of them moved over 2 km.

**The 20 that move most** (all students are at the address before; after: at or within 2 km of it, then the others)

| College | Students | At address | Elsewhere |
|---|---|---|---|
| Lone Star, Houston | 27,128 | 0 | CyFair 5,892; Montgomery 4,751; Tomball 4,573; North Harris 4,437; Kingwood 3,505; University Park 2,746; others 1,224 |
| Dallas College | 24,128 | 157 | Richland 5,891; Cedar Valley 5,630; Eastfield 5,558; Mountain View 3,630; North Lake 2,710; others 551 |
| Tarrant County, Dallas | 34,046 | 12,985 | Northwest 7,259; Northeast 7,066; Southeast 5,884; South 852 |
| Miami Dade | 23,391 | 3,114 | North 7,793; Kendall 7,039; Homestead 2,496; West 1,194; Padron 965; others 790 |
| Georgia State, Atlanta | 29,990 | 10,173 | Clarkston 5,036; Dunwoody 4,841; Decatur 4,261; Newton 3,424; Alpharetta 2,000; Buckhead 255 |
| Collin County, Dallas | 19,361 | 0 | Spring Creek 4,842; Preston Ridge 3,903; unnamed 3,736; Celina 3,555; Central Park 2,787; others 538 |
| Broward, Miami | 17,754 | 0 | North 8,154; South 5,786; Pines 3,638; Weston 176 |
| Texas A&M, College Station | 72,213 | 55,407 | RELLIS 14,534; Health Science 2,273 |
| Valencia, Orlando | 20,312 | 8,213 | Osceola 4,423; East 4,272; Public Safety 2,614; Poinciana 681; Winter Park 110 |
| Southern Nevada, Las Vegas | 19,613 | 7,608 | North Las Vegas 5,450; one unnamed, 29 km, 5,304; Mesquite 799; others 453 |
| Hillsborough, Tampa | 11,699 | 177 | 4,894; 2,166; 2,023; 1,516; 629; 172; 122 (all mapped under one name) |
| University of Houston | 40,739 | 29,892 | Sugar Land 7,581; Katy 3,266 |
| El Paso Community | 18,203 | 8,027 | Mission Del Paso 5,508; Transmountain 4,668 |
| St Petersburg, Tampa | 9,760 | 155 | Tarpon Springs 3,840; Gibbs 2,884; Clearwater 2,409; EpiCenter 316; Seminole 155 |
| San Jacinto, Houston | 14,816 | 5,217 | South 4,162; North 3,686; Generation Park 1,469; Maritime 282 |
| Pima, Tucson | 9,624 | 182 | 5,313; 1,507; East 1,186; Northwest 650; Downtown 603; 183 |
| Nebraska-Lincoln | 22,019 | 13,138 | East 8,881 |
| Santa Fe, Gainesville | 8,797 | 0 | main 6,652; Blount 1,872; Andrews 273 |
| Colorado Boulder | 36,932 | 28,293 | South 8,333; CINC 306 |
| St. Louis Community | 8,626 | 0 | Florissant Valley 4,205; Meramec 2,666; Wildwood 1,622; Harrison 133 |

**Call to make before launch.** The rule works well for two-year and mostly two-year colleges and looks too generous to some university land: RELLIS, Sugar Land, Colorado's South campus. Sharing only colleges of Carnegie class 1-14 or 23 (`C21BASIC` in the same file) keeps 321 of the 485 and 563,000 of the 814,000 moved, and drops all the doubtful ones, but Georgia State's real branches too. I suggest it. It is one condition; the plan builds the rule as settled until told otherwise.

## The six college towns: both answers, no second landing
The per-zone relaxation exists: `gate_relax` on the plan row, set by `tools/country/setbuilt.py <ids> university_rate "<reason>"`; no cap for one zone exists, so rule 7 adds one switched by the same field.
- **She keeps the real counts:** the six rows get the relaxation before the run. **She wants them held:** nothing to set; students become mco 76,894 (from 116,576), bmc 56,096 (66,371), cmi 67,809 (78,575), cey 47,217 (51,864), inc 53,837 (56,495), adr 82,060 (85,181).
- **At the next full build** either holds: the build runs the same function, the row keeps `gate_relax` while its counties stay the same (`world_plan.py:1020`), and a redraw carries `university_rate` over (`plan_zones.CARRY_RELAX`).

## Tests (network off, temp folders)
- `test_university_sources.py`: Miami, Miami Dade and Miami University; Houston and Clear Lake; a farm; shares adding up to the official count; no sharing within 2 km, or to a lone far campus; one small college out of reach left out and named; nothing placed still stops (existing test, unchanged); the 0.08 hold with and without the row's relaxation.
- `test_light_pass_airports.py`: the three steps run in place and `--education` on the same zone is still refused; university and medical steps keep every other array byte for byte on a merged pack with a split parent; a named zone without a copy, and one without a cache, stop before `backup` writes; market gets the whole region. **One expected result changes:** `id_lists(only={dub, isl})` without `--airports-only` gave isl and 1 omitted; now it stops and names dub.
- `test_enrich_medical.py`: the command line leaves the shipped outline's bytes alone and never calls `build_boundary`.
- On copies in `artifacts/trainworld/scratch/t8259/`, never live: sea, mco, ken, mim, dll (universities); phy, xud (medical). Expect sea 111,676; ken finishes and names Cerro Coso; mim and dll as in the table; phy 14,888 beds spread; every other array identical in the in-place zones; `read_pack.check` passes.

## Done, docs, after
- **Done:** `C:/Users/anita/projects/maps/venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline`, `... -m ruff check trainworld/pipeline`, `node trainworld/checks/gates.mjs`, and the copies script (all pass `worker_allowlist.py --tree t8259`). No light pass, solve, freeze or live pack. No text a player reads; the changelog item comes with the run.
- **Docs:** `docs/world-run.md` "The light pass" (rules 1, 3, 4); `docs/country-data.md` "Universities" (rules 5, 6, 7: it now says "no campus cap" and "at least 95%").
- **World data then runs** the small test of `next-data-run.md` section 6 (about 20 minutes, scratch tree), then the queue entries in its section 7.

## Production files
- `trainworld/pipeline/merge_cells.py#through`, `packio.py#res9_copy`, `tier0.py#education_osm#campus_spread#airports#update_pack`, `enrich_medical.py#main`, `enrich_universities.py#university_inputs`, `light_pass.py#id_lists#market`, `trainworld/checks/pack_gate.py#THRESHOLDS`, `trainworld/docs/world-run.md`, `trainworld/docs/country-data.md`

VERDICT: simplest
