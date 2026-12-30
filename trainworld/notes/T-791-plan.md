# T-791 plan: more jobs where jobs are already dense

**Call made mid-build, 12-29 11:48 (orchestrator, answering t791's question 1):** Yes to scratch/t791/t791build and to a temporary probe, as long as it is gone before you report. The Moscow masks: artifacts/trainworld/scratch/t791/tgt.py lines 30 to 35. It reads the municipal borders (the file read just above), takes the okrugs whose name contains 'Administrative Okrug' and whose oktmo starts with 45, and gives each cell its okrug with unit_shares; the city is those okrugs together, the Central one is the check. Import or copy that logic, read only. Landing sentence: 'Where no job counts are published, jobs bunch more in dense centres; places take it at their next solve.' Same 22% within a point is fine. Question: "Sandbox only allows scratch/t791 not scratch/t791build. I propose scratch/t791/t791build for proof pack copies via worker_copy, with a temporary tools Python probe. Where are the Moscow central district and city masks for the 17.3% check, and what is the landing sentence if prescribed?"

**Call made mid-build, 12-29 12:04 (orchestrator, answering t791's question 2):** Yes, pipeline/job_density.py, with those four. Move them, leave no second copy in tier0.py, and add the file to docs/code-map.md if its neighbours are listed there. Question: "tier0.py reaches 2061 lines over the 2000 line gate. I propose pipeline/job_density.py for nearby_jobs, signal_targets, job_xy and the jobs source marker helpers. This also lets pack_gate and world_run check sources without importing all tier0. Alternative is moving an unrelated part of tier0 out. OK?"

**Call made mid-build, 12-29 12:30 (orchestrator, answering t791's question 3):** One core now, zone by zone, in this order: Moscow, the four without the factor, Lleida, Quanzhou, Istanbul, Mumbai. Start with the zones that can prove the rule wrong. Take more cores only if they become free without waiting. Question: "The three core claim timed out after 30 minutes and was renewed. World pool now has one free of six, with t6033 and nextrun-test holding five. I can wait on three for parallel proof or retry on one when this claim ends. Which do you prefer?"

**Call made mid-build, 12-29 13:04 (orchestrator, answering t791's question 4):** The cache exists: C:/Users/anita/projects/maps/trainworld/data/work/wikidata_boardings.v3.json (1,320 codes; SVO, DME, VKO, ZIA, IST, SAW, JJN, XMN, ILD are in it). Copy it into your tree's data/work, read only from the main folder. Mumbai isn't in it: BOM and Istanbul are rows of pipeline/airport_passengers.csv, read the way the pipeline reads them. So no stand-in from shipped sites, except for a code in neither place: then say which. Compare today's rule and the full rule with the same airport figures on both sides, so the airports can't move the result. Question: "Moscow has no signal cache and data/work/wikidata_boardings.v3.json is absent. No-download guard stopped at airport_counts before any writes or figures. Is the boardings cache available elsewhere? I propose using cached passenger figures from shipped airport sites plus airport_trips and outside_outings for missing codes, only in probe, and using airport_passengers.csv for Istanbul LTFM."

**Call made mid-build, 12-29 13:07 (orchestrator, answering t791's question 5):** Moscow is right as planned. The empty cell: find the cause first. If only the replay makes it, use production's own function and square convention (the pack's float32) there and go on. If the new code could leave a cell without jobs in a real build, fix it in the code with that same convention, no nearest-cell fallback, and let the build stop when a zone's jobs before and after merging differ by more than rounding. Say in the report which it was. Mumbai: published input, yes. Question: "Moscow on merged points 17.176% to 21.892%, all four replay errors below 0.01%, Lleida 343 exact, IST >= staff, qua merged uncached passes. Lethbridge merged no-factor replay left one cell empty (has fine copy in production). Mumbai blocked by another uncached airport, will use published input or shipped count as instructed. For the empty cell I propose check cause and use pack float32 square convention or prefer matching unmerged H3 if on zone edge. Agree?"

**Call made mid-build, 12-29 13:24 (orchestrator, to t791):** Neon's review: artifacts/trainworld/review/t791-T-791-final-20261229131803478138-neon.md. The rule itself passed; good work. Two fixes: (1) tier0.update_jobs, and so --jobs and the staged solve, runs inside netget.cached_only(city), as update_pack does, so a missing GHSL tile or an uncached airport stops the zone and never goes to the network; test it with an uncached airport code. tier0.py stays under 2,000 lines. (2) the test that tier0.everyday_pack without osm still refuses a merged pack. Then the job_density tests, pipeline discovery, ruff and gates. Report in 8 lines.

**Call made mid-build, 12-29 14:38 (orchestrator, to t791):** T-6033 is on master (3c22e3661). Rebase your tree: node trainworld/checks/agent-tree.mjs rebase t791, settle tier0.py and world_run.py (both sides stay: borders and the reading stage are T-6033's, jobs and solve_staged yours), then agent-tree.mjs continue t791. tier0.py stays under 2,000 lines: if the merge goes over, move more of the jobs code to job_density.py, never drop a check. Then the job_density and zone_borders tests, pipeline discovery, ruff, gates, and Moscow's replay once more (one core; the queue is long, so claim early): 17.18 to 21.89%. Report in 8 lines, with what the merge changed. If a command is refused, report at once.

**Call made mid-build, 12-29 19:36 (orchestrator, to t791k):** Put the scratch tree under artifacts/trainworld/scratch/t791k/, not in your own tree: a junction to data/raw inside an agent tree could take the real files with it when the tree is removed. At the end remove only the junction itself (rmdir on the link, never a recursive delete), check that trainworld/data/raw still has its folders, and say in the report that the link is gone. Leave the rest of the scratch tree.

**Call made mid-build, 12-29 19:41 (orchestrator, answering t791k's question 1):** Yes: a harness in your scratch folder that calls world_run's own functions unchanged, with the scratch tree as root, and stops before the freeze. Before the first write it asserts that every root and output path resolves below artifacts/trainworld/scratch/t791k, and for the data/raw junction that nothing writes through it. Stop before market if its world inputs aren't in the scratch tree. Skip the queue's backup if it can't take a root: never point it at main's data; say what you skipped. In the report, list what the harness leaves out against the real command, so I know what batch 1 meets for the first time. If a command is refused, report it, don't go round it. Question: "world_run.py go only backs up reset rows, solve calls freeze including the freeze step even with --root, and worker rules limit scratch scripts to read-only reproductions. May I use a scratch-only Python harness for the dry and actual runner, explicitly stopping before market via publish if world inputs unavailable or before freeze via step, and call the queue backup helper separately on scratch if rootable? I recommend this over running an unmodified CLI that can freeze. No production edits."

**Call made mid-build, 12-30 04:05 (orchestrator, answering t791after's question 1):** Yes, your own scratch folder artifacts/trainworld/scratch/t791after is the right place for after.py and its report. It can stay there, nothing needs moving. Question: "Windows denied mkdir for bigrun/after outside writable roots. May I write and run after.py and report in artifacts/trainworld/scratch/t791after for you to relocate to bigrun/after? I recommend this allowed scratch folder."

**Settled after the second check (world data, 12-29; T-791-check-2.md).** All four fixes go in:
1. `pack_gate.py#joint_figures` works out the top cell and top zone figures that the joint gate now checks (production file).
2. `read_pack --unsolved` skips every test of balance, pull, kept share and rates in `check_gravity`, not one of them; the structural tests stay. `tier0 --jobs` brings the header's commute total along.
3. `solve_staged` runs undo, jobs and merge only for the members that lack the rule (as `put_at_share` does), so a solve for another reason costs nothing extra and test_solve_stage.py keeps its expected results.
4. `market_drives.build` compares with the stored centres before it overwrites them. A centre under 1 km away keeps its stored place, so small moves can't add up unseen over several runs; stored centres count only when the recipe is the same.


**What changed (12-29, after `T-791-check.md`):** jobs are worked out afresh; the ratio is gone, since the drift behind it was a fault in my replay script. Guests keep their jobs, the order before the solve is fixed, one distance rule covers all routed drives, errands work on merged packs, and the gate's place limit stays at 1%.

World data. Anita's yes 12-29; full strength is the orchestrator's pick. Evidence: `T-791.md`. The run: `big-data-run.md`. One landing, one builder. **To run** = waits until T-8259 has landed.

## The rule
**An OpenStreetMap job place counts 1 + D / 10,000, D being the jobs per km2 around it. The OSM part is then scaled back to its share of all jobs.**
- It holds where a zone's jobs come from the proxy alone, the existing `capped=True` case. No new flag, size threshold or city list.
- D is the proxy's own first pass (the three parts before any cap, times the zone's jobs), smoothed by a 2 km Gaussian. The result is never fed back in, so building twice gives the same answer.

## The drift is solved
The check was right. `inplace.py` looked up a building cell only under its own index or its parent's, so it lost the jobs of cells merged with a neighbour and spread them by population. Replayed without the factor, each cell placed by its 2 km zone:

| Zone | Old mapping, off | Jobs it dropped | By 2 km zone, off |
|---|---|---|---|
| Verona (no signal cache) | 11.1% | 14.5% | 0.010% |
| Montreal (no signal cache) | 8.1% | 10.6% | 0.001% |
| Lethbridge | 8.0% | 10.2% | 0.007% |
| Geelong | 9.1% | 11.5% | 0.000% |

("Off" = share of jobs in another 2 km zone than in today's pack, before airport staff.) So the proxy still gives today's jobs from the files on disk, with or without a signal cache. Fresh needs no more code than the ratio: both need the cell mapping, the guest mask and the airport step. **Build it fresh.**

## Code
1. **`tier0.job_shares`, capped only:** after the three shares and before the cell cap, `s_osm *= f`, then scaled back to its sum. What the place cap took off stays off.
2. **`tier0.jobs_from`** goes through `job_shares` in both cases; its second copy of the blend goes. Uncapped results stay byte-equal.
3. **`tier0.host_people_and_jobs`** is split: its jobs half takes the people as given, so a build and the step below share it.
4. **New step `tier0.py <ids> --jobs`**, for a proxy pack whose jobs source text lacks the rule (that text is the only record of who has it):
   - Building volumes and job places on resolution 9 cells: the signal cache, else worked out from the tiles and the job-place list by a helper cut out of `signals()`. No people, water mask or OSM extract is read.
   - Each such cell goes to a pack cell **inside its own 2 km zone**: itself, else its parent, else the nearest. Zone sums are exact, and the solve reads only those. People are the pack's.
   - **Guests** (St. Gallen, Cadiz, Lleida and Ravenna hold Liechtenstein, Gibraltar, Andorra and San Marino): pack cells where `cfg["guests"].unit_at` finds a guest keep today's jobs untouched. The rule runs on the host's cells with the host's total. Nice, with Monaco, has published counts and is out.
   - `airport_staff` once, after the proxy, on the pack cells' own points, so lengths match. It never lowers an airport.
   - `commute_work` = jobs x (1 - the header's home share). Total jobs and `commute_home` don't move.
   - **Errands and leisure:** the step sums its own OSM shop and leisure weights to the pack cells and hands them to `everyday_pack(city, osm=...)`. With them given, that function allows a merged pack and never calls `osm_on_cells`. One path for merged, fine, cached and uncached.
   - `zone_work`, `zone_row` and `zone_col` are not touched or repaired.
5. **Order, in `world_run.solve_staged`, inside the stage, before its snapshot:** `put_at_share` as today; the pre-solve rates; undo the merge of packs with a fine copy; `tier0 --jobs`; merge them again; snapshot; then as today undo, solve, merge, re-gate. `put_at_share` already does its own change this way. The rates move ahead of the rewrite, so the re-gate compares with the pack as players have it.
   - It can't go later. The re-gate's `own_pack_unchanged` fails a pack when anything but its gravity changed since the snapshot.
   - The first merge would stop on `read_pack.check_gravity`, because jobs have moved and the balance hasn't been made yet. So `merge_cells --unsolved` skips only the balance test. The solve then writes the balance, and the merge and the re-gate after it check in full. An unbalanced pack never leaves the stage.
6. **`market_drives.build`:** right after the rows are read, a place takes back its stored own centre and stored zone centres when none has moved 1 km and the zone count is the same. Pairs, zone hashes, the check at line 763 and the table's ratios then all use the stored points. The lie: road detours are measured from points up to 1 km off.
7. **`checks/pack_gate.py`, `--joint`:** a proxy pack is also judged on `top_cell_jobs`, `top_cell_jobs_vs_size` and `top_zone_jobs_share`. Today the re-gate skips them because a solve never moved jobs.

## Routed drives: how many places route anew
- None, as long as no place moves 1 km. As the code stands: all 4,319 in the run plus every place within 400 km of one, about 8 hours, and China would hit the step's 60-minute limit.
- Not settled: how many do move 1 km. Geelong's own centre moves 0.32 km. My earlier 0.70 km maximum used the faulty mapping and only looked at zone centres. One place that passes 1 km also makes its neighbours within 400 km route again. **To run:** the count over the 257 sample zones.

## The gate's place limit stays at 1%
- `osm_top_place_jobs_share` asks whether one mapped place is drawn too big. Keep it on the place's own weight, before the factor, where the cap holds it at 0.75%. Then `osm_signal_line` and `pack_gate.py:547` don't change, need no job total or density, and published-count zones aren't touched.
- It shouldn't run on packs that are only solved again: it reads the map list, which doesn't change. What does change is how many jobs sit together, and code item 7 checks that.
- With the factor, five of 257 sample zones had a place over 1% (Quanzhou 1.28%; old mapping). That is now for information only.

## Which zones
- **In the run: 4,319 zones, 5.71 billion people.** Code covers all 4,352 proxy zones.
- **33 proxy zones have no neighbour and so no joint solve** (23 million people: Lagos, Cyprus, Mallorca, Tenerife, Malta, Iceland's capital, nine remote Indonesian zones and others). `world_run solve` doesn't touch them. They take the rule at their next rebuild.
- **Out: 598 zones with published workplace counts**, Shanghai, Hong Kong, the US and Japan among them.
- Signal cache: 2,098 have it, 2,254 don't. All have their job-place list, and the building tiles are on disk. **No download.** 2,246 lists are older and don't mark industrial land; they stay so until a rebuild.
- Airport staff for packs built before that step may ask Wikidata for a passenger count not in the cache (Verona does). A small query, no file. Fill it before each batch.

## Tests (`trainworld/pipeline`)
- New `test_job_density.py` (cites `docs/country-data.md` "Jobs"): OSM share unchanged by the factor; even density changes nothing; of two equal places the denser area's gets more; the cell cap holds; uncapped `jobs_from` byte-equal.
- The step with the factor off gives back a pack's jobs by zone, on a merged fixture with a parent split between two zones, a cell joined to a neighbour, and no signal cache. With it on: totals, people, `commute_home`, guest cells and unrelated arrays equal; an airport at or above its staff figure; a second run changes nothing; a published-count pack is refused.
- `merge_cells`: an unbalanced pack merges with `--unsolved` and is still refused without it. `solve_staged`: the order above. `market_drives`: 900 m routes nothing, 1,100 m or a new zone count does. `--joint`: a top cell over the limit fails.
- No existing expected result should change. If one does, stop and report it.

## Done, docs, players
- `C:/Users/anita/projects/maps/venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline`, `C:/Users/anita/projects/maps/venv/Scripts/python.exe -m ruff check trainworld/pipeline`, `node trainworld/checks/gates.mjs` (all allowed for workers). Docs: `docs/country-data.md` "Jobs", `docs/world-run.md` on the solve's stage and routed drives.
- Players: about 2.3% of these zones' jobs move to another 2 km square; most in Seoul, 8.9% (T-791.md, not my replay). Lines into centers gain, outer ones lose: Seoul's Airport Railroad +16%, Gimpo Goldline -11% (estimates). 19 of 94 small test zones fit worse by over half a point.
- **Changelog draft** (area demand, with the first batch): "Big cities have more jobs in the center, so expect more riders on lines into downtown". No in-game string changes.

## Production files
- `trainworld/pipeline/tier0.py#job_shares#jobs_from#signals#host_people_and_jobs#everyday_pack`, `trainworld/pipeline/world_run.py#solve_staged`, `trainworld/pipeline/merge_cells.py#run`, `trainworld/pipeline/read_pack.py#check`, `trainworld/pipeline/market_drives.py#build`, `trainworld/checks/pack_gate.py#joint_checks_of`, `trainworld/docs/country-data.md`, `trainworld/docs/world-run.md`

VERDICT: simplest
