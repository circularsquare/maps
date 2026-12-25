# T-6921 plan: campuses come from the packs' own extract reads, and the Overpass ferry step goes

**Call made mid-build, 12-25 12:20 (orchestrator, to t6921):** Neon's review: FIX 1, 2 (the newest t6921 file in artifacts/trainworld/review of the main tree). Finding 1 is a real fault in our reading, not an OSM edit. What I found: - Bristol (Q459506) is relation 15914002, type=multipolygon, 37 outer ways and 1 inner, unchanged since 2026-09-07; bry's cache is of 12-13. - Chiba (Q1321803) is way 184861246, closed, amenity=university, wikidata tagged through every version since 2025; tyo's cache is of 12-09. So both existed when the caches were made and both were lost by us. Both elements are in artifacts/trainworld/scratch/t6921/fetched/ as chiba.osm and bristol.osm (OSM's own full XML; GDAL's OSM driver reads .osm).  1. Find each cause. Follow the element from the GDAL read (osm_features.py: _area_pass, _read_relations, _members, read) through tier0.osm_education to the csv and the outline cut in campus_pools. Leads, not answers: a member way outside a regional extract, a ring key that hides a way behind a relation, a GEOSException skip, make_valid, dropping by size or place, wikidata lost in a merge of rows. Say which step loses it, shown by a run on the two files. 2. Count how many are lost, before any fix: every element of the old bands (universities and colleges, by type node/way/relation) whose point is inside a registered pack's shipped outline and which has no row in that pack's cache at the same place (allow for the point moving inside its own outline). By type and by cause as far as the caches tell, with the 30 biggest by area named. Read-only, one core, about a minute if you can; print progress. 3. Say who else reads through the same step (schools, hospitals, parks, terminals, jobs) and could lose things the same way. 4. Fix the cause where it is and only if it is small and inside the files you hold or osm_features.py, with a test on a small fixture of the same shape. If the fix would change what every pack's build reads (parks, hospitals, jobs), don't make it: report the plan for it instead, and I decide. 5. FIX 2 of the review: the ten minutes count only the waiting for a slot, not the query's own time. T-6435 has landed and changed pipeline/shared_lock.py; the orchestrator rebases your tree before the landing, not you. A backup is reading data/ now: write nothing outside your tree and scratch folder, no downloads. runner_fixes.py's T-6923 case fails on master too: not yours. Report on the whole task.

**Call made mid-build, 12-25 12:35 (orchestrator, answering t6921's question 1):** Keep all university and college member ways, on the education read only (your keyword on read); schools and every other reader stay as they are. No tag rule. Before you rely on it, show on Chiba that university_sizes' inside/around handling takes a member way inside its relation once, so no student weight is doubled; if it doubles, stop and say so. Bristol: the plan only, as you say: name the packs it touches, what a cross-extract read costs in a build, and which other kinds (parks, hospitals, schools) lose split relations the same way, with a count if the caches allow. The landing must lose no campus the game has today: let the one-time conversion also add to each pack's cache the old bands' elements lost by these two causes (the member ways, and the split relations such as Bristol), printed by pack, and compare the world table again after a dry run of it. Finding 2 of the review as written. Question: "Chiba reproduced: osm_features.read hides way 184861246 under university relation 21214373 with no Wikidata. 165 missing old ways are members of retained campus relations, 23 have Wikidata. I can keep university and college member ways only on the education read (a keyword on read, all other readers and schools unchanged). Keep all such campus ways as the bands did, only Wikidata-tagged ones, or defer? I favor all to keep name matching and avoid a tag rule. Bristol reproduced: GDAL drops the relation before filtering, 35 and 3 members split across Bristol and Somerset. I will propose a cross-e"

**Call made mid-build, 12-25 13:04 (orchestrator, answering t6921's question 2):** Make it order-independent here. One rule: an institution's raw count is its own cached count where it has one, else the largest of its parent figures over all its sites. Work it out once per institution in build(), before assign, and use that one value for name matching, allocation and pools[q].raw; no second copy. Anything else that depends on site order (anchors stop at ANCHORS_MAX, the main campus on equal area) gets a fixed order too, by sorting the sites once at the top of build(), if that is all it takes. A test: build() gives the same table for the same sites shuffled, with an institution that has both an own count and differing parent figures. Report the pools whose count changes against today's pools.json, old and new, and the students each of the six comparison packs gets. If a pack's own total moves, say so. Question: "Both causes reproduced, Chiba takes 13983 once, dry conversion restores 173 ways and 3 relations across 69 packs. No lost institutions except 251 omitted hand and 44 outside. All six spot checks unchanged. Found a separate order effect: 13 common pools differ in raw count between bands and pack order, e.g. Q1305486 41642 to 30436. campus_pools.build takes first site count for allocation, last for name matching, while direct student counts are latest and parent counts are max. Should I leave this existing demand rule for a follow-up (my pick given tooling scope) or make the pool count order-ind"

**Call made mid-build, 12-25 13:26 (orchestrator, to t6921):** My rule for the count was wrong, change it: an institution's raw count is the LARGEST of its own cached count and every parent figure over its sites, one line in build(). Wikidata's latest own value is a wrong one for Heidelberg (1,107, against 28,413 as a parent figure) and Columbia (Q49088, 4,100 against 33,413), and the lower of the two is the odd one for Florida and Costa Rica too. Same single value for name matching, allocation and raw; the test's expectation follows. Give the new list of changed counts against today's pools.json. Second review (the newest t6921 file in artifacts/trainworld/review of the main tree): the tree's code passes, convert.py gets FIX 1 and 2, as written: 1. --go refuses while any batch, gate, packs or rebuildq-runner lock is held, and holds "packs" itself while it runs. 2. make_valid on the band polygons before the point, area and WKT, guarded as tier0.osm_education does; shared_lock.staged in place of the .part file and bare os.replace. convert.py also keeps a copy of every cache it changes in one folder it prints (data/work/pre-T6921/), so a wrong conversion can be put back. The cross-extract plan: too heavy for what it wins. Replace it in the notes by the open question only: which kinds really lose sites on extract borders and how many, and whether using the closed outer rings an extract does hold is enough (35 of Bristol's 38 ways are in its own). Then the dry run again, the pipeline tests, both gates, and a report on the whole task with the new list of changed counts. Nothing else.

Revised 2026-12-25 after the plan check (notes/T-6921-check.md, PASS WITH FIXES): its three fixes are in sections 2, 3, 5 and 6.

Written 2026-12-25 from master's code; nothing was built or measured. Paths are under `trainworld/pipeline/` unless they say otherwise. This is one landing.

**Differs from the task's words**
- The task says to move both steps to `osm_elements.py`. Neither needs a new reader there.
- **Ferries:** `EXTRA_WAYS` has been empty since 12-06, and `car_ferries_extra.json` on disk is `{"ids": [], "lines": []}`. The Overpass step fetches nothing, so it is deleted. QLever's planet file stays the one ferry source.
- **Campuses:** each tier 0 build already reads its universities and colleges from the extract into `osm_education_<id>.csv.gz`. The Overpass bands (fetched 11-12) are a second copy of that.

**Goals:** none less true. There is no refusal or rollback a player could meet.

## 1. Simplest model
- **Invariant: a campus is stored once, in the education cache of the pack whose outline holds it, and that cache is read only from the pack's extract.**
- The world table of institutions (`campus_pools`) becomes the sum of those caches. The bands, the per-pack split and `campus_outlines.py` all go.
- **Nothing simpler works:**
  - Dropping the world table brings back T-3273's fault: 168 institutions placed past their own count.
  - A campus reader per extract would download the whole world again, because extracts are swept after each run.
- **Track rules:** 0 rows added, 0 removed.

## 2. What the extracts hold

| | Car ferries | Campuses |
|---|---|---|
| In the extract files | Not kept: `osm_features` stores points and areas, no lines | Yes: `amenity=university/college` points, closed ways and multipolygon relations |
| Crossing two extracts | No issue: QLever is one planet file | `osm_features.read` keeps an object found in two of a pack's extracts once |
| A campus that is a relation | n/a | GDAL builds the outline with its holes. A `type=site` relation has no outline and is in neither source |
| Missing extract | n/a | `osm_features.build` downloads it. If that fails, the step stops and the old `pools.json` stays |

**Ten hand packs have no education cache:** nyc, bos, wdc, phl, bal, pvd, spf, wor, nhv and tor. The orchestrator fills them once before landing (section 5), and their own builds write them from then on. All ten configs have an `extract` since T-6920.

## 3. Changes
- **`market_drives.py`**
  - Remove `EXTRA_WAYS` and `FERRIES_EXTRA`.
  - `fetch_ferries` keeps only its QLever half. `ferry_lines` and `ferry_cells` read only `FERRIES_SRC`.
  - `car_ferries.npy` must keep the same bytes: its hash is in the recipe, and a new recipe re-routes every place (about 2 hours).
- **`campus_pools.py#world_sites`**
  - For each registered pack, take `tier0.osm_education(id, outline, config extract)`, keep the university and college rows inside that pack's shipped outline, and join them.
  - A campus that two packs' boxes both read is kept only by the pack that holds its point.
  - It only reads caches that exist: never an extract, never a download. A registered pack without one is named in one printed list and gives no campuses.
  - `wikidata_prefill.py` calls it once and passes the result on (it is called at two places there).
  - Take the list of ids as an argument, defaulting to the registry. Print progress at least once a minute.
  - Read outlines as `market_pull.outlines` does. Repair invalid ones first (Kolkata's is).
  - `POOLS` keeps its path without `campus_outlines.TIER0`.
- **`tier0.py#osm_education`:** the branch for caches with no `wkt` column goes, after the conversion in section 5.
- **`world_run.py`, a pack's build:** every pack with an `extract` writes its education cache while the extract is at hand, hand packs too (`tier0.osm_education` after the build step). `row_caches.py` clears it at each rebuild, and today the ten hand packs never write it again.
- **`wikidata_prefill.py#campus_ids`:** the ids come from `campus_pools.world_sites`, instead of three sources.
- **`light_pass.py`:** the `campus` step goes from `STEPS`, `Run` and the docstring.
- **`overpass.py#query`** (only `realnet.py` still asks)
  - Hold `shared_lock.held("overpass")`, so one query runs at a time.
  - Read `/api/status` on the main server and wait for a free slot before each try, at most 10 minutes a query in all, then fail with the server's last answer. An unreachable or unreadable status page counts as no slot. Keep master's retries for a request error and for a 200 answer with a "runtime error" remark. A 429, a 504 or an unreadable answer goes back to waiting, for 6 tries.
  - The other three servers go, since the status page speaks only for the main one. `post_query` folds into `query`.
- **`realnet.py#cmd_fetch_osm`:** calls `overpass.query`. Its own `OVERPASS` address and request go.
- **`tools/worker_allowlist.py`:** drop the `campus_outlines.py` line.
- **Docs**
  - `code-map.md`: the campus and overpass lines.
  - `data-register.md`: the end of the car ferries row.
  - `demand-worldwide.md` "Universities": "worldwide campus bands" becomes the packs' education caches.
  - `world-run.md` "The light pass": the campus step.

## 4. Readers (from a search)

| What | Readers | Owner after |
|---|---|---|
| `campus_outlines` | campus_pools.py:37, :40, :54-59; wikidata_prefill.py:27, :37-39, :47-49; tier0.py:1203-1204; light_pass.py:139; test_overpass.py:11, :28-29; tools/worker_allowlist.py:53 | none, deleted |
| `osm_education` and its cache | tier0.py:1198, :1558; wikidata_prefill.py:43; campus_outlines.py:197; row_caches.py:44 (cleared at each rebuild) | `tier0.osm_education` |
| `world_sites` | campus_pools.py:300; now also `wikidata_prefill.campus_ids` | `campus_pools.py` |
| `pools.json` (`campus_pools.load`) | tier0.py:1607 | `campus_pools.py` |
| `EXTRA_WAYS`, `FERRIES_EXTRA` | market_drives.py:250-256, :298, :313; test_market_drives_ferries.py:54-59; test_atomic_writes.py:182 | none, deleted |
| `overpass.query`, `post_query`, `OVERPASS` | market_drives.py:253; campus_outlines.py:67, :70; test_overpass.py:38; now `realnet.cmd_fetch_osm` | `overpass.py` |
| `realnet.OVERPASS` | realnet.py:1603 | none, deleted |

The cache and shape helpers in `overpass.py` (`read_cache`, `write_cache`, `polygon`, `area_m2`) keep all their readers.

## Deletes
symbols: campus_outlines, EXTRA_WAYS, FERRIES_EXTRA, post_query
files: trainworld/pipeline/campus_outlines.py

Data, deleted by the orchestrator after landing: `data/raw/tier0/campus/bands/`, the 3,919 `data/raw/tier0/campus/<id>.json.gz` files, and `data/raw/market_drives/car_ferries_extra.json`. Keep `campus/pools.json`.

## 5. One conversion, before landing
- Some education caches predate the `wkt` column and take their campuses from the split files on every read. I couldn't count them; the script prints the number.
- The worker writes `convert.py` in its scratch folder. For each such cache it writes back exactly what master's `osm_education` returns today. It does nothing without `--go`, replaces files atomically, and is safe to rerun.
- A cache with no split file gets an empty `wkt` column, which is how it already behaves. The script lists those.
- The orchestrator runs it from the main tree with no queue job running. Master reads converted caches as they are, so running it early is safe.
- The same script, with `--fill-hand`, writes the ten hand packs' caches from their extracts. The orchestrator runs that too, when no job is running.
- **Don't land until a second run finds 0 caches without `wkt` and 0 registered packs without a cache.**

## 6. Comparing old and new without a rebuild
One script in the worker's scratch folder, one core, writing only there. Run its old half **before editing**, since it needs `campus_outlines.py`.

1. **Ferries:** make `car_ferries.npy` in scratch from the `car_ferries.tsv` on disk with master's code, then with the new code. The two hashes must be equal.
2. **Conversion:** for every cache without `wkt`, the converted file read back has the same rows as master's answer. Coordinates may differ in the last floating-point digit.
3. **World table:** build it from the bands and from the caches, both with the Wikidata caches on disk. Leave the ten packs with no cache out of the new half, so nothing downloads.
   - Print institutions, sites and total count for both.
   - Print the students each gives van, kel, atl, ina, hos and jiw (T-3273's cases).
   - List every institution whose main campus is in no pack.

**Expected differences in 3:** newer OSM data, campuses outside every pack, and the ten packs left out. **Stop and report any other cause, with its ids.**

**The one real risk:** if a university's main campus is in a country with no pack yet (Libya, Senegal, Mali, Sri Lanka and the others on T-3764), a branch inside a pack becomes its main campus and can take the whole count. The orchestrator reads that list before landing.

## 7. What the player will see
Nothing at landing: no pack, `pools.json` or market file is rebuilt. At the next light pass, students can shift between campuses of universities that have several. A pack scaled to a national student total keeps that total. I have no size for the shift; section 6 measures it.

**Not asked for:** nothing.

## 8. Edit time and derived state
- **Edit time:** no game code, so nothing per edit or preview.
- **Derived state:** one table fewer to keep in step. `pools.json` stays, rebuilt by the light pass's wikidata step as now.

## 9. Production files
- `trainworld/pipeline/world_run.py`
- `trainworld/pipeline/market_drives.py`
- `trainworld/pipeline/campus_outlines.py` (deleted)
- `trainworld/pipeline/campus_pools.py`
- `trainworld/pipeline/wikidata_prefill.py`
- `trainworld/pipeline/light_pass.py`
- `trainworld/pipeline/tier0.py`
- `trainworld/pipeline/overpass.py`
- `trainworld/pipeline/realnet.py`
- `trainworld/pipeline/test_overpass.py`
- `trainworld/pipeline/test_campus_pools.py`
- `trainworld/pipeline/test_market_drives_ferries.py`
- `trainworld/pipeline/test_atomic_writes.py`
- `trainworld/tools/worker_allowlist.py`
- `trainworld/docs/code-map.md`
- `trainworld/docs/data-register.md`
- `trainworld/docs/demand-worldwide.md`
- `trainworld/docs/world-run.md`

No `.rs` or `.ts` files, no player text, no changelog item.

## 10. Done command and tests
From the tree's root, each with `venv/Scripts/python.exe`:
- `trainworld/pipeline/test_campus_pools.py`. New case, copying the file's own `sites` rows with two made-up outlines; its comment cites `docs/demand-worldwide.md` "Universities". It must show:
  - a campus in both packs' caches counts once, for the pack that holds it;
  - one outside both outlines is left out;
  - a pack with no cache is asked for through `osm_education`.
- `trainworld/pipeline/test_overpass.py`. The two cases are rewritten for `query`, with the lock, status and sleep patched. They must show that a busy status sends no query, a free slot sends one, an HTML answer is retried, and 6 failures end with the clear message.
- `trainworld/pipeline/test_market_drives_ferries.py` and `test_atomic_writes.py`: the same expectations with the extra file gone. The second one's ferry moves into the TSV row.
- `trainworld/checks/runner_fixes.py` (about a minute) for the cache helpers. Its stuck-browser case already fails on master (T-6923).

Then `node trainworld/checks/gates.mjs --change refactor --deletes trainworld/notes/T-6921-plan.md`.

No game run, benchmark, world build or live Overpass query. Check the commands with `tools/worker_allowlist.py` before launch; I didn't run it.

**Orchestrator's order, with no queue job running (t7814 finished):** read the comparison, run `convert.py --go`, run it again to see 0, land, delete the old data.

## 11. Estimate and builder
About 40-50 minutes for the worker. T-6920, the same kind of move, took 29 minutes from launch to landing (177 lines added, 357 removed); this one adds the comparison and the conversion. Builder: Astra or Sonnet.

## Notes for the orchestrator
- I ran one read-only PowerShell folder listing before switching to Read, Grep and Glob, which my brief limits me to. It changed nothing.
- I wrote no plan file, for the same reason. Save this as `trainworld/notes/T-6921-plan.md`; the gates command reads it there.

VERDICT: simplest
