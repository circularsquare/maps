# T-6502 plan: joins redo the zone shape steps only for the zones that changed

Written 12-14 against master 252939bc3. One landing. Paths are under `trainworld/pipeline/` unless said. Nothing in the pipeline was run: figures come
from job logs, git and two read-only scripts of mine over the packs and backups.

## What the brief assumed, and what is true
Skipping a whole step when its inputs are unchanged is correct but would almost never happen:
- **A census, jobs or staff-figure rebuild does change shapes.** Each rebuild cuts the zone's outline again (tier0.py:523-551). In the T-4876 and T-4703
  backups, 299 of 302 rebuilt packs came back with another `.boundary.geojson`: real geometry, often slivers (Gran Canaria 0.004 km2, Katowice about 0.5).
- **Of 37 `seams.py` runs since 12-08, 25 had a zone built since the run before.** Of the other 12, at least 5 registered gated zones (4902 to 4905, 4904 to 4907 ...).
  So a whole-step skip could fire in 7 of 37 at best, and in none of the rebuilds the task is about.
- **`realms.py` may not be skipped after any rebuild.** A rebuild unregisters the row (world_run.py:385-394) and `register.entry` (register.py:27-37) makes a new one
  without `realm`; realms.py is what puts it back ("realm changed on 84 of 4904 zones", exactly the 84 rebuilt). Today kat and spi, gated and not joined, have none.
- **A census change can move a factor with no shape moved.** `seams.py` reads `wp.Pop()`, whose pixels are scaled to the census totals of 27 countries
  (plan_sources.py:269, 275-306, 356-382). Its own docstring says plain GHS-POP.

## Simplest model and invariant
**Each zone's (or region's) slow part is kept under a hash of what it was made from; every step still runs, and writes its whole output from the parts.** A join
pays for the zones it changed. `zone_water.py` has worked this way since T-1977, which is why outlines take under a minute; this gives `seams.py` and
`realms.py` the same.

- No record ever says "the output is current", so none can be wrong after a failed, stopped or restored run, or when someone edits or deletes an output.
- Callers don't change: `seams.py` returns the same moved pairs in a join, `--reseam` and `--dry`. A direct step call always runs.

| Simpler idea | Why not |
|---|---|
| Skip a step when the hash of all its inputs matches | Fires in at most 7 of 37 joins; needs a record of the output, and a rule for what callers do with no result |
| Skip on shapes alone | Wrong: misses line factor, census totals, a zone added or removed, and the rows' `realm` |
| `wp.Pop(census=False)` in seams.py (no census input at all) | Changes factors in the 27 countries, so solves go stale. Not "the same files" |
| Reuse T-6461's key (`simbin.build`) | It is the compiler's file list; these steps compile nothing. Same principle, other mechanism |

## Measured (39-41 jobs in artifacts/trainworld/rebuildq, December)
| Step | median | range | after (estimate) |
|---|---|---|---|
| seams | 548 s | 425-1066 | about 60 s |
| zone_outlines | 55 s | 40-511 (the long ones look like an empty cache) | same |
| realms | 124 s | 105-214 | about 35 s |
| together | **about 12 min, not 15** | | about 2.5 min |

- Saved: about 9.5 min a join. Chile's rebuild (t4876-san-cl) 134 min: about 7%. Iran's (t4876-ahw-ir) 130 min: 7%. A join with nothing to build (t4703-mn-join) 41 min: about 23%.
- realms: 109 of its 144 s cut the split countries' land ("split countries cut, 113 s"), which depends on no zone at all.
- seams: the log doesn't split its time. One run stopped at 3.7 min had 26 of the 27 countries' census factors done. Both that part and the per-zone part go away for unchanged zones.

## Inputs, and what can change them
**seams.py**
| Input | Where | Changed by | In this plan |
|---|---|---|---|
| each registered zone's boundary file | seams.py:48, 60 | every rebuild | the zone's hash |
| registry ids and order ("the first pack winning") | :57-58, 76-78 | zone added, parked, retired | assembled fresh each run |
| header `country`, `regions` | :62, 74 | rebuild, replan | read fresh |
| GHS-POP 1 km tif | plan_sources.py:250 | never | people stamp |
| census totals and polygons, config, country land (Natural Earth, NE_REPLACE) | plan_sources.py:275-382, 396-449; admin_totals.py:85-131, 212-221; country_rules.py:424-443, 530 | a census rebuild; the table changed in 1 commit since 12-01 | people stamp |
| URBAN, the pixel rule; libraries | seams.py:39, 63-70 | a landing | code stamp |
| CENTRE_MIN, KM_*, SIDE_*, gap bridging | :40-44, 82-154 | a landing | worked out fresh |
| borders.json `commute_reach_km`, `admin1_default`, `pack_line_default`, `domestic_taper_off` | :136-147; borders.py:44-56 | hand edits (12-12 moved 4 pairs with no shape change) | read fresh |

**realms.py:** realms.json (:72); Natural Earth, geoBoundaries ADM1, Census states, UNITS, SOURCE_NAMES, NE_FIX (:35-51); geom.py. These make the regions' land, which is kept.
Registry ids, `center` and `country` (:180-191, 286), TOL_M, KEEP_KM and zone_outlines' shared runs (:218-232) make the rest, worked out fresh: about 30 s.

**zone_outlines.py:** boundaries, registry order, `center` latitude, the OSM sea file, zone_water.py's code (zone_water.py:155-176, 368-372, 407-417, 450-463), and `realm` plus
realms.json for the split by region (zone_outlines.py:295-326). Already kept per zone and window; 22 of its 45 s is cutting every outline, left alone.

## Changes
1. **`kept.py` (new, about 30 lines), the one owner of kept results:** `dump` and `undump` moved from zone_water.py as they are; `code_version(*files)`, generalised from zone_water's, hashing
   the files' text and the library versions (pyproj and GDAL added); `file_stamp(path)`, size and mtime, as zone_water does for the sea file.
2. **`zone_water.py`** uses them. Its stored version changes once, so the first join after landing redoes every window (the two slow runs were 456 and 511 s). The sea tiles stay.
3. **`plan_sources.Pop.people_stamp`** (new, beside `plan_people`, so whoever changes the scaling sees it). It covers:
   - file stamps of the tif, the Natural Earth zip and the NE_REPLACE files;
   - `census_isos()`'s result; for each of its countries the CONFIGS entry without `jobs`, and the file stamps of its `totals` and `polygons` (`admin_totals.source_path`);
   - NE_FIX, NE_PART, NE_INSIDE; `code_version` of plan_sources.py, admin_totals.py and geom.py.
   - One stamp for the world, not one per country: it changes about once a week, and then one join costs what it does now.
4. **`seams.urban_pixels`** keeps, per zone, the pixel keys and people inside it:
   - stored in `data/work/shape_cache/seam_pixels.pkl` under the boundary's sha256; the file as a whole under the people stamp and seams.py's code;
   - the bytes that are hashed are the bytes that are parsed (one read), so a file swapped meanwhile can't be kept under the wrong hash;
   - what is kept is a zone's pixels before "the first pack winning", so it depends on no other zone;
   - zones not in the registry are dropped; the file is written only when something changed, and **never under `--dry`** (tools/worker_allowlist.py lets workers run that form because it writes nothing);
   - the log says how many zones were worked out and how many kept, and why when it is all of them.
5. **`seams.main`** reads borders.json after the pixels are in, not before. Today a hand edit made during the 9 minutes is written over.
6. **`realms.build`**: the regions' land before any zone is looked at (`countries_ne`, `split_land` and the merge with whole countries) becomes one function, kept in
   `data/work/shape_cache/realm_land.pkl` under realms.json's sha256, the source files' stamps and the code of realms.py and geom.py. Everything after it runs each time.
   A direct `step realms` after an edited realms.json therefore works the land out again by itself.
7. **`world_run.Run.join`**: realms before zone_outlines. Outlines are split by the rows' `realm`, which the rebuilt rows don't have yet, so today a rebuilt zone of a split country
   (China, Russia, the US, India, Indonesia, Malaysia ...) goes to `outlines/_other.json` until the next join. docs/adding-a-city-by-hand.md:169 already has the right order.
8. **`tools/ops/nightly_backup.py`**: exclude `/shape_cache/**`, as `/zone_outlines_cache/**`.
9. **Docs:** world-run.md (the backup's exclusions, the join's last steps and their times, "Seamless pairs"); the docstrings of seams.py ("about 3 minutes", plain GHS-POP) and realms.py ("seconds"); code-map.md's list.

## Readers and callers
- `Run.seams`: world_run.py:1577 (join; stale pairs named at :1607-1611), :1761 (`--reseam --dry`), :1779 (`--reseam`; None is a fault, :1781). Result: `RESULT {"changed"}`, seams.py:185. Unchanged.
- `zone_outlines`, `realms` steps: world_run.py:1630-1631. Queue job t5277-realms (notes/rebuildq.json:7043). By hand: docs/adding-a-city-by-hand.md:169, world-run.md "Zones removed".
- `zone_water.dump`, `undump`, `code_version`: zone_water.py only. `add_water`: zone_outlines.py:269. `zone_outlines.outline_rings`, `pt`, `G`: realms.py:218-235.
- `realms.UNITS`, `NE`, `NE_FIX`: border_table.py:21, 26, 69; tier0.py:1945-1949.
- `Pop()`: plan_sources.py:673, 711; plan_zones.py:1655; world_plan.py:505, 900, 972; seams.py:174; checks/country_preflight.py:94, 170; pack_gate.py:414; state_gaps.py:34; zone_new_origins.py:33; tools/zonediff/build.py:61. They gain a method, nothing else.
- borders.json `seamless`: seam_record.py:57, solve_stage.py:81, the joint solve; committed by run_commit.py:40.
- Outputs checked by: freeze.py:96-104 (outlines.json required, realms.geojson optional, `outlines/` copied), checks/build_inputs.py:49, tools/deploy.py:233-234. All look at the files, none at how they were made.
- No open tree touches these files (checked 12-14 11:20).

## After a failed, stopped or restored run
- Killed mid-step: `dump` writes a temp file and swaps it, so the old cache stands. An unreadable cache counts as empty.
- `restore.py` or a hand edit puts an old boundary, registry or realms.json back: the hash is of what is there now, so it finds the old part or makes it again.
- borders.json, realms.geojson or an outline deleted or edited: written again by the next join, as today.
- A solve stage links `data/work` (solve_stage.py:30); the caches are replaced, never written in place.

## Deletes
- `dump`, `undump` and `code_version` from zone_water.py (moved to kept.py).

## What the player will see
Nothing, and no changelog item. After change 7 a rebuilt zone's outline in those split countries is in its region's file at once.

## Not asked for
Nothing.

## Edit time and derived state
- Edit time: none, this is the Python data pipeline. docs/track-rules.md: none.
- Derived state: two cache files that can be deleted at any time; each entry names its inputs. No output depends on their being right about another output.
- Hash cost: reading and hashing all 4,907 boundaries took 1.3 s (209 MB), the headers 1.3 s.

## Tests (unittest, no real data)
- test_seams.py: three small zones in a temp packs folder and a fake Pop that counts calls. Must show:
  - a second run asks for no pixels and gives the same pairs; one changed boundary asks for that zone only;
  - a zone taken out of the registry and put back gives the first run's pairs;
  - a changed line factor, or a country added to `domestic_taper_off`, moves the pairs with no pixels asked for;
  - a changed people stamp asks for every zone; `--dry` leaves the cache file as it was; a broken cache file counts as empty.
- The people stamp: moves with a changed totals file or `parent` rule, not with a changed `jobs` entry.
- test_realms.py (new), fake land: a second run doesn't cut land; an edited realms.json does; a row without `realm` gets it on a run that cut nothing.
- test_nightly_backup.py: the new folder is left out.

## Done
In the tree: `venv/Scripts/python.exe -m unittest` on test_seams, test_realms, test_border_slice, test_run_no_park, tools/test_nightly_backup; `gates.mjs --change tooling`.
The builder runs no pipeline script.

By the orchestrator before landing, with no rebuild job live. A scratch root (TW_RUN_ROOT through `world_run.py step`) holding copies of the registry, realms.json, borders.json and the packs' json and boundary files; raw
data is read in place and only the copies are written:
1. State A, as it is now: master's seams and realms, then the tree's twice (empty cache, then full). borders.json, the RESULT line, realms.geojson and registry.json: the same bytes in all three. The third run says 0 zones worked out and no land cut.
2. State B, all at once: kat's boundary from pre-T4876/20261214-092044, one zone taken out of the registry, one country's `commute_reach_km` removed, T-5277's realms.json, and ten rows without `realm`. Master's, then the tree's on
   state A's caches: the same bytes, with 1 zone worked out and the land cut.
3. Any differing byte stops the landing. About 45 min on one core, nearly all master's and the empty-cache runs.
4. zone_outlines in state B after realms: outlines.json the same bytes as master's. About 8 min more (change 2's one refill).

After landing: the first join fills both caches at today's speed, about 8 min slower for outlines that once. The second must show the gain in its step times.

## If something looks off
Delete `data/work/shape_cache/`: the next join works everything out. For good: revert the landing. No switch is added.

## Files
pipeline/kept.py (new), pipeline/seams.py, pipeline/realms.py, pipeline/zone_water.py, pipeline/plan_sources.py, pipeline/world_run.py, pipeline/test_seams.py, pipeline/test_realms.py (new),
tools/ops/nightly_backup.py, tools/test_nightly_backup.py, docs/world-run.md, docs/code-map.md

## Estimate
45-60 min for Astra, about 150 lines. T-6461, the same size, took 64 min from launch to landing; T-6175 23 min. Plus about 55 min of the orchestrator's comparison runs.

## Settled from the plan check (notes/T-6502-check.md)
These four are part of the build:
- `Pop.people_stamp` includes `census` (a tif-only stamp when it is False) and hashes `NE_REPLACE` as (iso, file stamp) pairs.
- `kept.code_version` takes GDAL's version from `pyogrio.__gdal_version__` and adds `pyogrio.__version__`; `zone_water.py` adds `geom.py` to its own call.
- `realms.py --dry` writes no cache, as `seams.py --dry` writes none.
- The cache paths are module-level constants in `seams.py` and `realms.py`, so `run_redirect.Redirect` sends them to the scratch root under `TW_RUN_ROOT`.

## Seen on the way
- **t5277-realms, before it runs:** it calls only `step realms`, so `outlines/caucasus.json` won't exist (the app then fetches the whole 14 MB outlines file) and Singapore's, Timor-Leste's and Puerto Rico's
  outlines stay out of their new regions' files until the next join. Add a third link to its chain: `world_run.py step zone_outlines --split` (seconds).
- `@groups` takes 328 s in the median join (223-444) and place_index 146 s. Neither was looked into; the first is worth a look after this.
- notes/launches.jsonl has a 12-14 16:12Z launch under T-6502 for "one filter and one switch on an internal page"; it looks like T-6510's, filed under the wrong id.

VERDICT: simplest
