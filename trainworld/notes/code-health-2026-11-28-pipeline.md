# Code health review: pipeline (2026-11-28)

Agent: code health, area pipeline (trainworld/pipeline and the world-run tooling it uses). Read only; the only thing run
was the pipeline's own unit tests (33 tests, 2.5 s) and a timing of reading and writing world_plan.json in a scratch
script. Real-network save builders (realnet, realshared, realcorridors, realauto, reallevels) were skipped: they write the
game's track model into saves, which the track rework (T-4521) is about to change.

**Overall state.** The pipeline is 42,000 lines of Python in 140 modules and works: writers replace files instead of
rewriting them, every shared file is behind a lock, the gate decides ship or park, and docstrings say what each step
is for. The cost is concentrated in a few places. Three files are past one read (world_plan.py 3,753 lines, tier0.py
1,890, world_run.py 1,869, with single functions of 389-1,417 lines). Per-country rules are kept as Python tables
inside the planner and tier 0, so nearly every country batch edits those big modules. build_city.py, the US city
builder, is also the base module 43 others import. And the most edited code (the zone planner, the runner) has no
tests, while the 33 tests that do exist are run by nothing. None of this is urgent, but each country added makes
the first two more expensive.

Baseline for the next run (lines): world_plan.py 3,753 (plan_zones 459, zone_groups 389, metro_remnants 134,
country_units 130); tier0.py 1,890; world_run.py 1,869 (class Run 1,417, 66 methods); realnet.py 1,482;
build_city.py 1,205 (CITIES literal 412); world_plan.json 12.7 MB, 490,000 lines. Commits since 10-28:
world_plan.py 32, tier0.py 20, world_run.py 17, realnet.py 12, osm_units.py 12.

---

## 1. Per-country rules live inside the planner and tier 0 code

- **What**: the tables a new country adds to are Python constants in the big modules: `world_plan.ZONE_RULES` (208
  lines), `SOLVE_REGIONS`, `ARCHETYPE`, `ABSORB`, `DE_FACTO`, `DE_FACTO_TAKE`, `LEFT_OUT`, `LINES`, `CORRIDORS`,
  `NE_INSIDE`, `NE_PART`, `NE_REPLACE`, `GB_SPLIT_FAR`, `METRO_EDITS`, `COUNTRY_TZ`; `tier0.NATIONAL_TERTIARY`,
  `NATIONAL`, `WB_STANDIN`; `admin_totals.CONFIGS`; `build_city.PACK_COUNTRY`. docs/adding-a-country.md sends an
  agent to about a dozen of them.
- **Where**: pipeline/world_plan.py (top 480 lines and scattered: ABSORB at 992, CARRY_RELAX at 3003), tier0.py
  (NATIONAL_TERTIARY 491-533), admin_totals.py, build_city.py 45.
- **Cost**: of world_plan.py's 32 commits since 10-28, about 20 are country batches adding 5-160 lines of table
  (ab719459c +162, 36442b179 +143, c2ec57113 +71, 3990153aa +61, 0b6f4a17a +61, 97b660d9d +55). tier0.py took four
  commits that only add a country's student figure (a14a79b75, 915a4ce11, 1c2ff68fa, 464899483). Each country agent
  opens a 3,753-line module to add data, two country agents collide in the same file, and since a run imports
  the pipeline at each step's start, editing these modules while a run is going changes the code of its next step
  (TASKS.md already says "between runs: the runner's files are in use while one runs").
- **Fix**: move every per-country table into one data-only module, `pipeline/country_rules.py` (Python rather than
  JSON, since entries hold paths, boxes and tuples), each table keyed by ISO code with its comment kept beside its
  entry. world_plan, tier0 and admin_totals import from it; docs/adding-a-country.md names that one file. Derive
  build_city.PACK_COUNTRY from NE_INSIDE there (finding 6). Proof: `world_run.py step world_plan zones --countries
  <two countries with rules, e.g. CN,CA> --out <scratch>` and `world_plan metros --countries US --out` give the same
  JSON before and after.
- **Size**: about 60-90 minutes (a move plus the two dry runs). **P2.** Do it before finding 2, between runs.

## 2. world_plan.py is three modules in one

- **What**: 3,753 lines (about 2.5 reads). Two functions are each a module's worth: `plan_zones` (459 lines, almost no
  inner structure) and `zone_groups` (389 lines, 15 parameters, 16 closures sharing its state, `merge` alone 93).
- **Where**: pipeline/world_plan.py. Seams by line: sources and geometry readers (Pop, Natural Earth, geoBoundaries,
  de facto land, state units; 490-1260, about 770 lines); metro planning (country_units to test_row; 1260-2090,
  about 830); whole-country zones (unit_borders to plan_metros; 2090-3700, about 1,600).
- **Cost**: every zone rule change since 11-04 (T-1984, T-3012's bridging and mending, T-3287's gap regions, T-3660)
  has meant reading most of a 1,600-line stretch whose main functions don't fit a screen; `zone_groups`' closures
  can't be read or tested apart from it.
- **Fix**: after finding 1, move the zone part to `plan_zones.py` and the readers to `plan_sources.py`, world_plan.py
  keeping the metros and `main` (`world_run.py step world_plan ...` keeps working through it). As its own second
  step, turn `zone_groups` into a small class whose closures become methods over the shared state (units, borders,
  travel). Same dry-run proof as finding 1.
- **Size**: moves about 60 minutes, the zone_groups class about 60 more. **P2.**

## 3. world_run.Run is 1,417 lines in one class

- **What**: the runner's class has 66 methods: rows and locks, region builds, gates, joins, the market step, freezes,
  backups and the report. The file is also the step launcher (Redirect, run_main, step_main, step_help, quiet_watch).
- **Where**: pipeline/world_run.py. Seams: the step machinery (160-335) to `run_step.py`; the join (join_only 748,
  join 1453, market_step, drives, market_only, join_ids, freeze, live_unit, solve, stale_stamp, group_files, backup,
  restore; about 450 lines) to `run_join.py` as a mixin; gates (gate_held, _gate_chunks, park) could follow.
- **Cost**: 17 commits since 10-28, each landing in the one class (T-4571, T-4199, T-2777, T-2298). Copies inside it:
  the join's tail runs zone_outlines, realms, zone_aliases and place_index through four identical try/warn blocks
  (1499-1522); join_only and market_only repeat the same stop-file, start, packs lock, wait-gates, report and exit
  skeleton; the "files a production build copies are missing" check is written twice (1490, 1584).
  `market_only` finds a failed join's ids by parsing the `### ... register ... --market --trips` header out of its
  log (join_ids, 1600), so a change to how step headers are printed quietly breaks recovery.
- **Fix**: the moves above; one loop over the four after-join steps; one helper for the locked-join skeleton; the
  join writes its id list into the batch's report.json and market_only reads that (log parsing as a fallback only).
  Proof: checks/runner_fixes.py and checks/step_help.py, which run without writing anything live.
- **Size**: about 90 minutes. **P2** (the runner is the second most edited pipeline file).

## 4. build_city.py is the base module, and paths are rewritten by an import hook

- **What**: 43 modules `import build_city as b` for `UA`, `fetch`, `RAW`, `WORK`, `PACKS`, `R_EARTH` and `CITIES`.
  Importing it builds the 412-line CITIES literal of hand-made cities, reads japan_zones.json and runs
  `plan_config.planned()` over the 12.7 MB plan (0.65 s of its own, 2.2 s with numpy and pandas, for every step
  process). It also makes an import cycle that two pieces of code work around: country modules import build_city, so
  plan_config cannot import them while CITIES is built, and `Cities.__getitem__` merges a planned city's country keys
  on first lookup (build_city.py 585, plan_config.with_country_keys).
  Separately, the pipeline has 147 module-level path constants (ROOT, RAW, WORK, PACKS, REGISTRY ...), each module
  working out its own. For scratch trees, world_run.Redirect (176-250) installs an import hook that rewrites every
  loaded pipeline module's string and Path constants and function defaults, with special cases
  (`KEEP = {("osm_units", "PACKS")}`, intercity's REGISTRY re-read). A path a module builds at call time from
  `__file__`, or copies from another module's constant before the hook runs, is not redirected.
- **Where**: pipeline/build_city.py 40-50 and 536-597, plan_config.py, world_run.py Redirect.
- **Cost**: any agent touching a country module reads past the US builder's imports; the lazy merge is a surprise
  for anyone reading CITIES; Redirect needs a new special case whenever a module keeps a path somewhere it can't see.
- **Fix**: `pipeline/common.py` holding the tree root (from `TW_RUN_ROOT`, which world_run already sets for its
  steps, else the file's own tree), RAW/WORK/PACKS/REGISTRY, UA, R_EARTH and `fetch`. Modules import it instead of
  build_city; CITIES stays in build_city. With one root, Redirect shrinks to setting the variable, and the cycle and
  `Cities` class go.
- **Size**: about 90 minutes (mostly mechanical `b.UA` to `common.UA`), plus one scratch-tree step to show a
  redirected run still writes inside the tree. **P3.**

## 5. Five ways to tell a pack's country

- **What**: `build_city.PACK_COUNTRY` (GP, MQ, GF, BQ) is a hand copy of world_plan.NE_INSIDE's alpha-2s, its comment
  saying the two must agree. Five `country_of` functions follow different rules: nocar (header JP, then its own
  PACK_COUNTRY for 9 hand-made packs with "GB-ENG", then a US blocks file, then the plan row, else exit);
  everyday_rates (nocar's, with GB-* turned into GB); enrich_medical (config iso2, "ca" as CA, header, else "US");
  intercity (header, registry, else "US"); market_zones and seams read the header directly.
- **Where**: build_city.py 45, nocar.py 105-131, everyday_rates.py 87, enrich_medical.py 166, intercity.py 132.
- **Cost**: T-3762 (11-19) had to add build_city.PACK_COUNTRY because the joint solve's border pairs gave French
  territories their own country while the world field and registry gave them France. intercity's default "US" means a
  pack with no country in its header joins US border pairs without a word.
- **Fix**: one `pack_country(cid, header=None)` (in common.py, finding 4, or a small module now) with one fallback
  rule that fails loudly, PACK_COUNTRY derived from NE_INSIDE, and the five callers using it (nocar's "GB-ENG" kept
  as a separate lookup for its England-only table).
- **Size**: about 45 minutes. **P2** (cheap, and its failure is a quiet wrong figure).

## 6. The tests that exist are run by nothing; the most edited code has none

- **What**: seven test files in pipeline/ (33 unittest tests, all passing today in 2.5 s) are not in checks/lint.cmd,
  checks/INDEX.md or any doc, so nobody runs them. zone_groups, plan_zones and the runner have no tests at all.
  `ruff check pipeline` fails today on one unused import (real_extra.py 21, gzip; tools/ has 10 more, the tools
  area's), so lint.cmd stops there.
- **Where**: pipeline/test_*.py, checks/lint.cmd.
- **Cost**: a test that breaks stays broken until someone happens to run it; lint is not clean, so "run it before
  handing back" can't be followed as written.
- **Fix**: lint.cmd runs `python -m unittest discover -s pipeline -p "test_*.py"` after ruff (a few seconds); drop the
  gzip import. For the zone planner, the dry-run diff of findings 1 and 2 is the proof; a standing golden check is
  not justified until a planner change actually breaks a country unnoticed.
- **Size**: about 10 minutes. **P2.**

## 7. Downloads written about nine times (said again: 8 days)

- **What**: "download to a cache once, via a .part file" is written in build_city.fetch, world_plan.fetch (4 tries),
  mexico.fetch, glyphs.fetch, world_field_build.fetch, osm_water._download, routes.download, parts_run.fetch and
  netget.cached_json (with retries); 22 modules call `requests.get`/`post` directly. The World Bank is fetched three
  ways (tier0.worldbank and plan_config.vulnerable_share through netget with WB_STANDIN; nocar.worldbank through its
  own cache; hospital_beds.worldbank with a bare requests.get and no retry), so the stand-in rule for countries with
  no figure applies in two of the four.
- **Where**: the files named; netget.py is the natural home.
- **Cost**: the 11-20 cleanup review (T-2382 item 1) called this low value since no download had failed since T-1979.
  Two days later Geofabrik's folder move broke runs, and T-4027 had to add geofabrik.py and edit five callers
  (japan_zones, osm_water, routes, world_plan, world_run).
- **Fix**: `netget.download(url, path)` (stream to .part, settle, retries) and the copies call it; one
  `netget.worldbank(indicator, iso2)` applying WB_STANDIN.
- **Size**: about 60 minutes. **P3.**

## 8. The plan file also holds run history

- **What**: world_plan.json is 12.7 MB, 490,000 lines, 4,911 rows. Of it, the rows' `run` records are 1.7 MB and the
  zone merge logs (`zones.<ISO>.merges`) 3.3 MB. Every `set_row` (9 call sites in world_run) re-reads and rewrites
  the whole file under the plan lock (0.2 s to read, 0.6 s to write, measured today).
- **Where**: pipeline/world_plan.json, world_run.set_row, world_plan.write and splice.
- **Cost**: 48 commits since 10-28 touch it (82 versions in history, 27 MB packed); its diffs are run noise around
  the plan changes an agent or Anita would want to see; no agent can read it, and a tool that writes it must take the
  lock or lose a run's records.
- **Fix**: run records into `data/work/world_run/rows.json` (or one file per row), merge logs into
  data/work/worldplan/, the plan keeping rows, units and status. `status` and plan_config read both.
- **Size**: about 60-90 minutes. **P3.**

## 9. Small items, each a few minutes

- light_pass backs up into a fixed `data/work/pre-T3244/` and keeps any file already there ("a backup made by an
  earlier start of this pass is the one to keep", light_pass.py 104-123). A later light pass that finds a leftover
  folder keeps the older files as its backup. Name the folder by batch. 10 minutes, P3.
- Dead functions still there since T-2382 item 3 (8 days): `osm_water.mask_on_grid`, `zone_outlines.segkey`. The
  unread nocar layer is still built (T-926, waiting on the next data batch).
- world_plan.json's `note` names docs/adding-a-city.md, which no longer exists (the rules are docs/world-run.md
  "The world plan"); world_plan.py's docstring has it right.
- `latin()` is written three times (osm_units, world_plan, realauto), and realauto's differs: a name with no letters
  ("123") is not Latin there and is in the other two. Fine as long as nobody "fixes" one to match.

## Deferred: the real-network save builders

realnet.py (1,482), realcorridors.build (579 lines in one function, already noted 11-20 under T-2383), realshared.track_model
(506) and realauto.py (946) write the game's track model into saves, so they wait for T-4521's merge.

---

## Next time

- Keep the scratch scripts this run wrote (function sizes, same-named functions across modules, module constants,
  methods per class) as one tool, say `tools/code_health/py_sizes.py`; this run rewrote them from nothing.
- Hot-spot counts should leave out data files (world_plan.json, borders.json, market_pull.json) and say how many
  commits are country batches, since in the pipeline those dominate and point at data, not logic.
- Say in the procedure whether running an area's own unit tests is allowed (this run did: 2.5 s, writes nothing).
- Decide which area owns the real-network builders after T-4521 (pipeline or track), so they are not skipped twice.
- Compare against the baseline line above; findings 1-3 are worth re-measuring after they land.
