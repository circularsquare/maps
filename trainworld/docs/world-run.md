# The world run: runner, plan and planned rows

What `pipeline/world_run.py` does for a world plan row with no agent per city: its flags, locks, gate,
solve, faults and scratch tree ("Running the pipeline"); the rule that makes the plan ("The world plan");
and how a plan row becomes a build config, with each country module's keys ("A planned city"). Moved
from `docs/adding-a-city.md` when that was split (T-1987). The procedure for a country is
`docs/adding-a-country.md`; a hand-made pack or a country module is `docs/adding-a-city-by-hand.md`.

Logs, check outputs and images go in `../artifacts/trainworld/` (from the maps root
`artifacts/trainworld/`), never in `notes/`.

## Named runs

From trainworld, use `python -I pipeline/world_run.py rebuild T-5548 JP,seo`.
The queue gives these commands `locks: own` and `backup: true`.

- `build TASK PLACES` builds planned and shipped rows, gates built rows and intact
  parked packs, and leaves gated rows ready for a later solve. Shipped rows reset
  with a backup unless this task already rebuilt them.
- `solve TASK PLACES` takes registered packs. Gated places join and shipped ones
  solve again. Market updates, fit settlement and a freeze follow.
- `rebuild TASK PLACES` runs both steps on one selection of plan rows.

PLACES is a required comma-separated list of ids, uppercase country codes or realm
ids. A country selects all its places. There is no country count limit or implicit
selection. Split realms use registered assignments. When a plan row in a split
country has no assignment, name individual ids. Queue checks print the zone count.
The run records its resolved ids in report.json. Use `--dry` for the selection,
build regions and current registered solve units. New outlines can change grouping.
Use `--jobs N` for cores or `--root DIR` for a scratch tree. Build and rebuild
accept `--why "diagnosis"` to retry unchanged failures. Vite picks a free port.

Only units containing a selected member solve. A parked or failed place blocks
its unit even after unregistration. Without its boundary, the run holds its
whole solve region or country. Fixed neighbours can receive new market packs.
Retry the same job to reuse passed units after a failure, including a market
failure. A different job cannot reuse the stage. Named runs settle fit only for their countries. Freeze still checks publication worldwide.

**Rules for any data run** (moved here from trainworld/CLAUDE.md, 2026-11-11):
- A task that uses, finds or rules out a source updates that country's cell in `docs/data-register.md`.
- A build, join or solve is a rebuild queue job (`tools/rebuildq.py`). The top ready job waits its turn for cores in
  `cores.py`'s line; a big run meant for the night is marked `"gives_way": true` and starts only when nobody waits. Start any other long run detached (a `.cmd` or
  `start` that outlives the session, log to a file) and write its batch id,
  log path, liveness check and restart command into the task's notes before waiting. Before it, check the
  copy's `data`/`app` junctions and the paths it will write; after it, report `status`'s shipped and parked
  counts with causes (T-613).
- While a solve runs, nothing else writes `data/packs`, any country's included (the packs lock). A unit's solve and
  re-gate run in its stage, so its re-gate's check of every other registered pack against its snapshot sees only the
  stage's packs: it catches a solve that wrote a pack it should not, not another writer. Another writer is caught
  only on a file the solve also changed, by the swap's conflict check (nothing goes live, the unit is solved again); a
  live change to a fixed pack mid-solve goes unseen until the next solve of the unit.
- Anything that writes `data/packs`, `data/built/res9`, `data/built/pairs`, `data/terrain` or `data/terrain-world-v2` (or the old `data/terrain-world`) replaces the file (write `<name>.part`,
  then `shared_lock.replace_atomic`, the one swap: on NTFS a reader holding the old file, a dev server's stream
  included, keeps it and can't refuse the swap, and a Python read of that name is waited out; a new folder goes to a
  fresh name with `shared_lock.publish_dir`; checks/gates.mjs refuses a raw swap, T-6185) and never rewrites it in place (`open(..., "wb")` on the pack itself, `r+b`, `np.save` onto it).
  Freezes (`pipeline/freeze.py`), 8800's snapbuild, solve stages, backups and terrain-world in every build hold those files as hard links, so
  an in-place write changes the served game, the stage or the freeze too. Every writer today replaces (`packio.write`,
  `put_arrays`, `merge_cells.write_stamp`, `realnet.py ship`, `joint_gravity`, `cross_everyday`, `market_zones`, `zone_outlines`,
  `realgraph`, `world_terrain`'s blocks and its `index.bin`, since T-3372; `market_drives`' two files).
- A pack rebuild backs up to `data/work/pre-T###/` first; the backup goes, without asking, once a later
  state is checked clean. A rebuild-queue job deletes its own backup when it ends clean (the 2 newest backups
  in `data/work` stay, and a failed job keeps its backup); one made by hand or by a run goes by this rule.
- World data is backed up nightly at 04:00 (`tools/ops/nightly_backup.py`, task `trainworld nightly backup`) to
  `%USERPROFILE%\backups\trainworld\current\` and `gdrive:trainworld-backup/current/` (newest freeze minus
  `packs/place-index`, `data/built` minus `solve/`, `data/work` minus `pre-T*`, `target`, `zone_outlines_cache`, `shape_cache`, and
  `world_run/locks`, and `run_commit.PIPELINE_OUTPUTS`; plus `data/raw` minus `osm/` and `osmdata/`, `data/sources`,
  `data/terrain`, and `data/terrain-world-v2` to Drive only), moving replaced/deleted files into `old/<stamp>/` (keep
  the newest 3 on disk and 7 on Drive). Restore from the maps root (packs from `current\freeze\packs` to `trainworld\data\packs` with no run live):
  missing folder with `rclone copy "%USERPROFILE%\backups\trainworld\current\<dir>" trainworld\<dir> --ignore-existing`
  (or `gdrive:trainworld-backup/current/...`); overwritten folder or older version from `old/<stamp>/` with
  `rclone copy "<backup>\<dir>" trainworld\<dir> --backup-dir <scratch>` (moves the bad live copy aside); single file
  (such as `pipeline/world_plan.json`) with `rclone copyto "<backup>\<file>" trainworld\<file> --backup-dir <scratch>`.
  A run never needs to wait for the backup (it reads packs from the newest freeze and briefly holds `packs` only for
  `data/built`).
- Inputs costly to make again live in `data/built/`, never in `data/work/`: the res-9 pack copies (`res9/`), the joint
  and cross-everyday pair files (`pairs/`, both through `pipeline/built_dirs.py`), the world plan state
  (`worldplan/`), the world field, the drives work folder (`market_drives/`: slope, place searches) and
  `terrain-fine-world/`. A test or tool that clears `data/work` then costs only caches (T-5725, T-5933).
- Cities added through the plan need no calibration beyond the gate (Anita, 2026-10-16).
- AWS means Anita's own account, for timing runs only (`docs/aws.md`); no data builds go on AWS. The friend's
  builds account is retired (T-4177).

## Running the pipeline

A world plan row ("The world plan", below) needs no agent: `pipeline/world_run.py` (T-540) does sections 3
to 7 and 11 of `docs/adding-a-city-by-hand.md` for it, with the gate (its section 8) deciding ship or park. From the maps root:

    venv\Scripts\python.exe -I trainworld\pipeline\world_run.py build T-123 ES --dry
    venv\Scripts\python.exe -I trainworld\pipeline\world_run.py build T-123 ES --jobs 6
    venv\Scripts\python.exe -I trainworld\pipeline\world_run.py solve T-123 ES --jobs 6
    venv\Scripts\python.exe -I trainworld\pipeline\world_run.py status

Use `rebuild T-123 ES` to build and solve in one batch. See [Named runs](#named-runs) for place
selection and retries. To change planned rows' origins, run `checks/zone_new_origins.py <ids> --apply`; for a
built row, apply its `--out` values (`{id: [lon, lat]}`) to the plan under the plan lock before rebuilding.

A run may start at any hour once it is ready: it needn't wait for the night (Anita, 12-28).

`--jobs N` gives the run N slots (default 2, up to 12 on a run Anita approves).
Each build takes one slot and runs each step on one thread. A gate chunk uses up to two
slots and an extract read uses one while builds go on. A GDAL read waits under the `osm-open`
lock until its node index (up to 6 GB) fits under Windows' free commit, up to 4 h (T-1080).
Joint solves use all N slots. The browser gate checks its chosen port before starting Vite.

Unless `TW_SIM_DIR` is already set, a run (and every
`tools/rebuildq.py` job) freezes `sim/` into a content-keyed cache outside `trainworld/`
(`%TEMP%/tw-sim-cache/<tree-id>/<key>`, keyed on the staged `sim/` copy and files its `.rs` sources include via
`include_str!`/`include_bytes!`) with its own `target/` and junctions to every other folder of `trainworld/`,
waiting out any `landing.lock` merge first, so landings mid-run neither recompile nor break steps in flight, and
jobs with the same key reuse the frozen copy and its compiled binaries (T-5050, T-6175; keeps `SIM_CACHE_KEEP = 2`
old keys and deletes older unused ones). Set `TW_SIM_DIR` and `TW_CARGO_TARGET_DIR` to point at a specific copy instead (`docs/adding-a-city-by-hand.md` 4);
the run prints, and reports as a note, every file where an external copy is not HEAD's `sim/`, saying which match the
tree (a change not yet committed). Run it in the background and wait once for the process.

**Code stands still while a job runs.** Jobs run from the checkout, and landings that touch
`pipeline/` (except `.md` and `run_commit.OUTPUTS`), the files under `checks/` that jobs use
(`JOB_CHECKS` in `tools/rebuildq.py`) or `app/src/game/countryIncome.json` (compiled into the frozen
`sim/` build via junction, `sim/src/demand/api.rs`) are refused while a job runs, before the landing's checks start
and again at the landing itself. A queue job with a live running process or a world run holding a
`batch-*` lock waits out any landing already in progress before running steps.
If a landing is refused, run `rebuildq.py pause` and finish again once the named work ends.

**Backups and retries** (T-4659). Build and rebuild refuse held rows, rows claimed by a live
batch, and shipped rows missing from the registry when they need a fresh build. They back up
the shared files and packs of each country touched by the rows being reset, including fixed
neighbours (`tools/country/backup.py T123 <batch>`). No reset means no backup. One plan write
claims the rows, stamps `source.rebuilt_for` and sets rows needing a fresh build to `planned`.
Retries of the same task skip rows already shipped for it. Built and gated rows keep their status.
An intact parked pack can go straight to the gate once the failure has been addressed.
For a build-code fix, `build` and `rebuild` accept `--fresh "reason"` (at least 40 characters) to
back up and reset shipped, built, gated and parked rows unless already rebuilt for this task.
The reason also allows unchanged retries and is recorded unless supplied separately with `--why`.
The newest freeze carries the old shipped pack until its replacement passes. Only use the printed
`restore.py` command while nothing else has written since the backup.

### Several countries and zone rows

- **Several countries at once** (T-786). Start one `build` per country or region, keeping the sum of
  `--jobs` within the cores allowed. Once they finish, use one `solve` naming all the countries
  or ids ready to ship. Each batch claims its rows and holds its
  region's extracts (a run needing the same extract waits). Every read-modify-write of the plan,
  the registry, the market rows and `made.json` takes a lock (`pipeline/shared_lock.py`, files in
  `data/work/world_run/locks/`, released when the process dies), and so do register.py,
  market_zones.py, zones.py, zone_boxes.py and world_plan.py. Gates of several runs overlap, but a
  joint solve overlaps no gate (a gate's snapshot would see its changes): the solve holds the
  `packs` lock and waits for gates under way (each holds `gate-<batch>`), and a gate does not
  start while `packs` is held. A run waiting for a lock prints so after 5 seconds, and `status`
  lists who holds what. A gate check comparing other packs against its snapshot skips packs no
  longer registered (another run's park or rebuild).
- **Three failures or parks in a row on one reason stop the run** (T-775): the reason with the row's id taken
  out (and, for a failed step, its numbers), so a code fault does not fail a whole country; rows
  failing a gate check on their own values do not count as one reason.

- **Zone rows** (whole-country cover, T-723, docs/zones.md 2): `world_plan.py zones --countries ES`
  (run through `world_run.py step world_plan zones ...`, which puts the pipeline on the path) writes
  a country's zone rows into the plan; then `build T-123 ES`. A zone row builds as
  a metro row does, with `kind` "zone". The free units are grouped by the merge
  rule (T-1140, docs/zones.md 2): a zone under the floor (0.5M, or 100,000 over 100,000 km²; 1M in
  China and Taiwan) joins a neighbour that is its biggest travel partner or gets half as much
  travel as the biggest, else one keeping the joined zone compact (75% of its convex hull) and not across mountains (T-4687), partners
  first, never into a ring, and two zones each holding a GHSL urban centre of 100,000 never by
  shape alone; nothing passing, it stays under the floor. Travel comes from the
  country's commuting table, or from GHSL gravity where there is none, so a new country needs no
  input of its own. A country's own rule (`world_plan.ZONE_RULES`, T-1191) may take its units by
  their parent (`group_level`: Korea's eup, myeon and dong by si, gun and gu) or leave land far
  from people dead space (`reach`: Canada, under 100,000 people within 150 km of a unit's centre,
  with `join_km` 150 so cities across it stay apart; `plan_units` zones and builds its rows on the plan
state's units, not geoBoundaries read afresh, T-1239); give a new country one when its plan units
  are not county-sized or its land is mostly empty. A
  pack built by hand in the country (Seoul, Toronto) stays as it is: the units with half their
  people in it are its, no zone may wrap it, and the solve includes it with the new rows as one of the
  country's members (the registry's `country`). Add `--out <scratch.json>` for a dry run, and read
  its merge log in the plan's `zones.<ISO>.merges` before running the rows.
- **Zoned land stays zoned** (T-4743, her 11-29): a replan never leaves land a shipped zone holds in no zone, since
  players will have built there. A shipped row's units skip the density and reach tests and stay free with most of their people in another pack
  (whose outline may cover only part of their land); one the regrouping still
  leaves out (an island over the water gap, a far town, a zone too small) joins the new zone, or grown metro, holding
  its old row's other units nearest it, else its old row's leftovers stay a zone of their own (the plan's
  `zones.<ISO>.kept_zoned`). After the splice, each shipped row's land (from its units) is checked against the new and kept rows' outlines and the
  packs left: over `LOST_KM2` (1 km2) or `LOST_PEOPLE` (50) uncovered refuses the write, as does a shipped unit left
  out on purpose (`LEFT_OUT`, de facto lines, `zoned_only`, outside Europe) or no longer a unit; a dry run is written
  and then exits 1 naming them.
- **A replan's order** (T-2302): the old rows are retired (unregistered, their files moved out of data/packs) before
  the new rows build, since a build cuts every boundary file in data/packs out of its outline (`osm_units.cut_packs`);
  a new row built beside its old zones' packs comes out a sliver and parks. Building elsewhere first (T-2301) and
  landing after the retire avoids the gap.
- **Zones removed** (T-1053): a replan, merge or re-split that takes zone ids out of the registry
  (a parked row of an earlier commit included) ends, once `zone_outlines.py` has rewritten the
  outlines, with `venv\Scripts\python.exe -I trainworld\pipeline\zone_successors.py` (seconds): each
  id ever shipped (`freeze.baseline`, "Freeze" below) and not in the working registry, a plan row being rebuilt
  excepted, gets its successor in
  `app/src/game/zone-successors.json`, the zone now under its old centre, so saves naming it load
  ([architecture.md](architecture.md) 11). `--set wnd=nlc` picks one by hand, `--set wnd=` none,
  `--spec <plan edit>.json` its `retire` map (a pick may name a plan row not yet gated), and a call with
  picks writes only those; `--dry` prints only. A plan edit's retire (`notes/T-3688/kit/plan_edit.py
  <spec> retire --go`) writes its picks before it unregisters, so commits and freezes never see the ids
  without one (T-4686). Smoke's `removed-zone-ids` check fails until it has run. A zone taken out by
  hand leaves commutes to its place in its group's other market packs, which `market_pack` refuses
  ("invalid commute between zones"): `market_zones.py <the group's other ids>` rewrites them without
  it (T-1113). The old units' joint and everyday files stay in `data/built/pairs/`, read by nothing; once the
  solve is done, `pipeline\pair_files.py unused` lists them and `--move` puts them in
  `data/built/pairs/retired/` (T-1976). Before a release that carries new world data, run
  `pipeline\big_regions.py` after `zone_successors.py`, so a big region's successor keeps its achievement points;
  `big-regions.json` is not in `freeze.GAME` and is committed by hand.

### Inputs, rows and the gate

- **Country inputs** (T-1979): at the run's start `pipeline/netget.py <ISO2>...` caches the national
  figures every planned row's build reads (World Bank employment and age shares, tertiary
  enrolment, vulnerable and farm employment and rural people), seconds when cached; a failure
  only goes in the report's notes. Every network request a build makes (those, GHSL tiles,
  `build_city.fetch`, ArcGIS layers, Wikidata) goes through `netget.request`: a reset connection, a
  timeout, a 429 or a 5xx waits 5, 20, 60, 120 and 240 s and asks again, so a server's bad minute
  costs seconds, not the row. `netget.settle` puts a download in the cache: an empty file, or a `.zip` that
  isn't one (an outage page), is deleted and stops the build.
- **Rows** go in plan order, a region at a time: rows sharing a Geofabrik extract, chained. The
  runner prepares all regions together after the country inputs. It clears stale caches and holds
  extract locks while downloading missing files (four tries), reading each once into caches for
  features, inland water, roads and admin relations, and settling all the outlines below. Only then
  do builds start. The next region can build during the last gate chunk of the previous one.
- **Per row**: a row that needs a build (`planned`, missing its pack on disk, a `parked` row with no `run.built_sha`,
  or whose build inputs changed since `run.built_on`, T-5931) first loses the
  per-city caches named after its id, which an earlier row of that id or its old outline left (T-1743, T-891, T-2437):
  `data/raw/tier0/osm_jobs_<id>`, `osm_education_<id>`, `lsoa2021_bgc_<id>.json`, `data/raw/<id>/<id>_plan_setores.gpkg`, `osm_*_<id>.json.gz` (older ones `.json`) in
  `data/raw/t142b` and `t196`, Australia's `sa1_<id>_*.json`, Canada's `da_<id>_*.json` and `ct_<id>_*.json`, `data/work/<id>`'s
  drawn and settled outlines, units and tier 0 signals. A country module's own outline and unit files (`<id>_kreise.geojson` and the like) stay, and are
  made again when they don't hold exactly the row's units (`row_caches.holds_units`). Then
  `build_city`, `pack_gate stations` (the gate's station and water-points files, `docs/adding-a-city-by-hand.md` 8, T-5931), `places`,
  `routes --keep-pbf`, `merge_cells` (which runs `read_pack`'s checks on its output before it
  replaces the pack, and fails the step otherwise; over several ids it keeps going past a failing pack and names every failed id), `everyday_rates`, each its own process
  and log; a failed step runs once more after a minute (a timed-out one does not), then records
  `run.failed` (stage, reason, `ran_on`) without changing the row's status (T-5930). A step whose log has not grown for 20 minutes (`QUIET_S`; `TW_QUIET_S` to change it; a region's gate gets at least 30 s a row, and its
  browser check prints each row's result as it lands, T-1308) dumps
  every thread's stack into its log, again after each further 20 silent minutes, and the runner
  prints a line saying so. At an hour (`STEP_ALARM_S`) a running step dumps its stacks once and the
  runner messages the active orchestrator via `inbox.send`, as it also does on a run's first parked
  or failed row and on a batch's end (skipped under `REBUILDQ_JOB`, `--dry`, or `--root`). A build that leaves any of its id's caches (`pipeline/row_caches.py`, which their writers
  name them from) older than its own start records `run.failed`, naming the files: it read an earlier row's
  (`reused_caches`, T-2437). Status `built`, with `run.built_sha` (the sha256 of its `.json` and `.bin`) and
  `run.built_on` (the stamp of its own build inputs, less `gate_relax`, `order` and `hold_reason`). A parked row keeps
  its pack, `built_sha` and `built_on` (T-5931), so after a relax, threshold change or gate fix, `build` re-gates
  that pack without rebuilding or downloading; it rebuilds only when its pack is missing, `built_sha` is missing, or its
  build inputs changed.
- **Gate**. The runner builds `trip_bands` from the frozen sim at startup, sharing Cargo's release
  target with the other pipeline binaries. It passes the program to the gate as `TW_TRIP_BANDS_EXE`.
  A standalone gate builds it when needed. Weekday outings per resident come from the pack alone,
  without market trips or attractions. The gate sums each purpose across distance bands and divides
  by two legs and by the sum of the pack's population array.
  Keep the world queue empty while switching long-trip rules and rows so an older run cannot write back its rule.
  Changing L or the domestic distance power changes the registry rule hash and rebuilds every row.
  A new border table also changes the hash. Changing W (`far_w`) leaves it alone.
  Every row pass recalculates domestic and foreign faraway rates for all places after merging rows.
  The rest are registered with their market packs (`register.py
  --market`; the browser check needs them; only the rows within reach of the new packs are
  worked out again when the market rule and the build inputs match, T-929, and only the joint and everyday files with pairs from the new packs
  read, T-1976), a snapshot of every registered pack taken first, and
  gated with `--browser --since --sample <batch>` on the runner's own Vite, started after the registration (it
  reads the registry once): every row's figures first, then the **browser check on a sample** (T-5884,
  `pack_gate.browser_sample`, from the pack headers): about a tenth of the gate's rows (`BROWSER_SAMPLE`), at least 1
  and at most 1 + a tenth, besides every row whose browser check failed in an earlier run's results, which is always
  checked (Anita 12-08); the special rows first in this order (the most people, T-2040; a row of a country with no
  other registered zone; a row with 1% or more of its people off its first land part, the pack's `parts`), then rows in an order seeded by the batch id, so a rerun of a
  batch picks the same; the cap counts the other rows only. A sampled row whose figures fail (it parks on them) gives its
  place to the next row that reads. The gate log names the picks and why; every other row's browser check SKIPs "not sampled".
  Of about 690 browser results to 12-08 three failed: Sainshand twice (no school trips on its made-up line, relaxed)
  and a dead Vite. The figure checks keep the one test of the row's own that it caught pack-wide,
  `every_purpose_trips` (social, medical and every other purpose with sites have outings, no browser);
  Sainshand's school_rate 0.21 passes it, as a purpose missing from the line alone only a solve on the line shows.
  The sampled rows split in plan order over
  three browser sessions at once (T-928, T-965; `city-browser.mjs` with `ROWS`, 8 zones a page
  load, a 180 s solve wait). A new game has 600 seconds to open (`TW_READY_MS` overrides in
  milliseconds). An opening timeout fails the row on the first try. Page crashes and waits
  that time out after opening get one retry on a fresh page. A zone over 20M people gets a
  session of its own (`pack_gate.BIG_ZONE_PEOPLE`) because removing Jakarta's test line for the
  next zone crashed its page out of memory, and Playwright's waits on a crashed page never end
  (T-2040). The new game logs progress every minute while opening. The gate stops a session
  whose log has not grown for 10 minutes (`BROWSER_STALL_S`).
  Its stuck zone is tried once alone (failed if it sticks alone too) and its later zones go on in a
  fresh session. **In chunks** (T-1978): while the region builds, its built rows are gated whenever
  `GATE_CHUNK` (10, `TW_GATE_CHUNK`, at least 1) wait, capped at `GATE_CHUNK` rows per chunk even
  after builds end (T-5932), each chunk with its own
  snapshot, register and Vite on the run's one app copy (logs `region<k>.<n>.*`, the first `region<k>.*`), one chunk at a
  time (a rerun of 100 already-built rows therefore pays about 10 Vite starts and snapshots instead of 1, roughly 2
  minutes each, buying the bounded fault). A pack that ships stays registered and its row is `gated` from that moment
  (T-5883), with its verdict's time (`run.gated`) and the sha256 of its `.json` and `.bin` (`run.gate_sha`, as merge_cells
  stamps them): whatever ends the run after (a stop, ctrl-c, a run fault, a solve fault), it is not gated again unless
  those files change. Because `pack_gate` writes verdict files only at the end (after the `other_packs_changed` check), a
  gate fault costs its chunk (at most `GATE_CHUNK` rows); earlier chunks stay `gated`, and if a process dies during the
  verdict write loop any complete verdict file already written is still applied while the rest stay `built` (T-5932). A
  Vite or port failure before verdicts unregisters the chunk and faults with a report. Each result json carries `seconds` (each check's, the browser check's and the rates' a share of
  their one run), and the gate's log ends with `seconds by check:`, the totals slowest first. One that parks is taken out again
  with its market pack, its market place left unused (place ids are positions), and its failing
  checks are its reason. Whenever the runner takes packs out of the registry, every registered
  market pack still naming their places is rewritten, however far away (`market_zones.py <ids>`,
  T-1743, T-1986; reading all 2,000 market packs takes about 30 s), or the next `market_pack`
  refuses them. That heal runs after the registry lock is let go, so `market_zones.py` itself also adds every
  zone naming a place no registered zone holds to the zones it rewrites, under the lock (T-2776, a scan of
  about 9 s): a register racing another region's unregister no longer parks. **One app a run** (T-2298, T-5885): the browser
  check serves a copy of app/ made once, at the run's start (`world_run.freeze_app`, `simbin.freeze_app`, after `freeze_sim`; it waits then, and only
  then, while a landing merges or a WASM rebuild after a sim/ landing is under way, T-4571, T-4881), a temp folder copying
  `app/` (65 MB, no `node_modules` or `dist`) and `sim/save-levels/`, with `node_modules` and every other top-level folder
  (`simbin.beside`, T-5711; the sim copy links the same way) as junctions, so `data/packs` is the live one; removed when the
  run ends. Before each chunk's Vite starts, `start_vite` copies the zones' game json (`freeze.GAME`: the registry the chunk
  just registered into, the market rows, zone names and aliases) into the copy, under the `registry` lock a register or
  unregister writes them under (other json stays frozen with the app code that reads it), since the app imports
  registry.json and a Vite reads it once. So no landing mid-run changes the page and no gate waits for one; a landing
  reaches the next run. An import that Vite cannot resolve stops the gate at once as a run fault, the rows staying built.
  Not a `vite build`: a build bundles registry.json (`cities.ts`, `saveFile.ts` import it) and copies only the registry's packs
  into `dist/packs`, so it could not see a chunk's new packs (notes/T-5884.md).
  **When the browser check breaks** (T-2399): after the first 3 sampled rows (of more than 3) have failed the same way with none
  passing (`pack_gate.BROWSER_SAME_FAIL`; the same way is the failed checks and the error's first line, ids and numbers
  taken out), the rest of the chunk's sample is not run; and 3 or more sampled rows all failing one way is a run fault, not
  parks: the rows stay `built`. Sampled rows all failing one way, 1 or 2 of them too, have the same check run on `mcu`, already
  shipped (`pack_gate.CONTROL_ZONE`, `GATE_CONTROL_ZONE`; T-5708): if it fails too, the gate ends with no verdict, a
  run fault; if it passes, 1 or 2 rows park. `checks/smoke.mjs` runs the same check on one small zone (`mcu`, Macau;
  `SMOKE_ZONE`, `SMOKE_NO_ZONE`; `pack_gate.py <id> --browser-only` by hand, BASE the Vite), so run smoke after an app change.

### Joint gravity, freeze and clean up

- **Joint gravity** runs once after the last region of a rebuild, or on its own with `solve`.
  A stop or fault leaves gated rows registered. A retry skips their gate while `gate_sha` matches
  the pack's `.json` and `.bin`. Otherwise the row leaves the registry and goes back to `built`.
  Use `build` or `rebuild` to gate it again. A rebuild restores a missing registry entry for a
  gated row along with its market pack (a register failure there is
  a run fault, the rows staying gated; so is a solve whose max column error is still over `intercity.SETTLED` at its
  step cap, after 20 steps without gain, or out of time, the stage dropped before anything merges,
  T-5913; intercity itself writes no pack,
  commutes or report from an unsettled solve). A unit's successful solve and re-gate stamps `gate_sha` again on every gated
  member. A pack with no country in its header (tor, lon, par, sao) takes the registry's
  `country`. Each solve unit a gated pack joined is solved once. A unit covers one country's part
  of a group, or one solve region in countries such as China, India and Indonesia. Neighbours
  within 150 km take part with their factors held fixed (docs/zones.md 4). Before the snapshot,
  the runner brings members to their work-from-home share, with the farm and family share where
  `borders.json` lists the country (T-6307, T-7041: `work_from_home.py`, one step per member
  that differs, none for a member at its share, never a `--fixed` pack: a res-9 member through `merge_cells --through`
  since the merge counts commuters, the others where they are; it scales both commute ends by (1 - share) / (1 - the
  pack's stored share), so with one share in a country the solve that follows is the old one x (1 - share)).
  It then takes the pre-solve rates. For proxy members whose jobs source lacks the density rule
  (country-data.md, Jobs), `tier0 --jobs` rebuilds jobs from the signals or the building tiles and job-place
  list, keeping residents, total jobs, home commuters and guest countries' jobs. It updates commuting
  jobs, errands and leisure. Each signal goes to its own cell, its parent or the nearest cell in its
  gravity zone. Members with a fine copy are restored before this step and merged again with
  `--unsolved` before the snapshot. That merge checks structure while the gravity still has the old balance.
  After the snapshot, the runner restores members with a res-9 copy to res-9 and merges them again after the solve.
  Members without a copy take part on their merged packs.
  The solve uses `intercity.py --solve <members> --fixed <neighbours> --name <unit>` on every core of
  `--jobs`, with four times the step's time limit for a unit of over 100 packs, until its max column error is
  under `SETTLED`. The second gate (`pack_gate.py --joint`) checks proxy jobs in the busiest cell
  (total and relative to pack size) and the busiest zone's share, plus `read_pack` (its gravity check
  included), `joint_borders`, `mean_commute_km`, the rates (`school_rate`, `university_rate`, `every_purpose_trips`: a solve rewrites
  the `everyday_kept_*` arrays they read), every other pack against the snapshot taken before the
  solve (computed once for the gate: any change ends the gate with no verdict, a run fault), and each member against it too, only its gravity allowed to change (`own_pack_unchanged`). The
  checks of a pack's own build (water, stations, people, routes, schools, hospitals, OSM signals)
  are not run again: the pack is held unchanged, and they read files beside it that may be newer than
  its build (a water cache rebuilt since failed Kuala Terengganu, T-3656). The browser check is not part of it. The rates run on
  the program the run built, before the solve too: a rate already outside its range then is a WARN, only a
  rate the solve pushed out FAILs (`TW_TRIP_BANDS_EXE`; `solve` and `rebuild` build it before taking the packs lock, a failed build leaves
  them SKIP with the reason, never a build per gate). A member missing from the snapshot gets the whole gate. A non-zero exit of
  `merge_cells` or `intercity` (or the snapshot or pre-solve `pack_gate rates`) is a run fault (the stage dropped, every new pack left gated). A re-gate FAIL drops
  the stage. If only new members fail, those park and the others stay gated. If an older member fails,
  every new member stays gated and the report records a problem. Other units can proceed. A unit's fixed list is
  cut to the packs registered when that unit runs, so a unit that parked earlier takes no later
  unit with it, and the market step leaves out commutes naming packs that left (T-997). Then `register.py
  <shipped and changed> --market --trips` (its zone files over `--jobs` processes when market_zones pools, and the local trips in chunks over `--jobs` processes) (or `market_zones.py --rows`
  when only parks happened). That step's time limit is 1800 s plus 2 s per registered zone, since the local trips
  run over every registered zone whatever the ids (3,545 zones took 26 minutes on a busy machine, T-2595); a hung
  step is told by the quiet-log stack dump, not the limit. After a market step that did not fail, `market_drives.py
  build --jobs N` (T-2054; log `join.drives.log`) routes the drives of the places it added or moved over the rows
  it wrote. Its limit is 3600 s plus 20 s per place solved, counting every registered zone when the solve has no
  ids. Searches are cached in `data/built/market_drives/sources/`. With the same recipe
  and zone count, the place and all its zone centres keep their stored coordinates if every move is under 1 km.
  Road detours can therefore start up to 1 km away. Each comparison uses the stored points so small moves add up.
  New or changed zones also affect partners within 400 km.
  When any cached search is of an older recipe (a routing or ferry change re-searches every place, hours), the step
  stops at once and says so instead of spending its limit (T-5708): the full rebuild is its own queue job. A failure is a report problem that parks nothing and does not stop the freeze: the old table stays, and a zone missing
  from it takes the drive rule. Then `@corridors` (T-4199, `tools/corridor_file.mjs`; log `join.corridors.log`, about
  10 s) makes the market's corridor file for the rows and drives now; a failure is a report problem, and loads work the
  corridors out themselves until a demand WASM build makes it. Once it is made, `zones.py --inter` (T-3077; log
  `join.inter.log`, about 20 s) reads it and every registered zone's market file for the registry's `interTrips` (zones.md 6), under the `registry`
  lock. It covers the whole world each time, since a rebuilt zone moves its neighbours' figures. A failure of either step
  is a report problem and the old figures stay; a zone with none is shown as the market's result has it. A new zone needs no terrain step: track is priced from the world's terrain blocks
  (`data/terrain-world-v2/`, T-2901), which hold all land, and its build takes the drives' hill shares from them. Once those
  blocks are made anew, run `routes.py --stage hills` (shipped packs and their market files; it does not start while a run is
  live). It leaves rows not shipped yet and names them: run it again once they ship, until it names none, before the freeze
  of the bus update. Then a check that every file `vite.config.ts` copies into a
  production build exists for each shipped pack (it copies the registry's packs, so nothing more
  needs listing). Then `realms.py` assigns each zone's realm and writes `data/packs/realms.geojson` (T-975).
  It reuses land in `data/work/shape_cache/realm_land.pkl` until the realm list, land sources or code change
  (T-6502, estimated 35 seconds with land kept, about two minutes from scratch). A zone without a realm always shows.
  Next `zone_outlines.py` writes `data/packs/outlines.json`, the coarse outline of every registered zone with the sea
  off its coast and the realms' clear shapes for the map's shade (T-5907), and splits it by the newly assigned
  realms (T-800, T-1145). It uses the run's `--jobs` and keeps sea work in `data/work/zone_outlines_cache` (T-1977,
  about two minutes when a few zones changed). It writes nothing when a clear shape is invalid, and an app build
  stops on an `outlines.json` without them (the game takes such a file as missing: every zone shows, with no realm shade). A new zone without an outline waits for its pack to load.
  For hairline spikes in boundaries run `boundary_spikes.py scan` (T-4722). Then `zone_aliases.py` rewrites
  `app/src/game/zone-aliases.json`, the search aliases of every zone (T-836, seconds; until it has run, the new zones are found by their own name only),
  and `zone-shown.json`, the everyday names of zones whose registry name isn't one (T-8027; until then they show the registry's), then
  `place_index.py` rewrites `data/packs/place-index/`, the world name index the search box finds far
  towns with (T-4004, about 2 minutes; until it has run, the new zones' towns are found only near them).
  A failure of any of these four (T-7660) is a report problem naming the command that runs it again: the later ones still
  run and the freeze goes on with the old files, so freeze again after the rerun. After rerunning `realms.py`, rerun
  `zone_outlines.py` too.
  Status `shipped`; a shipped row's build hand-offs (`data/work/<id>.cells.*`, `walk_zone.u8*`) are deleted
  then, since nothing reads them after (T-2554).
- **A joint solve runs in a stage** (T-5933, `pipeline/solve_stage.py`): the share update, pre-solve rates, jobs update, snapshot, `merge_cells
  --undo`, `intercity --solve`, the merge and the re-gate all run in `data/built/solve/<unit>/tree/` (TW_RUN_ROOT), a
  hard link of every file in `data/packs`, `data/work`, `data/built/res9`, `data/built/pairs` and the `*.json` of `app/src/game` and
  `pipeline`. Every writer replaces a file, never writes it in place, so the live files stay as they were until the
  re-gate passes; then the files the solve replaced, added or removed (by file id against the links' manifest) are
  swapped in, and the tree goes. A fault, a FAIL or a kill before the swap changes nothing live. If another writer
  changed one of those live files since, nothing goes live and the stage is dropped: a fresh solve's run faults and
  the next run solves again, a kept stage's is solved again at once. A swap cut short (its stage left "passed") is
  finished by the next run if the fixed packs and hand inputs still match. Otherwise the unit is solved again.
- **A unit solved before a fault is kept** (T-5890, T-5933). The stage records its members, fixed packs, progress and
  SHA-256 hashes of the packs and three hand inputs (`borders.json`, `border_pairs.json`, `net_commuting.json`).
  Reuse requires unchanged hand inputs. A retry re-gates a solved stage if its live packs still match. Once the
  stage passes, only fixed packs must match because the swap may have started. A retry of the same job
  skips a swapped unit while its packs match and includes it in the market step. The job drops its
  stages after success without a fit hold. The solve's code isn't recorded,
  so a fix landed between a fault and the rerun keeps the units solved before it; deleting `data/built/solve/` solves them all.
- **Solve cost** (T-2702): a batch solves each affected unit in full,
  so 4 rebuilt rows in Mexico cost all Mexico's solve (55 min of the 460 min of that
  solve). Batch small fixes in a big country with its next rebuild.
- **Start tiers** (T-3619): the solve does not rescore starts, and a start missing from `app/src/game/start-difficulty.json`
  shows as hard. After a solve, `venv\Scripts\python.exe trainworld\pipeline\start_difficulty.py --fresh --jobs N`
  (claim N cores; docs/zones.md "Start tiers"). Both `start_difficulty.py` and `zone_successors.py` write working game
  files (`freeze.GAME`); their output reaches master at the next freeze + sync (or run them as a rebuild-queue job that
  freezes). Before a release that carries new world data, also run `pipeline\big_regions.py` (after
  `zone_successors.py`): regions that have grown past 10M or 30M trips a day join `big-regions.json`, committed by
  hand so one freeze's bad figure can't make a region big for good.

#### Freeze, run commit and clean up

- **Run commit** (T-4760, T-5896, T-5897, T-5898): one writer for master's world game json (`freeze.GAME`:
  `registry.json`, `market-rows.json`, `zone-aliases.json`, `zone-names.json`, `zone-shown.json`, `attractions.json`, `country-arcs.json`,
  `local-splits.json`, `realms.json`,
  `start-difficulty.json`, `zone-successors.json`). Master's copy of each file changes only from
  a freeze's own copies, via `run_commit.sync` (`python -I pipeline/run_commit.py sync [label] [--freeze STAMP] [--root
  DIR] [--force] [--dry]`): it picks the newest passing freeze (noting any unverified newer ones it skipped; `--freeze`
  or `--force` overrides), hashes `data/frozen/<stamp>/game/*` into git, writes a tree from HEAD in a temporary index,
  commits, moves master by compare-and-swap under `data/work/landing.lock` (retrying on a racing hand commit and waiting
  up to 30 minutes for a live landing), and resets only those paths in the main index (`git reset -q HEAD --`) without
  touching the working tree. It is idempotent (healing any stale staged index entries on no-op calls, unless a merge,
  cherry-pick or revert is in progress), writes `pipeline/zones_shipped.json` in the same commit, and refuses forced
  freezes (`dropped`, `missing`, `unchecked`, `forced_live`, `pack_mismatch`), lost zones, or freezes whose manifest
  `pack_fit` is false unless `--force`.
  A solve or rebuild freezes first, then syncs. At report end (`write_report`), and at the end of a
  clean rebuild-queue job (`tools/rebuildq.py`, after its freeze; a refused freeze marks the job `not frozen`), `run_commit.commit` commits only dirty pipeline files (`PIPELINE_OUTPUTS`:
  `pipeline/world_plan.json`, `pipeline/zones_shipped.json`, `tools/fitboard/fit.json`) from working copies and runs
  `sync` (which does nothing if no new passing freeze exists). A run that stops, faults, parks out, skips its freeze, or
  only runs the build phase commits pipeline files alone. The working tree keeps its live game
  json as scratch for the next run. A merge window or skipped freeze records a report note. Landings (`agent-tree.mjs`)
  refuse direct edits to `freeze.GAME` files, naming the pipeline / rebuild-queue route; any stray hand commit is
  overwritten by the next sync. A `--root` scratch run never commits. A failed rebuild-queue job commits nothing.
- **Test pages in agent trees** use the newest complete freeze whose `game/registry.json` and
  `game/market-rows.json` both match the tree's files byte for byte. Without one, the main working
  copy's `data/packs` qualifies only if both files match and no world run or packs or registry writer
  is active at startup. Otherwise startup stops. Rebase the tree or point `TW_PACKS` at a chosen
  freeze's `packs` folder. The gate's `TW_APP_DIR` copy keeps its own data. Restart Vite after
  changing either file.
- **Freeze** (T-928, T-5897): a solve with no market failure and no other run live ends with
  `pipeline/freeze.py`, which hard-links every file a production build copies from data/packs (the routed drives' table
  included, T-2054), and copies every `freeze.GAME` file but `country-arcs.json`, which it makes from the frozen registry, market rows and
  outlines and from `data/built/hotels/rooms.json.gz` (`pipeline/country_arcs.py`; none for a world of one country, and no regions map
  without the hotel file), and the shares in `attractions.json`, which it works out again from the frozen packs
  (`pipeline/attraction_shares.py`) and puts in the checkout's copy too (with `--force`, without the zones that lack a file), into
  `data/frozen/<stamp>/` (hard links), checks that the frozen game json fits its own packs and `market-drives.bin`
  (`pack_integrity.check`, recording `pack_fit` in `manifest.json` and refusing mismatches unless `--force`), then syncs
  master's game json from that freeze (`run_commit.sync`). A publish during a later
  batch builds on it (`freeze.py build`, then `tools/deploy.py --dist`), so it never waits for one.
  Rotation keeps the newest three, the newest publishable freeze, any marked kept (`freeze.py keep`) and the
  published freezes shown by `freeze.py list`. After uploading data from a freeze, deploy records the prefix in its
  manifest's `uploaded` list (`freeze.py uploaded <stamp> <prefix>` for earlier uploads). A freeze stays published
  while the committed live or beta page in the website clone names its prefix in `tw-data`. If neither page can
  be read, rotation keeps every freeze with a recorded upload. Dated prefixes sort newest first, including a
  single optional lowercase letter for later uploads that day. Other prefixes sort last. Reusing data leaves the
  upload record alone. Published freezes retain older pack files as the working packs are replaced.

  Each freeze compares its zones with the newest published data. If that prefix has no freeze, the report
  warns before using the next available channel or says why there is no comparison. The freeze line and
  manifest record the result. `freeze.py list` shows the count that moved. Before publishing, run
  `python -I pipeline/freeze.py moved [stamp]` to refresh the comparison (default newest freeze).
  When zones moved, appeared or retired, the line points to the freeze's `moved.md`, grouped by country.
  A move is a change of more than 20% in people, jobs, daily trips within the zone or trips to other zones
  (near trips and commutes out, plus commutes in). Zero to nonzero counts. Missing figures do not.
  Old zones that share a successor in the new freeze count together. A comparison failure leaves the
  freeze usable and reports the error.

  Every zone id ever shipped (`zones_shipped.json` and the newest freeze's registry with its carried zones:
  `freeze.baseline`) that the working registry lacks is followed through `zone-successors.json` (`freeze.classify`,
  T-5705): ending at a registered zone or an entry of none it is resolved; ending at a plan row being rebuilt (units,
  not shipped) it is pending; else (a shipped row the registry lacks, no row and no entry, a loop) it is lost. A freeze
  refuses lost ids (if dropping a zone is intended, run `pipeline/zone_successors.py` first). A freeze
  carries pending ones (T-5705 S3): it stays the working state, so its game json is still the commit's and 8800 moves,
  and beside it `carried/` holds each pending zone's five files, hard-linked from the newest freeze holding them (its
  `packs/` or `carried/`; a link outlives that freeze's rotation), and `carried/entries.json` its registry, market-row, name and
  alias entries; the manifest's `carried` names them (name, country, status, `since` first carried, `files` false for
  an id in no freeze before, kept as a record only). Nothing carried enters a build. The freeze line and `freeze.py
  list` say "carried N (oldest D days)"; `freeze.py shipped` lists pending and lost ids.
  A publish build and `snap8800` with a named freeze refuse a freeze registry that lacks a zone the commit's registry
  ships and its `zone-successors.json` does not name (T-4767). `freeze.py --force` freezes past lost ids and missing
  files. A publish build has no override.
  Only a publishable freeze ships (T-5705 A1: manifest `publishable`, `freeze.publishable_at`): judged as of when it was
  made, one lacking no zone once shipped (its manifest records `carried`, `dropped` by `--force` and `unchecked`; a freeze
  older than that record is classified against the last commit before it), lacking no file and holding the drives
  table. A zone shipped after a freeze is not held against it. Publish builds and `tools/deploy.py` preflight refuse any other,
  naming its zones ("Tashkent and 35 more in UZ are being rebuilt"); deploy also refuses a build on live data/packs
  whose registry lacks a pending or lost zone, a build whose freeze has rotated out, and with `--skip-data` an R2
  version without market-drives.bin. `freeze.py list` shows which freezes are publishable.
  For local comparisons, `freeze.py build <stamp> --check` skips the publishability and missing-zone checks.
  It still verifies the freeze and builds corridors, links packs into `artifacts/trainworld/riders/<stamp>/dist`
  by default and marks `frozen.json` with `"check": true`. Deploy refuses every such build.
- **Clean up** (T-5888): a run's downloads stay until its rows are done, so a run stopped or faulted, and the next
  run, read them again instead of downloading (Russia's extracts take about 25 minutes). At the end of
  a batch, the `.osm.pbf` files and the OSM caches runs made (`made.json`) of each extract no row asked of it may still
  build from go (`osm_sweep.finished`), unless a rebuild-queue job yet to end clean (not a solve, which
  reads no extract) names a row using it, a row using it is claimed by another live run, or a run holds it; each is judged again holding its extract
  lock, so no run starts reading it meanwhile. A `--root` scratch run never deletes an extract a row of the real plan
  uses. The small `.admin.fgb` stays. A row may still build when it is planned, its pack is missing, or its build inputs changed
  since it was built (`gate_record.needs_build`); a gated row waiting for the solve, a held and a shipped one may not.
- **The 15 GB cap** (Anita 12-08 at 10 GB, raised 12-10): the OSM downloads kept in `data/raw/osm` (every extract's
  `.osm.pbf` and caches together) never come to more than `osm_sweep.KEEP_MAX`, 15 GB; there is no flag past it. Before anything is
  downloaded, reset or backed up, a run adds up what is on disk now and, for each extract it reads (its rows to build)
  and each one another live run's claimed rows still read, the size it will have: as on disk when every cache is there,
  else its `.osm.pbf` (on disk, else Geofabrik's size from a HEAD, nothing downloaded) times 2.2 (`CACHE_RATIO`: the
  caches are 1.2 times the `.osm.pbf`, Russia's measured 1.18). Over the cap, or a size Geofabrik did not give, it
  exits `refused, nothing changed`, naming each extract and its size and the other extracts' total, and says to split
  the run into regions with fewer extracts. Russia's ten extracts come to 9.3 GB,
  so a whole Russia run fits only with under 5.7 GB of other extracts on disk.
  At a batch's end `pipeline/osm_sweep.py` (by hand `python -I`, with `--dry-run` to preview) also deletes the downloads
  that were there before (`.osm.pbf` and every cache) of each extract no plan row may still build from, one no row uses
  included, unless a queued job other than a solve names a row using it, a live run claims one, or a run holds it. An unresolved selection
  keeps all downloads. It judges each again holding its extract lock, as the clean-up does (`osm_sweep.take`).
  The current `REBUILDQ_JOB` does not count. `.admin.fgb` stays.
  A later rebuild downloads the extract again (`downloads()`).

### Commute fit board

[Commute fit board](http://localhost:8800/twfit/) compares trips per person per average day, the share
over 10 km and daily commuters between zones per 100 residents. Only figures covering the measured
area can hold a country. England uses the English part of the England and Wales census.
City surveys appear as lighter dots for comparison. Each number without its own area-wide figure
uses its region's fixed range in `pipeline/fit_ranges.json`.
Where no regional range exists, the five European surveys supply the worldwide ranges
of 1.93–3.13 trips and 22–28% over 10 km. Countries with multiple zones and no
cross-zone census figure use 0.6–10 commuters per 100, or 1.9–11.1 in Europe.
Change these only with Anita's approval.
A number misses when the game is more than 40% below the low end or above the high end.
A two-sided figure sets both ends. An upward triangle sets only the low end (South Africa's
reported daily trips). A downward triangle sets only the high end (Indonesia's cross-district
commuters). Inside either limit the table shows “In range”. One pack has no
between-zone comparison. A first measurement before the switch sets the baseline. A new miss keeps the previous
accepted figures until a clean measure or Anita's yes. A failed refresh needs a successful retry.

From trainworld, run `python pipeline/fit_board.py measure JP` for live packs. Add
`--root <solve folder> --label "no cut"` to record a candidate at its packs' reach. Candidates
at different reaches coexist. The page compares only the candidate matching the current reach
in `pipeline/borders.json`. With archived `--bands`, the board assumes the chosen reach because
the headers belong to the live packs.
A candidate never changes the accepted figures. After Anita approves a live miss, run
`python pipeline/fit_board.py yes JP` with the country's two-letter code. These commands update
`tools/fitboard/fit.json`. Approval makes a new freeze when no run is live and the packs lock
is free. Otherwise the next freeze includes it.

The first measurement on no cut must pass every bar, even if the country just joined the
board or already missed that bar. An applicable figure without a reference or range
needs approval. A zero reference makes that comparison unavailable. Other numbers still count.
For a country without a two-sided daily trips figure covering the measured area, a change of more
than 40% in any applicable figure since the last manual yes holds it again. A rise
from zero counts. Clean measurements leave that manual comparison in place. The table
names the figures that moved past the threshold, even when they remain inside a range.

The most recently measured or approved countries come first. Countries without a reach
of their own show “10 km, default” as the no-cut target. Change compares the game with
the last successful measurement on different packs, or a separate candidate with the live game.
The board shows the survey or census ratio to two decimals and checks the full value.
A game point can appear without a survey. Hover over a point for the country and value.
A missing income figure only excludes it from the income plot. A single-zone country
stays out of the cross-zone plot.

Under the packs lock, each solve, light pass or queue writer records the registered packs
in every registered country's measured area, including countries new to the board.
Before releasing the lock it measures countries where
a pack appeared or disappeared or a header, binary or market file changed size or modification
time. This happens before deciding whether to freeze, even with another run live. A Scottish
pack is outside England's measure. A rewrite of an English market file counts for England.

A job waits in `fit held` for any of those countries still held, even if the hold predates
the job. Unrelated jobs can finish. Once its countries clear, dependent jobs can start and
the next queue sweep records completion and applies normal backup pruning.

A freeze refreshes other stale measures and records every hold in `fit_held`. A run does that refresh
in a fit board step of its own (`fit_board.py refresh`) just before its freeze step, so the freeze's
30-minute limit holds however many countries a market change left stale. trip_bands counts a
country's packs on the step's cores (`OMP_NUM_THREADS`), and the measure prints a progress line
each minute: the country, n of m, time so far. A forced freeze
during a live run uses the board as it stands. A held freeze allows commits and local previews
but can never be published.

### Riders on real networks

Before publishing a re-solve, compare the newest freeze with the published one from the main maps tree.
Allow about 45 minutes on four cores.

```
venv\Scripts\python.exe -I trainworld/tools/release/riders_check.py [<new stamp>] [--against <old stamp>] [--saves ber,tallinn=<path>] [--max 6] [--keep-dists]
```

The check imports the old freeze's largest real starts in countries with changed zones, plus any named
saves, into two builds of the same .tw-snap commit with three demand workers. Use `--max 0` for named
saves alone. Read daily rail trips, the ten biggest line changes per save and lines with riders on only
one side in `artifacts/trainworld/review/riders-<new stamp>.md`. The bench records stay in
`artifacts/trainworld/perfbench/runs/`. Both builds are removed unless you pass `--keep-dists`.

### The light pass (T-3244)

A demand change that needs no extract read and no joint solve (education, airports, the everyday kernel's
inputs, the market's normalisers) reaches every shipped tier 0 pack through `pipeline/light_pass.py`, not a
world run: the res-9 copies hold the joint solve's result and a merge keeps every zone's sums. From the maps
root (its gate's rates program builds from sim/ once at its start; no sim/ landings while it starts):

    venv\Scripts\python.exe -I trainworld\pipeline\world_run.py step light_pass run --jobs 10

Detached, as any data run. It holds the `packs` lock throughout (no world_run gate or solve starts), claims
its cores in cores.py, and makes a hard-link backup of data/packs and data/built/res9 into
`data/work/pre-T3244/`. Then `wikidata_prefill.py` reads registered packs' education caches and airport
audits, queries Wikidata 200 ids at a time and builds the world table for sharing student counts
(`campus_pools.py build`, T-3273). It lists packs missing education caches and skips them in the table.
Every build with an extract fills its cache, including hand packs. Next comes `merge_cells --through` with
`--keep-going`, "tier0 {id} --education --airports" on the packs whose airport audit names an airport and
"--education" on the rest (`--airports-only` runs "tier0 {id} --airports" on the first alone or every
zone named by `--ids` even without an airport audit. `--with lon,seo,sha` adds
hand-made tier 0 packs; `--through "tier0 {id} --everyday"` runs that step on every pack instead, the everyday destinations
alone; `--backup NAME` backs up into `data/work/NAME/`); `cross_everyday --group auto`; `market_zones --full --workers N`
(`--ids` selects regions for `cross`, then `market` includes the named zones and all registered
members of each pair file whose solved list includes one of them). The gate keeps the named zones. Next come every zone's
`localTrips`, then `@corridors` and `zones.py --inter` as in a solve's join (a failure prints a PROBLEM line and the pass goes on); the figures gate (`pack_gate.py --no-browser`) in N processes; `t2213_packs_load.py` against
the baseline; `freeze.py`. Logs and times in `../artifacts/trainworld/light_pass/<batch>/`. A pack whose
step failed stays res-9 in data/packs (or stays merged if `--undo` did not run) and the run stops after that step, listing the failed plan ids (`failed.txt`):
rerun with the two printed commands. `plan` prints the id lists and writes nothing.
Hand packs (the US metros, lon, par, tor, sao, the Japan metros) are not plan rows and are left as they are.

Only `tier0 {id} --airports`, `tier0 {id} --universities` and `enrich_medical {id}` may update
a merged pack without a fine copy. Each replaces one destination array. With a copy, undo the
merge, run the step and merge again. Before backup a named pass with `through` checks the packs,
copies and outlines, education and IPEDS inputs or medical and hospital building caches as needed.
It lists all blocked zones and stops. Unnamed passes count packs omitted for lack of a fine copy.
Steps after `through` need no fine copy, including on restart.

The standalone medical and tier0 education, university and airport steps read `data/packs/<id>.boundary.geojson`
once between them. They never build or write an outline or download inputs. They can still extract
terminals from local data and write the pack and each step's audit. Education runs first and its
changes remain if airports stops. Restore a missing shipped outline from backup. For a missing
download, check the reported file and source, get approval, then run the printed preparation command
separately in the pipeline environment before retrying. Size is unknown offline. A missing OSM
education cache needs a build with the zone's extract.

### Status, stopping and faults

- **Status** is each row's `status` in `pipeline/world_plan.json` (`planned`, `built`, `gated`,
  `shipped`, `parked`), recording only the furthest stage whose output is stored; `parked` is set only by a
  gate or re-gate FAIL on the row's own checks (T-5930). A run-step failure (extract download/read, build step,
  missing output file) is recorded on `run.failed` (stage, reason, `ran_on`) without changing `status`, or
  raised as a run fault. The `run` record also holds batch, seconds a step, gate warnings, a parked row's
  reason, and the claiming run while one runs it (`claim`). A
  batch's report (shipped, parked with reasons, warnings, times for preparation and each region's
  builds, gate and `gate_after_builds`, the gate's wall after its builds) and every log go to
  `../artifacts/trainworld/world_run/<batch>/`.
- **Stopping a batch or queue job**. Run `world_run.py stop <batch-or-job-id>` using the id from
  `world_run.py status` or `rebuildq.py status`. For a scratch batch include its `--root <tree>`.
  A queued batch stops its job. The current work finishes before the next region, gate chunk,
  solve unit or fit country. A stopped run skips the remaining freeze and exits 4. The request
  belongs to that attempt. Ctrl-c also stops a run. The old `data/work/world_run/STOP` applies
  to all runs until removed.
  If a step is stuck or the command has no stop checks, add `--now` to end the recorded Python
  process and its descendants on Windows. Check partial writes before retrying.
  Rows a gate shipped stay
  `gated` and registered (T-5883); the next run takes up `built` rows without rebuilding them (first taking out
  of the registry any registered with no ship verdict: a run that died mid-gate) and gated ones straight to its
  solve. The run ends by printing `status`.
- **Run faults** stop the run and park nothing for them (T-764, T-773, T-5050, T-5930): a `TW_SIM_DIR` (or frozen) copy whose
  `data/packs` or `app/src/game/registry.json` beside it is not this tree's (a missing `data` or
  `app` junction is made again to this tree's and named in the report's notes, T-779; checked
  at the start, before and after each gate, and before each joint solve), a Cargo/rustc compile error in any step
  (`build_everyday`, a row build, `register`, a joint solve or the market step; T-5050), a gate snapshot or `register`
  failure, `@groups` failure, a non-zero exit of `merge_cells`, `intercity` or pre-solve `pack_gate rates` during a solve,
  a registered pack outside the gate changing since its snapshot (`other_packs_unchanged`, checked once for the
  gate), a gate or re-gate that leaves a row with no result file (the gate itself died; a pack's own error is a FAIL in its
  result), and a browser check that failed the same way on 3 or more rows of a chunk. The rows of the chunk at fault
  stay `built`, rows gated before it stay `gated` and registered, the run's downloads stay on disk and a joint group's
  live packs are as they were (a solve that finished is kept in its stage); fix the fault and run again. The
  runner exits with code 2 and the report's `fault` says what happened.
- **Completion** (T-5736). Every selected place counts, including skipped rows. A `build` succeeds
  at `gated` or `shipped`. A `solve` or `rebuild` requires `shipped`. A fit hold alone exits 0 and
  names the held countries. A short row or a report problem exits 1, except that a short row with a
  backup exits 3 and prints the undo command. Problems include failed market updates, routed drives,
  corridor files, commits, freezes, discarded solves and three rows parking for the same reason. What does not
  leave the asked work undone is a note (`note:` lines: a sim copy unlike HEAD, a junction made again, country inputs
  not fetched, and a freeze carrying zones being rebuilt,
  parked or planned: "frozen, carried N (oldest D days)"; a row of the run's own left unshipped is caught as a row
  asked for). `checks/pack_gate.py <ids>`
  likewise exits 1 when a pack parks.
- **A scratch tree** (`--root data/work/<task>/trainworld`, with `data/raw` a junction to this
  tree's, `sim/` a copy, a registry, the world plan, `borders.json`,
  and the shared inputs: data/built's `world_field.*`, data/work's `outside.json`, `tiger_counties_simple.json`)
  takes every step's paths into `data/packs`, `data/work`, `data/built/res9`, `data/built/pairs` (its own, made on use),
  `app/` and the plan instead; the browser check is off there. Remove the junction (`rmdir`) before deleting such a tree.

## The world plan

- **Which cities, and where their edges go: the world plan** (T-536, notes/T-535.md).
  `python pipeline/world_plan.py` writes `pipeline/world_plan.json`, one row per metro in build
  order with its units, origin, name, id, extracts, time zone and archetype (row extents are computed from the rows' units when read, `osm_units.row_extents`); `check` adds the eight-pack test and the next-50 picture.
  People are GHS-POP 2025 at 1 km, a pixel counted where its centre falls. The rule:
  - **Metros.** Outside Europe and the US, GHSL urban centres (UCDB R2024A) over 1M people; a
    centre's area is the centre, every functional urban area (GHS-FUA R2019A) it holds half the
    people of, and the FUA around its population-weighted centre; centres sharing a FUA are one
    metro. In Europe (geoBoundaries' continent: Russia in, Turkey out), FUAs over 1M instead; in
    the US too, planned alone from US counties only (`world_plan.py metros --countries US`,
    docs/zones.md 2). In countries with census totals (`world_plan.census_isos`), the 1M threshold
    is measured on the census-scaled population grid inside each centre or FUA rather than UCDB's
    satellite count, and `plan_zones` promotes any uncovered city whose free units hold 1M+ people
    to a metro row before zoning the rest (T-5058: Adana, like Konya and Gaziantep, has no 1.5M
    zone cap).
    A smaller urban centre outside every metro's area whose edge lies within 3 km of a metro's
    own centres (in Europe, the centres inside its FUA) joins the nearest such metro's area, since
    GHS-FUA gives a town grown up to a metro a FUA of its own (Ikorodu beside Lagos; T-556).
  - **Order.** The UK, then the rest of Europe, then everywhere else, each largest first. A
    rerun keeps each earlier row's order and id: a row inherits them from the previous plan's row
    it shares the most people with; rows with none follow the last. A row inheriting a `held` row's id
    stays held (T-774).
  - **Units.** NUTS-3 2024 in Europe, ITL3 in the UK, Census 2020 counties in the US and Puerto
    Rico; elsewhere geoBoundaries gbOpen at the finest
    of ADM2-4 where the median person's unit holds 20,000 people or more. Land of the country (Natural Earth) that no
    unit covers, from 5 km2, is split among the units within 100 m of it, each part to its nearest (T-6853: a coastal
    sliver past several units, Lebanon's from Tyre to Beirut). A first-level unit that
    level misses a tenth of the people of takes the finest level covering it (Moscow), decided on the units as the
    files draw them; a country with such a unit then has its land no unit covers added once, to the units taken
    together, so none of a neighbour's added land lies under it (T-5776: Uruguay's departments). A unit of the chosen level that
    the units taken leave half of is taken too (a coastal unit whose point lies outside the simplified first-level
    coast: Buenos Aires's comunas, T-2695). Units a file draws round its others (Egypt's "Zemam Out", each
    governorate's desert outside its farmland) are split among them, each piece within 40 km of one to the nearest,
    the desert beyond in no unit (`ABSORB`, T-2965). No
    geoBoundaries at all: the territory whole (Hong Kong, Macau). Zones take units on the de facto lines: a unit
    held by another side goes to it (`DE_FACTO_TAKE`, Crimea to Russia: the plan state keeps such units as drawn,
    under the file's country) or is left out (`LEFT_OUT`, occupied Ukraine; docs/zones.md 2). `world_plan.py
    --fresh` refuses to write a state that lacks a unit a `plan_units` country's rows hold (T-5776). The plan state's
    units are filled by the same rule and stamped with the `GB_CACHE` they were filled under; its readers refuse a
    state with another stamp, and `world_plan.py refill` fills it again after a bump (T-7282). A line drawn from a file (`LINES`: Israel and Palestine on COD-AB's Green Line, India and
    Bhutan on OSM's Nepal and Bhutan) bounds
    the built outlines themselves (`osm_units.line_cut`), since a build's outline is OSM's relations, not the extent.
  - **Extent.** A unit is in when half its people live in the metro's area, the larger share
    winning. A unit with half its people in an existing pack is taken, and an extent is cut along
    every existing pack and every earlier row, so nothing overlaps. A metro left with no unit takes
    the one at its area's densest free square km; one under 1M people after this is dropped, with
    its reason, in the file's `dropped` list.
  - **Over 40M people**, split along the coarsest admin level whose units fit, each piece grown
    by adjacency, the first from the unit group nearest the metro's densest square km, the rest
    from the most populous group left; a piece under 1M joins a touching piece it fits in, else is
    dropped.
  - **Name**: the centre's (or FUA's); a split piece or the rest of an existing pack's metro takes
    its largest second-level unit's name; a name not in Latin script falls to the next that is.
    **Id**: the first unused of the name's first three letters, then its first two with each later
    letter, then its first with any two later letters.
  - **Origin**: the densest 1 km of the extent. **Time zone** from the origin (timezonefinder),
    `utc_offset` its standard offset rounded down.
  - **Extracts** from Geofabrik's `index-v1.json`: from the continents down, the extract or set of
    children covering the outline with the least total area (US states against us-midwest; one
    smaller extract anywhere in the index, as Puerto Rico's, counts too); none inside another.
  - **Archetype**: the country's in the register (England's A only for English units), else D.


## A planned city

**A planned city** (a world plan row, T-537) has no hand-written entry: `build_city.py` adds every
`planned` row of `pipeline/world_plan.json` to `CITIES` through `pipeline/plan_config.py`
(`plan_config.py <id>` prints one), so `build_city.py <id>` builds it at tier 0 from global
sources. Each field comes from the row or a rule:

- **Outline**, `pipeline/osm_units.py`: each plan unit takes the OSM `boundary=administrative`
  relation (any admin level, from the row's extracts, cached in `data/raw/osm/<extract>.admin.fgb`)
  whose overlap with it is at least half their union, both taken on land less inland water, or the
  several relations of level 8 or coarser that lie mostly inside it when together they overlap it
  better (a NUTS-3 unit is often two or three districts). For a territory whole (Hong Kong, Macau:
  Natural Earth's 1:10m outline, which misses reclaimed land and islets) a quarter inside is enough
  (T-1144). Whatever of a unit no relation covers keeps
  the unit's own polygon when that is at least a tenth of it (or at least 200 km2 on a large unit,
  `REST_MIN_KM2`), or when an uncovered part of a non-NUTS-3 unit
  touches land the build already fills that way (`osm_units.fill_strips`, T-5060), and the build prints each such unit
  (T-610); a NUTS-3 unit's polygon may not ship (non-commercial terms), so its gap takes the
  geoBoundaries units lying mostly inside it instead, at the finest level with an open licence
  (T-925, data-register.md). Units are clipped to the OSM coastline, holes filled except for other rows' units, a tenth or
  more (or at least 200 km2 on a large unit) of another plan row's geoBoundaries unit (outside the row's own units) — plus any thinner strip of the same
  row touching that cut land, and any piece left stranded off the row's own units by those cuts — left out, since that
  row's build fills so much from the unit's polygon (`osm_units.held_land`, T-3033, T-5060: an unrelated thinner
  overlap along a shared border stays, OSM's line; the build prints the rows that take the land back at their next
  build, and it is in no zone until then), the outline cut along packs outside the run. Drop detached pieces
  under 0.05 km2 or with nobody in them (GHSL 100 m), unless an empty piece of at least 0.05 km2
  lies within 500 m of the zone or it holds 0.2 km2 of GHSL built surface (all buildings, 2020, `BUILT_KEEP_M2`; T-3375: Singapore's Jurong Island
  and Sentosa, which have no residents; an empty islet or a reserve has next to none; whole units with no
  residents beside a metro join it in the plan instead, docs/zones.md 2). Units with
  their OSM names go to `data/work/<id>.units.geojson`, the outline to `.outline.geojson`;
  `osm_units.py <id>` writes them and prints each unit's match.
- **Settlement** (`pipeline/zone_borders.py`). Draw all outlines first. Earlier rows in plan order
  win overlaps. Fixed neighbours include intact packs already built on a restart. Apply the rules in
  [zones.md section 2](zones.md) and write `data/work/<id>.settled.geojson`. Every tier 0 build reads
  that file, including planned US rows. A standalone build settles its own drawing against fixed neighbours.
  Country checks use each row's unit countries, or the pack country without units. The explicit lines
  in `country_rules.LINES` take precedence over Natural Earth, including its territory and de facto
  corrections. Reject entire pieces touching excluded land. Preserve units planned for future zones.
  Both rows record each transfer and an interior point in `run.moves`. Restart both if one build
  failed. A freeze requires exactly one shipped owner per point. Clear the records after a successful
  freeze with both sides shipped. `checks/split_zones.py --waiting` lists remaining transfers and
  flags a transfer only if both boundary files name their settled outlines as the source.
- **From the row**: origin, region name, `utc_offset`, `iso2`, the extracts (also the water
  source's).
- **Water cell** 25 m, or 50 m where the mask would pass 150M pixels (as `japan_zones.py`).
- **Jobs blend**: the population share is ILO's modelled vulnerable employment share (World Bank
  `SL.EMP.VULN.ZS`, cached per country), held to 0.2-0.5; the other two shares move with it from
  tier 0's `JOB_BLEND` (population 0.2) to Mumbai's and Lagos's (0.2, 0.3, 0.5).
- **Commute reach** the country's in `borders.json`; **work from home** the country's share in `work_from_home.json` (0 with no entry; [country-data.md](country-data.md#work-from-home)); airports from Wikidata, O&D share 1; hospitals
  and the land-use cap tier 0's defaults; **Latin place names** when most of the units' OSM names
  are not in Latin script.
- **Country keys** (T-555): when the row names a `module`, that module's `plan_hooks(row)` returns
  the keys it supplies for any city in the country, put over the defaults above (a country outline
  also drops the Latin names rule, which reads osm_units' names). A key a module has for one city
  only (a typed-in table, a survey, an airport's judgement) stays out. A module
  without `plan_hooks` stops the config: add one, `{}` if nothing carries. The keys join on the
  config's first lookup in `CITIES` (`build_city.Cities`), since the modules import build_city.
  After the build, `everyday_rates.py` takes a planned pack's country from its row (via `plan_config.country_of`).

  | Module | Keys | For |
  |---|---|---|
  | england | outline (whole ITL3 units, ONS BGC), district totals, population by LSOA, BRES jobs and sectors, GIAS schools | English rows |
  | france | outline (départements from their communes), population by commune, INSEE jobs by commune of work | NUTS-3 units to départements by name |
  | germany | outline (Kreise, VG250), Zensus 100 m population scaled to Gemeinden, Pendlerrechnung jobs | NUTS-3 units to Kreise by VG250's `NUTS` |
  | usa | outline (settled cartographic county footprint), people by 2020 block less institutions, LODES WAC jobs and sectors (newest year back to 2016), ACS work from home over the row's counties, the US reach (`commute_reach_km`, factor 1) with each cell's state as its region; per-state caches in `data/work/usa/` (`usa.py state <fips>` ahead of a run, `usa.py check <id>` for figures by county) | US rows (unit set USA, county GEOIDs); Puerto Rico rows (PRI) take the outline, people and work from home only |
  | brazil | population by 2022 census tract (the states' GeoPackages in `data/raw/tier0/brazil/`, 1.5 GB); RAIS jobs at CNEFE's addresses up to PNAD's people at work (caches `rais_2025_cep.npz`, `cnefe_cep_cells.npz` there; `brazil.py check <ids>` for figures against a built row) | every Brazilian row, zones too (T-2437, T-3747) |
  | canada | everyday destinations by census tract of work | any province |
  | mexico | population by urban AGEB and rural locality (census 2020), DENUE jobs and everyday destinations (SCIAN 46 + 81 errands, 71 + 72 leisure; errand share of jobs allowed up to 30%) | every Mexican row, zones too (T-2080, T-2081, T-2558) |
  | australia | population by 2021 census SA1 (ABS ArcGIS layer, no account) | every Australian row, zones too (T-1857) |
  | china | population by township | every mainland row, zones too |
  | korea | the 2025 census by si, gun and gu (`admin_totals` config KR) | every Korean row |
  | district_jobs | jobs and jobs_url only. Each district gets its share from `district_jobs.csv` of population times the World Bank employment rate per resident. Tier 0 spreads jobs within districts, including airport staff. `district_jobs.py check hon sin` compares live packs with this split. | Hong Kong and Singapore |
  | admin_totals | census totals by unit (`country_rules.ADMIN_TOTALS_CONFIGS`) | rows of a country with an entry and no module of its own |
  | india, nigeria | none | |

To build an existing pack's metro as a test, `world_plan.py row <pack> <out.json>` plans it as if
the pack did not exist, a one-row plan file whose row names the pack in `test_of` (the outline is
not cut along it); build it into a scratch folder by patching `build_city.WORK` and `PACKS`.
