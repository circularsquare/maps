# T-6386 plan: players' networks before and after a data change, Europe first

Planner t6385-plan, 2026-12-13, read from master at 11098d8e5. Her 12-12 yes (gap 2), for Europe's no-cut re-solve
(notes/T-6263-plan.md): run the real world network starts of each rebuilt European city, plus her Tallinn save, on the
last published freeze and on the new one; list total riders and the lines that move most. Saves picked by the
orchestrator. After the tooling freeze ends 12-14. Builds on T-6385 landing 1 (`freeze.published`,
`freeze.changed_zones`; notes/T-6385-plan.md).

## The simplest model

**Invariant: the two runs differ only in data. Same code (one tree, two builds of it, one per freeze), same save bytes
(the published freeze's `real/<id>.save`, or a named file), same demand workers (3), so every move the report shows is
the data's.** The solver is the game itself, run by the existing bench runner (`tools/perf_bench.mjs run`) on a build
of each freeze (`freeze.py build`); one new script only picks the saves, starts the two builds and the two bench runs,
and writes the comparison.

Why not the native figure diff (`agent_cargo.py figures`, demand_mem), the cheaper runner: it solves only the zones and
market packs it is handed (`--zones nyc --market ""` at landing) and drops buses and ferries. Which zones and market
packs a real network opens is the game's rule (its clusters, `marketZonesNear`); copying that into a list per save
would be a second copy of the rule, and Europe's change lives exactly in the market's commutes between zones, which
`--market ""` leaves out. A game run of a real start costs about 2-4 minutes, so ten fit the hour.

Why not snap8800 with a named freeze: it rebuilds 8800, which is hers. play.mjs: one open game per Vite port, built for
probes, not for loading saves back to back.

## Settled

1. **Builds.** `freeze.py build <stamp> --check` for each freeze, on the `.tw-snap` tree (8800's commit, its WASM
   already full), into `artifacts/trainworld/riders/<new stamp>/{old,new}/dist`. `--check`: the build skips the
   publishable and the unshipped-zone refusals (the new freeze may be held by the fit board or carry zones; a carried
   zone is simply not in the build, and the report says which), links the packs instead of copying them
   (`TW_LINK_PACKS=1`, as snapbuild does: 7.7 GB per dist otherwise), and writes `"check": true` into frozen.json.
   deploy.py's preflight refuses a dist whose frozen.json has `check`. The script holds `data/work/snapbuild.lock`
   (`snap8800.take_lock`) for the two builds only, so no snap8800 build or other check build overlays `.tw-snap`'s game
   json meanwhile; if it is held, it stops naming the owner's pid. It claims 4 cores (`cores.py claim`, min 2) for the
   builds and releases them before the bench, which claims its own. The publish build took 74 s; two builds, about 3
   minutes.
2. **Which saves.** The real starts are `real/<id>.save` in the published (old) freeze's `packs/`: the network players
   start from now, the same bytes for both runs. A start runs when its zone's country (the `country` of the start's id
   in the OLD freeze's registry, `freeze.game_entries(old)`: the start's own zone may be carried or absent in the new
   one; all 41 ids are zones there) has any zone in `freeze.changed_zones(old, new)`. For Europe's re-solve that is
   ber, lon, mad and par (DE, GB, ES, FR); mos and ist only if RU or TR changed. At most `--max` (default 6) starts,
   the largest save files first (bigger networks); the rest are listed in the report as not run. `--saves` adds saves
   that always run: an id (`ber`, a real start even if its country did not change) or `key=path` (`tallinn=<file>`).
   Europe's first use passes her Tallinn save, her newest (orchestrator 12-13):
   `artifacts/trainworld/scratch/t6386/fetched/trainsworld-helsinki-day-118.save` (Tallinn is in zone pos, EE, in the
   rest-of-Europe round).
3. **The runs.** `node trainworld/tools/perf_bench.mjs run <dist> --label riders-<new stamp>-old --saves
   <key=path,...> --no-ledger`, then the same on the new dist (`-new`). The bench imports each save into a fresh game
   with 3 demand workers on its claimed cores and waits for the trips to be calculated, as it does for the release
   bench; its full record per save is `artifacts/trainworld/perfbench/runs/<label>-<key>-1.json`. A save is imported
   as a file (load level 0), where New Game opens a real start fresh; which lines run can differ between those two
   paths (notes/T-6330.md), never between the two runs here.
4. **What the bench adds.** In each full record, `riders`: read right after its work counts (before the bench's
   fixed edit) with `STATE.trips({ byId: true })` from checks/lib/reads.mjs, the one copy of that read:
   `{tripsPerDay, railTripsPerDay, byId: {lineId: [name, ridersPerDay]}}`. Not in the ledger line. `--saves` takes
   `key=path` items (key: lowercase letters, digits and hyphens, not a bench save's name); a bare name still means a
   bench save or `perfbench/saves/<name>.save`. `fetchSaves` parses the items, registers each `key=path` in `SAVES`
   under its key and returns the keys; `main()` replaces `names` with that list before `measure()` or `compare` use it,
   so `SAVES[n]` and the run file name `<label>-<key>-1.json` only ever see the key, never a path. perf_bench imports
   `{ STATE }` from `../checks/lib/reads.mjs` (it imports none of it today) and calls
   `page.evaluate(STATE.trips, { byId: true })` right after `rec.counts`. A failed save's record has `failed`; the
   report shows it and goes on.
5. **The report.** `artifacts/trainworld/review/riders-<new stamp>.md`, for her:
   - a header naming the published freeze (channel, prefix, stamp), the new freeze, the code (.tw-snap's commit),
     the zones each freeze carries, if any, and the minutes the check took;
   - one summary line per save: "London (real start): rail trips a day 4,210,000 -> 4,037,000 (-4.1%)";
   - per save, the 10 lines whose riders a day moved most (absolute), each "name: old -> new (+x%)", a `*` on a line
     that moved more than 20% (T-6385's bar, her number); then any line with riders in one run and none in the other.
   - No bar of its own (nothing in the data yet says where one would sit). The first run measures the noise floor
     (settled 7); lines within it are not starred.
6. **Clean up.** Both dists are removed at the end (links only; the freezes keep their files), unless `--keep-dists`.
   The bench's run records stay (small).
7. **Noise.** The bench runs each save once on each side. Landing 2's done run checks whether one save on unchanged
   data gives the same figures on both sides; if it does not, the spread becomes a fixed note in the report header
   ("the same data moves a line by up to X% from run to run") and lines within it are not starred.
8. **Cost.** Two builds (about 3 min) plus one run per save per side. From the release bench (notes/perf-ledger.jsonl,
   v0.5.0.1): NYC's real save (109 lines, 4 zones, 9 market packs) 104 s to playable after an 11 s boot; Tokyo with 13
   zones 117 s; Belgrade (mostly buses) 632 s. London, Paris and Berlin are of NYC's size (171, 97, 133 lines), Madrid
   smaller (44). Europe's first use, four starts and Tallinn: 2 x (about 3 + 2.5 + 2.5 + 1.5 + 3 to 10) min plus the
   builds, so about 30-45 minutes on 4 cores. The default of 6 starts keeps any check under about an hour.
9. **When it runs.** Not at every freeze: on the freeze a re-solve wants to ship, before the publish. The publish
   skill's prep gets one line (below); T-6263's look at Europe's freezes should call it (the orchestrator adds that
   step to its plan, which this planner does not edit).

## Landings

Estimates from finished Astra tooling landings, launch to landing: T-6255 7 min (33 lines), T-6328 87 min (119
lines), T-6292 the fit board 74 min (262 lines). Both landings after T-6385 landing 1.

1. **The bench and the build learn the check** (Astra, ~40 min).
   - `checks/lib/reads.mjs#STATE.trips` (`byId`), `tools/perf_bench.mjs#fetchSaves#main#runOnce` (key=path saves
     returned as keys and used as `names`, the `STATE` import, `rec.riders`) and its header comment, `pipeline/freeze.py#build#main` (`check`, `--check`, the riders default out,
     `TW_LINK_PACKS`), `tools/deploy.py#preflight` (refuses a check build).
   - Tests: `pipeline/test_freeze_carry.py` (deploy refuses a dist whose frozen.json has `check`). The bench has no
     unit tests; landing 2's run is its check.
   - Docs: docs/world-run.md Freeze bullet (`build --check`, never published).
   - Done: that test file; `node --check trainworld/tools/perf_bench.mjs`; gates `--change tooling`.
2. **The riders check** (Astra, ~70 min plus about 15 min of machine time for its done run).
   - New `tools/release/riders_check.py#main#pick_saves#build_both#run_bench#compare#write_md`: CLI
     `venv\Scripts\python.exe -I trainworld/tools/release/riders_check.py [<new stamp>] [--against <stamp>]
     [--saves ber,tallinn=<path>] [--max 6] [--keep-dists]`; default new = the newest freeze, against = the published
     one (`freeze.published`, which warns and names the channel when a newer channel's served prefix has no freeze on
     disk; the report header repeats that warning); refuses when they are the same freeze, or when there is no
     published freeze and no `--against`; with no save to run it says so and builds nothing.
   - Docs: docs/world-run.md, a short "Riders on real networks" section after "Commute fit board" (what it runs, the
     command, where the report goes, about 45 minutes); .claude/skills/publish/SKILL.md "Before asking for the yes":
     "If `freeze.py moved` lists zones in a country with a real network start, or a re-solve's plan asks for it, run
     riders_check.py on the freeze being built (about 45 minutes on 4 cores) and give her the report's full path";
     docs/code-map.md (tools/release).
   - Done: one real run, `riders_check.py --saves ber,tallinn=C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6386/fetched/trainsworld-helsinki-day-118.save --max 0`
     on the newest freeze against the published one (20261212-230124, beta 2026-12-13); when the newest freeze is
     the published one, add `--against <the newest older freeze>` (`freeze.py list`) so the two sides differ: four
     bench runs finish, the report is written, both dists are
     gone, nothing in data/packs or data/frozen changed (`freeze.py check` on both freezes). For a save whose country
     has no changed zone between the two freezes, the rail trips match within 0.1%, or the spread goes into the report
     header as settled 7 says. Gates `--change tooling`.

Total about 110 min of agent time and about 15 minutes of machine time.

## Deletes and folds

Nothing to delete: the landing figure diff (native, on the NYC save) stays for code changes; this check is for data
changes, on the game. It reuses the bench's runner and freeze.py's build rather than adding a runner. The hand-written
scripts in `artifacts/trainworld/scratch/fdtrack/` were the pattern for running one save on two states; this is the
same for freezes, as a tool.

## Edit time and derived state

Offline tooling only: nothing in app/ or sim/ changes, no edit or preview path, no data written. The report is derived
from two bench records and stored nowhere else.

## What the player will see

Nothing in the game. Before Europe's re-solve ships, she gets a short report of how riders on London's, Paris's,
Berlin's and Madrid's real networks and her Tallinn save change with the new data, line by line.

## Text for her (the report, not player text)

Title "Riders on real networks: <new stamp> against <channel> <prefix>"; per save a heading "<city> (real start)" or
the save's key, the summary line "rail trips a day old -> new (+x%)", the table "Lines that moved most" with columns
"line", "riders a day", "change", and "Not running in one of the two" when there are any. A `*` key under each
table: "moved more than 20%".
