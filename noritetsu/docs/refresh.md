# Refreshing newly opened lines and publishing safely

Standard procedure for checking which countries have newly opened passenger rail lines, refreshing
only those countries, verifying nothing broke for saved rides or the live map, and publishing to
`anita.garden/noritetsu/`.

## 1. Detect changed countries

Run the read-only detector (about 35-45 s across all 120 countries, 1 core, no downloads):

```powershell
python tools/refresh.py check --all --json ../artifacts/noritetsu/refresh-check-YYYY-MM-DD.json
python tools/refresh.py check cn in jp        # or specific countries
```

`check` queries QLever's daily OSM Planet index for modified passenger rail routes, infrastructure
relations (`route=railway|tracks`), and `railway=station` nodes, assigns each to its noritetsu
country via `dist/regions.json`, filters against each country's `data/proc/<cc>` extract date and
existing pickles, and runs lightweight external register checks (`cn` 12306 station list, `jp` MLIT
N02 release year, `in` IR GTFS repo, `ch` Schienennetz).

Check the report and pick only countries with real openings or fixes. Quiet countries stay
untouched.

## 2. Prepare compute, downloads, and any code changes

- **CPU cores**: check `python ../cores.py list`. Claim cores (`python ../cores.py claim <n> <name> --pid <pid> "reason"`) before long builds (>2 cores), and release after. Use `OMP_NUM_THREADS=1` or `2` when trainworld is busy.
- **Permission gates**: ask Anita before large `.osm.pbf` downloads or rebuilds running past ~2 hours. Never commit, push, or deploy without her explicit yes in that message.
- **Shared build changes**: if a fix touches shared code (`build_model.py`, `build_tiles.py`, `ownership.py`, `pieces.py`, `rinf.py`, `along.py`), trial it first on affected countries with `tools/ab.py <countries>` (own `NORITETSU_AB_DIR`) before rebuilding into `dist/data/`.
- **Per-country rules**: put country-specific fixes in `rules/<cc>.py` (named-train regexes, `SKIP_ROUTES`, `PAST_STOPS` / `extra_route_stops`).

## 3. Refresh selected countries

Preview the exact commands first, then run:

```powershell
python tools/refresh.py plan cn in
python tools/refresh.py run cn in --fetch-register --refresh-live
```

What `run` does per country:
1. Snapshots `dist/data/<cc>/lines.json` and runs `tools/compare_lines.py save <cc>`.
2. Downloads the dated Geofabrik `.osm.pbf` (or `openstreetmap.fr` for `hk`), runs `extract.py`
   with that country's flags (`--station-areas`, `--bbox`), runs post-extract steps
   (`--construction`, `--clip`, `--join`, `--fill`, `--convert`), writes
   `data/proc/<cc>/extract_meta.json`, and deletes the `.osm.pbf` immediately after.
   (Multi-file extracts — `ru`, `es` Canary Islands, `xa` — must be extracted manually per
   `<cc>_sources.md`, then run with `--skip-extract`.)
3. Runs `tools/rebuild.py -j 1 <cc>` (model + tiles), `tools/line_types.py <cc>`,
   `tools/compare_lines.py diff <cc>`, and prints the full new/gone/changed line diff.
4. Runs `tools/build_regions.py` and gates on `tools/ride_check.py` + `tools/regression_check.py`.

## 4. Pre-publish verification checklist

Complete every item before asking Anita for a publish yes:

1. **Trip-preservation & regression audit (automated + manual scan — #1 gate).**
   Noritetsu is a trip tracker: keeping already-recorded trips, lines, and segments intact is the
   most important check. Run BOTH scripts against the live baseline before publishing:
   ```powershell
   python tools/ride_check.py ../artifacts/noritetsu/ride_check_cache --only <cc,...> --refresh
   python tools/regression_check.py ../artifacts/noritetsu/ride_check_cache --only <cc,...>
   ```
   (Do **not** pass `--refresh` again after a rebuild until after you publish, or you will overwrite
   the pre-deploy baseline.)

   `tools/regression_check.py` exits 1 if it finds any standard blocker:
   - **`LINE_GONE`**: live line vanished with no alias (or aliased to a dropped line). Confirm it is
     a bad stub/renamed junction curve or restore/alias it before shipping.
   - **`LINE_TRUNCATED`**: live line lost stops and shrank >= 10% or >= 2 km. Diagnose why (missing
     OSM station node, station throat unnamed in register builder, closed/suspended terminus).
   - **`STATION_SWAP_UNALIASED`**: live line kept its route, a station fell off, and a station on
     the new line sits within 1 km. Should be caught automatically by `carry_aliases` (including
     junction-to-junction) and `carry_line_station_aliases` (`aliases.json["line_stations"]` for
     split interchanges where the old id stayed live on another line). Investigate any remaining hit.
   - **`STOP_DROPPED` (non-service)**: real stop dropped from a line (e.g. KTM ETS Padang Rengas,
     Kolkata Blue Kavi Subhash). Restore via `rules/<cc>.py` `PAST_STOPS` / `extra_route_stops` so
     riders who logged it before keep their trip, unless the station never opened to passengers.
   - **`SPLIT_LINE`**: line broke into more connected components than in live.
   - **`POSSIBLE_DUPLICATE`**: newly added non-service line overlaps >= 75% of stops with another
     non-service line (failed twin merge or ungrouped opposite-direction routes). Exclude true
     duplicates in `rules/<cc>.py` `SKIP_ROUTES` or fix direction-stripping / register filters.
   - **`SHORTENED_NON_SERVICE` / `SIZE_OR_CLUTTER_JUMP`** warnings: inspect for broken relations,
     spurious register lines, or named-train regex gaps inflating `lines.json` and "Also on this
     track" lists.

   **Manual scan** (what the script cannot know automatically):
   - Review the `[MANUAL SCAN]` list of newly added non-service lines printed by
     `regression_check.py`. For every major newly added metro, light rail, or HSR line, verify via
     news/official sources that passenger service is actually open (OSM mappers sometimes flip
     `construction` tags during trial runs). Exclude unopened lines or non-rail guided buses
     (e.g. ART) in `rules/<cc>.py` `SKIP_ROUTES`.
   - Check `ride_check.py`'s km-shift table (>10% and >1 km) for bad track snaps or detours that
     keep stations connected while distorting recorded trip distances.
   - If fixing a bad build already sitting in `dist/data/<cc>`, run `build_model.py` with
     `NORITETSU_PREV_DIR=../artifacts/noritetsu/ride_check_cache/live` so `carry_aliases`,
     `carry_line_aliases`, and `carry_line_station_aliases` carry over ids from the pre-deploy
     live baseline rather than the broken local build.
2. **Length sanity check:** `python check_model.py --region <cc>` for every refreshed country.
   Published operating lengths should stay within ~2-3%, or explain intentional changes (such as an
   OSM line rename) in `<cc>_sources.md` and update `check_model.py`.
3. **Unit tests:** `python -m unittest discover -s tests` must pass.
4. **Data size and memory check:** note any big jump in `lines.json`, `ways.json`, `along.json`,
   or `geom/` count/size (for example if OSM added many single-train routes) and verify
   `looks_like_service` classifies single trains as `service=True`.
5. **Page and i18n checks** (always run before deploy; `deploy.py --check` also enforces the last
   two):
   - If any page file changed: `node --check` on `dist/*.js` and the extracted inline script from
     `dist/index.html`, and verify new visitor strings with Anita and translate every language.
   - `node tools/lint_map_expressions.js dist/index.html`
   - `node tools/i18n_check.js`
6. **Visual check on `http://localhost:8800/noritetsu/`:**
   - Launch headless Chrome with its own `--user-data-dir` and private `CDP_PORT` (never 9222,
     never broad `taskkill`; stop only your own Chrome PID).
   - Capture screenshots of key newly added or restored lines with `tools/screenshot.js` into
     `../artifacts/noritetsu/<run>/`, inspect them, and verify zero console/MapLibre errors.
7. **Record decisions:** update `<cc>_sources.md`, `HISTORY.md`, and `TASKS.md`.

## 5. Safe publish procedure (only on Anita's yes)

Never publish while any build is running or writing `dist/`. `tools/deploy.py` enforces a 10-minute
quiet window on `dist/data` and `data/logs/*.txt` plus process and `tools/slot.py` checks.

1. **Preflight:**
   ```powershell
   python tools/deploy.py --check
   ```
   Verifies all 120 countries have `lines/stations/foot/ways/aliases/types.json`, `geom/`, and
   `.pmtiles`; no old `credits.json`; shared files (`search.json`, `closed.json`, `operators.json`,
   logos) exist; `website/noritetsu/` has no `regions.json` or `data/`; expression lint and
   `i18n_check.js` pass; and no build is active.
2. **Dry run:**
   ```powershell
   python tools/deploy.py --dry-run
   ```
   Stages gzipped JSON in `data/deploy_gz/` and lists every `rclone sync` upload and deletion.
   Check that:
   - Upload count/size matches only the refreshed countries + shared JSONs (`regions.json`,
     `search.json`, `closed.json`).
   - Deletions match only expected gone/aliased `geom/<line>.json` files (never a whole country or
     trainworld's `*_extra.pmtiles` / `extra.json` / `track_extra.json`).
3. **Commit in `maps`** (explicit paths only, never `-a` or `git add .`, only when Anita says to
   commit).
4. **Upload to R2 and copy page files:**
   ```powershell
   python tools/deploy.py
   ```
   Uploads raw `.pmtiles`/logos first, then gzipped `.json`, and `regions.json` last (so visitors
   never fetch an index referencing unuploaded files), then copies wrapped page files into
   `../website/noritetsu/`.
5. **Post-deploy verification and Cloudflare 2-hour cache check (`N-018`):**
   - Cloudflare's `noritetsu data` cache rule sets a 2-hour edge TTL that overrides
     `Cache-Control: no-cache`, so `deploy.py`'s built-in plain `verify()` may temporarily see old
     cached copies (`cf-cache-status: HIT`) for up to 2 hours.
   - Immediately after upload, verify R2 actually holds the new bytes using a **cache-busted**
     request (`?v=<timestamp>`) for `regions.json`, `data/search.json`, `data/closed.json`, and
     each refreshed country's `lines.json`, `stations.json`, `aliases.json`, and `.pmtiles` (range
     `bytes=0-99` -> `206`, `PMTiles` magic, no `Content-Encoding`, valid CORS for `anita.garden`).
   - Once the 2-hour edge TTL expires, `python ../artifacts/noritetsu/stale_check.py` (checks all
     600 country JSONs) and `python tools/deploy.py --verify` should report 0 mismatches.
6. **Website repo (`../website/noritetsu/`):**
   - Check `git -C ../website status --short noritetsu`.
   - For a data-only deploy (no page/i18n edits), `website/noritetsu/` should have no diff and needs
     no commit or push.
   - If page or i18n files changed, leave them uncommitted/unpushed and hand Anita the diff unless
     she explicitly asked to push `website`.
