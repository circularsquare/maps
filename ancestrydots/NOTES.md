# ancestrydots notes

The record for the US ancestry dot map (this folder), its Canadian sibling (`canada/`) and the combined
US + Canada map (`combined/`). Moved here from agent memory on 2026-11-30; `COMMANDS.txt` has the commands.

## US map

## Goal
Interactive dot map of USA showing nationality/ancestry as colored dots, 1 dot per 100 people, expanding to all 50 states. Page in the website repo (`/ancestrydots`, `/ancestrydotsna`); the pmtiles live on R2 (bucket `anitamaps`, public base https://data.anita.garden/), since GitHub Pages breaks range requests.

## Data Sources
- **Primary ancestry**: ACS 5-year estimates, B04006 (census tract level, 2020-2024)
- **B04006 gap**: does NOT include groups covered by race/Hispanic origin questions — filled by B02015 (Asian), B02016 (Pacific Islander), B02020 (AIAN), B03001 (Hispanic)
- **Shapefiles**: cartographic boundary (cb_) tract shapefiles, pre-clipped to coastline; optional areawater subtraction

## Stack
- **Frontend**: MapLibre GL JS 4.7.1 + PMTiles (pmtiles@3.2.0)
- **Tile format**: PMTiles vector tiles (tippecanoe, built from source in WSL Ubuntu)
- **Local viewing**: through `maps/serve.py` on localhost:8800 (register once with `python serve.py add`); it speaks HTTP Range, which PMTiles needs. Never `python -m http.server`.
- **Data pipeline**: Python — geopandas, pandas, shapely

## Data pipeline order
1. `python fetch_data.py --all` — fetch ACS CSVs
2. `python download_shapefiles.py --all --areawater` — fetch shapefiles
3. `python scatter_dots.py --all` — generates GeoJSON + legend.json automatically
4. tippecanoe in WSL (run on WSL native filesystem for speed) — converts GeoJSON → PMTiles
5. `python scatter_dots.py --write-legend` — regenerate legend.json standalone if needed

## Key files
- `data/processed/dots_all_1per100.geojson` — dot data for all states (index.html always loads `dots_all`)
- `data/processed/dots_all_1per100.pmtiles` — tiled version served to browser
- `data/processed/legend.json` — precomputed label metadata (label, group, subgroup, color, population)
- `ancestry_colors.csv` — source of truth for colors (HLS values per label)
- `COMMANDS.txt` — full command reference

## Tippecanoe settings (current, in COMMANDS.txt)
```
cp /mnt/c/.../dots_all_1per100.geojson ~/dots.geojson
tippecanoe -o ~/dots.pmtiles --name ancestry-dots --layer dots \
  --minimum-zoom 5 --maximum-zoom 9 \
  --drop-rate 1.0 --drop-densest-as-needed --maximum-tile-bytes 1000000 --full-detail 12 --force ~/dots.geojson
cp ~/dots.pmtiles /mnt/c/.../dots_all_1per100.pmtiles
```
- `--drop-rate 1.0` — no per-zoom culling; `--drop-densest-as-needed` handles tile size limit
- `--maximum-zoom 9` — balances file size vs quality; MapLibre overzooms for z10+
- `--full-detail 12` — controls coordinate quantization within tiles (higher = less grid artifact when overzooming)
- Source layer name is `dots` (must match `'source-layer': 'dots'` in index.html)
- With 5 states: ~9.7MB PMTiles. All 50 states estimated ~95MB (GitHub Pages limit is 100MB).

## GeoJSON feature properties
Each dot has: `label`, `group`. (`color` was stripped — it's deduplicated in MVT so doesn't help PMTiles size, and is overridden by legend.json anyway.)
- Initial map circle-color is `#888888` until legend.json loads

## Key lessons learned (tippecanoe)
- Always use `dots_all` everywhere — index.html loads `dots_all_1per100.pmtiles`, so always build/copy that file
- `--drop-densest-as-needed` only fires when tiles exceed `--maximum-tile-bytes`; it does NOT replace `--drop-rate`
- String properties compress almost to nothing in MVT (deduplicated) — stripping them doesn't shrink PMTiles
- Grid-aligned dot artifact when overzooming = increase `--full-detail`
- Biggest PMTiles size lever = max zoom level (each zoom level ≈ 4x more tiles)

## Legend features
- Groups collapsible via `<details>`, with subgroup headers inside
- Individual entries: `<input type="color">` styled as a dot — opens native color picker
- Color overrides update MapLibre paint via leading-edge throttle (300ms)

## Color scheme
Hue wheel: blue (W. European) → purple (MENA) → yellow (Latino) → orange (Native) → green (African/Afro-Caribbean) → red (Asian) → teal (Pacific)

## Deployment reminders
- `data/favicon.png` must be copied to the website along with other data files so the favicon shows up online



## Colours are hand-edited

Do not suggest or run `python scatter_dots.py --write-colors`. The `ancestry_colors.csv` file is now the authoritative source for colors and is edited manually.

**Why:** The user transitioned to manual color editing after iterating on the HSL lightness equalization approach. Running `--write-colors` would overwrite their manual edits.

**How to apply:** Color changes go directly in `ancestry_colors.csv`. `--write-legend` is still fine (reads the CSV, updates legend.json counts/colors).

## Canada and the combined map

Canadian sibling of the US map, built inside `maps/ancestrydots/canada/` (user chose to reuse the ancestrydots folder, not a new repo). Goal: 1-dot-per-100 map of Canada colored by ethnic/cultural origin, same MapLibre+PMTiles frontend and scatter machinery as the US map.

### Data source (verified 2026-07-13, downloaded & inspected)
- **StatCan 2021 Census Profile, catalogue 98-401-X2021006** — free, Open Government Licence, bulk CSV.
- Long format: each geography repeats ~2600 characteristics keyed by `CHARACTERISTIC_ID`. Columns: DGUID, ALT_GEO_CODE, GEO_LEVEL, GEO_NAME, CHARACTERISTIC_ID, CHARACTERISTIC_NAME, C1_COUNT_TOTAL, ... (see README_meta in the zip).
- **Ethnic or cultural origin block = CHARACTERISTIC_ID 1698 (total) then 1699–1948 = 250 individual origins.** Next topic (Religion) starts at 1949. This is the DA-level curated subset (the full ~500 origins exist only down to CSD 5,000+, too coarse). 250 is RICHER than the US B04006 list.
- Origins ordered by national frequency: Canadian, English, Irish, Scottish, French, German, Chinese, Italian, Indian (India)... tail: Karen, Edo, Tajik, Amhara, Paraguayan. Full clean list saved to `canada/origins_da.txt` (id<TAB>name).
- **Geography = Dissemination Area (~400-700 people), FINER than US tracts (~4000).** Verified DA-level origin counts are populated (sample Yukon DA, pop 480, had 28 non-zero origins).
- Counts **random-rounded to nearest 5** — invisible at 1:100 scale.
- **Multiple-response**: origins sum to MORE than population (a person reports multiple). Matches the US map, which already plots 1 dot per 100 *responses* not persons (scatter_dots.py fractional carry-forward loop) — transfers unchanged.
- CSV encoding is **latin-1** (has é etc.), NOT utf-8 — must specify or Python chokes.

### Download URLs
- Profile CSV (regional splits, pick to avoid the 2.2GB national): `https://www12.statcan.gc.ca/census-recensement/2021/dp-pd/prof/details/download-telecharger/comp/GetFile.cfm?Lang=E&FILETYPE=CSV&GEONO=006_<Region>` where Region ∈ Territories_Territoires(11MB), Atlantic(185MB), Quebec, Ontario(739MB), Prairies, British_Columbia. Zip contains `98-401-X2021006_English_CSV_data_<Region>.csv`.
- DA boundary: cartographic (coastline-clipped, = US cb_ analog) `.../geo/sip-pis/boundary-limites/files-fichiers/lda_000b21a_e.zip` (197MB, 57,932 DAs). Digital/full-extent is `lda_000a21a_e.zip` (98MB) — do NOT use, dots would land in water. `b`=cartographic, `a`=digital for 2021.

### Pipeline mapping (vs US)
Only the front changes; scatter/tippecanoe/legend/index.html are geography-agnostic and reused. DA polygons keyed by DGUID (e.g. `2021S0512...`) join to the profile CSV on DGUID.

### Build state (as of 2026-07-13, plumbing proven end-to-end)
Scripts in `canada/`:
- `fetch_data.py` — downloads a region's profile zip, streams the long CSV → `data/raw/origins_<region>.csv` (dguid,cid,origin,count). Ran clean on Territories (3499 rows/222 DAs/155 origins).
- `convert_boundaries.py` — one-time: 414MB DA shp → `data/shapefiles/da_2021.parquet` (399MB, DGUID+PRUID+geom, EPSG:4326). **Cuts build from 4m21s → 3.2s.** Already run.
- `build_dots.py` — joins DA polygons (parquet cache, filtered by PRUID per region) to origins, scatters 1-dot-per-100-responses via US carry-forward logic → `data/processed/dots_<region>_1per100.geojson`. Groups attach from ancestry_colors_ca.csv.
- `make_colors.py` — classifies all 250 origins → groups, generates `ancestry_colors_ca.csv` + `groups_ca.json`. National pops in `data/raw/national_pops.csv` (extracted from Canada-level rows, present in every regional file — no big download needed for pops/legend).

Territories plumbing test passed: 1543 dots, Inuit #1, accented names correct (Métis stored as UTF-8 é; the `M?tis` seen in console is just a Windows print artifact, data is clean).

### Taxonomy (in make_colors.py ORIGIN_GROUP, all 250 assigned)
Reuses US 12 groups + relabels: `native`→"Indigenous", `american`→"Canadian & regional"; adds `other` (grey) for pan religion/race labels. Judgment calls awaiting user review: Jewish/Israeli→mena, Afghan→s_c_asian, African American/Canadian/Nova Scotian→african, Indo-Caribbean/Guyanese→afro_carib, Mennonite/PA Dutch→western, Mayan→latino, Roma→eastern, South African/Australian/NZ→other.

### FULL CANADA BUILD DONE (2026-07-13)
All 6 regions downloaded+parsed. `build_dots.py --all` → `data/processed/dots_all_1per100.geojson` (488,188 dots, 72MB, ~70s build). `canada/index.html` loads it directly (geojson source, Canada-wide center [-96,58] z3.2), renders correctly — southern corridor lit up, Toronto glows magenta (S Asian), Indigenous orange across the north. Verified via playwright screenshot. View: `cd canada && npx serve . -l 8091`.
- `build_dots.py` now has `--all` (merges every origins_*.csv, full parquet, no PRUID filter).
- `canada/COMMANDS.txt` documents the whole pipeline. `canada/.gitignore` re-includes ancestry_colors_ca.csv (parent *.csv would ignore it); maps-root `data/` already ignores canada/data/ (parquet/zips/geojson).

### PMTiles DONE + WSL gotcha (RESOLVED — WSL was never broken)
**WSL is fine.** The `getpwuid(0)/mount failed` error came from the DEFAULT distro being `docker-desktop-data` (a storage-only distro) after Docker Desktop ran. FIX: always target Ubuntu explicitly — `wsl -d Ubuntu -e bash -c '...'`. Ubuntu already has **tippecanoe v2.80.0** installed (from the US map) and sees `/mnt/c`. Do NOT use Docker; do NOT try to "fix" WSL. Also suppress profile noise with `2>/dev/null` (Ubuntu .profile spams "screen size is bogus").

PMTiles built and wired: `dots_all_1per100.pmtiles` (~15MB, minzoom 3 / maxzoom 9). index.html uses it (vector source, `source-layer:'dots'`, pmtiles.js protocol). **minzoom must be ≤ the initial map zoom (3.2)** or dots vanish below minzoom — first build used minzoom 4 and showed nothing until zoomed in.
Tile command (from canada/, via Ubuntu; copies geojson to /tmp first since tippecanoe on /mnt/c is slow):
`tippecanoe -o dots.pmtiles --name canada-ancestry-dots --layer dots --minimum-zoom 3 --maximum-zoom 9 --drop-rate 1.0 --drop-densest-as-needed --maximum-tile-bytes 1500000 --no-feature-limit --full-detail 12 --force dots.geojson`

### Palette UNIFIED with US map (2026-07-13) — toward a shared US+CA tileset
User's goal: eventually show US + Canada on ONE page/tileset with shared colours. Step 1 done — merged the colour/label space:
- `canada/labels.py` = `canonical(raw)`: strips `, n.o.s.`/`, n.i.e.` + a small ALIAS table (Salvadorean→Salvadoran, Argentinian→Argentinean, Trinidadian/Tobagonian→Trinidadian and Tobagonian, Cambodian (Khmer)→Cambodian, Mayan→Maya, Slovenian→Slovene, First Nations (North American Indian)→First Nations). Shared by make_colors.py AND build_dots.py.
- make_colors.py now loads `../ancestry_colors.csv` (US) and for any canonical label present there adopts the US group+hue+sat+lit VERBATIM (115/250 shared). Canada-only labels (135) keep group-spread colours. This fixed the "French looks like English" complaint — French now = US hue 210/sat 0.80 (distinct saturated blue) vs English 196/0.50.
- build_dots.py emits canonical labels into the tiles (verified: no n.o.s. labels remain; "French"=39,635 dots).
- Regenerated ancestry_colors_ca.csv + legend.json + dots + PMTiles.

### Palette tweaks layered in make_colors.py (2026-07-13, user-directed)
- `CUSTOM_GROUP={american,other}`: coloured uniformly, IGNORING US per-label colours. american=light teal near "Canadian" (hue186/sat.55/lit.63) relabeled "North American"; other=pale desaturated purple spread (hue275/sat.18/lit.74) relabeled "Other (Canada)".
- `GROUP_OVERRIDE`: Asian→east_asian, New Zealander→american, Jewish→other (these win over US match).
- `FRANCOPHONE={French Canadian, Québécois}` take the French colour. `FRENCH_HS=(216,0.86)` — French nudged purpler+more saturated (diverges slightly from US French 210/0.80, by explicit request). NOTE: Acadian & Franco Ontarian were left as light teal (literal reading of "french ones"=just those two); user may want them French-blue too.
- `SPECIAL_COLOR={Asian:(342,0.35,0.62)}` desaturated pink.
- afro_carib relabeled "West Indian". Australian→western, South African→african (US-matched, not overridden).
- **Colours + groups are 100% legend.json-driven at runtime** (index.html colours by `['get','label']` line ~733, filters by label line ~725; tile `group` property is VESTIGIAL). So colour/group tweaks only need `make_legend.py` — NO dot rebuild, NO retile. Tiles' group prop is now stale-but-unused; will self-correct on next build_dots --all.
- Info panel: 2021 census gave 4 write-in lines, kept up to 6 origins/person (ACS allows 2), 35.5% reported >1. Em dashes removed from info panel per user.

### COMBINED US+CANADA MAP BUILT (2026-07-13) — `ancestrydots/combined/`
North American map, both countries on ONE tileset + shared palette. Files:
- `combined/make_combined_legend.py` — merges ../data/processed/legend.json (US) + ../canada/data/processed/legend.json (CA) → combined/data/processed/legend.json. **Canada (session) colours WIN for the 115 shared labels; populations summed** (US+CA). 343 total labels.
- `combined/data/processed/combined.pmtiles` (~100MB, 4.4M dots = US 3.9M + CA 488k). Tiled by feeding BOTH geojsons to one tippecanoe run with `-l dots` (lowercase L forces single layer — no need to physically merge the 730MB of geojson). minzoom 3 maxzoom 9.
- `combined/index.html` — copied from canada/, centre [-96,47] z3.3, GROUP_ORDER adds `no_ancestry`, GROUP_LABELS: no_ancestry="No Reported Ancestry (US)". Info panel describes both sources (CA 2021 census up to 6 origins / DA; US ACS 2020-24 up to 2 / tract). Points at combined.pmtiles (local) + R2 placeholder `na_combined_1per100.pmtiles`.
- Serve: `cd combined && npx serve . -l 8092`. Verified via screenshot — seamless border, consistent colours.
- Retile combined: `tippecanoe -o combined.pmtiles -l dots --minimum-zoom 3 --maximum-zoom 9 --drop-rate 1.0 --drop-densest-as-needed --maximum-tile-bytes 1500000 --no-feature-limit --full-detail 12 --force <US.geojson> <CA.geojson>` (via `wsl -d Ubuntu`).

### Indigenous colours hand-placed (make_colors.py INDIGENOUS_COLOR, merged into SPECIAL_COLOR)
23 Canadian Indigenous origins given explicit (hue,sat,lit) reflecting linguistic family + region, harmonized with US "native" scheme. **Lightness=latitude** (Inuit palest l0.53 Arctic → eastern Algonquian darkest l0.43); **hue=family** (Athabaskan/Dene 26 → Ojibwe/plains 27 → Cree/Algonquin 28 → eastern Algonquian 29-30 → Iroquoian 31-32 → Métis 33). Direct US equivalents matched: Ojibway=Chippewa (#c26d27), Blackfoot=Blackfeet (#ba6826), Inuit~Alaska-Native pale. Cherokee & Maya stay US-matched (not in the dict). Researched by a subagent. Applied to both maps via legend regen (no retile).

### Combined-map default view + dot size (combined/index.html)
Centre Pittsburgh [-79.9,40.44], zoom 4.4, **minZoom 4.4** (zoom-out capped at the east-coast view, per user "zoomed out to cap"; can't see full continent — offered to relax). All 3 tilesets are maxzoom 9 (US sets no map maxZoom either, so zoom-IN already matched). Size slider default value=0.9 (~27%, "3 ticks down from 35%"); range 0.5-2.0 step 0.05.

### North American group colour = #3ca7af (hsl 184/0.49/0.46, the OLD US teal)
User first asked for pale blue #7bbeea then reverted to #3ca7af. make_colors american group centre=hue191/sat.49/lit.46/range14 so Canadian (top pop) lands at hue184=#3ca7af. FRANCOPHONE now = {French Canadian, Québécois, Acadian, Franco Ontarian} (all take French blue 216/0.86, excluded from the teal).

### Web deploy — DONE for combined (2026-07-14)
Deployed the COMBINED map (not the Canada-only one) to the website repo `~/projects/website` (Jekyll, branch master, custom domain anita.garden + circularsquare.github.io):
- New folder `website/ancestrydotsna/` = combined/index.html + data/favicon.png + data/processed/legend.json. US-only map LEFT untouched at `website/ancestrydots/`.
- `pages/projects/projects.md`: entry now `ancestry dot map (canada + us) (just us)` — main link + "(canada + us)" → /ancestrydotsna, "(just us)" → /ancestrydots.
- Committed + pushed (b84b5de). `*.pmtiles` is gitignored in the website repo (R2-hosted) so only index/legend/favicon committed.
- Uploaded to R2 as `na_combined_1per100.pmtiles` (Anita, 2026-11-30: "canada ancestry dots has been live").
- Combined index.html isLocal logic: localhost→local pmtiles, else→R2 na_combined_1per100.pmtiles. Bottom-left title = "Ancestry Dot Map" (dropped "North American"); browser <title> still "North American Ancestry Dot Map".

The Canada-only map (canada/) is NOT deployed (combined supersedes it). To deploy it separately it'd need its own R2 upload + website folder.

### Both maps now start zoomed out — US pmtiles RE-TILED to minzoom 3 (2026-07-14)
Made the US-only map match the combined default view: center Pittsburgh [-79.9,40.44], zoom 4.4, minZoom 4.4, dot size 0.9 (edited BOTH website/ancestrydots/index.html AND source maps/ancestrydots/index.html; pushed 721c140). BUG this exposed: the US pmtiles was minzoom 5, so at zoom 4.4 NO dots showed. FIX: re-tiled US `maps/ancestrydots/data/processed/dots_all_1per100.geojson` → pmtiles at **--minimum-zoom 3** (was 5), 89MB, verified dots render at 4.4. All 3 tilesets now minzoom 3 / maxzoom 9.
Combined local pmtiles renamed by user to `na_combined_1per100.pmtiles`; index.html local path updated to match (pushed 43ae4d3).

### R2 uploads done
The re-tiled US `dots_all_1per100.pmtiles` and the combined `na_combined_1per100.pmtiles` are both on R2 (Anita, 2026-11-30: "canada ancestry dots has been live").

### Screenshot tooling that works here
WSL works when Ubuntu is targeted explicitly (above). For screenshots, `npx playwright screenshot --channel chrome ...` against a local `npx serve` works for visual verification (Chrome at /c/Program Files/Google/Chrome/Application/chrome.exe).
