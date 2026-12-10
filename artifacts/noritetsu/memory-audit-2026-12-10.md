# noritetsu browser memory audit, 2026-12-10

**Built the same day:** item 1 (shared whole span), item 2 (station bubbles near the view) and
the plain tile cache cap from item 3 (`maxTileCacheSize: 24`). Before/after numbers are in
`noritetsu/HISTORY.md`, 2026-12-10. The rest is task N-023 in `noritetsu/TASKS.md`.

Measured only; no project file was changed. Page: `noritetsu/dist/index.html` as of commit 84b114981,
served at http://localhost:8800/noritetsu/, headless Chrome (`--headless=new`, real GPU: ANGLE on the
AMD RX 6600), 1600x900 forced with setDeviceMetricsOverride, own profile, one Chrome at a time.
Heaps are read after a forced GC (HeapProfiler.collectGarbage) on the page and on both MapLibre
workers. Heap numbers repeat to 0.1 MB between runs (the start view read 113.3 MB five times);
process working sets move by up to ~100-200 MB between runs, so compare heaps first.

Scripts and raw results (scratchpad, may be cleared):
`C:\Users\anita\AppData\Local\Temp\claude\s\908190862369\scratchpad\nori_memory\` (`measure.js` is the
driver, `run.ps1 <scenario>` runs one session; `*.json` / `*.log` are the results).

## Baseline

"Main" is the page's JS heap, "workers" the two MapLibre workers together. Renderer and GPU are the
Windows working set / private bytes of those Chrome processes, in MB.

| Session | Main heap | Workers | Renderer WS / private | GPU WS / private |
|---|---|---|---|---|
| 1. Start view (world, nothing loaded) | 113.3 | 78.6 | 485-540 / 377-406 | 238-248 / 220-228 |
| 2a. Panned through Japan (5 stops, z9.5-10) | 153.8 | 116.9 | 699 / 581 | 309 / 363 |
| 2b. Then Europe (de fr gb it, 10 stops; be ch came along) | 270.4 | 156.9 | 982 / 873 | 371 / 422 |
| 2c. Then China (4 stops) | 296.9 | 166.4 | 1052 / 948 | 397 / 488 |
| 3. Then a search ("shinjuku") | 332.6 | 166.4 | 1113 / 1005 | 392 / 504 |
| Search only, from the start view | 149.0 | 78.6 | 542 / 433 | 239 / 239 |
| 4. Signed-out rider, 330 rides (jp gb de fr), start view | 246.9 | 121.9 | 786 / 675 | 246 / 227 |
| Moscow z9.5 (Russia only loaded) | 235.9 | 110.3 | 698 / 594 | 254 / 260 |
| Moscow, Russia's along.json expanded (what a ride there triggers) | 281.6 | 110.3 | 752 / 644 | 254 / 235 |

All Chrome processes together: about 1.0 GB at the start view, 1.75 GB after session 3.

Counts after 2c: 8 countries loaded, 7,958 lines, 51,129 stations, 96,528 sections; 120 countries' track
on the map as 480 layers (550 in all) and 127 sources; 476 tiles held in MapLibre's caches plus 28 on screen.

Rides are stored in localStorage `noritetsu.rides.v1` as `{v:1, rides:[{id, region, line, from, to,
date, note, added, ...}]}`; the test rider's 330 rides are 55 KB there. The rides themselves cost
nothing worth measuring. What they cost is the countries they force loaded at startup (startRegions)
and the ridden overlay: 7 MB main + 16 MB workers for 2,702 drawn pieces.

## Where it goes

Measured by removing one thing at a time after session 2c, with a GC between (browse2 run; the order
matters a little where things share objects):

| What | Main | Workers |
|---|---|---|
| MapLibre's retained tiles (mostly countries no longer on screen: rail-jp 35, rail-fr 30, rail-de 26 tiles while looking at Chengdu) | 116.3 | 4.1 |
| Station bubbles source (`stations`, 47,820 points): the worker's geojson-vt index, which keeps every tile it has cut | 0.2 | 78.3 |
| ... and the main-thread copy MapLibre keeps of the same features (`_data`) | 5.2 | |
| Panel totals cache `UNION` (183,650 span lists over 1,446 groups; 95% are just `[[0,1]]`) | 27.2 | |
| Unexpanded along.json kept per country (`ALONG_RAW`) | 17.4 | |
| Line model itself (LINES, LINE_BY_ID, SEC_BY_GID, CLOSED) | 16.7 | |
| Footprints `FOOT` + `FOOT_INTO` | 16.1 | |
| STATIONS | 10.0 | |
| Derived indexes (NODE_SECS, SEC_GRID, JGRID, SECS_AT, PASS, SECJ) | 9.6 | |
| `OWNSP` (54,347 span lists, 96% `[[0,1]]`) | 7.7 | |
| Station search keys (_n, _n2, _k, _nm) | 5.2 | |
| Lines' `display` and `highspeed_sections` | 4.8 | |
| Line search keys and other `_` caches | 1.6 | |
| Left: MapLibre, the style's 550 layers, basemap, regions, closed track | 58.2 | 83.9 |

Other parts, from the other sessions:

- **Search index** (`SEARCH_IX`, 20,242 lines and 129,537 stations as objects with three normalised
  strings each): **35.6 MB**, kept for the visit once anyone types. The parsed search.json itself is
  dropped after reading; only the derived objects stay.
- **The 120 countries' track at the world view** (480 layers, 120 sources, their tiles): removing them
  all took main from 113.3 to 22.7 MB, workers from 78.5 to 15.0 MB, and the renderer working set from
  485 to 302 MB. So about **90 MB main + 63 MB workers** of the start view is the per-country track.
- **The layers alone**, without tiles: at Tokyo z10, removing the 119 other countries' layers and
  sources (their tile caches already emptied) freed **28 MB main + 63 MB workers**. That is about
  190 KB per layer, mostly because both workers hold their own compiled copy of every layer.
- **Russia's along.json**: about **65 MB** of heap as parsed (25.8 MB file, 1.66 million rows; Germany
  has 142k, Japan 52k). Once expanded for crediting it is **110.6 MB** (ALONG_MAP + ALONG_INTO_MAP).
  The other countries in the browse session expand to sizes in proportion to their rows.
- **ways.json** (kept for the visit once someone clicks track in that country): Japan 6.4 MB,
  Germany 13.3 MB, Russia 6.5 MB.
- **closed.json** (drawn from the start): 5 MB main + 10-14 MB workers.
- **regions.json outlines**: 4.1 MB. GEOM for 330 ridden lines: 6.1 MB.

Heap sampling from navigation to the settled start view puts 23.6 MB of live memory in addTrackLayer
and 51.8 MB in MapLibre's own code (layers and tiles); after panning, 31.2 MB is in mergeSpans, which
is the UNION and OWNSP spans.

**Raw against derived.** Apart from along.json, nothing is held twice. `lines.json` and
`stations.json` objects are the model: mergeRegion edits them in place and keeps them. foot.json is
turned into new arrays and the raw file is dropped. REGION_FILE is emptied. The LOADING promises
resolve to nothing, so they don't hold `l`, `s` or `f`. The duplicates are elsewhere: along.json kept
raw until first used; the station bubbles held once as STATIONS, again as MapLibre's `_data` features,
and again in the worker's index; and closed.json held as CLOSED_ALL and as the source's `_data`
(the coordinate arrays are shared, so that one costs little).

## Improvements, easiest first

Savings are for the session 2c state unless said. "Measured" means tried in the page and read back;
"estimate" means worked out from the counts.

### 1. Share one `[[0,1]]` for whole spans (UNION, OWNSP)
- **Saves 28.6 MB main, measured.** 226,635 lists were each a fresh `[[0,1]]`. Shared, the main heap
  went from 286.0 to 257.4 MB. Grows with every country loaded.
- **Effort:** small. mergeSpans returns one frozen constant when the result is the whole section.
  OWNSP is only ever read through spansLength, so it could hold the number instead.
- **Risk:** none visible. The only catch would be a caller that writes into a returned span. None of the
  callers I read do (spansLength, spansMeet, spansAnd, the ridden painter); freezing the constant
  would turn a missed one into an error instead of a wrong total.

### 2. Station bubbles only for countries near the view
- **Saves 58.6 MB in the workers, measured** (163.7 to 105.1 MB, plus 3.5 MB main), sending only the
  countries within one view-width of the screen (here China, 10,056 of 47,820 stations).
  The worker's geojson-vt index keeps every tile it ever cut from z0 down, so it grows with every
  place visited; a fresh setData starts it again.
- **Effort:** small to medium. paintStations filters by `regionsInView(...)`, and considerCamera calls
  it again when the set of nearby countries changes (not on every camera stop).
- **Riders see:** bubbles show from z9, where only nearby countries are on screen anyway. Panning into a
  country already loaded could show its bubbles a moment later, after the setData. Rides are not
  affected. Each change of country costs one setData, much smaller than today's all-stations one.

### 3. Fewer tiles kept for countries off screen
- **Plain cache cap:** `maxTileCacheSize: 24` in the Map options. One line. **Measured:** the main heap
  only went from 296 to 286 MB, because the tiles are spread over many small caches. GPU process
  private memory went from about 485 to 387 MB, and the renderer working set from 1112 to 989 MB.
  Going back to a place reloads more tiles from cache, so track can blink in briefly.
- **Better:** when a country's track is well off screen at z5 and up, empty its source's tile cache,
  or remove its 4 layers and its source and re-add them when it comes back into view, which
  queueRegionTiles already does.
  - **Saves** up to the measured 116 MB of retained tiles, most of the ~100 MB of GPU memory, and the
    layer cost: 28 MB main + 63 MB workers with only one country left. These are estimates for this
    session, since part of the 116 MB is the basemap's own cache.
  - **Effort:** medium. TILES, TRACK_SET and hitLayers need to forget the country, and WAYS for that
    country can go at the same time (6-13 MB a country).
  - **Riders see:** coming back means the tiles are read again, so there is a short wait before the
    track draws. Zooming out to the world adds all the countries again, so that view's cost doesn't
    change. Rides are safe: the ridden overlay, totals and crediting come from the line data, not
    from the track tiles.

### 4. Load along.json only for countries with rides
- **Saves 17.4 MB in the browse session, measured, and about 65 MB when Russia is loaded.** That is
  for anyone with no rides in those countries, which is every first visit. Only crediting reads it
  (ALONG and ALONG_INTO), and only for rides in that country.
- **Effort:** small to medium. loadRegion asks for along.json only when a ride is in that country.
  Adding the first ride in a new country, signing in or importing fetches it, then recredits when it
  arrives.
- **Riders see:** a first ride in a new country could show its percentage a moment late. Before the file
  arrives, a parallel line could briefly show less credit than it will.

### 5. A smaller expanded along for riders (Russia)
- **Saves** about 90 of Russia's 110 MB, an estimate: 1.66 million rows as Int32 and Float32 typed
  arrays with an offset per section, about 20 MB.
- **Effort:** medium. Only alongFor and the two `get` wrappers change.
- **Riders see:** nothing.
- Also worth a look, in the build: Russia has 26 along rows per section; other countries have 3 to 9.
  That may be real (wide corridors around Moscow) or a sign that along.py's 30 m test is too loose
  there. It is a data call, so I only flag it.

### 6. A leaner search index
- **Saves** most of the measured 35.6 MB, an estimate. Keep only `_k`, one string per entry, and work
  out `_n` and `_n2` only for entries whose `_k` matches (`score` checks `_k` first and almost
  everything fails it): roughly 15-20 MB saved. Or keep per-country columns as shipped, with one
  joined lowercase string to search with indexOf: down to a few MB.
- **Effort:** medium; it all happens in readSearchIndex and search().
- **Riders see:** nothing. Search stays as fast or gets faster. The first keystroke still loads 7.7 MB.

### 7. Drop the per-country click layer (`track-hit-<cc>`)
- **Saves** an estimated 7 MB main + 16 MB workers in layers, plus one of the three line buckets each
  rail tile builds, so less tile and GPU memory too.
- **Effort:** medium. A click or tap would query the `track-<cc>` layers in a box of about 8-16 px
  around the point (queryRenderedFeatures takes a box) instead of a wide invisible line.
- **Riders see:** clicking on track should feel the same. Tap targets on phones need a check.

### 8. Smaller footprints (FOOT, 16 MB)
- **Saves** an estimated 8-12 MB. Typed arrays per section, or leaving out entries that only repeat the
  default footOf gives. 18,684 of 46,023 entries have a single part; I did not check how many of those
  equal the default.
- **Effort:** medium; FOOT is read in several places.
- **Riders see:** nothing.

### 9. Small, low priority
- **ways.json:** keep it only for the last few countries clicked. 6-13 MB a country. Small effort; a
  later click there fetches it again.
- **regions.json outlines as Float32Array:** 4.1 to about 1 MB. Small effort.
- **closed.json:** 5 MB main + 10-14 MB workers, from the start. The real saving would come from moving
  it into the tiles: a build change, medium to large effort.
- **Typed arrays for coordinates:** not worth it now. GEOM only holds ridden and selected lines
  (6 MB for 330 rides), and station x/y are two numbers each.

### 10. Large: a world overview for the zoomed-out view
- **Saves** most of the start view's cost: about 90 MB main + 63 MB workers + ~180 MB renderer working
  set. One low-zoom track source (z0-5) for every country, with country sources only from about z6
  and only near the view.
- **Effort:** large: a build step (build_tiles) and page changes.
- **Riders see:** the world view should look the same. The page shows the overview below the switch
  zoom, so the hand-over has to match.

### Not recommended: unloading the line data of far countries
Rides need their countries loaded: the panel totals, the ridden overlay, crediting and migration.
Lines that cross a border are joined across countries (joinLine, LINE_FOLD, shared stations, FOOT
pointing across borders), so taking one country out cleanly is a large and risky change. If it is
ever wanted, it should only apply to countries with no rides, and only after 1-4 have been done.
Those four get most of the gain without touching the model.

## Together

Items 1, 2, 3 (the version that empties off-screen caches) and 4 would take session 2c from about
296 MB main + 166 MB workers to roughly 140-170 MB + 105 MB, and the GPU process down by about
100 MB. That is an estimate, adding the measured parts. The start view only drops with 10, or a
little with 7.

## How to compare a fix

Run the same sessions with `run.ps1 browse2` (pan, then knock-outs), `run.ps1 rides`,
`run.ps1 searchonly` and `run.ps1 pan_only_ru` from the scratchpad folder, with the server on 8800.
Compare the main heap and workers columns first.
