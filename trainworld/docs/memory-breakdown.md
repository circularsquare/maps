# Where a game's memory lives

A reference for anyone cutting memory: which process, worker and holder takes what on a big game, what each grows
with, and how to measure it again. Figures are Windows private bytes in MB, headless Chrome on the dev server (about
30 MB a context above production, T-2485; on a phone emulation about 0.4 GB above, T-3160) unless a row says otherwise.
Each figure names the note it was measured in.

## How to measure

`checks/memory-breakdown.mjs` (its header has the options). One run opens its own Vite and a throwaway headless
Chrome (1400 x 900, `?demandWorkers=auto`, so the page's own pool rule runs), imports a save, jumps to a focus city,
waits for the load's final, and reads:

- **load peak**: the 2 s sample with the most private bytes over every process of the profile, with each context's
  V8 heap and ArrayBuffers and the demand workers' WASM as the client reports it (`twDemand.client.memory()`);
- **settled**: 30 s after the final, after a forced collection: every context's heap, ArrayBuffers and
  `WebAssembly.Memory`, each demand worker's role (solving, aux, focus pool), Chrome's memory-infra accounting of the
  renderer and the GPU process (`lib/memory.mjs` `memoryDump`), the canvases and every MapLibre source's tiles in view
  and in its cache (`graphics`), and with `--snap` the page's and clock worker's heap snapshot summaries: biggest
  constructors and who holds the ArrayBuffer bytes (`lib/heapsnap.mjs`);
- **after pan**: the same after flying across 6 cities (`--pan na|asia`) and back;
- with `--edit`, whether a train count edit's solve asks for the figures on screen (`ShownStore`, below).

The two players' saves are `typical` and `big`. The T-5382 scorecard is a focus city alone against the same city inside a big save:

    node trainworld/checks/memory-breakdown.mjs nyc --focus nyc --pan na --snap --label nyc-alone
    node trainworld/checks/memory-breakdown.mjs na --focus nyc --pan na --snap --edit --label na-nyc
    node trainworld/checks/memory-breakdown.mjs compare nyc-alone na-nyc
    node trainworld/checks/memory-breakdown.mjs tyo --focus tyo --pan asia --snap --label tyo-alone
    node trainworld/checks/memory-breakdown.mjs asia --focus tyo --pan asia --snap --edit --label asia-tyo
    node trainworld/checks/memory-breakdown.mjs compare tyo-alone asia-tyo

`nyc` is `T-007-real-nyc.save` (109 lines, 1,756 stations), `tyo` the shipped Tokyo real network (1,933 stations),
`na` `na-day-491.save` (175 lines, 2,240 stations, 163 zones), `asia` `t3600-asianita-1852.save` (221 lines, 2,647
stations, 160 zones). The city-alone saves are not the big saves' own city networks, so a delta includes that
difference. `compare` prints every bucket at each stage and the MB above the city alone. A cold load of a big save is
5-8 minutes at one solving worker (T-3917). Output: `artifacts/trainworld/t5382/<label>.json`.

## The buckets

| Bucket | What it is | Grows with | Big save (Asia / North America, 1 solving worker, final + 30 s) |
|---|---|---|---|
| Solving worker WASM | every reached zone (fine or coarse), the market packs and corridor table, the network's set-up, its periods | zones reached, market packs, stops x samples | 1,489 (1,232 in use) / 1,325 (1,144) (T-3917) |
| Aux worker WASM | a commute copy of every open zone, fine (bubbles' cells and modes), zones open bare | zones open | 225 / 385 (T-3917) |
| Clock worker | the world: track model (WASM), lines, timetables, trains, ledgers, packed outlines copy | stations, track, trains, game days | JS 124 + buffers 168 + WASM 289 = 581 / 116 + 196 + 257 = 569 (T-3917) |
| Page JS + ArrayBuffers | UI state, drawn network, results and bubble sums, outlines, corridor table | network, zones shown, results | 202 + 260 / 158 + 257 at load; 284 + 933 (up to 1,215) / 227 + 686 after 15 min (T-3917) |
| GPU process | MapLibre's and the overlay's textures and buffers | tiles cached while flying, canvases | 426 -> 1,030 / 439 -> 1,019 over 15 min (T-3917) |
| Other workers | MapLibre's workers, commuters, shade, sums and the rest (below) | tiles parsed, geojson | 209 -> 326 / 216 -> 332 (T-3917) |
| Renderer outside any heap | Blink's partitions, malloc, compiled code, each worker's isolate, WebGL client side | contexts, script size, canvases | about 780 -> 1,170 / 720 -> 1,100 (T-3917) |

Totals: 4.2-4.3 GB settled, 4.9-5.5 GB at the load's peak, 5.3-6.5 GB after 15 minutes of play (T-3917). Each further
solving worker adds its own 1.2-1.4 GB on these saves. The 7,070-station player save took 7.7 GB at one worker with
2.36 GB of demand WASM (T-3757): about 70% of it outside the demand workers.

Rates: a reached zone is a median 3.0 MB in a solving worker (Shanghai 30, T-1169), coarse about 0.7 of fine
(`demandLod.ts`); a market pack about 2.0 MB, about 2.2 open per reached zone (T-1169); the whole tab about 0.8 GB per
1,000 stations (T-3757); a new game about 1.1 GB (T-3071).

## Inside each bucket

**Solving worker.** Asia 1,489: cities about 572, market about 662 (split by pass share, T-3373 B), 247 above the live
heap at the peak. WASM never shrinks (T-3472): 400-470 MB of Asia's sits empty once zones go coarse, and returning it
costs a whole re-solve (T-3492). Under the split pool (`?split`, on by default) each solving worker holds only its
zones and the market's holder (T-3373 B), so this is per worker, not per pool.

**Aux worker.** It opens every zone the solves cover, fine, with no everyday layer and no market (`demandWorkerPacks.ts`
`aux`), plus the zones open bare. It is never busy, so it answers the questions that need no period's result.
Its consumers (all `demandQueries.ts`, worker `auxAt`):
- `cityCells` (a zone's cell positions; the page keeps them per zone and frame): commuter bubbles for the zone in view
  and nearby zones (`commuterView.ts`), airport and attraction marks (`airportMarks.ts`, `attractionMarks.ts`), the
  station tool's catchment preview (`stationTool.ts`), the trip view (`tripView.ts`);
- `cellModes` (the bubbles' commuters by mode from the sums it is handed) and, for a bare zone, `bare`,
  `bareFlows`, `bareSquares`, `tripLengths` and `trip`;
- `zoneSquares` (a zone's 600 m squares): bare zones and zones being re-leveled first, else worker 0 then the aux;
- `cells` while a zone re-levels (T-4265: the aux keeps its copy while the solving workers reopen the zone).
Every one of these is about the zone in view, a zone beside it with bubbles on screen, or a selection. A station
click's riders, transfers and line figures go to the solving workers, not the aux. So the aux holding only zones on or
near screen has one cost: a question about a zone it closed waits for the zone to reopen there, which `whenOpen`
already handles for a zone still downloading. A phone (`phoneLoad`) has no aux worker: its solving worker answers
these (`auxShared`), so Stage 1 does not touch phones.

**Clock worker.** T-3071 and T-2485 found no single big holder on NYC (JS 127, buffers 103, WASM 65). On a phone
the packed outlines copy is 10 MB (T-3497) and the clock's buffers 60-66 MB (T-3160). The ledgers were about 1 GB on a
99 MB save before the fold (T-3757). On a big save its WebAssembly track model is about 0.23-0.27 GB and the rest is the
whole continent's track tables, strokes and cached result buffers (measured 2026-12-04, below).

**Page.** At load, T-3071 put NYC's 267 MB of buffers on the corridor table and market drives (151 MB) and bubble
sums. The growth in play was the workers' bubble sums of every zone, sent at each final (T-3493: 1,340 of 1,991 MB
arriving in 10 minutes on all-China); they are now sent only for zones on screen. Next by size (T-3493): the clock's
`trips.board` (2 hours sent again on each slice change), query answers, the rounds' `result.parts`. Each world state
also rebuilds the whole drawn network (`renderer.setNetwork`, 0.44-0.54 s, T-3917). After a collection the page
still held 0.37-0.41 GB more buffers than at load after 15 minutes (T-3917); `--snap` after `--pan` names the holders
(below): about 1,500 chained buffers and the track and sample tables.

**GPU process and MapLibre.** MapLibre 6.13.0 (`app/package.json` `^6.13.0`). The map is made in `map/mapView.ts`
`createMap` with no `maxTileCacheSize` or `maxTileCacheZoomLevels`, so MapLibre's defaults apply: each source keeps up
to (tiles across + 1) x (tiles down + 1) x 5 tiles out of view (`TileManager.updateCacheSize`), 60 for a 512 px
vector source at 1400 x 900, 100 at 1920 x 1080, 175 for a 256 px raster source at 1400 x 900. Every source has its
own cache, the GeoJSON ones included, and a cached tile keeps its GPU buffers. Only `video.tsx` touches it (it raises
the private `_maxTileCacheZoomLevels` to 40 for recording). The GPU process grew 0.6 GB in 15 minutes of flying
between cities (T-3917); on a phone after five jumps 12-13 tiles were cached a source (T-3497).

**Other workers.** The app's own: `clock`, `demand` (solving, aux; and the focus pool's while it runs), `demandSums`,
`commuters`, `shade`, `focusShade`, `outlineTopo`, `demFlat`, `realRoute` (track and street snapping), `ferryWater`,
`countryNear`, `placeSearch`, `diagram`, `gzip`, `cacheWrite`, `freezeTrace`; plus MapLibre's workers, which parse
vector tiles and hold every GeoJSON source's data and index. MapLibre's worker held up to 90 MB committed after the
basemap's tiles parsed, collected late (T-2802). The harness lists every worker by file.

**Renderer outside any heap.** On a phone's first line (T-2802): Blink's buffer partition 100-120 (26-28 of it script
sources, more on the dev server), the ArrayBuffer partition 72-94, WebGL contexts and canvases about 110, malloc
66-79. On the production Tokyo peak (T-3160): Blink's garbage-collected heap 290 (55 once collected), PartitionAlloc
299, malloc 105, WebGL and GPU transfer about 145. On the T-5382 saves it is 0.43-0.87 GB, of which the big save adds 0.1-0.2 GB;
the memory-infra table below shows `malloc` and the partitions moving most.

## Code facts the T-5382 stages stand on

- **`snapOn()` is false by default** (`demandClientSolve.ts` `snapOn`): it needs `!this.h.holding`, and the client
  makes a `Holding` whenever `SPLIT === "plan"` (`exactSum.ts`: the default unless `?split=0`),
  except a phone's one-worker pool, where `smallDevice()` turns it off instead. So no solve carries `snap`, no worker
  sends `shown`, and `ShownStore` stays empty on every default pool; the T-4220 edit aside finds no snapshot and does
  nothing (`demandAside.ts`, `asideNothing`). The worker side is shaped for the period split too: a local result's
  copy of touched populations is taken only when the worker holds some periods, not all
  (`demandWorkerSolve.ts`, `mine.length < PERIODS.length`), and the store keeps one worker's `zones` and
  `marketZones` (the newest), not the union a split pool's holders would send. Stage 3 reusing the store needs these
  three changed for holders that each send their own zones for every period. `--edit` shows it live (`lastSolve.snap`,
  `demand.shownBytes`).
- **MapLibre's tile cache** is the default above; Stage 2 sets `maxTileCacheSize` (and if wanted
  `maxTileCacheZoomLevels`) in `createMap`'s options, both public 6.13 map options.
  *Stage 2 done:* `map/tileCache.ts`; Settings' Map tile cache (8-60 tiles per source, Auto 12 on a
  `smallDevice()`, else 28) sets `maxTileCacheSize` at creation and live on the map and each source's
  `tileManagers` entry (private fields, as video.tsx's); video recording lifts it. `demFlat`'s terrain
  PNG cache is 5 x that count (was 400).
- **The aux worker's consumers** are the list above; none needs a zone off screen.
  *Stage 1 done:* `demandClient.ts` (`holdersOf`/`holds` solving holders only; `auxFetching`/`auxOpen`/`onAuxOpen`),
  `demandClientPacks.ts` (`auxWanted`/`auxKeepSet`/`ensureAux`/`fetchAux`/`whenAuxOpen`/`closeAux`, swept with
  `CLOSE_MS` 60 s and `KEEP_SPARE` 2), `demandWorkerPlan.ts` (`setupAuxCity` from `auxJobs`, kept by `pruneVersions`: the newest 6 and those on screen)
  and `demandWorkerQuery.ts` (lazy `cellModes` subzone setup on demand); `auxShared` (phones) unchanged.

## Recommendations for T-5382

Ordered by the 2026-12-04 numbers (MB above the city alone, NA / Asia, settled; after a flight in brackets) and Anita's
decisions above:

1. **Stage 1, aux worker on or near screen only**: aux WASM +302 / +135 (+268 / +134). Close an aux zone when it
   leaves the zones with bubbles on screen plus a margin, as bare copies already close (`sweep`, spare zones 60 s, at
   most 2 kept); reopen through `whenOpen`. Keep `auxShared` (phones) out of it. WASM keeps its high water, so the
   saving shows only if the aux never opens the far zones, i.e. at load too. Approved, audit for sense first. The aux's
   353-370 MB on NA equals a solving worker's, so a near-screen aux should come out near the 68 MB of the city alone.
2. **Stage 2, cap MapLibre's cache.** GPU process +0.2-0.34 GB in a flight on every save, and renderer `malloc`
   +0.2-0.5 GB. `openmaptiles` and `tw-real-*` sit at their 60 cap, `terrain-dem` at 110-121 of 150 with decoded
   `dem@rE` buffers in the page. `maxTileCacheSize` is one number for every source, so judge it by `--pan` (GPU process,
   renderer `malloc`, `dem@rE`, MapLibre workers at "after pan" against "settled"), and check `terrain-dem` apart.
   Approved, audit first.
3. **Stage 3-5, ghosting, an opt-in setting** (solving WASM +623 / +357, plus the aux and focus pool): with it on, a
   save opens showing the previous session's distant figures, then refreshes a city at a time (everything after a
   game update). Off, the game behaves as today. Needs the `ShownStore` changes above first (measured: store empty on
   both big saves). This is what moves the target: the solving WASM and the load peak (+2.1 / +1.5 GB) are the largest
   pieces, and nothing else in the table is as large and as removable.
4. **Stage 6 targets**, now with holders, in order: (a) the clock's continent-wide tables: +378 / +322 settled, +535 /
   +362 after a flight, of which the 0.23-0.27 GB track WASM is the world itself; the removable part is the cached
   `rows@Promise` buffers (23 MB NA), chained buffers (25-34 MB) and the sample tables; (b) the page: +160 / +272
   settled and +243 / +594 after a flight, about 1,500 chained buffers (52-74 MB, also on the city alone), `lastNet`
   sample and track tables held in both the page and the clock (about 40 MB), `dem@rE` (up to 15 MB), and 178-287 MB
   of buffer backing the snapshot cannot attribute; (c) renderer `malloc` and partitions (above).
5. **Reaching about 1 GB above the city alone** on NA needs back about 0.9 GB settled and 1.2 GB after a flight; the
   aux (0.3) and cache cap (up to 0.2 GPU + `malloc`) are within reach, ghosting must find the rest (the solving
   WASM's 0.6). Asia's 0.4 / 1.0 GB shortfall is smaller settled, and its page growth (+594) matters most there.
   Whether that is reachable is judged after Stage 1 and 2, with `compare` on the same four runs.

Gaps in this run: no load-peak WASM or per-role rows (the sampler cannot read WASM without a collection), no
after-pan renderer dump for `asia-tyo`, and no run at the 7,070-station class.

## Measured 2026-12-04 (T-5382 stage 0)

The six commands above, run once each on the dev server, 1,400 x 900, 4 cores, `errors: 0`; raw JSON in
`artifacts/trainworld/t5382/` (not in git). `nyc-alone` and `tyo-alone` are the city's own saves (109 lines / 1,756
stations; 133 lines / 1,933), `na-nyc` and `asia-tyo` the big saves focused on the same city. Pools: NYC alone and NA
3 solving + 1 aux; Tokyo alone 3 solving + 1 aux; Asia (`demandWorkers=auto`) 2 solving + 1 aux. Times from the import
to the final: 90 s (NYC alone), 270 s (NA), 160 s (Tokyo alone), 316 s (Asia). The sums below are worked from each
stage's saved `ctx` and `demand.mem`, with roles re-derived by `assignRoles` (greedy closest-WASM pairing; the saved
`role` fields of the first run mislabelled `na-nyc` settled's aux as solving and `asia-tyo` after pan's second solving
worker as the focus pool). They are by hand, so each is within 1-2 MB of what `compare` prints.

### Scorecard: city alone -> big save, MB (+ = above the city alone)

| | NYC load peak | NYC settled | NYC after pan | Tokyo load peak | Tokyo settled | Tokyo after pan |
|---|---|---|---|---|---|---|
| **All processes** | 3,012 -> 5,093 (+2,081) | 2,487 -> 4,393 (+1,906) | 3,289 -> 5,468 (+2,179) | 3,282 -> 4,828 (+1,546) | 2,663 -> 4,072 (+1,409) | 3,583 -> 5,547 (+1,964) |
| Renderer (the tab) | 2,450 -> 4,360 | 1,917 -> 3,711 (+1,794) | 2,508 -> 4,553 (+2,045) | 2,754 -> 4,048 | 2,120 -> 3,387 (+1,267) | 2,693 -> 4,516 (+1,823) |
| GPU process | 479 -> 648 | 495 -> 600 (+105) | 693 -> 821 (+128) | 444 -> 604 | 466 -> 605 (+139) | 801 -> 937 (+136) |
| Browser + utility | | 75 -> 82 | 88 -> 94 | | 77 -> 80 | 89 -> 94 |
| Solving WASM (all workers) | | 735 -> 1,358 (+623) | 735 -> 1,359 (+624) | | 870 -> 1,227 (+357) | 870 -> 1,327 (+457) |
| Aux WASM | | 68 -> 370 (+302) | 102 -> 370 (+268) | | 68 -> 203 (+135) | 102 -> 236 (+134) |
| Focus pool WASM | | 0 | 0 -> 68 (+68) | | 0 | 0 -> 68 (+68) |
| Clock (JS + buffers + WASM) | | 250 -> 628 (+378) | 436 -> 971 (+535) | | 250 -> 572 (+322) | 364 -> 726 (+362) |
| Page (JS + buffers) | | 223 -> 383 (+160) | 336 -> 579 (+243) | | 250 -> 522 (+272) | 326 -> 920 (+594) |
| Demand workers JS + buffers | | 184 -> 292 (+108) | 189 -> 286 (+97) | | 162 -> 147 (-15) | 194 -> 259 (+65) |
| MapLibre workers | | 16 -> 17 | 21 -> 22 | | 18 -> 20 | 28 -> 29 |
| Other workers | | 14 -> 14 | 30 -> 30 | | 24 -> 24 | 36 -> 83 (+47) |
| Renderer outside heaps (V8 used) | | 427 -> 649 (+222) | 659 -> 868 (+209) | | 478 -> 672 (+194) | 773 -> 868 (+95) |

The renderer rows of each stage add up (Tokyo settled: 357 + 135 + 322 + 272 - 15 + 2 + 194 = 1,267). The load peak is
the 2 s sample with the most private bytes (at 41 / 89 / 47 / 179 s from the start), which reads no WASM, so its rows
are processes only: 20 s into an edit the totals were 5,624 (NA, +156 over after pan) and 5,896 (Asia, +349), the
renderer taking all of it (4,553 -> 4,720; 4,516 -> 4,871) while the GPU fell 14 and 7.

Reading it:
- **The big saves cost 1.4-1.9 GB settled and 2.0-2.2 GB after a flight over the same city alone**, and 1.5-2.1 GB at
  the load peak. A ~1 GB target needs back 0.9 GB (NA) and 0.4 GB (Asia) settled, 1.2 / 1.0 GB after the flight.
- **Settled, the pieces above the city alone** (NA / Asia): solving WASM 623 / 357 (what ghosting reaches), the clock
  378 / 322, the page 160 / 272, the aux 302 / 135 (Stage 1), outside heaps 222 / 194, the GPU 105 / 139.
- **Flying makes the big saves grow where the small ones do not.** The page grows 243 / 594 MB (alone: 113 / 76), the
  clock 343 / 154 (alone: 186 / 114; the game runs, so some is ledgers and trains), outside heaps 209 / 95.
- **Asia's page is the outlier after a flight**: 522 -> 920 MB (JS 172 -> 271, buffers 350 -> 649) for 4.1 -> 5.5 GB.
- A **focus pool** (one 68 MB context beside the pool) shows after a flight on both big saves and Tokyo's own pan.

### Chrome memory-infra (`dump`), settled -> after pan, MB

| | NYC alone | NA | Tokyo alone | Asia |
|---|---|---|---|---|
| renderer `malloc/allocated_objects` | 80 -> 301 | 99 -> 589 | 94 -> 394 | 114 -> (no renderer dump) |
| renderer `partition_alloc` | 636 -> 864 | 1,159 -> 1,298 | 631 -> 801 | 1,066 -> (none) |
| of it `array_buffer` / `buffer` buckets | | 566 / 609 -> 698 / 667 | | 563 / 532 |
| `v8/workers/heap` | 100 -> 103 | 159 -> 178 | 105 -> 110 | 155 |
| `webgl` (2 contexts) | | 140 -> 160 | | 140 (115 + 25) |
| GPU `malloc/allocated_objects` | 52 -> 85 | 78 -> 110 | 54 -> 105 | 76 -> 128 |
| GPU `gpu/dawn`, `shared_images` | 47 -> 46 | 44 -> 52, 8 -> 15 | 44 -> 43, 5 -> 8 | 43 -> 44, 5 -> 32 |
| GPU process (private bytes) | 495 -> 693 | 600 -> 821 | 466 -> 801 | 605 -> 937 |

- **Renderer `malloc` is the flight's biggest unexplained mover**: +221 (NYC alone), +490 (NA), +300 (Tokyo alone); none of
  it is V8's heap (`v8/main` 117 -> 130 on NA), and NA's `malloc/partitions` allocator reads 154 -> 641. Candidates:
  decoded and parsed tile data, DEM and image copies; not yet attributed. The after-pan renderer dump of `asia-tyo`
  was empty (only the empty `Renderer 11024` row came back), so Asia has the settled figures only.
- The GPU process grows 0.2-0.34 GB in a flight on every save (NYC +198, NA +221, Tokyo +335, Asia +332): its
  `malloc` and shared images are part, the rest is not listed by memory-infra.

### MapLibre tile caches after the flight (tiles cached / cap)

`openmaptiles` 60/60 on all four (view 4-6); `tw-real-us` 60/60 (NYC alone, NA); `tw-real-jp` 21/60 (Tokyo alone,
Asia); `tw-real-cn` 52/60, `-kr` 12, `-tw` 9, `-hk` 12 (Asia); **`terrain-dem` 110 (NA), 114 (NYC alone), 121 (Tokyo
alone), 119 (Asia) of 150**, the most tiles of any source. Settled it was 9 of 150 (NYC) or 18 (Asia): the flight alone
fills these caches. The city-focus and zone sources hold 0-6.

### Heap snapshots (`--snap`): clock worker and page, MB

| | NYC alone | NA | Tokyo alone | Asia |
|---|---|---|---|---|
| clock heap total, settled -> pan | 260 -> 304 | 621 -> 630 | 257 -> 266 | 557 -> 561 |
| clock ArrayBuffer bytes held | 167 -> 209 | 475 -> 481 | 158 -> 167 | 404 -> 408 |
| page heap total | 245 -> 351 | 396 -> 461 | 265 -> 342 | 430 -> 607 |
| page ArrayBuffer bytes held | 97 -> 193 | 198 -> 253 | 111 -> 172 | 199 -> 362 |

Who holds the buffers (holder path = ArrayBuffer <- typed array <- property <- owner), after the flight:
- **Clock.** The track model's `WebAssembly.Memory` is the biggest holder (257 MB on NA as `[]@Memory <- []@Array`, 225
  MB on Asia as `cachedUint8ArrayMemory0 <- context@set_cash`): the same bytes the context table lists as clock WASM,
  so the snapshot's totals count it twice against the table. Then, on NA (Asia in brackets): 165 (244) chained
  ArrayBuffers 34 (25); `rows@Promise` 23 (5), 70 (39) cached result buffers; continent-wide `strokes` segments 15 (13,
  5,707 buffers); the `table@Map` track tables 14 + 7 + 4 (12 + 6); `band`/`stroke`/`lane` `tables@Object` 7 + 4 + 4
  (6); `pts` 6 (6; 10,663 / 18,921 buffers). All of it is the whole continent's track, whatever city is on screen.
- **Page.** The biggest holder everywhere is 1,460-1,570 chained `[]@ArrayBuffer` (detached or cached) buffers: 59 MB on
  NA (1,570), 74 on Asia (1,460), **52 on NYC alone (1,568)**, so it is a per-session cost that does not scale with the
  save but does with flying (NA settled 790 buffers, 10 MB; Asia settled 509, 61 MB). Then the same continent-wide
  track and sample tables the clock holds, held again by the page as `lastNet@ClockClient`: the former four-number track offsets 14 (12),
  `sampleBand` 7 (6), `samples` 7 (6), `sampleStroke` / `sampleBend` / `sampleLane` 4 each (NA); settled the same
  tables are `net@Object`. Then `dem@rE` terrain buffers (NA 5 MB in 18; Asia 15 in 60; NYC alone 9 in 35: the DEM tile
  cache's decoded copies), `loads` 6-10, `rings` 4-11 (711-2,556 buffers), `OneWayChevrons` 5.
- The page's `backing` in the context table (431 NA, 649 Asia after the flight) is far above what its snapshot reaches
  (253, 362): 178 and 287 MB of ArrayBuffer memory the snapshot cannot attribute, an open question for Stage 6.

### Live check of the `snapOn()` finding

`--edit` on both big saves: `holding` true (split pool), `curSnap` false, `lastSolve.snap` false, `ShownStore`
`shownBytes` 0, at settled, after pan and 20 s into a train count edit (NA 363 zones open, Asia 388). So the code finding
above holds on a real big game: no solve carries `snap` and the store never fills.

### Anita's product decisions (2026-12-04, `notes/T-5382-plan.md`)

Run the full measurement and keep this doc (done); Stages 1 and 2 approved if audited to make sense; ghosting
(Stages 3-5) is an **opt-in player setting**, off by default; with it on, distant cities stay at their last computed
riders and income; a big save opens showing the **previous session's** distant figures, and **after a game update
everything is fully refreshed** (rolling and bounded, so memory stays safe); target: work toward **about 1 GB above the
focused city alone**, without sacrificing other things; a click in a distant city may wait a few seconds; later stages
may run beside the v0.5 track rework.

## Caches & Memory Fixes Registry

**Last updated: 2026-12-04** (T-5452). If this date is old, a cache was probably added or capped without a row here: grep
`app/src` for `new Map` / `new Set` / `.clear()` and update both tables in the same change. Each row names a file and
symbol that existed on 2026-12-04; the caps are read from the code, not measured.

### What an edit replaces is let go

Once an edit replaces a network, a demand result or an edge map, only what is still on screen or in work keeps it (T-7397):

- Trip calculations: of all the solves in `DemandClient.log`, only the one in hand (and the focus pool's) holds what the
  workers sent, in `Solve.got`. Being replaced empties it (`workers/solveGot.ts` `replaceSolve`), so anything new a worker
  sends goes in `SolveGot`. The last final's results are kept apart, in `DemandClientPublish.settled`. A replaced solve
  holds its network (`Solve.svc`) weakly too (T-7423): whatever reads it later holds it itself (`settled`, a queued
  publish through `inOrder`) or needs only what the solve keeps (`ids`, `layout`, `cities`).
- A key that only says whether something kept is still fresh holds the old object weakly (`WeakRef`, `WeakMap`), and nothing
  kept with the new data may reach the old: a function made beside both keeps both, and one line's figures (or any slice
  of a result's arrays) keep the whole result's buffer (`PerLine`'s `dep`). A list that keeps rows
  from an earlier draw keeps that draw's variables: its row function reads the view from the signal (`LinesTab` `lineRow`).

### Major in-memory caches

| Cache | File and symbol | Cap / eviction | Owner | Check together with |
|---|---|---|---|---|
| MapLibre out-of-view tiles, per source | `map/tileCache.ts` `applyTileCache`, `tileCacheSize`; `map/mapView.ts` effect on `display.tileCache`; slider in `ui/SettingsTab.tsx` | the player's pick 8-60 tiles per source, step 4 (`TILE_CACHE_MIN/MAX/STEP`); Auto 12 on `smallDevice()`, else 28 (`tileCacheAuto`); `unboundTileCache` lifts it while `video.tsx` records | GPU (buffers) + Native (parsed tiles) | `demFlat` `tileBytes` (sized from the same count), MapLibre workers' GeoJSON data, `terrain-dem` |
| Terrain PNG bytes | `map/demFlat.ts` `tileBytes`, `demBytes` | LRU by re-insertion; `tileCacheSize() * BYTES_PER_TILE` (5) entries | Main (page ArrayBuffers) | MapLibre tile cache above; `dem@rE` decoded copies |
| Flattened DEM bitmaps | `map/demFlat.ts` (`ImageBitmap` from `workers/demFlat.worker.ts`) | none kept: a cancelled tile's bitmap is closed (`signal.aborted` -> `bitmap?.close()`), the worker's OffscreenCanvas leak was fixed in T-5382 6a | Main / Other worker (demFlat) | `tileBytes`, MapLibre `terrain-dem` cache |
| Water mask fetches | `workers/clockGround.ts` `waterFetches`, `waterSettled` | LRU by re-insertion; settled rasters beyond `WATER_KEPT` = 16 dropped, in-flight never; `WATER_FETCHES` = 32 at once | Clock | `ferryWater.worker.ts` `rasters`; the track model's own copy (`masksIn`) |
| Road crossings fed to the track model | `workers/roadFeed.ts` `RoadFeed` (`inModel`, `fetches`) | cleared on reset (`inModel.clear()`); no cap | Clock | `BusRoads` `tiles` (a separate copy of the same basemap tiles) |
| Placed zone lookups | `game/zones.ts` `placed` | cleared whole at 50,000 entries | Main | `game/boundaries.ts` `cache` (no cap) |
| Trip view rebuild guard | `map/tripView.ts` `builtOn` | one reference to the drawn network: not a cache, but a stale one pinned the old network until T-5382 6a; rebuilds when `overlay.renderer.net` differs | Main | `renderer.setNetwork`, `lastNet` held by the page and clock |
| Bus and rail road routing | `map/busRoads.ts` `BusRoads`: `tiles`, `legs`, `snaps` | `legs` cleared past 300, `snaps` past 400, all cleared on a graph reset; `MAX_TILES` 100 caps a leg's length, not the cache | Main | `RoadFeed`, `ferryWater` |
| Ferry water | `workers/ferryWater.worker.ts` `tiles`, `rasters`, `legs`, `assembled` | `KEEP_TILES` 160, `KEEP_RASTERS` 12, `KEEP_LEGS` 200 | Other worker | `clockGround` `waterFetches`, `ferry/ferryWater.ts` (page side) |
| Band memo | `map/lineBands.ts` `BandMemo` (`memo`): each sample's ribbon in typed columns (`RibbonPool`, `ShapePool`, `DepPool`, T-4310) | replaced when the network's bands are rebuilt (past 400 changed edges, the pools start again); interned ids never renumber while it lasts | Clock | `map/ribbonSlots.ts` `SlotState` (the lines' slots and Traffic ribbons) |
| Demand worker zone and market state | `workers/demandWorkerState.ts` `cities`, `everyday`, `marketParts`, `sumsByRound`, `cityOn`, `auxJobs`; `capRatio` | by open zones, never an inactive city (T-7505) (solving holders hold their assigned zones; dedicated aux holds only near-screen + bare zones, swept after `CLOSE_MS` 60 s, `KEEP_SPARE` 2); `auxJobs` capped at the newest 6 and those on screen (`pruneVersions`); `capRatio` drops its oldest past 32 | Solving / Aux | `demandWorkerPacks.ts` `reopenLater`, `spareParts`; `snapOn()` and `ShownStore` (empty by default) |

### Past memory fixes and regressions

Newest last; MB are what the task recorded, not re-measured here. Where a row has no number, the note has the detail.

| Date | Task | Fix | Commit | Impact |
|---|---|---|---|---|
| 2026-11-16 | T-3373 stage A | solving workers together keep within 17.5% of the memory budget | `b3d2ea95d` | about 0.5 GB (NYC, 2 workers) and 3 GB (all-China, 1) less; loads up to a third slower |
| 2026-11-25 | T-4187 | the clock worker's drawing cache on big player networks | see `notes/T-4187.md` | clock worker 323 -> 299 MB on an emulated iPhone, drawn map identical |
| 2026-11 | T-4310 | the bands' memo as typed columns (`BandMemo`) | see `notes/T-4310.md` | detail in the note |
| 2026-11-30 | T-3373 stages 6-8 | split-zones pool, slot pool, shared saves; on by default (`?perfOff=split` falls back) | `b3c985c09` (flip) | each solving worker holds only its zones and the market's |
| 2026-12-04 | T-5382 stage 0 | the measuring harness and this document | `8c9236e83` | the scorecard above |
| 2026-12-04 | T-5382 stage 6a | demFlat OffscreenCanvas leak, stale `tripView` `builtOn`, `waterFetches` LRU, `zones` `placed` cap | `62ec88383` | -276 MB on NYC (TASKS.md line) |
| 2026-12-04 | T-5382 stage 2 | Map tile cache slider with Auto cap, demFlat abort cleanup | `620db8af3`, `29e9d9a34` (tooltip) | -125 MB GPU and -465 MB combined pan growth, as briefed for T-5452; the doc's own record is only the Settings range and Auto values |
| 2026-12-05 | T-5382 stage 1 | Dedicated aux worker holds only zones on or near screen (swept like bare zones, lazy `cellModes` subzone setup) | `1a55d995e`, `04c0301b6` | NYC `memory-breakdown.mjs` (vs `nyc-alone`): aux WASM 65 MB settled (was 65; live 21 -> 15 MB), 65 MB after pan (was 97, -32 MB; live 35 -> 27 MB); combined with Stage 2 + 6a, after-pan GPU 693 -> 573 MB (-120 MB), renderer 2,508 -> 2,335 MB (-173 MB, renderer `malloc` 301 -> 81 MB), all processes 3,289 -> 2,996 MB (-293 MB) |
| 2026-12-21 | T-7397 | what an edit replaces is let go: replaced solves, the click grids' older networks, the marks' older results, the clock worker's edge maps | see `notes/T-7397.md` | page buffers over 12 minutes of play on a 5,884-station save: +158 -> +62 MB; the clock worker's share not measured |
| 2026-12-22 | T-7423 | older trip results and replaced solves' networks: the money, achievement and station figures' keys, the lines list's kept rows, the zoomed-out station layer | see `notes/T-7423.md` | New York save, two edits with the panels opened: 1 of 26 results' figures still held, and only the current network; MB not measured |

Measuring this again: `node trainworld/tools/perf_bench.mjs run <dist> --label L --saves typical --pan asia` records settled and
after-pan MB by bucket (GPU, page, clock, solving, aux, native) in `notes/perf-ledger.jsonl`; `perf_bench.mjs trend`
prints them by release, and a big save against its city alone when both were run (`na-nyc` / `nyc-alone`,
`asia-tyo` / `tyo-alone`). The bench's buckets are Windows private bytes of a production build, so they sit below
`memory-breakdown.mjs`'s dev-server figures.
