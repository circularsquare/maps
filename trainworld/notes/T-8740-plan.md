# T-8740 plan: hills and real railways packed per place

Written 2027-01-02 against master a33125a27. Read and measured here: the code, the held railway files, every region's OSM stops, tile counts for three places. Not run: the window, a real hill download. Nothing was downloaded. [guess] marks what isn't measured. The licence lines are my reading, not legal advice.

Anita, 01-01: both in the first release, downloaded per place; online play stays the default and keeps today's sources; a downloaded place may differ a little ("can have the 2 versions").
## Differs from what was asked
- **Hills can't be made from files we hold.** We have no heights, only the ground's price classes. They need a fetch from the address the game already uses ("Downloads that wait").
- **The packed stations take names and places from OpenStreetMap only**, so a few differ from online play. This removes every other railway source from that file.
- "Per place" is **per zone for hills, per country for railways**, as T-8736 sized them. Toronto's download has Canada's railways and none across the river in Detroit.
## 1. Simplest model
**Invariant: a packed file answers the same web address as the online one. The game never knows which it got; only `desktop/files.cjs` does.** So nothing in `app/` changes. Track rule rows added or removed: 0.
- **Railways** are a few files a country. They go in a folder with the same names as on the web, and `files.cjs` already serves those, byte ranges included.
- **Hills** are many small tiles: 72 for Singapore, 15,217 for Japan, about 1.6 million for the world. They go in one SQLite file per zone. `files.cjs` gets one lookup: tile address, then the zone files, then the web.

Why nothing simpler works:
- Loose hill files need no lookup, but installing and deleting hundreds of thousands of small files is slow on Windows, and neighbouring zones share tiles, so removing one zone would have to know about the others.
- PMTiles would need a reader in the window, which has no npm packages. Electron 45.8.3 has SQLite built in (`node:sqlite`: seen in its binary, not run yet, so landing 3 starts by trying it).
- **The satellite pictures (T-8741) use the same file format.** Its program writes one file a country and leaves the cut per zone to this task.

**The tile file**, for hills and satellite: table `tiles(z, x, y, bytes)`, key z/x/y; table `meta(key, value)` with layer, zone, content type, zoom range, bounds, credit lines, date made. Written under a temporary name, then renamed.

**Which tiles a zone holds:** zoom 0-12, each tile that touches the zone, or its 10 km ring where no other zone lies (T-8741's rule). Each file is whole by itself. The repeats cost Japan 22% (18,614 tiles in 41 files, 15,217 different). No tile is left out for being sea: an absent one would look like a failed download.
## 2. The program
`trainworld/tools/offline_layers.py`, same shape as `satellite.py`:

| Command | Does |
|---|---|
| `plan <country or zone>` | counts tiles and bytes, lists the addresses and the railway files; no network |
| `rails <country>` | makes the railway files from held ones; no network |
| `hills <country or zone>` | fetches, rounds and packs the hills; goes on where it stopped; has a byte cap |
| `check <country or zone>` | reads everything back: tile list complete, tiles open, sizes, credits, no field the game doesn't read |

Kept in `artifacts/trainworld/offline/<CC>/`, out of git: `plan.json`, `report.json`, `credits.json`, `hills/<zone>.sqlite`, `rails/`, plus `raw.sqlite` (tiles as fetched; deleted once `check` passes).

**Railways, per country:**
- **Track** (`<cc>.pmtiles`): only the `track` layer with `k`, `r`, `n`, `x`, all that `realNetwork.ts` reads. Line names, colours, widths and the points layer go. Tried on sg, ca and jp: 587,958 pieces came back with the same shape.
- **Stations** (`stations.json`): each published station is matched to its OSM stop, by its own OSM id, else the nearest stop within 500 m, one with the same name first. Place, name and English name come from that stop. No stop: left out. Fields `n`, `e`, `x`, `y`, `l`.
- **Lines** (`lines.json`): id and kind only.
- **Snapping** (`<cc>.rgr`): as it is.
- **`regions.json` and the snapping `index.json`** go in each country's folder, whole (1.6 MB, 0.5 zipped), so a country works alone.
- Not packed: what the "All" setting adds (freight, abandoned, under construction). Offline, "All" shows the normal network.

Folder: `rails/data.anita.garden/noritetsu/...` mirrors the web. The snapping files sit in `rails/realgraph/`, because their web address has the game's version in it. The Places window (T-8772) puts them under that version, as it does the zone files.

**How well OSM covers the stations** (all 121 regions, 130,481 stations): 115,248 have an OSM id, 14,673 more have a stop within 500 m, **560 have none**. About 1,760 matched ones have another name. Half of the missing are Georgia (119) and Kazakhstan (161): landing 1 looks at why before leaving them out. Switzerland (about 620 other names) and Hong Kong (234 of 254) differ most.

**Hills:** rounded to a quarter metre, lossless WebP. 13 kB a tile in Singapore, 18 Toronto, 19 Japan; PNG is 40-65% bigger. Fetching follows `satellite.py`: one request at a time, a gap, a byte cap, back-off on 429/503, stop at 401/403, a generic client name.
## 3. Sizes
| | Singapore | Toronto | Japan, 41 zones |
|---|---|---|---|
| hill tiles in the files | 72 | 396 | 18,614 |
| **hills packed** (six sample tiles each, ± a third) | 0.9 MB | 7 MB | 360 MB |
| hills fetched once | 3 MB | 20 MB | 590 MB |
| track, now → packed (measured) | 0.08 → 0.06 MB | 7.98 → 5.55 (Canada) | 10.52 → 6.77 |
| stations and lines, now → packed (measured) | 0.04 → 0.02 | 0.36 → 0.13 | 2.28 → 0.98 |
| snapping (measured) | 0.03 | 1.37 | 3.16 |
| **railways packed**, with the 1.6 MB of outlines | 1.7 MB | 8.6 MB | 12.5 MB |

World: railways 361 MB before slimming, hills about 32 GB (both T-8736). The world's hills are made on the rented machine with the street map and the satellite, not here.

**Land between zones** (for T-8772, not built here): at zoom 12 Canada's gaps are about 415,000 tiles and 6 GB. One coarse file a country to zoom 8 or 9 would be about 45 or 170 MB for Canada [guess]. Without it the land there is flat grey offline; prices and building don't change.
## 4. What the window reads, landing 3
In `desktop/files.cjs`, `answers` gets one step between disk and web: an address of the hills' form is looked up in `files/tiles/hills/*.sqlite`.
- It is a small table, address form → layer, so satellite is one more row.
- Files open once, read-only. Bounds in `meta` say which to ask. The content type comes from `meta`, not from ".png".
- A way to close and forget a zone's file, since Windows won't delete an open one. T-8772 calls it.
- A broken or half-written file counts as absent and the web answers.

To check there, in the trial's hidden window:
1. **Exact heights.** The game labels the bytes "image/png" when it decodes them (`groundHeights.ts:27`). Chromium should go by the bytes themselves. If not, pack PNG: Singapore 1.3 MB, Toronto 10, Japan 590.
2. **Outside the packed tiles** the map should stretch a lower zoom (read in MapLibre's source, not run).
3. **Snapping beside a country that isn't there** (Singapore without Malaysia): the click answers and doesn't hang.
## 5. Readers (nothing moves; each keeps its owner)
| Thing | Readers | Owner |
|---|---|---|
| hill tiles | `map/basemap.ts:330,333`, `map/demFlat.ts:40,139`, `game/groundHeights.ts:44` | `basemap.ts` `terrainUrl` |
| `regions.json`, railway base | `map/realNetwork.ts:130`, `map/realStations.ts:107`, `map/realSnap.ts:123` | `regionsJson.ts` |
| `<cc>.pmtiles` track | `map/realNetwork.ts` | same |
| `stations.json`, `lines.json` | `map/realStations.ts:137,161,165,247-250` | same |
| `.rgr`, its `index.json` | `map/realSnap.ts:139`, `game/realGraph.ts`, `workers/realRoute.worker.ts` | `realGraph.ts` |
| files on disk | `desktop/files.cjs` `fromDisk` | `files.cjs` |
## 6. Licences: may it be in a download, with which credit
Pages read 01-02 unless another date is given.

**In the packs:**

| Source | Redistribute? | Credit |
|---|---|---|
| OpenStreetMap (track, snapping, packed stations) | yes, ODbL (read 12-30) | "© OpenStreetMap contributors, under the Open Database License", the licence's link or text, and the packed files stay open: no lock on them, and we say where to get them |
| Hills, [Terrain Tiles](https://github.com/tilezen/joerd/blob/master/docs/attribution.md) | yes for Singapore, Toronto, Japan | SRTM, GMTED2010 and 3DEP: "courtesy of the U.S. Geological Survey"; ETOPO1: NOAA; Canada: "Contains information licensed under the Open Government Licence - Canada" |
| the same, elsewhere | yes: Australia, Austria, Norway, New Zealand (CC BY), UK (OGL), Mexico (INEGI free use), EU-DEM (name the source, say it is modified) | each one's line from that page; we ship all of them everywhere |
| the same, ArcticDEM (far north) | **open**: the page calls it an unlicensed product, the makers' page only asks for acknowledgement | the makers' wording |

**Used in noritetsu's own station and line files, so online only. None is in the packs as a name or a place:**

| Source | Redistribute? | Credit, or what is open |
|---|---|---|
| Malaysia, data.gov.my | yes, CC BY 4.0 ([FAQ](https://developer.data.gov.my/faq)) | name data.gov.my; the page doesn't speak of the train feed by itself |
| Singapore | yes, commercial too ([licence](https://data.gov.sg/open-data-licence)) | dataset, date, source, "Singapore Open Data Licence version 1.0", link |
| Hong Kong | yes, commercial too ([terms](https://data.gov.hk/en/terms-and-conditions)) | the Government, the source body and DATA.GOV.HK; we'd cover claims against them |
| US (FRA), Canada, France, Britain, Japan (N02), Taiwan, Australia | yes (read 12-30) | as in `notes/T-3853-credits.md` and the 12-30 notes |
| Switzerland, BAV | likely: search results quote "Open use. Must provide the source" | **open**: the terms page refuses automated reading (403) |
| Germany, Mexico, Argentina, Thailand (CC BY 4.0), Norway (NLOD) | yes by noritetsu's own notes | **not re-read**: Mexico 403, Norway 406, Argentina's page moved, Thailand's shows no terms, Germany not tried |
| EU railway register (RINF) | **open** | its [terms](https://www.era.europa.eu/system/files/2022-11/rinf_terms_of_use_en.pdf) say the entries belong to whoever issued them and give no reuse licence. The agency's [general notice](https://www.era.europa.eu/content/disclaimer-and-copyright-notice) allows copying with credit, but for its own material |
| Israel, ministry timetable | **open** | the page came back empty; a forum copy reads as a disclaimer with free use |
| Iran, iranrail.net | **open** | the site is suspended; no terms to read |
| Türkiye, TCDD | **open** | no terms on its front page |
| Former USSR, Tariff Guide No. 4 | **open** | only a copyright line; its preface calls the data public (noritetsu's notes) |

**One thing stays from those sources:** the yes/no marks for "no passenger line here" on track (`n`, `x`) and each line's kind. They are our own judgement, made partly by reading the registers. I'd keep them: no name, place or table of theirs is in the file.
## 7. Downloads that wait for Anita's yes
Address: `https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png`, open, no account.
- **Singapore 3 MB and Toronto 20 MB**: landing 2 needs these.
- **Japan 590 MB**: only to measure a whole country. 15,217 requests, one to two hours. Can wait for the world run.

The railways need no download.
## Deletes
Nothing in the game. `raw.sqlite` after a good `check`. Once `offline_layers.py` works, the trial scripts in `artifacts/trainworld/scratch/hillsrail/` and `standalone2/hills.py`.
## What the player will see
Online and on the website: no change. In the downloaded game with a place on disk and no internet: hills, the cross section's ground line, the real world network, its stations, and snapping to it. Some station names differ from online. No new text in this task; the credits lines belong with T-3853's credits page.

Not asked for: nothing.
## Edit time, derived state
Edit time: none. An edit reads none of this except snapping, whose file is the same. Derived state: none in the save, none to rebuild. The packs come from noritetsu's files and are made again when those are published again.
## Production files
Landing 1, railways from held files:
- `trainworld/tools/offline_layers.py` (new)
- `trainworld/tools/test_offline_layers.py` (new)
## Later landings' files
Landing 2, hills: the same two files.
Landing 3, the window: `trainworld/desktop/files.cjs#answers` and a new tile lookup in it, `trainworld/desktop/files.test.mjs`, `trainworld/desktop/trial.mjs` (a step "packed"). Start it after T-8753 lands if that touches these.
## Done commands and tests
- **1:** `python trainworld/tools/test_offline_layers.py`, then `plan`, `rails` and `check` for SG, CA and JP. System Python: the maps venv has no pmtiles reader. Tests on a made-up region: unread fields gone and shapes equal; a station takes its OSM stop's name; one with no stop is left out; two runs give equal files. A picture of Toronto's packed track and stations beside today's.
- **2:** the same test file with a fake server: stops and goes on without asking twice, stops at the cap and at 403, `check` finds a missing tile, heights within an eighth of a metre. Then Singapore, then Toronto.
- **3:** `node --test trainworld/desktop/files.test.mjs` (from the file, from the web when absent, broken file, closing) and the trial's "packed" step with all web hosts refused: Toronto shows hills and real track, a click snaps, and the three checks in section 4 pass.
## Goals
No fare, rider, cost or building rule is touched, so no goal in GOALS.md moves. It gives offline play the two layers she asked for.
## Estimate
| Landing | Minutes | Builder | Waits for |
|---|---|---|---|
| 1 railways | 85 | Sonnet or a Gemini worker | nothing |
| 2 hills | 80 | the same | 1, and the yes for 23 MB |
| 3 window | 75 | Claude (Gemini may not run its tests) | 2, T-8753 |

Later, tasks of their own: cutting the satellite per zone into this format (after T-8741), the world run and hosting, the Places window and the land between zones (T-8772).
## Open questions
- Ask Anita: may landing 2 fetch the hills of Singapore and Toronto, 23 MB, from the public address the game already uses?
- Ask Anita: in the download, real stations take OpenStreetMap's names, so about 1 in 70 reads differently from online and up to 560 of 130,000 are missing. Fine? I'd say yes.
- For the orchestrator: ArcticDEM before the far north is packed, and the open rows above for online play, which already uses those files today.

VERDICT: simplest
