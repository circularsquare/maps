# T-8736: the downloadable game's own window, and packing satellite, hills and real railways

Planned 2027-01-01. Nothing built, no game run, no code changed. Builds on [T-3853-plan.md](T-3853-plan.md), [T-8512-A.md](T-8512-A.md), [T-8512-BC.md](T-8512-BC.md).
Marks: **[page]** = the owner's page read today through a summarising fetch tool, **[measured]**, **[read]** in code or notes, **[guess]**. Not legal advice.
Scripts and outputs: `../artifacts/trainworld/scratch/standalone2/`.

Anita, 01-01: "could we have these packaged into the download though? [...] it would be great if we could get it into the first released standalone version."

# The shape of the app (Anita, 01-01)

"we definitely want an online (no download) mode that is the default i guess lol. and if the downloaded ones are already available we can just use em"

- **The app opens and plays online with nothing downloaded.** It starts at the same start menu as the website. Nothing asks the player to choose places at the first start, or ever.
- **Downloading places is optional**, from a button the player can ignore.
- **Each file is taken from disk when it is there, else from the web.** That is decided file by file, so there is no online or offline mode to switch, and no setting.
- Satellite is a tick in the Places window, off at first. Without it satellite still plays online.

# Part 1. The three layers in a place's download

## What the game uses today [read]

| | Satellite | Hill shading | Real railways and snapping |
|---|---|---|---|
| Source | EOxCloudless 2024 everywhere; Japan's GSI photos and the US's USGS photos on top | Terrain Tiles on AWS | our own files, mostly OpenStreetMap |
| Address | `SAT_SOURCES`, `map/basemap.ts` | `TERRAIN_TILES`, `map/basemap.ts` | `regionsJson.ts`; `realgraph/` beside the trip data |
| Zoom, format | 0-14 JPEG (GSI to 18, USGS to 16) | 0-12 PNG, heights as colours | one file a country, zoom 0-13; `<cc>.rgr` for snapping |
| Default | off | on | on, faint |
| Read besides the eye | nothing | the line's cross section (`game/groundHeights.ts`). **Not prices**: those use our own ground files | snapping (`map/realSnap.ts`, `workers/realRoute.worker.ts`); station names come from the nearest real station (`map/realStations.ts`) |

## May we ship it

- **EOX 2024: no.** CC BY-NC-SA 4.0. Non-commercial means "not primarily intended for or directed towards commercial advantage or monetary compensation"
  ([licence](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en)). A free game with a suggested $5 is a grey area that neither the licence nor EOX settles. My reading:
  a store page that suggests a price is close enough to payment that we shouldn't rest a file we can't take back on it. Free on Steam with no donation would be easier to
  defend. EOX also bars commercial apps from its public tile server and sells offline packs separately [page: cloudless.eox.at/llms-full.txt]. The same doubt covers streaming it inside the app.
- **EOX 2016: yes by licence** (CC BY 4.0, [page](https://cloudless.eox.at/license-non-commercial)), but copying their server in bulk isn't addressed, so ask first. Hazy in Chengdu, Chongqing, Lagos, Guangzhou.
- **Earth Genome's yearly Sentinel-2 mosaic, 08-2025 to 08-2026: yes.** CC BY 4.0, files meant to be downloaded, 10 m, 17,849 squares from 60 S to 70 N, a finished colour
  picture in each ([page](https://source.coop/earthgenome/earthindeximagery-v7)). `sat2.md` passed over an older version as incomplete; this one is whole.
  **Looks** [seen, six cities, `standalone2/v7-six-cities.jpg`]: Singapore, Lagos, Chengdu and New York are clear, London is clear but dark and brown from a dry summer, **Mumbai has
  blue-grey haze patches with hard edges**. Other monsoon cities are not checked. North of 70 N there is no picture.
- **GSI and USGS photos**: online only. GSI copying may need an application; USGS is public domain but far too big at zoom 16.
- **Hills: yes.** About a dozen sources, all public domain, CC BY or open government licences, none non-commercial ([list](https://github.com/tilezen/joerd/blob/master/docs/attribution.md)); the
  EU's row names no licence there. The list must ship inside the app. The bucket is an open data set anyone may copy without an account; no bulk terms are stated.
- **Real railways: yes for the track and the snapping files** (OpenStreetMap, ODbL: credit, same licence, no copy protection). The track files also carry line names, partly from national registers;
  the game doesn't read them, so drop them when packing. **Station files: only where the terms were read.** Unread or unclear: EU countries taken from the RINF register, Israel, Malaysia, Iran,
  Turkiye, the ex-USSR guide (`licences-before-money/lic-transit.md`). A country left out loses its real station dots and name suggestions offline, nothing else.

## Size, in MB

Six sample tiles a place and zoom, 8 MB fetched in all, times the tiles a place touches with 10 km around it [measured]. With six tiles, read these as plus or minus a third. WebP is a picture format
a quarter to a third smaller than JPEG here. Earth Genome's own tiles may come out up to 1.4 times larger than EOX's re-encoded ones (`sat2.md`'s London sample).

| | Singapore | Toronto | New York | London | Japan |
|---|---:|---:|---:|---:|---:|
| Game data and street map (T-8512 estimate; London's game data guessed at 20) | 9 | 45-59 | 108-147 | 106-142 | 750-1,050 |
| Satellite to zoom 14 (10 m, as online) | 7 | 58 | 118 | 78 | 1,280 |
| Satellite to zoom 13 (20 m, soft) | 3 | 25 | 37 | 37 | 360 |
| Hills to zoom 12, heights to a quarter metre, WebP | 1 | 9 | 28 | 20 | 270 |
| Hills to zoom 12, as AWS has them | 3 | 25 | 94 | 82 | 545 |
| Hills to zoom 11, as AWS has them | 2 | 6 | 31 | 25 | 203 |
| Real track, stations, snapping: the whole country | 0.1 | 9.5 | 49 | 12 | 15 |
| Freight, abandoned and planned lines (setting "All") | 0.03 | 14 | 79 | 8 | 5 |
| **Total, all three at the recommended zooms** | **17** | **122-136** | **303-342** | **216-252** | **2.3-2.6 GB** |

World: real railways 361 MB without "All" (the 1.29 GB in T-3853-plan.md is everything noritetsu publishes). All zones: about 1.6 million hill tiles (32 GB packed), 23 million satellite tiles (about 190 GB) [guess from tile counts].

## Where our own copy comes from

| | From | Work | Machine | Storage a month [guess] |
|---|---|---|---|---|
| Real railways | on this PC | 30 min: drop line names, list by country | minutes | under $0.01 |
| Hills | AWS bucket, by zone | 60 min: fetch, round, pack | about 100 GB in small files: 1-2 days here, zone by zone | $0.50 |
| Satellite | Earth Genome, full squares about 370 MB each, 6.6 TB in all | 90 min, plus a cloud check of cities first | rented machine beside the data, about a day; five days or more here | $3 |

This PC has 47 GB free, so nothing whole-world is kept here. The street map's 104 GB world file needs the rented machine anyway: do satellite and hills in the same rental. `sat2.md` guessed $50-150 for satellite alone.
**One file per zone and layer**: every tile touching the zone, plus tiles in the 10 km around that touch no other zone. Rings that overlap neighbours would be downloaded many times over in a country.

## Recommendation

1. **Hills (zoom 12) and real railways go in every place's download, without asking.** They are on by default online, snapping needs one of them, and they add 1 to 77 MB to the four cities.
2. **Satellite (zoom 14) goes in the first release as one tick** for the whole Places window, off at first because satellite is off by default in the game and adds half to four fifths to a city. If its
   files aren't ready, the release doesn't wait: the tick comes later and satellite plays online.
3. **The picker shows one total per place**, with the tick adding to it: "New York, 205 MB", tick "Satellite pictures, 118 MB more". No tick per layer.
4. **Same zooms as online.** The game then has no second set of limits: a file on disk answers exactly what the web would.
5. **Don't stream EOX 2024 in the app.** Until our copy exists, the app uses EOX 2016 (one name, as T-8532 landing 7). Our copy can later replace 2024 on the website too.
6. Left out: GSI and USGS photos, and the "All" railway lines. Offline, "All" draws the passenger file's lines only.

The US railway file (49 MB) is a quarter of New York's base download. It is counted once for all US cities. Cutting it by zone would save about 45 MB but needs a second way to read it: not at first. A place takes its own country only, so Detroit has no Windsor snapping offline.

# Part 2. T-8736

## Model

**Every file the game fetches has one web address. The app is asked for it by that address and gives the same bytes, from disk if they are there, else from the web.**

One page setting, `tw-files`, holds the app's inner folder (`net/`). `fileUrl("https://host/path")` gives `app://trainsworld/net/host/path` with the setting, and the address unchanged without it, so the website behaves
as today. Trip data, ground, street map, hills, satellite and railways all pass through it. This replaces the plan's separate setting for the street map: one setting now, none later.

Why not simpler: the trial caught all https traffic in the app, which needs no page setting. But then sign-in, cloud saves and uploads would run through our code too, and any mistake there breaks accounts. Why not one setting per layer: six places to keep right.

Two landings, two tasks: T-8739 (the setting) and T-8736 (the app). T-8736 doesn't wait for T-8739: without the setting, the app plays from the web.

## T-8739: one address setting for the game's files (35-50 min)

- `game/dataBase.ts`: new `fileUrl`; `DATA_BASE` and `TERRAIN_BASE` pass their page settings through it. It joins text; a URL object would escape the `{z}` in tile addresses.
- `map/openMapTiles.ts`: `ROUTES` through it. `OPENFREEMAP` stays the web address, since it is compared with the style and with the index's tile addresses.
- `map/basemap.ts`: `TERRAIN_TILES` and the three `SAT_SOURCES` addresses.
- `map/regionsJson.ts` (`regionsJson`): each base from `noritetsuBases`, not in `rings.ts`, which workers share. An open tree, `t5900`, edits this file: land after it or merge.
- A small test: with no setting each address is unchanged; with it, the street map's index, its tile addresses, a hill tile and the railways' base all start with the inner folder, and `{z}` survives.
- `docs/code-map.md`, the `dataBase.ts` line. No track rule rows, no figure changes, no strings, no changelog item.
- Done: typecheck, `node trainworld/checks/ts-test.mjs src/game/dataBase.test.ts`, and one game run where map, hills and railways draw as before.

Files of T-8739: `trainworld/app/src/game/dataBase.ts#fileUrl#DATA_BASE#TERRAIN_BASE`, `trainworld/app/src/map/openMapTiles.ts#ROUTES`,
`trainworld/app/src/map/basemap.ts#TERRAIN_TILES#SAT_SOURCES`, `trainworld/app/src/map/regionsJson.ts#regionsJson`, `trainworld/app/src/game/dataBase.test.ts` (new), `trainworld/docs/code-map.md`.

## T-8736: the app (about 90 min)

New folder `trainworld/desktop/`, plain JavaScript, Electron 45.8.3 pinned. `package.json` names the version and nothing is installed by npm.

- **`main.cjs`**: registers `app://` with the trial's rights and opens one window on `app://trainsworld/`. A second start brings the first window forward (two would share one save store).
- **Lockdown**: sandbox on, page kept apart from the shell, no Node in the page, no popups, and the page can't leave its own address. A link opens in the player's browser only if it is `https:` or `http:`; anything else is dropped.
  The session refuses every request except `app://trainsworld/`, `blob:`, `data:` and the six file hosts below. The list lives in `files.cjs` and both users read it there. The account server joins it with sign-in (T-3853-plan.md section 10). Permissions: clipboard writing, storage and location; the rest refused.
- **Downloads and file windows**: in normal use Electron's own are left alone, so **Download as a file** asks where to save and **Load file** opens the picker. That is how saves move between the website and the app.
- **Closing** (also quitting): autosave runs every 60 s, and the write the page starts as it goes isn't waited for, so a plain close can lose the last minute [read: `clockState.ts`, `clockClient.ts`]. So the first close is held, and the app asks the page to save.
  The page answers saved or failed through the game's own `saveThen` (`workers/clockSaves.ts`), which waits for the real write. `saveBeforeReload` gives up after 1.5 s without saying whether it saved, so it isn't used. Saved: the window closes the normal way, so the
  page's other closing writes still run. At the start menu there is nothing to save and it closes at once. Failed, or no answer in 10 s (the game's own wait, `SAVE_WAIT_MS`): the app asks "This game isn't saved. Close anyway?". "Close" closes, past the page's own hold too (`saveSafety.ts`).
  "Keep playing" calls `stayInSlot`, so autosave goes on. A second click on the cross while waiting does nothing. A crashed page closes at once. Windows shutting down gets what a browser tab gets today.
- **`app/src/main.ts`**, beside `retryLoadsInPage`: one page-wide object with two calls, save-for-closing and keep-playing, built on `saveThen` and `stayInSlot` as that line is. Needed because the page's other handle on the game, `window.tw`, exists only with `debug=1`. The website never calls it.
- **`files.cjs`**: turns an inner address into a file or a web fetch. Three cases: the game's own files from the built folder; `net/<host>/...` from `files/<host>/...` in the app's data folder, else the web; anything else is "not found".
  Only the six file hosts are fetched: tiles.openfreemap.org, s3.amazonaws.com, data.anita.garden, tiles.maps.eox.at, cyberjapandata.gsi.go.jp, basemap.nationalmap.gov. No path may climb out of its folder. Byte ranges work from disk and
  web (the railways and trip tables need them). A web answer is passed on without its compression and length headers, since Electron has already unpacked it. Web answers are not kept on disk.
- **The page**: the built `index.html` with `tw-files` added as it is served. Nothing else in the build changes. A released app carries the published page, which names the web address of its trip data, and no trip data of its own.
- **Saves**: the game's own storage in `trainsworld` under the user's app data. That folder name and `app://trainsworld` never change after release: changing either hides every save.
- **`trial.mjs`**: the hidden run, cut down from `scratch/t8512bc/work/run.mjs`. It stays as the app's one check. One variable (`TW_APP_TRIAL`) makes `main.cjs` keep the window hidden and silent, answer its own question boxes as the trial says, save downloads into the trial's folder
  without asking, and use the trial's own data folder. The trial hands the file picker its file, as the old one did. Every process it or `main.cjs` starts has `windowsHide: true`; gates.mjs doesn't scan this folder.
- **Where the trial finds Electron**: `C:/Users/anita/projects/maps/artifacts/trainworld/electron/v45.8.3-win32-x64/electron.exe`. If it isn't there it stops and names the path. The orchestrator unpacks it there from
  `artifacts/trainworld/scratch/t8512bc/downloads/electron/electron-v45.8.3-win32-x64.zip`. SHA-256 `ecd177071a451c969516cc945187ea1c9dcd5c95804c852081e8d36a994c7600`, read 01-01 in
  https://github.com/electron/electron/releases/download/v45.8.3/SHASUMS256.txt ; the zip on disk has the same [measured].
- **Which build it loads**: `--dist <folder>`, by default `artifacts/trainworld/publish/v0.6-page/dist` (0.6, build mydbk250, all 4,950 zones beside it, 7.5 GB). That page has no web data address, so its trip data comes from disk and the map from the web.
  Two steps need another build. Closing needs one with the `main.ts` line: the orchestrator builds the tree's, since workers make no full builds. Playing with nothing downloaded needs a page with `tw-data` and `tw-terrain`: once 0.6 is published, the page in the website repo.
- `tools/opensource/export.py`: `desktop` goes public (AGPL covers the shell), its `node_modules` doesn't.

Not in it: sign-in, Community and leaderboards (the address has no dot, so `account.ts` finds no server and hides them [read]); reading packed map files (with the street map files); saves also as normal files; installers; updates.
`modded.ts` needs no change: a host with no dot counts as local [read], so T-3853-plan's landing 2 loses that half.

**Done when** (`node --test trainworld/desktop/files.test.mjs`, typecheck, then `trial.mjs`, 3 cores claimed, when the computer has room):
1. Unit test: own file, byte range, missing file, climbing path, unknown host, disk before web, compression header dropped; the request list passes the app and six hosts and refuses others, `file:` included; only `https:` and `http:` links go out.
2. The typical save opens with the street map drawn from the web, and has the same lines, stations and riders as Chrome on the same build in the same run.
3. **Closing** (tree's build): rename a station, close within a second, start again: the new name is there. Once more with the page's answer held back: after the limit the question is asked, "Keep playing" keeps the game and it still saves. At the start menu the window closes at once.
4. **Moving saves**: the typical save goes in through Load file; Download as a file writes one; Chrome loads it on the same build with the same lines and stations.
5. One ground file put in `files/` by hand is served from disk with its host refused. Street map and hills through the setting wait for T-8739's build; until then the unit test covers their addresses.
6. **Nothing downloaded**: a new city opens with data, ground and map all from the web and an empty `files/`. Waits for a published page, as above; if it isn't there yet, the report says this step is open.
7. The window never showed, no dialog opened and no process is left.

If the web map is slower to appear than in Chrome in the same run, report it. MapLibre's worker hands any address that isn't http to the page's main thread [read], so street map tiles take one more step in the app. Electron and Chrome were level from disk.

**Linux**: same code, not run here. First tried with the packages (landing 10 of T-3853-plan.md).

## Production files

- trainworld/desktop/package.json (new)
- trainworld/desktop/main.cjs (new)
- trainworld/desktop/files.cjs (new)
- trainworld/desktop/files.test.mjs (new)
- trainworld/desktop/trial.mjs (new)
- trainworld/app/src/main.ts#retryLoadsInPage (one line beside this call)
- trainworld/tools/opensource/export.py
- trainworld/docs/code-map.md

## Readers of what moves (master, 01-01)

| Thing | Readers | Owner after |
|---|---|---|
| `DATA_BASE`, `dataUrl` | `diagram/view.ts:806`, `game/placeSearch.ts:51`, `game/dataFiles.ts:20`, `game/marketRule.ts:319`, `game/placeList.ts:42`, `game/walks.ts:43`, `map/coarseOutlines.ts:225,251`, `map/realSnap.ts:139`, `map/regionWater.ts:10`, `ui/NewGame.tsx:128`, `workers/clock.worker.ts:281`, `workers/clockClient.ts:516`, `workers/demandClientPacks.ts:910,1253` | `dataBase.ts` |
| `TERRAIN_BASE` | `workers/clockClient.ts:516` | `dataBase.ts` |
| street map address | `map/basemap.ts:95,395`, `map/busRoads.ts:112` (its template also feeds `roadFeed` and the ferry tool) | `openMapTiles.ts` |
| `TERRAIN_TILES` | `map/basemap.ts:313` (`terrainUrl`), from there `basemap.ts:329,332`, `game/groundHeights.ts:44` | `basemap.ts` |
| `SAT_SOURCES` | `map/basemap.ts:106,132,508` | `basemap.ts` |
| railways' base | `map/realNetwork.ts:127`, `map/realStations.ts:106`, `map/realSnap.ts:123` | `regionsJson.ts` |

## Deletes

Nothing in the game. `scratch/t8512bc/work/app` (the throwaway shell) goes when `trial.mjs` passes.

## What the player will see

On the website, nothing. In the app: a window with the same start menu and the same game, online, with nothing to download or choose first. The account buttons are missing. Links open in their browser. Closing and reopening keeps every game, the last edit included.
If a save takes longer than 10 s or fails, the app asks before closing.

Strings (drafts, new, shown only by the app): "This game isn't saved. Close anyway?", buttons "Close" and "Keep playing". When a save fails, the game's own notice shows too ("This game could not be saved. Download it as a file before leaving.", reused).

**Not asked for**: none built. Ideas: should the window reopen at the size and place it was left? Should F11 make it full screen?

Edit time: untouched. Derived state: none. Track rules: 0 rows added or removed. Goals: none further away; Saves 1 holds, the save format is the same.
Builder: Claude (`node --test` and `trial.mjs` are refused for Gemini workers). Times: changes of 40-150 added lines took a median 95 minutes from launch to landing over the last 300 landings, 150-400 lines 203, queueing included.

## What can be built now

| | Minutes | Touches simulation or data files |
|---|---:|---|
| T-8736, the app | 90 | no: a new folder and one line in `main.ts` |
| T-8739, the address setting | 35-50 | no: four map files, after `t5900` |
| T-8741, a 40-city look at Earth Genome | running | no; Anita's yes 01-01 |
| The hills packer, tried on Singapore and Toronto | 60 | no; about 30 MB from AWS |
| Railway files for packing, and reading the unread register terms | 30 + 60 | no: copies, noritetsu's own files untouched |

Waiting: the list of places (trip data is being rebuilt), street map files (rented machine), the Places window (T-8735, her yes), the edge and saves that need places.

## Not checked

Whether the WebP hill tiles decode to exact heights in the game (PNG at the same rounding is 1 / 13 / 41 / 28 / 442 MB for the five places). Seams between Earth Genome squares. Its colours against EOX 2024 side by side. Terms of the unread registers. Anything on Linux. Rental price.

VERDICT: simplest
