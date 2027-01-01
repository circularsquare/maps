# T-3853: plan for the downloadable game

Written 2026-12-30 by a planning agent. Nothing built, no game run. It builds on [T-3853-design.md](T-3853-design.md) (12-29), whose
first question Anita has answered: one release, with offline places in it, no rush.
Marks: **[read]** in code or docs, **[measured]** from files on this PC, **[web]** from the page linked, **[guess]** worked out or remembered.
Scripts and outputs: `../artifacts/trainworld/scratch/standalone/` (`sizes`, `units`, `layers`, `churn`: a .py and a .txt each).
12-31: trials A, D and E are done. A is [T-8512-A.md](T-8512-A.md), marked **[seen]** below. Sizes in sections 2, 3 and 6 are now from `place_sizes.py` there; credits are in [T-3853-credits.md](T-3853-credits.md).
2027-01-01: trials B and C are done too ([T-8512-BC.md](T-8512-BC.md)). Satellite, hill shading and real railways are now planned into the downloads, and the app has its own plan: [T-8736-plan.md](T-8736-plan.md). Where the two differ, that one holds.

Settled already, not reopened: T-3853, T-3988 (itch.io, $0 or donate, $5 suggested), T-3729 (Steam, free) in [TASKS.md](../TASKS.md); no
offline cache on the web version (T-3815, [DECISIONS.md](../DECISIONS.md)); after 0.6 ([plan-0.6.md](plan-0.6.md)).

## 1. The shape

An Electron app (a small program with its own copy of Chrome inside) that opens the same built game as the website. The page asks for
its files at one address inside the app. The app answers from the computer when it has the file, and from the web when it doesn't. So
with internet the whole world plays as on the web, and without it the downloaded places play.

**Online is the default (Anita, 01-01):** "we definitely want an online (no download) mode that is the default". The app opens and plays with nothing downloaded, and nothing asks the player to choose places at the first start.
Downloading places is optional. Each file is taken from disk when it is there, else from the web, file by file, so there is no mode to switch.

Why it fits: the page already looks for city data beside itself unless a line in the page says otherwise ([dataBase.ts](../app/src/game/dataBase.ts))
[read]. The app needs no second way of loading.

Trip data is tiny. The street map is nearly all of a download, and we don't have our own copy of it yet.

## 2. What the game gets from the internet

World sizes are raw files on disk [measured] unless marked. "Published" means compressed, about 0.46 of raw.
What happens without each file is from trial A (the published 0.5.2.1 with every outside address blocked) where marked [seen], else [read].

| What | From | World | New York | Japan | Without it today | Offline player gets |
|---|---|---|---|---|---|---|
| Game: code, trip rows, 15 languages, fonts, flags | anita.garden | 64 MB | same | same | nothing starts | in the app |
| Sounds (6 short files; there is no music) | anita.garden | 0.25 MB | same | same | silence | in the app |
| City data, 5 files a zone, 4,950 zones | data.anita.garden | 6.58 GB, 3.17 GB published [measured] | 10.8 MB, 4.9 published | 89.7 MB, 38 published | a new city opens empty and grey; a save opens, its clock runs, no fares come in and it loses money [seen] | per place |
| Same with the neighbours it needs (section 6) | same | - | 34.8 MB, 13 zones, 14.6 published | 90.9 MB, 44 zones, 39 published | border trips missing | per place |
| Long-trip tables (market-drives, market-zones; the corridors table is among the game's own files) | same | 12.8 MB with corridors | same | same | no trips between cities | in the app |
| Zone outlines, coarse sea | same | 17.6 MB | same | same | no outlines; sea counts as land | in the app |
| Ground for building costs | same | 751 MB | 1.2 MB | 2.9 MB | Construct is refused | per place |
| Real network starts | same | 4.6 MB | - | - | the menu stays and says it could not be downloaded [seen] | in the app |
| Real track for snapping | same, and the real railway overlay's files | 154 MB, plus the overlay | US 27.9 MB, plus the overlay's 39 | 3.2 MB and up, plus the overlay's 10.5 | the button stays lit and does nothing [seen] | with the country and its overlay |
| Name index for far searches | same | 371 MB | - | - | finds only near places | online only; each place has its own names |
| **Street map** (roads, water, names) | OpenFreeMap | 104 GB [[web](https://btrfs.openfreemap.com/areas/planet/20261227_080001_pt/planetiler_out.log)] | 400-600 MB whole [guess] | about 2.8 GB whole [guess] | blank land; no new bus or ferry line; road crossings are free, and nothing says so [seen] ([T-4275.md](T-4275.md)) | per place, slimmed |
| Hill shading, line cross sections | AWS Terrain Tiles | not measured | not measured | not measured | flat look (shading is on by default); the cross section is a flat strip at 0 m [seen] | per place, about 28 MB for New York, 270 for Japan (T-8736) |
| Satellite pictures | EOX, GSI, USGS | not measured | not measured | not measured | a plain background when switched on, nothing said [seen; USGS not tried] | per place behind one tick, from an open source instead of EOX 2024: about 118 MB for New York, 1.3 GB for Japan (T-8736); GSI and USGS photos online only |
| Real railway overlay | data.anita.garden/noritetsu | 1.29 GB, of which the game reads 0.29 GB by default | US 39 MB, 61 more for extras | 10.5 MB, 3.5 more for extras | no overlay, though it is on by default; no snapping to real track either [seen] | per country, without the extras (T-8736) |
| Accounts, cloud saves, Community, leaderboards, Friends | market.anita.garden | - | - | - | buttons hidden, game plays; after one failed check nothing more is asked for [seen] | when online |
| Sending feedback | same | - | - | - | says the server seems to be down and keeps the message [seen] | when online |
| Play counts, crash counts, achievement counts | same | - | - | - | never asked for [seen] | when online |
| Google sign-in | accounts.google.com | - | - | - | hidden with the other account buttons [seen] | see section 8 |
| New version check | the page itself | - | - | - | says no | itch, Steam or a small check |
| "Current location" in the new game menu | the browser, which may ask the internet | - | - | - | not tried | when online |
| Links out (Discord, Ko-fi, Wikidata, About) | their own sites | - | - | - | not tried | when online |

The blank-land row matters most. The same map files price road crossings (`workers/roadFeed.ts`), route buses (`map/busRoads.ts`) and find
ferry water (`ferry/`). A plain background would be a different game.

The street map can be missing in two ways, and the game treats them differently [seen]:
- **Its index doesn't load** (offline from the start): Construct goes ahead with road crossings free. The bus tool says "Too far from a road",
  which is false. The ferry tool says nothing for 40 s, then that the water did not load. A note blames an ad blocker.
- **The index loads and map pieces don't** (the edge of a downloaded place; probably also internet lost during a game): Construct is refused
  with "The roads here did not load. Try again.", the ferry tool answers at once, and no note says the map is missing.

Snapping follows the real lines drawn on the map (`map/realSnap.ts`), so the 154 MB of real track is no use offline without the overlay's files
and its list of regions (`regions.json`, 1.6 MB).

## 3. How big a download is

- **The app itself**: about 205 MB as a Windows download, plus a zoomed-out map of the world (size unknown until trial C). Electron
  45.8.3 is 159 MB zipped for Windows, 124 for Linux, 121 for new Macs [[web](https://github.com/electron/electron/releases)]. The game and the
  data every place shares are 46 MB compressed, 97 MB unpacked [measured]: the game 28, long-trip tables 11, zone outlines 6.7.
- **The street map can shrink a lot.** In the 12 city-centre map pieces on disk, the layers the game reads are 19% of the bytes at the
  closest zoom and 63% one zoom out [measured, `layers.txt`]. Shops and other points of interest alone are 58% at the closest zoom, and the
  game never draws them. Buildings are 19% (Anita is already asking whether to drop them, [basemap-buildings](basemap-buildings-2026-12-30.md)).
  A centre has more shops than a suburb, so I assume 40% is left overall [guess].

Game data for each place, compressed as published, on top of that shared part [measured on freeze 20261230-214916]. "Neighbours" is what
the place needs from zones just outside it. **Street map tiles are left out of every measured column**: unknown until trial C.

| Place | Trips inside zones | Trips between zones | Outlines, names, headers | Neighbours | Ground | **Game data** | Street map, slimmed [guess] | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Singapore | 0.2 | 0.1 | 0.0 | 0.8 | 0.0 | **1.1 MB** | 5-15 MB | 6-16 MB |
| Lagos | 1.1 | 0.1 | 0.0 | 0 | 0.2 | **1.5 MB** | unknown | - |
| Tokyo | 3.5 | 0.6 | 0.6 | 5.0 | 0.3 | **10 MB** | unknown | - |
| Toronto | 1.2 | 0.2 | 0.0 | 9.8 | 0.2 | **12 MB** | 50-150 MB | 60-160 MB |
| New York | 4.0 | 0.8 | 0.1 | 9.7 | 1.2 | **16 MB** | 100-300 MB | 115-315 MB |
| Netherlands | 5.5 | 1.5 | 0.4 | 7.6 | 0.2 | **15 MB** | unknown | - |
| Netherlands, Belgium, Luxembourg | 9.5 | 2.6 | 0.8 | 11 | 0.7 | **25 MB** | unknown | - |
| Japan | 28 | 4.7 | 5.9 | 0.4 | 2.9 | **42 MB** | 0.8-1.5 GB | 0.85-1.55 GB |
| Germany | 33 | 8.0 | 3.1 | 23 | 3.9 | **71 MB** | unknown | - |
| US | 194 | 36 | 7.1 | 52 | 56 | **345 MB** | unknown | - |
| India | 312 | 73 | 15 | 41 | 11 | **451 MB** | unknown | - |
| Europe without Russia | 381 | 62 | 36 | 22 | 53 | **554 MB** | unknown | - |
| Whole world | 2,558 | 444 | 164 | 0 | 450 | **3.6 GB** | about 40 GB | about 44 GB |

Unpacked, the game data is about twice as big (New York 36 MB, Japan 94, US 696, whole world 7.0 GB). Also left out: real track for snapping,
a file per country (US 28 MB, Germany 12, Japan 4.7, India 5.0, world 153), hill shading, satellite, the real railway overlay and the world name index.
The guesses this replaces were a little high: New York 21, Toronto 14, Singapore 3, Japan 45 MB, world 3.8 GB. They counted every
neighbour whole (section 6). Neighbours can be most of a city's download: 9.7 of New York's 16 MB.

Map guess: whole map 104 GB from 90 GB of OpenStreetMap ([web](https://planet.openstreetmap.org/pbf/)), so 1.15 times the regional
extract (Japan 2.4 GB, [web](https://download.geofabrik.de/asia.html)), times 40%.

## 4. Where saves live, and bringing them across

- Saves are in the browser's own database (IndexedDB) for anita.garden, settings in its small storage (localStorage) [read]. Typical save
  0.1-0.2 MB, a very big one 1.2 MB [measured]. The browser may clear them if the disk fills, and the game asks it not to.
- The app has a separate storage, so web saves don't appear by themselves. Two ways exist today [read]: **Download as a file** in Saved
  games, then **Load file** in the app; or put the game on the account and sign in.
- Files go one game at a time. A "download all" button on the web is a small, useful addition later.
- In the app, saves stay in the same database (no new code), and the app also writes each one as a normal file into a folder. That gives
  a real backup, and Steam can copy that folder between computers without any code from us ([web](https://partner.steamgames.com/doc/features/cloud)).
- The app's inner address must never change after release: changing it hides every save.

## 5. The shell

| | Electron | Tauri | A tiny program that opens the player's browser |
|---|---|---|---|
| Browser inside | its own Chrome, same everywhere | Windows: Edge's; Mac: Safari's; Linux: whatever the system has [[web](https://v2.tauri.app/reference/webview-versions/)] | the player's |
| WebGL2, as used | as in Chrome | Linux: known blank windows, and slow drawing that reports no error [[web](https://v2.tauri.app/develop/debug/linux-graphics/)] | as in the browser |
| Fifteen or more workers, some with WASM | as in Chrome | an open Safari report says workers can't load from an app's own address [[web](https://bugs.webkit.org/show_bug.cgi?id=206741)], maybe out of date | fine |
| Big saves, 4-8 GB of memory ([memory-breakdown.md](../docs/memory-breakdown.md)) | same as Chrome [guess, trial] | unknown on Mac and Linux | same |
| Size | +120-160 MB | a few MB | a few MB |
| Steam | fits | fits less well | poor: no window of its own |

**Electron.** The size it saves elsewhere is less than one city's map, and it is the engine every check here runs on.

What the game needs is less than it might seem [read]: no shared memory between workers (no SharedArrayBuffer), so none of the special
page headers; no WebGPU.

- **Overlay**: works without Valve's code library but needs a game that redraws constantly, which web pages don't
  ([web](https://partner.steamgames.com/doc/features/overlay)); Electron reports are mixed. Don't promise it. We can't use that library
  anyway: outside contributors' code is AGPL ([licences-before-money.md](licences-before-money.md)).
- **Steam Deck and Linux**: Electron has a Linux build. I found reports of trouble in Game Mode, so test on a real Deck.
- **Mac**: Steam takes only apps checked by Apple ([web](https://partner.steamgames.com/doc/store/application/platforms)). That needs a Mac
  and Apple's yearly membership ([web](https://www.electronjs.org/docs/latest/tutorial/code-signing)), about $99 [guess].
- **Windows**: an unsigned app shows a warning outside Steam. Signing costs money too; itch players are used to the warning [guess].
- **Updates**: Steam updates by itself. The itch app does too, but a copy downloaded from the itch page never does
  ([web](https://itch.io/docs/butler/pushing.html)), so the app checks a small file of ours and says a new version is out.

## 6. Can the data be cut by place?

Yes, as it is, and the smallest sensible piece is **one zone** (a city with its surroundings; median 1.1 MB, largest 13.2 MB raw).

- A place needs two kinds of neighbour [read]. Zones within 4.5 km of its own land come whole, because a station near the edge serves
  people there (`REACH_M`, [cityReach.ts](../app/src/workers/cityReach.ts)). Zones within 30 km need only their file of trips between zones, with
  the small outline and names (`MARKET_REACH_M`, [demandClusters.ts](../app/src/workers/demandClusters.ts)). New York needs 9 whole and 3 in part,
  Toronto 5 and 4, London 15 and 4, Tokyo 6 and 1. Across 150 random zones: median 11 with itself, 9.8 MB raw, 4.1 published [measured].
- So the player picks a city, and its neighbours' trip data comes along unseen. Their street map does not.
- The world's long-trip tables are 13 MB for everyone, so a downloaded city still has its trips to far cities.
- Countries are lists of zones: Japan's 41 pull in 3 more in part, France's 59 pull in 27 whole and 15 in part.

Everything is a file with a size. A place is a list of files. Two places sharing a file count it once.

**A constraint I didn't expect:** the trip data changes with every release. Between the 12-25 and 12-30 copies all 4,950 long-trip files
changed, and 2,173 of the main ones [measured, `churn.txt`]. The game's own rows and those files must come from the same copy (T-7995's
lesson in plan-0.6). So each game update means fetching the trip data again, about 15 MB for New York. The street map doesn't change with
a release and is kept.

## 7. What the player sees

1. **Start**: the same start menu, with one more button, **Places**. With internet nothing else differs, nobody has to download anything, and the game never
   asks them to. Places already downloaded are used without being asked.
2. **Places**: the world map with zones. Search or click a city, or choose a whole country. It says "New York, 210 MB", keeps a total and
   shows free disk space. Hill shading and real railways are always in that figure; one tick, off at first, adds satellite pictures and says how much (T-8736). Downloaded places are listed with a remove button.
3. **From a game**: each saved game that needs places not on the computer has **Download its places**, with the size.
4. **At the edge, offline**: land outside is grey, as outside the zones today. Track, stops and stations can't be placed there, and the
   message says the place isn't downloaded. With internet there is no edge.
5. **Opening a save without its places, offline**: it doesn't open, and says which places to download. Today it opens: the clock runs, lines pay
   running costs with no fares ($250M gone in six game hours on the typical save), and it autosaves [seen, autosave read]. A save from level 47 or
   older is also converted without the water data: 536 old stations were counted, 464 with the data [seen], and the next save keeps that for good
   [read]. Never open it with cities switched off either: that would stop lines and change the figures.
6. **Offline, the online-only things** (Community, accounts, and satellite where its pictures weren't downloaded) are greyed out.

Draft wording: "Places", "Download for offline play", "Download its places ({size})", "{place} isn't downloaded", "Remove download".
All go to Anita with pictures before the window is built.

## 8. How it is built

- **One build.** The app holds the same built files as the website. City data and ground have page settings today (`tw-data`,
  `tw-terrain`). One more, `tw-files`, sends every file address, street map, hills, satellite and railways included, through the app (T-8736).
- **One "if desktop".** The app gives the page one small object: places, sizes, download, remove, online or not. The Places window exists
  when that object does. No other code asks.
- **The street map file**: take OpenFreeMap's weekly world file (allowed; copying their live map is limited to 3,000 pieces and 50 MB a
  download, [web](https://openfreemap.org/tos/)), drop the unread layers, cut one file per zone, put them on our own storage. Zoomed-out
  levels ship in the app. The world file is 104 GB and this PC has 47 GB free [measured 01-01], so this runs on a rented machine, which also cuts the hills and satellite files (T-8736).
- **The list of places** (files, sizes, checksums) is written at publish by one tool from the published files.
- **Updates**: a game version and its trip data form one set. The app keeps playing the old set until the new one is complete, then switches
  and deletes the old. An update that arrives before a flight can't take the player's city away.
- **Online features** need the server to accept the app's address (a server deploy, her yes). Google refuses sign-in inside apps
  ([web](https://developers.google.com/identity/protocols/oauth2/policies)), so it opens the normal browser; password sign-in works as is.
- **Modded mark**: `modded.ts` marks a game for good when the page's host looks like another website [read]. The app's inner address must
  count as ours before anyone plays a real save in it. `app://trainsworld` does already: a host with no dot counts as local [read].

## 9. Licences: what may be shipped

What blocks a paid download, and every credit line: [T-3853-credits.md](T-3853-credits.md). Full table: [lic-assets.md](licences-before-money/lic-assets.md); per country: [data-register.md](../docs/data-register.md). Not legal advice.

- **Don't ship**: EOX 2024 satellite (non-commercial; don't stream it in the app either), Japan's GSI pictures (copying may need an application; streaming is fine).
- **Open satellite source to ship instead**: Earth Genome's 2025-26 Sentinel-2 mosaic, CC BY 4.0 (T-8736).
- **Fine to ship with credit**: OpenStreetMap, the slimmed street map, the map style, ground heights, population from GHSL, all fonts, flags.
- **Settle before shipping**: China's population grid (716 zones, no licence stated); Nepal, Kyrgyzstan and Turkmenistan shapes (about 20
  zones); City Population figures (377 zones, uncredited); Sao Paulo's survey; the real London, New York and Paris starts; `snap.wav`.
  The website serves all of these already. The difference is that a download can't be taken back.
- **The app must carry its own credits**: Settings only links to a web page today. It also needs the libraries' licence texts, the map
  style's missing credit, no copy protection, and public source (AGPL), the shell included.

## 10. Landings, in order (after 0.6)

Order changed 01-01 (T-8736): one address setting for all files, the app before the map files, and the three layers packed with the street map.

| # | What | Size | Waits for |
|---|---|---|---|
| 1 | The app: window, online play, files from disk when there, saves kept (T-8736) | 75-90 min | - |
| 2 | One address setting for every file the game fetches (T-8739; in T-8736-plan.md) | 35-50 min | tree t5900 |
| 3 | Places window and edge: pictures and wording (T-8735) | small | Anita's yes |
| 4 | Hills packer on two cities, railway files for packing, the unread register terms (T-8740) | 150 min | 2 |
| 5 | Files by zone: street map slimmed, hills, satellite; host them. The app reads them | large, mostly machine time | a rented machine, the look at 40 cities' satellite (T-8741) |
| 6 | The list of places, written at publish | small | 5 |
| 7 | Places window with downloads that can stop and resume | large | 3, 6 |
| 8 | The edge, and saves that need places | medium | 7 |
| 9 | Updates as one set; new version notice; saves also as normal files | medium | 6 |
| 10 | Credits inside, Windows and Linux packages, itch page | medium | licence answers |
| 11 | Offline proof: cold start, build at a border, bus, ferry, crossing prices, snapping, same riders as online; a Steam Deck | medium | all |
| 12 | Sign-in through the browser, Community and leaderboards in the app | medium | server deploy |
| 13 | Steam build. No Mac (Anita, 01-01) | medium | Valve |

Satellite is the one part of 5 that may follow after the first release: then its tick is not shown yet.

## 11. Risks

- **The street map is bigger than guessed**, or slimming takes something the game reads. Trial C.
- **Something left out near a border** shows as fewer riders, quietly. Landing 11 compares offline and online figures on the same save.
- **An update leaves a place half new.** Hence sets.
- **Two more places to publish to** for every release, and old app versions that stay in use. Each old version needs its trip data
  kept online (about 3 GB a release).
- **Disk**: whole-world players would need about 44 GB. Offer cities and countries only.

## 12. Useful now, before 0.6 ships

None touches the game's code. All use the published 0.5.2.1 build on disk (`artifacts/trainworld/publish/20261225-120044-r2/dist`), which already looks for its data beside itself [read], and stay in
the scratch folder. Sizes are my guesses.

| | What | What it tells us | Size | Alone tomorrow? |
|---|---|---|---|---|
| **A** | Run that build in Chrome with every outside address blocked: open the typical save, lay track, a bus, a ferry. Log each request and what breaks | The true list for section 2, and which failures need a message | small | done 12-31: [T-8512-A.md](T-8512-A.md), section 2 |
| **B** | Throwaway Electron shell around that build, window hidden, city data from disk. Open the typical and big saves; compare load time and memory with Chrome. Close, reopen, is the save there | Whether Electron holds up, and that saves last | small to medium | yes, after a yes to download Electron (159 MB) |
| **C** | Ask the map tool for sizes without downloading the map (`pmtiles extract --dry-run`, [web](https://docs.protomaps.com/pmtiles/cli)) for Singapore, Toronto, New York, London and Japan. Then cut Singapore for real, drop the layers and measure what is left | **The biggest unknown**: how big a city is | small | yes, after a yes to download the tool and Singapore's map (tens of MB) |
| **D** | Turn `units.py` into the tool that lists every place's files and total | The sizes the Places window shows, for any later data | small | done 12-31: `place_sizes.py`, section 3 |
| **E** | One credits and licence file from the libraries, fonts and data list, with the missing ones added | Needed for any download, and the website lacks it too | small | done 12-31: [T-3853-credits.md](T-3853-credits.md) |

All five are done ([T-8512-BC.md](T-8512-BC.md)): C's Singapore map drew in B's shell with the network off.
If the plan changes to Tauri or to whole countries, A, C, D and E still hold; only B is thrown away. A and B claim cores like any game
run, B checks that it draws on the graphics card, and neither shows a window.

## 13. Questions for Anita, answered

1. Download Electron, a map tool and Singapore's map: done 12-31.
2. Mac: not at first. Windows and Linux (01-01, "um. okay").
3. Satellite, hill shading and real railways online only at first: she would rather have them in the download, ideally in the first release (01-01). Planned in [T-8736-plan.md](T-8736-plan.md).
