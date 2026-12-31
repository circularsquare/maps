# T-3853: plan for the downloadable game

Written 2026-12-30 by a planning agent. Nothing built, no game run. It builds on [T-3853-design.md](T-3853-design.md) (12-29), whose
first question Anita has answered: one release, with offline places in it, no rush.
Marks: **[read]** in code or docs, **[measured]** from files on this PC, **[web]** from the page linked, **[guess]** worked out or remembered.
Scripts and outputs: `../artifacts/trainworld/scratch/standalone/` (`sizes`, `units`, `layers`, `churn`: a .py and a .txt each).

Settled already, not reopened: T-3853, T-3988 (itch.io, $0 or donate, $5 suggested), T-3729 (Steam, free) in [TASKS.md](../TASKS.md); no
offline cache on the web version (T-3815, [DECISIONS.md](../DECISIONS.md)); after 0.6 ([plan-0.6.md](plan-0.6.md)).

## 1. The shape

An Electron app (a small program with its own copy of Chrome inside) that opens the same built game as the website. The page asks for
its files at one address inside the app. The app answers from the computer when it has the file, and from the web when it doesn't. So
with internet the whole world plays as on the web, and without it the downloaded places play.

Why it fits: the page already looks for city data beside itself unless a line in the page says otherwise ([dataBase.ts](../app/src/game/dataBase.ts))
[read]. The app needs no second way of loading.

Trip data is tiny. The street map is nearly all of a download, and we don't have our own copy of it yet.

## 2. What the game gets from the internet

World sizes are raw files on disk [measured] unless marked. "Published" means compressed, about 0.46 of raw.

| What | From | World | New York | Japan | Without it today [read] | Offline player gets |
|---|---|---|---|---|---|---|
| Game: code, trip rows, 15 languages, fonts, flags | anita.garden | 64 MB | same | same | nothing starts | in the app |
| Sounds (6 short files; there is no music) | anita.garden | 0.25 MB | same | same | silence | in the app |
| City data, 5 files a zone, 4,950 zones | data.anita.garden | 6.58 GB, about 3.0 GB published [guess] | 10.8 MB, 4.9 published | 89.7 MB, 39 published | the city can't open | per place |
| Same with the neighbours it needs (section 6) | same | - | 44.8 MB, 16 zones | 95.4 MB, 47 zones | border trips missing | per place |
| Long-trip tables (market-drives, market-zones, corridors) | same | 12.8 MB | same | same | no trips between cities | in the app |
| Zone outlines, coarse sea | same | 17.6 MB | same | same | no outlines; sea counts as land | in the app |
| Ground for building costs | same | 751 MB | 1.2 MB | 2.9 MB | Construct is refused | per place |
| Real network starts | same | 4.6 MB | - | - | that start fails | in the app |
| Real track for snapping | same | 154 MB | US 27.9 MB | 3.2 MB and up | no snapping | with the country, later |
| Name index for far searches | same | 371 MB | - | - | finds only near places | online only; each place has its own names |
| **Street map** (roads, water, names) | OpenFreeMap | 104 GB [[web](https://btrfs.openfreemap.com/areas/planet/20261227_080001_pt/planetiler_out.log)] | 400-600 MB whole [guess] | about 2.8 GB whole [guess] | blank land; no bus routes, ferries or road crossing prices ([T-4275.md](T-4275.md)) | per place, slimmed |
| Hill shading, line cross sections | AWS Terrain Tiles | not measured | not measured | not measured | flat look | online only at first |
| Satellite pictures | EOX, GSI, USGS | not measured | not measured | not measured | no pictures | online only |
| Real railway overlay | data.anita.garden/noritetsu | 1.29 GB | - | about 40 MB | no overlay | online only at first |
| Accounts, cloud saves, Community, leaderboards, Friends, feedback | market.anita.garden | - | - | - | buttons hidden, game plays | when online |
| Play counts, crash counts, achievement counts | same | - | - | - | silent | when online |
| Google sign-in | accounts.google.com | - | - | - | password sign-in still there | see section 8 |
| New version check | the page itself | - | - | - | says no | itch, Steam or a small check |

The blank-land row matters most. The same map files price road crossings (`workers/roadFeed.ts`), route buses (`map/busRoads.ts`) and find
ferry water (`ferry/`) [read]. A plain background would be a different game.

## 3. How big a download is

- **The app itself**: about 300 MB [guess]. Electron 45.8.3 is 159 MB zipped for Windows, 124 for Linux, 121 for new Macs
  [[web](https://github.com/electron/electron/releases)]; then the game, the shared tables and a zoomed-out map of the world.
- **The street map can shrink a lot.** In the 12 city-centre map pieces on disk, the layers the game reads are 19% of the bytes at the
  closest zoom and 63% one zoom out [measured, `layers.txt`]. Shops and other points of interest alone are 58% at the closest zoom, and the
  game never draws them. Buildings are 19% (Anita is already asking whether to drop them, [basemap-buildings](basemap-buildings-2026-12-30.md)).
  A centre has more shops than a suburb, so I assume 40% is left overall [guess].

| Place | Trip data and ground, published | Street map, slimmed [guess] | Total |
|---|---:|---:|---:|
| Singapore | about 3 MB | 5-15 MB | 10-20 MB |
| Toronto | about 14 MB | 50-150 MB | 60-160 MB |
| New York and around | about 21 MB | 100-300 MB | 120-320 MB |
| Japan | about 45 MB | 0.8-1.5 GB | about 1-1.5 GB |
| Whole world | about 3.8 GB | about 40 GB | about 45 GB |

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

- A zone's trips need the zones within 30 km of any station (`MARKET_REACH_M`, [demandClusters.ts](../app/src/workers/demandClusters.ts))
  [read]. New York needs 15 more zones, Toronto 9, London 23, Tokyo 7. Across 150 random zones: median 12 with itself, 14.5 MB raw [measured].
- So the player picks a city, and its neighbours' trip data comes along unseen. Their street map does not.
- The world's long-trip tables are 13 MB for everyone, so a downloaded city still has its trips to far cities.
- Countries are lists of zones: Japan's 41 pull in 6 more, France's 59 pull in 51.

Everything is a file with a size. A place is a list of files. Two places sharing a file count it once.

**A constraint I didn't expect:** the trip data changes with every release. Between the 12-25 and 12-30 copies all 4,950 long-trip files
changed, and 2,173 of the main ones [measured, `churn.txt`]. The game's own rows and those files must come from the same copy (T-7995's
lesson in plan-0.6). So each game update means fetching the trip data again, about 20 MB for New York. The street map doesn't change with
a release and is kept.

## 7. What the player sees

1. **Start**: the same start menu, with one more button, **Places**. With internet nothing else differs, and nobody has to download anything.
2. **Places**: the world map with zones. Search or click a city, or choose a whole country. It says "New York, 210 MB", keeps a total and
   shows free disk space. Downloaded places are listed with a remove button.
3. **From a game**: each saved game that needs places not on the computer has **Download its places**, with the size.
4. **At the edge, offline**: land outside is grey, as outside the zones today. Track, stops and stations can't be placed there, and the
   message says the place isn't downloaded. With internet there is no edge.
5. **Opening a save without its places, offline**: it doesn't open, and says which places to download. Never open it with cities switched
   off: that would stop lines and change the figures.
6. **Offline, the online-only things** (satellite, hill shading, real railways, Community) are greyed out.

Draft wording: "Places", "Download for offline play", "Download its places ({size})", "{place} isn't downloaded", "Remove download".
All go to Anita with pictures before the window is built.

## 8. How it is built

- **One build.** The app holds the same built files as the website. Three settings in the page say where things are: city data
  and ground have theirs today (`tw-data`, `tw-terrain`), the street map gets one. All four users of the street map take the address from the
  same place ([openMapTiles.ts](../app/src/map/openMapTiles.ts)) [read].
- **One "if desktop".** The app gives the page one small object: places, sizes, download, remove, online or not. The Places window exists
  when that object does. No other code asks.
- **The street map file**: take OpenFreeMap's weekly world file (allowed; copying their live map is limited to 3,000 pieces and 50 MB a
  download, [web](https://openfreemap.org/tos/)), drop the unread layers, cut one file per zone, put them on our own storage. Zoomed-out
  levels ship in the app. The world file is 104 GB and this PC has 89 GB free [measured], so this runs on a rented machine or by country.
- **The list of places** (files, sizes, checksums) is written at publish by one tool from the published files.
- **Updates**: a game version and its trip data form one set. The app keeps playing the old set until the new one is complete, then switches
  and deletes the old. An update that arrives before a flight can't take the player's city away.
- **Online features** need the server to accept the app's address (a server deploy, her yes). Google refuses sign-in inside apps
  ([web](https://developers.google.com/identity/protocols/oauth2/policies)), so it opens the normal browser; password sign-in works as is.
- **Modded mark**: `modded.ts` marks a game for good when the page's host looks like another website [read]. The app's inner address must
  be on its list of ours before anyone plays a real save in it.

## 9. Licences: what may be shipped

Full table: [lic-assets.md](licences-before-money/lic-assets.md); per country: [data-register.md](../docs/data-register.md). Not legal advice.

- **Stream only, don't ship**: EOX 2024 satellite (non-commercial), Japan's GSI pictures (copying may need an application).
- **Fine to ship with credit**: OpenStreetMap, the slimmed street map, the map style, ground heights, population from GHSL, all fonts, flags.
- **Settle before shipping**: China's population grid (716 zones, no licence stated); Nepal, Kyrgyzstan and Turkmenistan shapes (about 20
  zones); City Population figures (about 235 zones, uncredited); Sao Paulo's survey; the real London, New York and Paris starts; `snap.wav`.
  The website serves all of these already. The difference is that a download can't be taken back.
- **The app must carry its own credits**: Settings only links to a web page today. It also needs the libraries' licence texts, the map
  style's missing credit, no copy protection, and public source (AGPL), the shell included.

## 10. Landings, in order (after 0.6)

| # | What | Size | Waits for |
|---|---|---|---|
| 1 | Places window and edge: pictures and wording | small | Anita's yes |
| 2 | Street map address as a page setting; the app's address in `modded.ts` | small | - |
| 3 | Street map files: slim, cut by zone, host | large, mostly machine time | trial C |
| 4 | The list of places, written at publish | small | 3 |
| 5 | The app: window, files from disk or web, links in the browser, saves also as files | medium | trial B |
| 6 | Places window with downloads that can stop and resume | large | 1, 4, 5 |
| 7 | The edge, and saves that need places | medium | 6 |
| 8 | Updates as one set; new version notice | medium | 4, 5 |
| 9 | Credits inside, Windows and Linux packages, itch page | medium | licence answers |
| 10 | Offline proof: cold start, build at a border, bus, ferry, crossing prices, same riders as online; a Steam Deck | medium | all |
| 11 | Sign-in through the browser, Community and leaderboards in the app | medium | server deploy |
| 12 | Steam build; Mac if wanted | medium | Valve, Apple |

## 11. Risks

- **The street map is bigger than guessed**, or slimming takes something the game reads. Trial C.
- **Something left out near a border** shows as fewer riders, quietly. Landing 10 compares offline and online figures on the same save.
- **An update leaves a place half new.** Hence sets.
- **Two more places to publish to** for every release, and old app versions that stay in use. Each old version needs its trip data
  kept online (about 3 GB a release).
- **Disk**: whole-world players would need about 45 GB. Offer cities and countries only.

## 12. Useful now, before 0.6 ships

None touches the game's code. All use the published 0.5.2.1 build on disk (`artifacts/trainworld/publish/20261225-120044-r2/dist`), which already looks for its data beside itself [read], and stay in
the scratch folder. Sizes are my guesses.

| | What | What it tells us | Size | Alone tomorrow? |
|---|---|---|---|---|
| **A** | Run that build in Chrome with every outside address blocked: open the typical save, lay track, a bus, a ferry. Log each request and what breaks | The true list for section 2, and which failures need a message | small | yes, needs nothing |
| **B** | Throwaway Electron shell around that build, window hidden, city data from disk. Open the typical and big saves; compare load time and memory with Chrome. Close, reopen, is the save there | Whether Electron holds up, and that saves last | small to medium | yes, after a yes to download Electron (159 MB) |
| **C** | Ask the map tool for sizes without downloading the map (`pmtiles extract --dry-run`, [web](https://docs.protomaps.com/pmtiles/cli)) for Singapore, Toronto, New York, London and Japan. Then cut Singapore for real, drop the layers and measure what is left | **The biggest unknown**: how big a city is | small | yes, after a yes to download the tool and Singapore's map (tens of MB) |
| **D** | Turn `units.py` into the tool that lists every place's files and total | The sizes the Places window shows, for any later data | small | yes, needs nothing |
| **E** | One credits and licence file from the libraries, fonts and data list, with the missing ones added | Needed for any download, and the website lacks it too | small | yes; Anita reads the credits later |

Order: C, B, A, then D and E. With C's Singapore map in B's shell and the network off, that is the whole idea working for one city.
If the plan changes to Tauri or to whole countries, A, C, D and E still hold; only B is thrown away. A and B claim cores like any game
run, B checks that it draws on the graphics card, and neither shows a window.

## 13. Questions for Anita

1. **Download Electron (159 MB), a small map tool and Singapore's map for tomorrow's trial?** I'd say yes: without it C and B can't start.
2. **Mac in the first release?** It needs a Mac to build on and Apple's yearly membership. I'd start with Windows and Linux (Steam Deck
   included) and leave Mac players the website.
3. **Offline without satellite, hill shading and the real railway overlay at first?** They'd still show with internet. I'd say yes.
