# T-8772 plan: the Offline play window picks and downloads places

**Call made mid-build, 01-02 05:36 (orchestrator, to offlist):** The Opus review (artifacts/trainworld/review/offlist-T-8772-final-20270102053226919558-opus.md, read it whole) finds six things; all are right. Decisions: 1. test_deploy_beta.py: add publish_offline_list to the fakes, and one test there for 2. 2. Agreed plan change: an offline list that can't be built or sent never stops the online release. offline_list.py keeps refusing; the call in deploy.py catches it, prints loudly that this release has no offline list, why, and the one command that makes it again, and goes on. In the dry run the same failure is printed too. 3. Agreed plan change: outlines (.boundary.geojson only) get a reach of their own. Take the 80 km of clockInactive.ts, read from the game's source, as it covers the 40 km of ZONE_REACH_M too. Report how many bytes that adds to London, Tokyo and New York against 40 km; if it is over 3% of a place, take 40 km and say so. The test that says a zone at 40 km brings nothing changes with it: it brings its outline and nothing else. 4. A layer's table counts only once it says it is uploaded (one field, written by the upload step, naming the folder on our storage). A table without it: the layer is left out and named as packed but not uploaded. With a test. 5. Don't touch tools/ops/disk.py (another tree holds it). Write the list into a temporary folder that is gone at the end, not into publish/<version>/. 6. Distances in degrees use the box's highest latitude, as widenBox does. With a test at 70 north. Then the same checks again, test_deploy_beta.py with them. Run no deploy. Report briefly.

**Call made mid-build, 01-02 05:40 (orchestrator, to offlist):** One addition (agreed plan change): a layer's table may hold a file for the whole world (key world: the low zooms, about 20 MB; notes/T-8794-plan.md on master describes it, the street map will have one too). The list reads it and place_files/place_totals add it once per download, however many places are picked. One test: two places share the world file and it counts once. A table without it is fine.

**Call made mid-build, 01-02 05:43 (orchestrator, to offlist):** Second Opus review (artifacts/trainworld/review/offlist-T-8772-final-20270102054221584853-opus.md): four of the six hold, three small things are left, all agreed: 1. After a failed list the staged copy stays (the 7-day cleanup takes it later), so that the printed command works; that command names the layers folder, and the upload command with its headers is printed after it. The test checks that bin and gz survive a failed list and that the command names the layers folder. 2. `import offline_list` moves inside the guarded part, dry run and real run. 3. Addresses are built from the `uploaded` folder when an entry has no url of its own; `date` is information only. Test with the two different. Also print one line when an uploaded satellite or map table has no world file. Then the same checks. A short report, please.

Budget: tooling

(Landing 1. Brief landings 2 to 4 and 7 with `--kind logic`, 5 with `--kind ui`, 6 with `--kind logic`.)

Written 2027-01-02 against master fe96b6084 and the trees `winpack` (T-8753) and `railpack` (T-8740). Read in the code and the notes named; only the land between zones was measured here. Nothing built, run, downloaded or uploaded. [guess] marks what isn't measured. Look and wording: `notes/T-8735-design.md`.

## At the top: two things this can't do alone
- **The street map has no task.** `T-3853-plan.md` landing 5 counts on it, but nobody packs it or reads it from disk. Without it an offline city is a blank map with no bus, ferry or road crossings. Landings 1 to 6 can be built before it; the download can't go to players without it. Both tasks are written out at the end.
- **The satellite's cut per zone** (after T-8741) is also unfiled. If it is late, the tick isn't shown and nothing else waits.

Differs from what was asked: **"Update for all" is landing 7 and can follow the first release.** There are no older downloads to update until the second one. It has to be in the next release that changes our data.

## 1. Simplest model
**Invariant: on the player's disk there is one list (which files a place needs, from one release) and the player's picks. What is downloaded is what lies under its final name. What is left to do is the difference.** No progress is saved and no "done" mark is kept, so nothing can disagree with the disk after a crash.

- A file is written as `<name>.part`, checked against its size and SHA-256 from the list, flushed to disk, then renamed. So a file under its final name is whole.
- A zone counts as **downloaded** when every file it needs is there, its neighbours' and its country's included, satellite left out. One function in the app's main process says so, and the edge (T-8773), New game and saves all ask it.
- The game's own code never learns which files are on disk, as in T-8740.

Why nothing simpler works:
- *One archive a place*: neighbours overlap (9.7 of New York's 16 MB of trip data is other zones), so two cities would fetch and store it twice, and 3.6 GB would be stored again for every release.
- *Let the page download*: it stops when the page reloads, and the page would need to write to the disk.
- *A record of what is finished*: a second truth beside the disk.

Track rule rows added or removed: 0.

## 2. The list of places
**Made by one new program, `trainworld/tools/offline_list.py`, called by `deploy.py`** after the trip data is uploaded and before the staged copies are dropped. It reads those staged files, which are exactly what players get. So a size is never typed by hand: satellite for Hong Kong is 3.7 MB today and may change with the quality.

Published as `https://data.anita.garden/trainworld/offline/<data version>.json`, not in the version's own folder: files there are cached for a year, and this one may be written again, for example when satellite is added. Guess 2 MB zipped; the window asks for it when it opens.

| Part | Holds |
|---|---|
| each zone | its five trip files; zones within 4.5 km (whole); zones within 30 km (trips between zones, outline, names); ground blocks up to 40 km around it |
| each country | real railway and snapping files |
| each layer: map, hills, satellite | one file per zone, under `trainworld/offline/<layer>/<date>/` |
| every file | web address, place on disk, bytes to fetch, bytes on disk, SHA-256 |

- The neighbour rules already exist in `artifacts/trainworld/scratch/standalone/place_sizes.py` (`neighbours`, `need`). They move here, with the reaches read from `cityReach.ts` and `demandClusters.ts` so they can't drift.
- The 40 km is T-8773's need: Construct works in gaps up to that far. At zoom 14 it adds 7% to the world's street map tiles beyond the 10 km ring [measured], nearly all countryside.
- Names and countries aren't in it: the game has them.
- A layer that isn't on our storage yet is left out, and the program says which. A zone missing from a layer that is there stops it.

**What every place shares goes into the app itself**, not into the first download: long-trip tables, all outlines, `world.water`, the real starts (about 18 MB) and a world street map and hills to about zoom 6 (about 35 MB [guess]). Then a row's size is the truth for that place, and the app shows a map before anything is downloaded. The Windows download grows from about 185 to about 240 MB.

## 3. On the player's disk
Everything is under `%APPDATA%\trainsworld\files`, which uninstalling removes (T-8753); saves are beside it and never touched.

| Where | What |
|---|---|
| `places\list.json`, `places\picks.json` | the list the downloads follow; the picks (a city, or a country by its code) and the satellite tick |
| `data.anita.garden\trainworld\<data version>\...` | trip files, unpacked as the browser would get them; snapping files |
| `data.anita.garden\noritetsu\...` | real railways |
| `tiles\<layer>\<zone>.sqlite` | map, hills, satellite |

- **Half finished**: on start, and when the window opens, the difference is worked out again. A `.part` of a file sent as it is goes on from its last byte; one that is sent zipped (all small) starts over. If the server answers with the whole file, it starts over too.
- **Damaged on the way**: the check fails, the part is deleted and fetched once more; the second time it counts as a server fault.
- **Damaged later**: a wrong size counts as missing and is fetched again. Same size but bad bytes isn't noticed: T-8792 treats a broken tile file as absent, and removing and downloading again repairs the rest. A full re-check is left out.
- **Removing** deletes the files named in the list that no other pick needs. It never walks or empties a folder. An open tile file is closed first, through T-8792's function.
- A country pick is its code, so a later release's new zones come with it.

## 4. Downloading
New `trainworld/desktop/places.cjs`, in the app's main process. So it goes on with the Offline play window closed, in a game, and when the page reloads. **Closing the app stops it; it goes on by itself at the next start**, after the menu has drawn.

- In the order picked, zone by zone, so the first city of a country can be played before the last has come. Four files at once [my choice, to be tried]. Requests carry no cookies and the name `trainsworld`.
- One rule for every failure: wait, longer each time up to five minutes, and at once when the internet is back or the window opens. The row says why:
  - **No internet**: "Waiting for internet". Downloaded places keep working. Without any list yet, the window shows only that line.
  - **Our server is down**, or a file isn't there: "The server seems to be down" (exists).
  - **Full disk**: before starting, if the files don't fit with 1 GB to spare [my choice: saves need room, and a full disk loses them], the button is off and the line beside Free disk space says "Not enough disk space". If it fills up on the way, the same words stand on the row, and it goes on when there is room.
- The page gets one small object, `window.twPlaces`, from a new `preload.cjs`: the state, a message when it changes, and pick, remove, satellite, download. Every call is checked to come from our own page, and a pick must be in the list. No object, no button: the website shows nothing of this.

## 5. Update for all (landing 7)
The list on disk belongs to one release. When the app is newer, or our list for this release has changed, the places show "Update available", and one button, "Update 54 MB", does all of them.

- The new list is saved as `next.json`. Files with the same SHA-256 are renamed into the new version's folder, the rest of the old is deleted, `next.json` becomes `list.json`, and the normal download does the difference. Stopped halfway, the next start finishes the same steps.
- It needs no room for two copies: the new app can't use the old trip data.
- **Nothing is deleted before the button is pressed**, so a player can still go back to the older app.
- After installing 0.7, places can't be played offline until they are updated. That is what the message from before the install is for ("your downloads are for 0.6."). Today it shows whenever there are downloads; it should only say so when `dataVersion` differs.

## 6. Land between zones
**Leave it out of the first version: no extra file per country.** Measured on all 4,950 zones (`artifacts/trainworld/scratch/offlineplay/gaps.py`):

| | Land in zones | Gap up to 40 km | Farther than 40 km | Gap land already on a zone's own tiles |
|---|---:|---:|---:|---|
| Japan, India, France | 93-99% | 1-6% | 0-1% | all of it to zoom 8, 90% and more at 9 |
| US | 88% | under 1% | 12% | 23% at zoom 6, 6% at 8 |
| Canada | 22% | 6% | 72% | 27% at zoom 6, 10% at 8 |
| Australia | 15% | 4% | 82% | 31% at zoom 6, 7% at 8 |
| World | 55% | 5% | 40% | 34% at zoom 6, 16% at 8 |

- Beyond 40 km nothing can be built offline anyway (T-8773), and up to 40 km the zone brings its streets and ground.
- There the map shows the world map from the app, stretched: coasts, big lakes, borders, coarse. Not flat grey.
- If players miss it, one coarse hills file a country to zoom 8 is about 45 MB for Canada [guess], as one more layer in the list. Nothing here has to change for it.

## 7. What goes on our storage
| | World | A month now | From 15 March |
|---|---:|---:|---:|
| Street map, slimmed | 40 GB [guess] | $0.60 | $0.74 |
| Hills | 32 GB [guess] | $0.48 | $0.59 |
| Satellite | 90 GB (T-8741) | $1.35 | $1.67 |
| Railways, world map, lists | 0.5 GB | $0.01 | $0.01 |
| **Together** | **about 163 GB** | **$2.44** | **$3.01** |

- Trip data is there already, about 3.6 GB a release. Each release that a download still uses must be kept: 5 to 7 cents a month each.
- Sending files to players costs nothing. Requests cost $0.36 a million after the first 10 million a month ([prices](https://developers.cloudflare.com/r2/pricing/), read today). All of the US is about 3,200 requests, so about 3,000 such downloads a month are free and the next thousand cost about $1.15.
- A new map or satellite edition doubles that layer until the old one is deleted, which needs its lists gone first. `r2_purge.py` only looks at dated version folders, so it never touches `offline/` [read].

## Landings
Astra builds what runs in the app's main process (Gemini may not run `node --test trainworld/desktop/...`); Neon builds the rest. **Opus reviews landings 2, 6 and 7**: a wrong delete, or a place wrongly called downloaded, is quiet and costly.

| # | What | Minutes | Worker | Waits for |
|---|---|---:|---|---|
| 1 | The list, and its call in `deploy.py` | 70 | Neon | - |
| 2 | Places on disk: what a pick needs, what is there, removing | 60 | Astra | 1's format |
| 3 | The queue: fetch, go on, check, wait, full disk | 70 | Astra | 2 |
| 4 | Into the app: `preload.cjs`, start, closing, shared files packed | 60 | Astra | 3, T-8753 |
| 5 | The window: search, map, picks, sizes, satellite tick, the two buttons, downloading and waiting rows, remove | 75 | Neon | the strings; 4 only for the trial |
| 6 | Offline: saves that need a place, New game, the list to the edge | 60 | Astra | 5, T-8773 landing 4 |
| 7 | Update for all | 70 | Astra | 6; before the second release |

Can be left out of the first version without a player missing it: landing 7, a file for the land between zones, the full re-check of files, downloading after the app is closed, a pause button, a pick for the whole world (about 77 GB without satellite), and satellite if its files are late.

## Production files
- `trainworld/tools/offline_list.py` (new)
- `trainworld/tools/test_offline_list.py` (new; cites docs/code-map.md "### Benches, deploy and tables")
- `trainworld/tools/deploy.py#main`
- `trainworld/docs/code-map.md`

## Done, landing 1
`venv/Scripts/python.exe trainworld/tools/test_offline_list.py`. On a made-up staged release of four zones: a neighbour at 4 km comes whole, at 20 km in part, at 40 km not at all; a file changed by one byte changes its SHA-256; a zone missing from a layer stops it; a missing layer is named; two runs give equal files; with `--dry-run` deploy uploads nothing. Then by the orchestrator on the newest staged release: totals for Singapore, Toronto, New York and Japan beside `place_sizes.txt`, every difference explained by the 40 km of ground.

## Later landings' files
**2.** `trainworld/desktop/places.cjs` (new), `trainworld/desktop/places.test.mjs` (new; cites docs/code-map.md "## desktop/: the downloadable game"), `trainworld/docs/code-map.md`.
Done: `node --test trainworld/desktop/places.test.mjs`, in a temporary folder: two cities sharing a neighbour count it once; removing one keeps it; a saved game and a stranger's file beside the folder survive every removal; a list naming a path outside `files` is refused whole; a short file counts as missing; a zone with one neighbour's file missing isn't downloaded.

**3.** `trainworld/desktop/places.cjs#*`, `trainworld/desktop/places.test.mjs#*`.
Done: same command, with a small server in the test: cut at half and going on by range; an answer with the whole file; one bad byte, then good; bad twice; 404 and 503; no connection, then back; no room before and during; the process ended mid-file, then a fresh start ends with the same bytes.

**4.** `trainworld/desktop/preload.cjs` (new), `trainworld/desktop/main.cjs#open#newerVersion`, `trainworld/desktop/files.cjs#answers` (a second folder, the app's own shared files), `trainworld/desktop/files.test.mjs#*`, `trainworld/desktop/trial.mjs#*`, `trainworld/tools/desktop_pack.py#pack` (its file list names only `main.cjs` and `files.cjs`), `trainworld/tools/test_desktop_pack.py`, `trainworld/docs/code-map.md`.
Done: both Node tests and the packer's. Then a trial step, run by the orchestrator once Anita has allowed the trial: download Singapore from the trial's own server, end the app halfway, start again, finish, refuse every host, open a game there. Also in it: times with and without a download running, for four files at once.

**5.** `trainworld/app/src/game/offlinePlaces.ts` (new), `trainworld/app/src/game/offlinePlaces.test.ts` (new; cites docs/code-map.md "### src/game/"), `trainworld/app/src/ui/OfflinePlay.tsx` (new), `trainworld/app/src/ui/achievements.css`, `trainworld/app/src/ui/StartMenu.tsx#Menu`, `trainworld/app/src/ui/NewGame.tsx#NewGameSheet`, `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`, `trainworld/docs/code-map.md`.
Built from `RealNetworks.tsx`'s parts (`Modal`, `regionMap`, its list) and `NewGame.tsx` `findStart` for cities; countries by `tCountry`. Done: `node trainworld/checks/ts-test.mjs offlinePlaces`, typecheck, `node trainworld/checks/i18n.mjs`, and pictures of each state in `T-8735-design.md` with a made-up `twPlaces`, beside the design's. Without `twPlaces` both menus look as today.

**6.** `trainworld/app/src/game/offlinePlaces.ts#*`, `trainworld/app/src/game/offlinePlaces.test.ts#*`, `trainworld/app/src/game/memoryCheck.ts#saveRefusal`, `trainworld/app/src/workers/clockSaves.ts#filePending`, `trainworld/app/src/ui/NewGame.tsx#NewGameSheet`, `trainworld/app/src/game/downloaded.ts` (T-8773's).
- The list of downloaded zones goes to `downloaded.ts` when the browser says it is offline, and "no list" when it is back.
- A save whose active zones (`zonesOf`) aren't all downloaded doesn't open offline. The ways to open one pass `saveRefusal`; a file (`clockSaves.ts:266` `filePending`) asks `memoryRefusal` itself, so it gets the same question. One function answers both.
- New game offline: cities that aren't there are grey, with "Not downloaded"; the first downloaded one is lit.

Done: `node trainworld/checks/ts-test.mjs offlinePlaces`, typecheck; offline with one zone missing is refused, with an inactive one missing it opens, online neither is asked.

**7.** `trainworld/desktop/places.cjs#*`, `trainworld/desktop/places.test.mjs#*`, `trainworld/desktop/main.cjs#newerVersion`, `trainworld/app/src/ui/OfflinePlay.tsx#OfflinePlay`.
Done: both commands above. A changed file is fetched, an equal one renamed; ended after each step in turn, the next start reaches the same folder; nothing is gone before the button.

## Readers of what is shared
| Thing | Readers | Owner after this |
|---|---|---|
| the folder `files` | `files.cjs` `answers`; `main.cjs` `newerVersion` ("your downloads" when not empty: now asks for picks); T-8792's lookup; the uninstaller | `places.cjs` writes, others read |
| `saveRefusal` | `ui/saveRun.tsx:132,140,146`, `clockSaves.ts:180,215,255,391` | `memoryCheck.ts` |
| `zonesOf` | `memoryCheck.ts:102`, `clockSaves.ts:266` | same |
| `findStart` | `ui/NewGame.tsx:215`, `ui/Leaderboard.tsx:133` | `ui/NewGame.tsx` |
| `regionMap` | `ui/RealNetworks.tsx:33`, `ui/RegionGoals.tsx:26` | same, unchanged |
| the staged release | `deploy.py` `main`, `drop_staged` | `deploy.py` |

Needed from **T-8792**: its lookup reads two folders (the player's and the app's own), and its close-a-zone function.

## Deletes
`artifacts/trainworld/scratch/standalone/place_sizes.py` once landing 1's totals agree. The "not empty" test in `newerVersion`. No production code is replaced.

## What the player will see
In the downloaded game, "Offline play" on the start menu and on New game. Search a city or country or click the map, see its size, press Download. It goes on while you play, and after closing the app at the next start. Unticking satellite images removes the ones downloaded. Offline, a save whose city isn't there says so and doesn't open. Online and on the website nothing changes.

## Strings
From `T-8735-design.md`, already seen by Anita in the pictures: Offline play · Find a city or country · 41 regions · Include satellite images · 196 MB more · Free disk space · Download 361 MB · Download · 84/205 MB · Waiting · Waiting for internet · Update available · Update 54 MB · Remove · Remove Japan? One saved game needs it for offline play. · Not downloaded.
Reused: The server seems to be down (`cloud.unreachable`) · All of {country} · About {n} min left · Keep · Done.
**New, for her:** "Not enough disk space" · for a save: "Nagoya isn't downloaded." and "Nagoya and 3 other cities aren't downloaded."

## Not asked for
- Refusing to open a save offline when its city isn't there. See the question below.

## Edit time, derived state, goals
Edit time: none; no edit asks any of this. Opening a save offline compares two short lists in memory. Derived state: none in the save; on disk only the list and the picks. Goals: none further away. No goal covers refusing a save, and the refusal is offline only.

## Needs Anita's yes
Now:
- Ask Anita: offline, a save whose city isn't downloaded doesn't open and says "Nagoya isn't downloaded." Opened without it, the trial save lost $250M in six game hours and saved over itself. I'd say yes.
- Ask Anita: are "Not enough disk space" and "Nagoya and 3 other cities aren't downloaded." fine?

Later, when each is ready:
- **First upload**, Singapore and Toronto, to try the real server: about 75 MB without satellite. Under a cent a month.
- **The world's upload**, about 163 GB: $2.44 a month, $3.01 from 15 March. Without satellite 73 GB, $1.35 at the March price.
- **The rented machine** that makes it: about EUR 28 for satellite (T-8741). Street map and hills fit in the same rental; their extra time isn't measured. It fetches OpenFreeMap's world file, 104 GB.

## Tasks to file
**Title: The street map packed per zone for the download** (Neon; one Opus review of which layers the game reads)
- Context: notes/T-8772-plan.md. OpenFreeMap's tiles, only the layers the game reads, zoom 0-14, in T-8740's tile file, with 40 km around a zone where no other zone lies, and a world file to about zoom 6. Singapore first: about 14 MB in 660 tiles, inside their limits; needs Anita's yes.
- Goal: Singapore's streets, water and names are in one checked file, and the game draws and routes the same as online.

**Title: Downloaded game reads the street map from disk** (Astra or Claude; after that and T-8792)
- Context: one more row in T-8792's lookup. The map's index comes from the web first and from disk when that fails, and the lookup ignores the date in a tile's address: OpenFreeMap changes it with every edition, so an old index would ask for tiles that are gone.
- Goal: With Singapore on disk and every web host refused, the map, a bus route, a ferry and a road crossing's price work.

**Title: Satellite pictures cut per zone for the download** (Neon; after T-8741)

VERDICT: simplest

## After the plan check (orchestrator, 01-02 03:55; these win over the text above)
Check: notes/T-8772-check.md, passed with fixes.
- **Landing 1:** the checksum is of the unpacked bytes as they lie on the player's disk, the size to fetch is the packed one; a zone's own file is the one from `stage/bin` (`bin_gz`), never `packs/`. Map, hills, satellite and railways aren't in the staged release: each layer's tool writes its own small table of files, sizes and checksums beside its files (T-8740's `report.json` today), and the list reads those; a layer without one is left out. `offline/<data version>.json` is uploaded without `immutable`. `TERRAIN_PREFIX` is read from `deploy.py`. A worker may not run `deploy.py`: its dry run is tested by importing it in `test_offline_list.py`. No flag starting with `--out`.
- **Landings 2 and 4:** the list, the next list and the picks are written to a second name, flushed and renamed, like every file. A place counts as downloaded only if the list's data version is the app's own.
- **Landings 5 and 6:** "Offline play" is on the start menu and on New game opened from there, and isn't offered while a game runs, so nothing is removed or changed under a running game. The test is run by its path: `npm run test:ts --prefix trainworld/app src/game/offlinePlaces.test.ts`.
- **Landing 7:** within one release a changed file is downloaded and checked first, then renamed over the old one; files no longer needed go last. Only for a new release are the old files deleted first, after the player's click.
