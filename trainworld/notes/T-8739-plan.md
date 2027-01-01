# T-8739: one page setting for every file address the game uses

Planned 2027-01-01 on master 0bdfc21e2. Nothing built, no game run, no code changed. It replaces the section "T-8739" in [T-8736-plan.md](T-8736-plan.md), whose model it keeps.
Revised the same day after its check ([T-8739-check.md](T-8739-check.md), pass with fixes): both fixes are in "Tests".
**[read]** in code. Not in this task: packing hills and railways (T-8740), anything in `desktop/` or `main.ts` (T-8736, being built).

## Model

**Invariant: every file the game loads from another host is asked for through `fileUrl`. With the page setting `tw-files` the address starts with that folder; without it, it is the web address, unchanged.**

`fileUrl("https://host/path")` gives `<tw-files>host/path`. The app adds the setting as it serves the page (`<meta name="tw-files" content="app://trainsworld/net/">`, already so in the builder's `files.cjs` [read]) and answers from
disk or the web. The website's page never has it.

Why not simpler:
- **No setting, the app catches web requests itself**: it would then carry sign-in and uploads too (T-8736-plan.md). Redirecting only the file hosts inside Electron was not tried.
- **One setting per layer**: six to keep right.
- **A table of hosts in the game**: the addresses already stand once each, beside their zoom limits and credits. A table would split them. The app's list of hosts is a lock, and the test below compares the two.

## Every address, and where it gets the setting

| Files | Host | Goes through `fileUrl` in |
|---|---|---|
| City data, outlines, name index, snapping graphs, real starts, long-trip tables | data.anita.garden/trainworld | `dataBase.ts` `DATA_BASE` |
| Ground for building costs | data.anita.garden/trainworld | `dataBase.ts` `TERRAIN_BASE` |
| Street map: index and tiles, both routes | tiles.openfreemap.org | `openMapTiles.ts` `ROUTES` |
| Hills, and the heights in the cross section | s3.amazonaws.com/elevation-tiles-prod | `basemap.ts` `TERRAIN_TILES` |
| Satellite, three sources | tiles.maps.eox.at, cyberjapandata.gsi.go.jp, basemap.nationalmap.gov | `basemap.ts` `SAT_SOURCES` |
| Real railways, stations, and the "All" lines | data.anita.garden/noritetsu | `regionsJson.ts` `regionsJson` |

Left alone: the account server, Google sign-in, and links a player clicks. Fonts, sprites, sounds and the map style are the game's own files beside the page.

This is all T-8740 needs: a hill tile is asked for as `net/s3.amazonaws.com/elevation-tiles-prod/terrarium/z/x/y.png`, a country's railways as `net/data.anita.garden/noritetsu/data/<cc>.pmtiles`, snapping as `net/data.anita.garden/trainworld/<version>/realgraph/`.

## Changes

1. **`game/dataBase.ts`**: new `filesAt(setting)`, which gives the function, and `fileUrl`, made from the page's setting. It joins text: a URL object would escape the `{z}` of a tile address. An address that isn't `https://` comes back as it is, so
   local ones (8800, dev servers) never change. `DATA_BASE` and `TERRAIN_BASE` put the content of their own settings through it. `fileUrl` takes one argument only, so it can be handed to `map`.
2. **`map/openMapTiles.ts`**: `ROUTES` through it. `OPENFREEMAP` stays the web address: it is compared with the style's address and with the tile addresses in the index.
3. **`map/basemap.ts`**: `TERRAIN_TILES` and the three `tiles` of `SAT_SOURCES`.
4. **`map/regionsJson.ts#regionsJson`**: each base from `noritetsuBases`. Not inside `rings.ts`, which workers share. The base it returns is the one `realNetwork`, `realStations`, `realSnap` and `realExtraBase` build on, so they follow.

**Workers** have no page, so their `fileUrl` changes nothing. That is right: each gets its addresses from the page already (`setDataBase`, the clock's `terrain`, the road tile template, the regions' base), and none makes a web address itself [read].
**MapLibre's worker** hands an address that isn't http to the page, which fetches it [read: maplibre-gl 6.13, `makeRequest`]. So `app://` tiles need no extra protocol.

## Readers (grep, 01-01)

| Thing | Readers | Owner |
|---|---|---|
| `DATA_BASE`, `dataUrl` | diagram/view.ts:806; game/dataFiles.ts:20; game/marketRule.ts:319; game/placeList.ts:42; game/placeSearch.ts:51; game/walks.ts:43; map/coarseOutlines.ts:225, :251; map/realSnap.ts:139; map/regionWater.ts:10; ui/NewGame.tsx:128; workers/clock.worker.ts:281 (`setDataBase`); workers/clockClient.ts:516; workers/demandClientPacks.ts:910, :1253; checks/figure-net.mjs:47, :61 | dataBase.ts |
| `TERRAIN_BASE` | workers/clockClient.ts:516 | dataBase.ts |
| `ROUTES` | openMapTiles.ts only; its answer: map/basemap.ts:95, map/busRoads.ts:112 | openMapTiles.ts |
| `OPENFREEMAP` | openMapTiles.ts only | unchanged |
| `TERRAIN_TILES` | map/basemap.ts:313 (`terrainUrl`): basemap.ts:329, :332; game/groundHeights.ts:44 | basemap.ts |
| `SAT_SOURCES` | map/basemap.ts:106, :132, :508 | basemap.ts |
| `noritetsuBases` | map/regionsJson.ts:34 | rings.ts, unchanged |
| `regionsJson` | map/realNetwork.ts:127; map/realSnap.ts:123; map/realStations.ts:106 | regionsJson.ts |

## Order

**After T-8736 lands.** Nothing here needs its files changed, but both edit `docs/code-map.md`, and the test reads its host list. It doesn't wait for the trees `t5900` or `relfix`, as the older plan said: t5900 is the 0.4.7.4 hotfix branch of 12-12, and relfix's one change to `basemap.ts` is already on master.

## Tests

- **New `game/dataBase.test.ts`**, with a page that has all three settings (stubbed before the import, as `crashCount.test.ts` does):
  - `filesAt("")` returns each address unchanged; with a setting, each starts with it, `{z}` survives, and an `http:` or relative address is untouched;
  - `DATA_BASE` and `TERRAIN_BASE` start with the folder, and `dataUrl("nyc.bin")` under them;
  - `openMapTiles` with a stubbed fetch: the index is asked for in the folder, its tile addresses come back in the folder, also by the second route (`//planet`);
  - `regionsJson` returns a base in the folder;
  - every address asked for passes `mayAsk` of `desktop/files.cjs` once its folder is taken off. Comment cites docs/architecture.md "Threads, pipeline and determinism", where data addresses are described.
- **One game run** (row "App logic"): a one-off script in the worker's own scratch folder, `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/<tree>/`, by its full path, on the worker's own Vite. It adds the setting to the page, pointing at a made-up folder on the same address, and answers that folder from the web.
  New York, hills on, satellite on for one view. It must show: street map, hills and satellite drawn; no request straight to any of the five hosts; each folder address passes `mayAsk`. One picture. Railways come from beside the page on a dev server, so the unit test covers them.
  The website without the setting is what every other check already runs.

**Done:** `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/game/dataBase.test.ts`; the run above; `node trainworld/checks/gates.mjs --change feature`. All allowed for a Claude worker.

**Later, not the worker's:** the next time the orchestrator has a build with this in it, `node trainworld/desktop/trial.mjs --only same,disk` on that build, which is T-8736's open half of its step 5.

## Production files

- trainworld/app/src/game/dataBase.ts#filesAt#fileUrl#DATA_BASE#TERRAIN_BASE (`filesAt`, `fileUrl` new)
- trainworld/app/src/game/dataBase.test.ts (new)
- trainworld/app/src/map/openMapTiles.ts#ROUTES
- trainworld/app/src/map/basemap.ts#TERRAIN_TILES#SAT_SOURCES
- trainworld/app/src/map/regionsJson.ts#regionsJson
- trainworld/docs/code-map.md
- trainworld/docs/architecture.md

Docs: one line each, where `dataBase.ts` is named.

## Deletes

Nothing in the code. T-3853's separate street map setting was never built and isn't needed. In `T-8736-plan.md` the section "T-8739" becomes a link here (orchestrator).

## What the player will see

Nothing, on the website or in the app: the app plays from the web before and after this. It is what lets T-8740's files be used. No text, no changelog item.

**Not asked for:** nothing.

Edit time: untouched; addresses are made once, as the page starts. Derived state: none. Track rules: 0 rows added, 0 removed. Goals: none further away.

**Builder and time:** Claude Sonnet, about 30 changed lines and a test, **40-45 minutes**. T-8062, 20 lines in the same start-up code, took 70 from launch to landing, queue included.

VERDICT: simplest
