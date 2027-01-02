# T-8793 plan: the street map packed per zone for the download

Budget: tooling

Written 2027-01-02 by reading the style and every reader in `app/src`, and by slimming map tiles already on this computer (12 city-centre tiles of zoom 13 and 14; random ones of zoom 4 to 12, 40 to 150 a zoom, from the ferry work). No request was made. Scripts: `streetslim.py`, `streetcount.py`, `streettime.py` in `artifacts/trainworld/scratch/standalone2/`. [guess] marks what isn't measured.

## 1. Simplest model
**Invariant: a zone's file holds every tile of zoom 7 to 14 that touches the zone or its 40 km ring where no other zone lies, and each tile holds everything the game draws or reads from it, shapes unchanged.** One `world.sqlite` holds zoom 0 to 6 of the whole world. Tile file, table and shared tiles are as in T-8794: each zone that touches a tile has it.
- **40 km, unlike the pictures' 10.** Building works up to 40 km outside a zone (T-8773), and crossing prices, bus routes, ferries and street names all come from these tiles. Without them Construct is refused there. It costs the world 7% more zoom 14 tiles (T-8772). Panning alone wouldn't need it: past the files the map stretches zoom 6.
- **One edition for everything packed**, whatever the source, so roads meet at every tile edge.
- **A tile the source doesn't have, or with nothing left in it, is still a row**: an empty tile, zipped. The game reads "404" as "no roads here, no water here" and would price a crossing at nothing. So an empty row means "nothing there" and a missing row means "not downloaded".

Why nothing simpler works: unslimmed tiles need no list of layers, but a centre's zoom 14 tile is 400 KB, of which the game reads 50.

## 2. What is kept
One table, `KEEP`, in the program: layer, which pieces, which fields. Everything else goes, whole layers first: points of interest, buildings, house numbers, mountain peaks.

| Layer | Pieces kept | Fields | Read by |
|---|---|---|---|
| transportation | road classes of `DRIVE_CLASSES`, motorway, path, pier; **any bridge, rail too** | class, subclass, brunnel, service, access, oneway, layer | map, crossings, bus, tram and rail snapping; the ferry search takes every bridge |
| transportation_name | the same classes, with a name | class, names | main road names; stop and station names (the minor ones aren't drawn, but are read) |
| water | all | class, brunnel, intermittent | map, ferry search, travel time |
| waterway, water_name | all | names | map |
| place | all | class, rank, capital, names | map; station names |
| landcover | wood, glacier, ice shelf | class, subclass | map |
| landuse | residential | class | map |
| park | areas, not label points | none | map |
| aeroway | runway, taxiway | class | map |
| boundary | not at sea | admin_level, disputed, maritime, claimed_by | map |
| aerodrome_label | with an airport code | iata, names | map |

**Names**: `name`, `name_en`, `name:latin`, `name:nonlatin`, and `name:` for the game's 16 languages plus the five Chinese keys `basemap.ts#langTextFields` asks for. About 45 other languages go. A game language added later shows Latin names offline until the files are made again.

**What it saves**, share of today's zipped bytes that is left:

| Zoom | 4-5 | 6 | 7-8 | 9-10 | 11-12 | 13 | 14 |
|---|---|---|---|---|---|---|---|
| Whole layers only | 100% | 100% | 97% | 97% | 96% | 63% | 19% |
| All three cuts | 36% | 47% | 56% | 55% | 67% | 44% | 13% |

Zooms 13 and 14 are city centres, so the country share will be higher. World: 20 to 40 GB [guess]; `world.sqlite` 30 to 50 MB [guess], more than the 20 MB assumed so far. Singapore's own sizes settle both guesses better. If the world file is over 50 MB, cut it at zoom 5 and start the zones at 6: one constant.

**Fonts, icons, style: nothing to pack.** The style, the one icon, the letter shapes, the Chinese and Korean fonts and the right-to-left helper all ship inside the game already (`app/public/basemap`, `fonts`, `rtl`) [read].

## 3. Where the tiles come from
- **The world: OpenFreeMap's own weekly file**, 104 GB, one SQLite file in the common MBTiles form, on the rented machine. Their terms forbid anything else: copying the live map is limited to 3,000 tiles and 50 MB a download (read in T-3853). Toronto alone is about 11,000 tiles.
- **Singapore: the live map**, once. 1,217 tiles of zoom 7 to 14 with the 40 km ring, plus 7 above it: 1,224, not the 660 written earlier, which had a 10 km ring. Mostly sea, so about 15 to 20 MB [guess].
- **The packer has one reader.** `fetch` writes what it gets into a file of the same MBTiles form, so Singapore tests the very code the world uses. MBTiles counts rows from the south: y is turned over in that one reader.

## 4. The program
`trainworld/tools/street_zones.py` (new). Zones, folders and `zone_need` come from `offline_layers.py`; writing a tile file and the table from `satellite_zones.py`, so this is built after T-8794. `zone_need` gets the ring's width as an argument. Folder `offline/<CC>/map/`, for the world `offline/map/`: the list calls this layer `map`.
- **`fetch <CC>`**, run by the orchestrator only. Reads the map's index once, notes the edition, and asks for that edition's tiles only. One at a time, half a second apart (about 15 minutes), name `tile-maker/1.0`, nothing else in the request. What came is kept and never asked again. It refuses before its first request if more than 2,800 tiles are needed, and stops at 45 MB over all runs together, at a 403, and at the fourth 429 or 503 in a row, each waited out as the server says. If the edition is gone partway it says so and starts a new file. 204 and 404 are kept as "the source has none".
- **`pack <CC|world>`** with `--planet <file>` for the world's file; without it, the fetched one. No network. Slims each tile once per zone that has it and zips with no time stamp, so two runs give equal files. `--workers` splits by zone. In plain Python it takes 7 ms for a zoom 12 tile, 86 for a centre's zoom 14: the world is some 70 core hours [guess], so about five on 16 cores.
- **`check <CC|world>`**, against the source: every tile that should be there is; each kept piece has the same shape bytes and the same kept values as the source, in the same order; no wanted piece is missing and no unwanted one left; a tile in two zones is equal; table sizes and checksums match.

`meta` also holds the edition, `encoding: gzip`, and the credit "OpenFreeMap © OpenMapTiles Data from OpenStreetMap" with its links. `world.sqlite` holds the map's index too, cut to tile address, zooms and credit. The slimmed files are a changed OpenStreetMap database, so the credit also says they are under the ODbL. The credit in the map's corner comes from the index, so it stays right offline.

## 5. What the game side needs (T-8795, nothing built here)
- Address `tiles.openfreemap.org/planet/<any edition>/{z}/{x}/{y}.pbf`, with one or two slashes before `planet`. Disk first at every zoom: unlike satellite, no packed tile has a hole.
- Unzip before answering, since the app's own addresses may not be unzipped by the window [not tried]. A missing row goes to the web, and when that fails the answer is a failed connection, never 404.
- Online, a downloaded tile can lie beside a newer one from the web, and a road may miss its other half by a little at that edge.
- The index from the web first, from `world.sqlite` when that fails.

## Production files
- `trainworld/tools/street_zones.py` (new)
- `trainworld/tools/test_street_zones.py` (new)
- `trainworld/tools/offline_layers.py`
- `trainworld/tools/test_offline_layers.py`
- `trainworld/tools/satellite_zones.py`
- `trainworld/docs/code-map.md`

`offline_layers.py`: the ring's argument, and the writing half of `slim_mvt_tile` takes the layer, pieces and fields, so rails and streets use one slimmer. `satellite_zones.py`: only if its writer needs the layer's name passed in. `code-map.md`: one line under "### Benches, deploy and tables", cited at the top of the test file.

## Deletes
Nothing. `slim_mvt_tile` keeps its one caller, `rails`; the railway files must come out byte for byte as before. No save, edit or game state is touched.

## Done commands and tests
`venv/Scripts/python.exe trainworld/tools/test_street_zones.py`, `test_offline_layers.py` and `test_satellite_zones.py` the same way. No worker makes a request. After Anita's yes the orchestrator runs `fetch SG`, `pack SG`, `check SG`.

Tests, on made-up tiles in a temporary folder and a server of the test's own:
- **The table can't fall behind the game.** From `positron.json`, every layer and field a drawn style layer uses is in `KEEP`; hidden ones are named in the test with why. From `roadTiles.ts` and `waterTiles.ts`, every field they look up is in it. From `intl.ts`, every game language is. A made-up extra language fails.
- Poi and building layers go; a rail line goes and a rail bridge stays; an unnamed road's name entry goes; `name:sw` goes and `name:ja` stays; oneway -1 and a negative layer come back as they were.
- `check` fails for one changed shape byte, one lost piece, one lost field, one missing tile, and a wrong edition.
- A tile the source lacks is an empty row; a tile outside the ring has no row.
- y is turned over: one tile north of the equator lands where the live address has it.
- `fetch`: goes on without asking twice, stops at the cap, at 403 and at the fourth 429, refuses 2,801 tiles, sends nothing but the address and the client name.
- Rails are unchanged on the held SG files. Two packs are equal files.

**Opus review**, of `KEEP` against the code above, and once, as a throwaway script: the game's own `decodeRoads`, `decodeStreetNames` and `decodeWater` give equal results on held tiles before and after slimming. How it looks is judged in T-8795, Singapore beside the online map.

## What the player will see
Nothing yet. Later the same map offline as online.

## Not asked for
Nothing a player can see.

## Edit time, derived state, goals
None, none, and no goal in GOALS.md moves.

## Needs Anita's yes
Ask Anita: to try the offline street map on Singapore, may we download 1,224 map tiles, about 15 to 20 MB, from OpenFreeMap (tiles.openfreemap.org)? It is the map the game already shows, and inside their limit of 3,000 tiles and 50 MB.

## Estimate
80 minutes, Neon, plus the Opus review.

VERDICT: simplest

## After the plan check (orchestrator, 01-02 06:02; these win over the text above)
Check: notes/T-8793-check.md, passed with fixes, all agreed: after T-8794; zooms 12 to 14 are found by T-8794's descent from zoom 11, never by every box of a big
northern zone; the drift test reads `basemap.ts#langTextFields` too (three more Chinese names); the world file's index sits under the key `tilejson` with the fields the
check lists. `motorway` and `pier` go from `transportation_name`. The build and its tests need no tiles of Singapore; fetching them is mine after Anita's yes.
