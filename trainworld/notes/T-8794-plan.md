# T-8794 plan: satellite pictures cut per zone for the download

Budget: tooling

Written 2027-01-02. Read: `satellite.py`, `offline_layers.py`, `desktop/files.cjs`, `basemap.ts`, and `offline_list.py` as it stands in tree `offlist`. Run, reading only: which tiles of Hong Kong and Puerto Rico each zone would take (`artifacts/trainworld/scratch/standalone2/zonecut_try.py`, `zonecut_left.py`). Nothing was cut or downloaded. [guess] marks what isn't measured.

## 1. Simplest model
**Invariant: a zone's file holds every made tile, zoom 7 to 14, that touches the zone or its 10 km ring where no other zone lies, byte for byte as the country's file has it.** It is the hills' rule (T-8740). Nobody owns a shared tile: each zone that touches it has it, so nothing is missing at a shared edge, a zone can be removed without asking the others, and any copy found first is the right one.
- **Repeats are few**: Puerto Rico's five zones take 2,045 zoom 14 tiles, 1,890 of them different: 8% twice.
- **Zoom 0 to 6 is one file for the whole world**, `world.sqlite`, downloaded once with the first place that has satellite ticked. About 20 MB [guess: 2,200 tiles of 10 KB]. Zone files start at 7, so no zoom is in both.
- **10 km, not 40.** Satellite is only made that far, so there is nothing more to cut. The street map and ground go to 40 km because building needs them; pictures aren't needed to build.

Why nothing simpler works: one file a country means all of Japan for Tokyo. Giving each shared tile to one zone saves 8% and leaves holes when only the other zone is downloaded.

## 2. The program
`trainworld/tools/satellite_zones.py` (new), two commands, one core, no network. It opens the country's `tiles.sqlite` read-only and never writes in `artifacts/trainworld/satellite/`.

**`cut <country>`** (`HK`, `PR`, later `world`)
1. Zones and outlines through `offline_layers._resolve_target`; `world` means all zones. Country folder: `satellite._default_out_dir`.
2. Stops with a count and the command to run if a tile in `plan.json` isn't in `tiles.sqlite` (Puerto Rico today). Old files stay.
3. Deletes the old table, then writes each zone's file under a temporary name and renames it, then `world.sqlite` (every stored tile of zoom 0 to 6), then the table, last. A stopped run leaves no table.
4. Per zone: find the zoom 11 tiles its ground touches, then look only at tiles stored under those. Under a zoom 11 tile wholly inside the ground, take all; else test each tile's box. Zooms 7 to 10 are tested directly. Listing the whole zoom 14 grid of a big northern zone would be millions of boxes, so `_tiles_touching` is used only to zoom 11.

**The zone's ground** is one function, `zone_need`, moved out of `offline_layers.plan_hill_tiles` and used by both, so hills and satellite can't drift apart. Changed as it moves: metres become degrees at the outline's highest latitude, at most 85, as `widenBox` in `cities.ts` does. `satellite.py` makes its ring at the middle latitude, which is never wider, so no made tile is missed.

**Folder**: `offline_layers._default_out_dir(<country>)` + `satellite/`, so `artifacts/trainworld/offline/HK/satellite/`, and a worker's own run goes to its scratch. For `world` it is `artifacts/trainworld/offline/satellite/`, the one place `offline_list.py` looks. So a one-country trial is never taken for the real layer.

**The tile file** is T-8740's: `tiles(z, x, y, bytes)`, key z/x/y; `meta(key, value)` with layer, zone, content type `image/webp`, lowest and highest zoom held, bounds, the two credit lines and the links copied from the country's `meta`, and the edition date. Rows go in sorted, so two cuts of the same tiles with the same date are equal files. A zone without one tile still gets a file, since the list refuses a layer that lacks a zone.

**The table**, `manifest.json`, as `_read_zone_layer` and `_layer_uploaded` read it:
- `date`: the edition (`--date`, today if left out). It is in the address: `offline/satellite/<date>/<zone>.sqlite`.
- `uploaded`: `""` after every cut. Only the upload step writes the storage folder there (`offline/satellite/<date>`). Until then the list leaves the layer out.
- `files`: zone id → `disk`, `fetch` (the same number: WebP doesn't zip) and `sha256` of the finished file. No `url` or `path`; the list makes both.
- `world`: the same three fields for `world.sqlite`, beside `files`. The list ignores it today; see section 4.

**`check <country>`** ends non-zero on any failure:
1. **Together they hold everything.** What must be held comes from `plan.json`, not from the outlines, so it tests the cut: each planned tile and its parents down to zoom 7 is in at least one zone's file.
2. Each zone alone is whole: every stored tile its ground touches is in its file, tested here with the plain box test on every stored tile, and no other tile is.
3. Every row's bytes equal the country's, so shared tiles are equal too. `world.sqlite` equals the stored zooms 0 to 6.
4. Sizes, checksums and zone ids in the table match the files and the registry.
5. Stored tiles in no file are counted by zoom and named. They pass only if none is planned or the parent of a planned one.

**Hong Kong has 59 of those (424 KB of 5.1 MB)**, all over Shenzhen and Zhuhai: whole zoom 11 tiles are made, so some of the neighbour's ground comes along. In the world's run Shenzhen and Zhuhai hold them. So "every tile of the country's file" is checked as every tile with that country's own ground.

## 3. Findings for the world's run (T-8741, not built here)
- **The release must be cut from one `world` folder, not from country folders joined.** In a country's own run a border tile can have the neighbour's ground clear, and Hong Kong's copy and Shenzhen's would differ. `satellite.py plan world` already makes such tiles whole. Hong Kong's and Puerto Rico's cuts prove the cutting and are not for release.
- **`low` can't do the world.** It opens every zoom 11 picture at once: at least 337,000 of 256 KB, about 88 GB of memory. It has to work in parts before that run. `satellite.py` has 5 lines left, so that is its own task.

## 4. What the game needs, and who has it
- **T-8792** has the lookup and takes the satellite as one more row. For that row:
  - The address is EOX's: `tiles.maps.eox.at/wmts/1.0.0/<any edition>/default/g/{z}/{y}/{x}.jpg`. **y comes before x**, unlike the hills. The content type is `meta`'s, not ".jpg".
  - **Zoom 0 to 10: the web first, the disk when it fails. Zoom 11 and up: the disk first.** Ground in no zone is clear in our tiles, and a low tile covers much of it, so Canada's north would vanish online for someone who downloaded Toronto.
  - Left over: online, a tile on the ring's outer edge can have a clear strip 10 km or more from the zone. Look at it in Toronto's picture.
  - The credit under the map must name Earth Genome when its tiles are shown. Today it only names EOX.
- **T-8772** (agent offlist, in its fixing round): read `world` from a layer's table, put it in `files`, and add it once to any place that has the layer. Disk path `tiles/satellite/world.sqlite`. T-8793's street map needs the same. Until then zooms 0 to 6 have no satellite offline; nothing breaks.
- **No task has the upload step** that sends a layer's folder and fills `uploaded`. One command for map, hills and satellite; to be filed. It must refuse a date that is already on the storage.

## Production files
- `trainworld/tools/satellite_zones.py` (new)
- `trainworld/tools/test_satellite_zones.py` (new)
- `trainworld/tools/offline_layers.py`
- `trainworld/tools/test_offline_layers.py`
- `trainworld/docs/code-map.md`

`offline_layers.py`: only `zone_need` out of `plan_hill_tiles`. The hills task (landing 2 of T-8740) edits the same file: not both at once. `code-map.md`: one line under "### Benches, deploy and tables", beside the satellite's.

## Deletes
The ring's code inside `plan_hill_tiles`, now `zone_need`. Readers: `plan_hill_tiles`'s counts go to `plan.json` and `report.json` only; a count may rise a little in the far north. `manifest.json` is read by `offline_list.py` alone. No save, edit or game state is touched.

## Done commands and tests
`venv/Scripts/python.exe trainworld/tools/test_satellite_zones.py`, the same for `test_offline_layers.py`, then `venv/Scripts/python.exe trainworld/tools/satellite_zones.py cut HK` and `check HK`: 1 zone, 612 tiles of zoom 7 to 14, 59 named as the neighbours'. `cut PR` must stop and name its missing tiles until 01-04. **Afterwards the orchestrator runs `cut PR` and `check PR`** and the task closes: its goal names Puerto Rico.

Tests, on a made-up country of small tiles in a temporary folder:
- Two zones with a shared edge: the edge tiles are in both, equal; either file alone covers its zone.
- A tile in the ring over another zone's ground isn't taken; over nobody's ground it is.
- `check` fails when a planned tile is taken out of every file, when one is taken out of only one of the two zones that share it, when one byte differs, and when a file changes after the table was written.
- A stored tile over a neighbour country is counted and passes; the same tile when planned fails.
- A zone at 70 N, 6 degrees tall: a tile 9.5 km east of its top corner is taken (fails at the middle latitude).
- A zone with no tile gets a file and a row. A cut stopped halfway leaves no table. Two cuts are equal files.
- The table goes through the real `offline_list._read_zone_layer` once that is on master; with `uploaded` empty `_layer_uploaded` says no. Land this after T-8772's landing 1.

## What the player will see
Nothing yet. Later, with "Include satellite images" ticked, a place's pictures offline, and the whole world when zoomed out.

## Not asked for
Nothing a player can see.

## Edit time, derived state, goals
None, none, and no goal in GOALS.md moves: no rule of the game is touched.

## Estimate
50 minutes, Neon. Both cuts take seconds. The world's reads and writes about 95 GB once, on the rented machine.

VERDICT: simplest

## After the plan check (orchestrator, 01-02 05:55; these win over the text above)
Check: notes/T-8794-check.md, passed with fixes: its five gaps (section 6) are all agreed and part of the build. The second matters most: a country
whose `low` or `cells` wasn't run is refused with the command to run, never cut into half empty files. Tree offlist's list reads `world` since 05:42.
