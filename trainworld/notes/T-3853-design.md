# Playing trainsworld offline

A player downloads the game, opens it and chooses the cities they want to take with them.

They can search for a city, see the area it covers on the map and see how much space it will take. Picking another city updates the total, counting anything the two share only once.

They can also pick a saved game and download everything needed to keep playing it.

Once the download finishes, they can disconnect, reopen the game, build track, run buses and ferries, and save normally.

The map shows where their downloaded area ends. They can add more places when they're online again or remove downloads without losing their saves.

If a save needs a place they removed, the game tells them what to download before opening it. Their trains and passengers stay as they were.

## What needs downloading

Today the game gets four things from the internet.

* **City data.** Where people live and work, where they travel, place names, boundaries and water. Nearby places matter too. One real save with three active areas needed eleven areas' worth of longer distance travel data.
* **The map.** Roads, water, buildings and labels. The game also uses this map to route buses and ferries and price crossings. A blank background would change how the game plays.
* **Terrain.** The shape of the ground determines construction costs. The optional shading that makes hills visible comes from a separate source.
* **Account services.** Signing in, sharing, rankings and copying saves between devices. None is needed to play. Saves can stay on the computer.

I'd leave satellite pictures, hill shading and the optional overlay of real railway lines online for the first version.

## Two ways to build it

**Download only the places the player chooses.**

I measured the five existing data files for each of these cities, before compression.

| City | City data | Ground heights and classes in its surrounding rectangle |
|---|---:|---:|
| Toronto | 3.36 MB | 0.19 MB |
| London, England | 5.78 MB | 0.42 MB |
| New York | 10.85 MB | 1.21 MB |

The detailed map and neighbouring places are extra. I don't know their complete sizes yet. The game should show the actual total before the player agrees to download.

This takes more work because each city needs a complete list of what it uses. It gives the smallest downloads. On a 50 megabit connection, every 100 MB takes at least 16 seconds. The biggest risk is leaving something out near a border.

**Install the whole world's simulation data and choose only the detailed maps.**

The existing files for all 4,950 areas take 6.63 GB. The world's construction terrain takes another 751 MB. That comes to about 7.38 GB before the detailed maps, the game itself and other shared files.

This removes most of the work of deciding which neighbouring places to include. It also makes expanding a network easier. At the same connection speed those two sets of files alone would take about 20 minutes uncompressed. Everyone pays that cost, even someone who only plays Toronto.

## My recommendation

Download chosen places. The difference between a few megabytes of city data and seven gigabytes for everyone is worth the extra work.

Keep one description of each downloadable area, including its files and sizes. Use that same description to install it, show its price in storage and decide where the player can build.

Make the downloadable game work online first. It can use the same game we have today inside a desktop window. The offline downloads can follow once we have a map we can distribute ourselves.

The map is the biggest uncertainty. Even Toronto's surrounding rectangle needs about 11,100 map pieces at today's detail levels. Our earlier research recorded a public download limit of 3,000 pieces and 50 MB. We need another arrangement or our own supply of maps.

## Questions for Anita

* Would you like to release the downloadable game while it still needs internet, or wait until players can take cities offline?
* Should the first offline version include satellite pictures, visible hill shading and the real railway overlay, even if that makes downloads considerably larger?
* When a player takes a long railway offline, should they be able to download its whole route in one click, or is choosing cities and countryside individually enough for the first release?

--- for the orchestrator

**Simplicity review.** One release catalogue with explicit area membership and file sizes is sufficient. Installed coverage is the union of selected entries. No second simulation, save format, inferred city ownership or repair pass.

**On the edge.** Automatic coverage for arbitrary saves needs the existing reach rules. The game really does model neighbouring demand and track across zones. Whether a separate route selection interface earns its complexity is uncertain.

All paths below are relative to `C:/Users/anita/projects/maps/trainworld/`.

**Brief and standalone**

* `TASKS.md:119–128` covers T-3729, itch and T-3853. `research/steam-page.md:42–47` suggests Electron or Tauri, separate desktop save storage and an initially connected build. No standalone implementation or measured wrapper size found.
* Prefer Electron initially for a consistent browser engine. Its installed overhead and performance are unmeasured. The existing published web files excluding packs measured 64,427,316 bytes in `../artifacts/trainworld/publish/20261225-120044-r2/dist/`.
* `research/steam-page.md:15–16,81–84` records the store sequence and Anita's release responsibilities. Store approval is separate from offline feasibility.

**Measured dependencies**

* `app/vite.config.ts:19–34,158–180` defines the registry and five files per zone. Current local total 6,629,043,175 bytes across 4,950 entries. `app/src/game/registry.json:47258–47309,164995–165020` supplies the example areas and bounds.
* `data/packs/tor.*`, `lon.*`, `nyc.*` using those five suffixes measured 3,361,712 / 5,776,482 / 10,852,125 bytes. Ordinary gzip separately measured 1.57 / 2.61 / 4.96 MB. Production compression differs.
* `app/src/workers/cityReach.ts:1–20`, `app/src/workers/demandClusters.ts:20–34`, `app/src/workers/demandClientPacks.ts:84–88,1148–1155,1223` establish 4.5 km local reach, 30 km market reach, detours and shared tables.
* `notes/T-7519.md:6–10,29–38` records a real three area save fetching eleven markets, 39.90–40.17 MB cold transfer and 6.4 seconds ideal transfer at 50 Mbit/s. This is a load sample, not full offline coverage.
* `app/vite.config.ts:176–201` shared raw files measured `world.water` 579,453 B, `market-drives.bin` 4,373,925 B, `market-zones.bin` 7,885,970 B, `outlines.json` 16,960,000 B. Ship shared once.
* `app/src/workers/clockGround.ts:164–170,480–510` requires construction terrain and water. `data/terrain-world-v2/` measured 751,384,666 B including index. Example rectangle totals use existing one degree files, without surrounding demand buffers.
* `app/src/map/openMapTiles.ts:1–9,33–45` establishes the shared vector source. `app/src/map/basemap.ts:13–15,67–73,119–128,241,381–386` distinguishes local styling, fonts and sprites from live tiles, optional elevation and imagery.
* Registry rectangles through zoom 14 give Toronto 11,136, London 12,939 and New York 33,671 tile addresses. Calculated coverage only. `notes/T-8156-cause.md:4,9` records no local tile collection. Full bytes unknown.
* `notes/T-4328.md:7–16` records the November offline limits. Reconfirm before release. Bulk redistribution rights remain unverified.
* `app/vite.config.ts:202–222`, `app/src/map/realNetwork.ts:6–18,198`, `app/src/workers/placeSearch.worker.ts:120–139` cover real starts, routing graphs, external railway overlays and search shards. Include selected starts and local search, disclose unavailable extras.
* `SPEC.md:403–425,425–434`, `app/src/game/account.ts:1–18,118–131` establish local saves, optional sync and published origin scoring. Desktop import through existing save files. Keep rankings disabled pending an explicit origin decision.

**Landings**

1. Desktop packaging, stable local storage, existing save import/export and online play. Verify workers, graphics, range reads and restart.
2. Resolve map distribution. Build one Toronto sample including gameplay tiles, terrain, neighbours and shared data. Measure actual installed and transferred bytes. This blocks honest complete city totals.
3. Generate the release catalogue from shipped files. Select cities, count shared files once, verify downloads before switching versions, retain the last complete installation on interruption.
4. Serve existing loaders locally through `app/src/game/dataBase.ts:14–31` and the shared map source. Enforce installed coverage before edits or opening saves. Never silently deactivate missing cities.
5. Verify disconnected cold launch, boundary construction, buses, ferries, crossing prices, passenger figures, save reopening, removal and interrupted updates against connected play.

Read only. No files changed, builds, benchmarks or game checks run. Sizes are local measurements and published observations. Work estimates are relative because no desktop prototype exists.
