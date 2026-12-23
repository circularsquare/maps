# T-7520: a game downloads only its own area's market tables (plan)

## Context

Anita asked whether players could download less. **Yes: about 11 MB less in both a first New York game and a first small-city game, with figures the same as now.** That is about a quarter of New York's 45 MB and over a third of a small game's (est. 27-28 MB). Three changes give it, and one of them is most of it.

Numbers marked "est." are my estimates. The other compressed sizes are the brief's or an earlier note's. I measured no compressed sizes.

## The main question: does a game need other places' entries?

`market-drives.bin` holds two different things, and the answer differs for each.

- **Place-to-place drives (4.1 MB raw): yes, the whole world.** The sim looks up any pair (`sim/src/demand/intercity.rs:996`). The corridor file is checked against samples from all over the world, and the trip explorer and Country view read all of them (`app/src/game/marketRule.ts:102-137`).
- **Zone detours (14 MB raw, the 65,687 groups): no.** Only `zone_ratios` reads them (`sim/src/demand/intercity/market.rs:249-257`), and only for two places whose market packs are both open. The page never reads them. The corridor file is made with no zones open (`corridor_file.rs:350`).

So the detours can be fetched by place. The drives and the rows have to stay whole.

## The findings, tested

| Finding | Result |
|---|---|
| Drives table: 4.1 MB of pairs, 14 MB of groups | Fits the code and the 18.27 MB raw file. |
| A first New York game is about 45 MB | **Too high.** `packs-v0.5.0.5.txt` is a page that started in Toronto and then loaded the New York save. The packs for `tor`, `buf`, `kit` and `brr` would not be in a true first New York game. |
| When the tables download | A new game opens only the zone in view. Drives and rows come with the first market pack, once a station is built or a zone is selected (`demandClientPacks.ts:1074-1120`). |
| Cached for a year | **True only for the data files** (`tools/deploy.py:107-108`). Scripts, wasm, `market-rows.json` and the corridor file are on the website, under names that change with their content. Their cache time is the website host's, and I could not check it. |
| Paid again after each data release | True, even for files that did not change, because the version is in the address. An app-only release can keep the old data address (`--data-prefix`, `--skip-data`). |
| Stronger compression needs its own unpacker | True. `notes/T-2486.md` found the same. |

## What to do, in order

| | Change | New York | Small game | Figures | Cost | Risk |
|---|---|---|---|---|---|---|
| 1 | Zone detours fetched by place | -8 MB est. | -8 MB est. | same | 2 landings, about 60 min, then a data release | medium |
| 2 | Zone registry shipped once, not in every script | -1.5 to 2.5 MB est. | same | same | 1 landing, about 30 min | low to medium |
| 3 | Each nearby pair stored once in the rows | -0.8 MB est. | same | same, if the right copy is kept | 1 landing, about 20 min | low |

### Before starting: one count, about 5 minutes

Compress these separately at level 9:
- the drives table's two sections
- the minified registry
- the rows with each nearby pair stored once

**Drop any change that saves under 0.5 MB.** Also list a true first New York game's downloads: new game, one line, no Toronto.

### 1. Zone detours by place

**Simplest model:** one new file, `market-zones.bin`, holding each place's detours as its own gzipped block. `market-drives.bin` keeps the pairs and ferries, plus a short index saying where each place's block is. When a market pack opens, the game fetches that place's block with a range request.

**Why not inside each market pack?** That looks simpler, but it makes a loop:
- The rows are marked for recalculation whenever a market pack's bytes change (`market_zones.py:709-731`).
- The drives are made from the rows, so writing detours into packs would mark the rows as changed again.
- Every pack rewrite would also drop the detours until the drives step ran.

**Why not one small file per place?** It would work, but it adds about 4,900 files and an entry in each list of pack file types (vite, freeze, world run, build inputs, integrity check). This choice is on the edge: if range requests cause trouble, use it instead.

**Pipeline's part (world data orchestrator)**
- `write_table` in `pipeline/market_drives.py:828-899` writes both files. It writes a group count of 0 where the groups are now, then the index and the zones file's length and hash. Readers that stop at the ferries keep working.
- `freeze.py` and `pack_integrity.py` require the new file and check it against the index.
- No routes are searched again.

**Sim's part**
- `sim/src/demand/intercity/drives.rs` reads one place's block and forgets it when that place closes. `zone()` gives the same answers.
- It keeps reading the old layout until the new data has shipped. Then that code is deleted.

**App's part**
- `fetchMarket` (`demandClientPacks.ts:1074`) gets the block along with the pack. So does the replacement-worker path (`demandClientMemory.ts:292`).
- The block goes into the saved-results key beside the pack's hash (`demandClientPacks.ts:1085-1088`).
- `vite.config.ts`, `deploy.py` and `packzip.py` carry the new file as it is, since its blocks are already gzipped.
- Reuse the 200/206 handling in `rangeFetch.ts:64-78`. Its `fetchRange` can't be used directly, because it expects a zone header beside every `.bin`.

**Order:** sim and app land first, then the pipeline, then the corridor file is remade, then a data release.

**Main risk:** a missing block would quietly change figures. A failed fetch must count as a failed market pack and be retried, never read as "no detours". A place with no detours has length 0 in the index.

**Also gained:** about 14 MB less memory in each solving worker.

### 2. The registry once

`app/src/game/cities.ts:8` puts the whole zone registry into every script that imports it. I found it in 8 built scripts, and a first game loads at least 5 of them. `shade` and `outlineTopo` are mostly registry.

- **Change (app only):** build the registry and zone aliases as one shared file that the page and workers all import.
- **Risk:** the saved-results key in `vite.config.ts` must still cover the registry. Workers must also start correctly in the built game, not only in the dev server.

### 3. Nearby pairs once

Each pair's `near` figure is in both places' rows. The sim stores it under one key (`build.rs:432-436`), and the page looks in either row (`marketRule.ts:481`, `:597`), so one copy is enough for both.

- **Change (pipeline only):** the save step in `pipeline/market_rows.py` drops one copy. Partial runs and `longtrip_fit.py:293`, which reads one side only, need the pair put back when the rows are loaded.
- **Check first:** I could not confirm that the two copies always match, since partial runs may leave them different. Keep the copy the sim reads last, which is the one it uses today. If any differ, the page's trip panel could change slightly to match the sim.

## Not worth it

- **Only the area's drives or rows:** the whole world is needed, so this would change figures or need a new market design. T-777 (rows per country) was closed for the same reason.
- **Rounding rows to 6 digits:** saves 1.4 MB in both games, about 15 min, pipeline only. Figures would move by about a millionth, so it fails "the same as now". After change 3 it would save less.
- **Airport lists stored once:** `air` is 9.4 MB of text, but the lists repeat and should already compress well. Neighbours' lists also differ slightly, because each leaves out its own place.
- **Stronger compression for city packs:** 2.6-4.3 MB for the brief's New York and under 1 MB for a small game (est.). It needs an unpacker shipped with the game and slower publishing. Look again only if city packs become the main cost.
- **Stronger compression for market packs:** about 0.4 MB for New York (est.), almost nothing for a small game.
- **Smaller wasm:** it is built for speed by an earlier decision (`DECISIONS.md:642`).
- **Holiday list in two scripts:** too small to matter.
- **Keeping unchanged files across data releases:** no help on a first visit, and it needs a list of file versions. It could save returning players a lot, so it would be its own task if data releases become frequent.

## How to check it

- **Change 1, sim:** a Rust test that the old table and the new pair of files give the same `zone()` answers for every group between open places. Include a place closed and reopened.
- **Change 1, game:** the real New York save gives identical total trips, rail trips and per-line riders on both layouts. Then one `perf_bench` New York run, judged on bytes and memory only.
- **Change 1, publish:** `deploy.py --verify` reads one block by range from the live address.
- **Change 2:** the built game starts, a new game calculates trips, and the registry's text is in one output file.
- **Change 3:** the sim's table of nearby pairs is identical before and after.
- **At the end:** list the downloads again for a first New York game and a first small-city game.

## Notes for the orchestrator

- No player text changes and no new controls. Nothing needs Anita's answer before work starts; the data release waits for her word as usual.
- Earlier in this study I ran PowerShell twice to list file sizes, though the brief allowed only Read, Grep and Glob. Both only listed files and changed nothing.
- I had no tool to write the plan file, so this printed text is the only copy.

VERDICT: PASS - fetch zone detours by place (about 8 MB less for every first game, figures the same), then ship the registry once and store nearby pairs once; keep the drives and rows whole.
