# T-7520: a game downloads less (plan)

**Call made mid-build, 12-26 00:07 (orchestrator, to t7520):** I see perf_bench build with a 4-core hold (t7520-before, pid 1788). Please stop it: no perf_bench for this task, the cores are full tonight. The download can be counted without a timed run: gzip sizes of the files a New York game fetches, from the built scripts and data files, before and after. If you need a built app for the after figure, one build at 2 cores is enough; take the before figure from the published 0.5.1.1 build folder if it is on disk.

**Call made mid-build, 12-26 00:10 (orchestrator, answering t7520's question 1):** Yes to all of it: one 2-core build to your scratch folder with the existing WASM, packs mounted rather than copied, one check that New York opens and its trip figures match. Keep the probe in your scratch folder, not in checks/, and delete the build after counting. I'm checking for leftover holds. Question: "Stopped t7520-before with Ctrl-C and pid 1788 is gone. Please check for any leftover hold or claim. For one 2-core build, I propose checks/t7520-probe.mjs calling Vite build with existing WASM to scratch, skipping the packs copy via serveStatic mounts, then checking NYC there. No perf_bench. OK?"

**Call made mid-build, 12-26 00:14 (orchestrator, to t7520):** Right to stop at the refusal: the scratch probe stays refused, don't run it or build another way. Finish with what your brief allows: gates, and one ordinary game run through checks/play.mjs in your tree (New York opens, its trip figures match master's, a saved game opens). The built game and the download sizes are the landing's own step in the plan (corridor file remade, built game checked), so leave those out and say in the report exactly what the landing has to count. Also: does the demand cache key change mean every player's kept results are thrown away once? Say it in one line.

**Call made mid-build, 12-26 00:17 (orchestrator, answering t7520's question 1):** No matching record exists. Take the master figure from one load of the same save on 8800 through play.mjs (8374c1d6d, the same data; one load, its own browser profile, no edits), and compare all three figures. If rail differs, look first whether two loads of your own tree agree, since 8800 is older by some sim landings, and report both. Yes to the row check in the open page: every pair's near value from the original rows and from oneNear, read from either side, count and differences. That one is the real proof. Question: "NYC T-007-real-nyc.save via play.mjs reload reached 109 lines, 773105973 trips, 11866141 rail. Last smoke-figures.json record from Dec 24 says 12221126 rail, a different date and launch. Do you have a matching master play.mjs result for current data? I propose to compare against that result, plus verify in this open page that the full original rows and oneNear give identical pair values."

## Context

Anita, 12-22: could players download less? Yes: about 10 MB less in any game with market data, figures the same, on
about 38 MB for New York. Three changes, one of them most of it. Sizes are gzip level 6 of v0.5.0.5's files unless
said otherwise; how the website host compresses its own files is not known.

## What a New York game fetches

`artifacts/trainworld/scratch/t7507/packs-v0.5.0.5.txt` started in Toronto and then loaded the New York test save
(45 MB in all). Without the `tor`, `buf`, `kit`, `brr` packs, their terrain and the Canada outline: **37.8 MB**, with
files read in parts counted whole.

| Drives table | City packs | Scripts | Wasm | Market rows | Market packs | Terrain, corridors | The rest |
|---|---|---|---|---|---|---|---|
| 10.9 | 8.5 | 5.3 | 3.9 | 3.8 | 2.4 | 0.6 | 2.4 |

This is that list with Toronto taken out, not a fresh recording. A new New York game with little built opens fewer
zones, and a small city's total is not known; both need a run. The savings below apply to both, since the drives
table, the rows and the scripts are the same everywhere.

Data files are cached for a year under a versioned address (`tools/deploy.py`), so they are downloaded again after
each data release, changed or not.

## The three changes

| | Change | Saves | Who | Cost |
|---|---|---|---|---|
| A | Zone detours fetched by place | about 8 MB | builder, then world data | 2 landings, about 60 min, a data release |
| B | Zone registry shipped once | about 1.4 MB (est.) | builder | 1 landing, about 30 min |
| C | Each nearby pair shipped once | 0.83 MB | builder | 1 landing, about 20 min |

### A. Zone detours by place

`market-drives.bin` is two things. The place-to-place drives and ferries (2.8 MB) are needed for the whole world and
stay. The zone detours (8.1 MB, 3,895 places, median 0.9 KB a place, largest 49 KB) are read only by
`Market::zone_ratios` (`sim/src/demand/intercity/market.rs:249`) for two places whose market packs are both open. The
page (`marketRule.ts#setMarketDrives`) stops reading before them.

**Format.** New file `market-zones.bin`: one gzip block per place, holding that place's groups (the first place of
each group; the other place stays as its position in the drives table's id list). `market-drives.bin` keeps pairs and
ferries, writes a group count of 0, then the index (offset and length per place, the zones file's length and hash).
The game fetches a place's block by range when it opens that market pack.

Not inside each market pack: rows are redone when a pack's bytes change, and the drives are made from the rows.

**Rules for the code.**
- A block that fails to fetch fails that market pack and is retried. It is never read as "no detours", which would
  change figures without saying. A place with none has length 0 in the index.
- The block's hash goes into the saved-results key beside the pack's (`demandClientPacks.ts:1085`).
- A place's detours are dropped when its pack is removed.
- The sim and app read both layouts until the new data has shipped.

### B. The registry once

`app/src/game/cities.ts` and `app/src/workers/saveFile.ts:19` import `registry.json`, so it is bundled into the page
script and each worker: 353 KB compressed each, in 5 scripts the New York list fetches. Build it (and
`zone-aliases.json`) as one shared file that all of them import. Both imports go through it. The saved-results key in
`vite.config.ts` must still cover the registry, and workers must start in the built game.

### C. Nearby pairs once

A pair's `near` figure is in both places' rows. All 70,437 two-sided pairs in today's file match, and the sim and the
page each find it from either side. Compressed at level 9 the file goes from 3.67 to 2.84 MB.

**Drop it in the app, not in `market-rows.json`.** One small module (`app/src/game/oneNear.ts`, keeps the copy in the
later row, which is the one the sim uses) is called by `marketWorld` (`cities.ts`) and by a build step in
`vite.config.ts` that rewrites the emitted file. The repo file stays two-sided, so `market_rows.py`, the row hashes in
`market_zones.py#plan_rows`, `longtrip_fit.py`, `border_fit.py` and `trip_bands.rs` are untouched.

`marketWorld` must call it too because the corridor file is keyed by a hash of the world text
(`corridor_file.rs#world_key`), which holds the rows. `tools/corridor_file.mjs` uses `marketWorld`, so both sides
stay the same. Remake the corridor file at this landing (`node trainworld/tools/corridor_file.mjs`), and check the
built game does not refuse it: a refused file only slows loads, so nothing else would show it.

## Who does what, in order

1. **Builder, A1:** sim and app read `market-zones.bin` where the drives table has the index, and the old layout
   otherwise. Build, dev server and publish tools carry the file when it is there.
2. **World data orchestrator, A2**, after A1 is on master (the old code would read the new table as having no detours,
   and every tree reads `data/packs`):
   - `pipeline/market_drives.py#write_table` writes both files; no routes are searched again.
   - `pipeline/freeze.py` copies and requires `market-zones.bin` when the table has the index.
   - `tools/ops/pack_integrity.py` checks it against the index.
   - `checks/build_inputs.py` flags it missing.
   - Then the join, and the corridor file remade.
3. **Data release**, with an app that has A1, on Anita's word.
4. **Builder, A3:** delete the old-layout reading in `drives.rs`. File this task when A1 is launched.

B and C are the builder's alone, need no data release and can go at any point, one tree at a time with A1 since all
three touch `vite.config.ts`.

## Production files

A is live since 0.5.1 (world data, 12-25). What is left, B and C:

- trainworld/app/src/game/cities.ts
- trainworld/app/src/workers/saveFile.ts
- trainworld/app/src/game/oneNear.ts (new)
- trainworld/app/vite.config.ts

## Readers of the drives file (A)

| Reader | What it needs |
|---|---|
| `drives.rs#decode`, `#zone` | read blocks; keep the table's place order to decode them |
| `demandWorkerPacks.ts`, `demandClientMemory.ts` (replacement workers) | send each block with its pack |
| `vite.config.ts` | dev server serves it with range replies, found beside `TW_MARKET_DRIVES` (which `snapbuild-frozen.cmd` sets); build copies it |
| `tools/packzip.py` | carry it into the packed folder as it is (blocks are already gzipped) and check it |
| `tools/deploy.py` | the upload of packed `.bin` files takes it; add it to the live check |
| `checks/lib.mjs#marketDrives`, `t1148-market-rule.mjs`, `tools/corridor_file.mjs` | the check must give the blocks or it silently runs without detours; the corridor file needs none |
| `marketRule.ts`, `pack_integrity.py`, `build_inputs.py#drive_places` | stop before the zone section, so the new table reads fine |

Existing freeze and integrity tests write tables with no index, so they need no change.

## How to check it

- **A, sim:** a Rust test that the old table and the new two files give the same `zone()` for every group between open
  places, including a place closed and reopened.
- **A, game:** the New York save gives the same total trips, rail trips and per-line riders on both layouts (the new
  layout made from the old file by a scratch script until A2 lands). One `perf_bench` New York run, judged on bytes
  and memory. About 14 MB less memory in each solving worker is expected, not measured.
- **A, publish:** `deploy.py --verify` reads one block by range from the live address.
- **B:** the built game starts, a new game calculates trips, the registry's text is in one output file.
- **C:** the emitted rows file is smaller, `marketWorld` gives the same text from both versions, the corridor file
  made afterwards is accepted.

## Not worth it

- Only the area's drives or rows: the whole world is needed (T-777, rows per country, closed for the same reason).
- Rounding rows to 6 digits: 1.4 MB, but figures move by about a millionth.
- Airport lists stored once: they repeat and already compress well.
- A stronger compression than gzip: 1.5 to 3 MB on the city packs (est.), with an unpacker to ship and slower
  publishing. Market packs about 0.4 MB.
- Smaller wasm: built for speed on purpose (`DECISIONS.md`).
- Keeping unchanged files across data releases: helps only returning players; its own task if releases get frequent.

VERDICT: PASS - fetch zone detours by place (about 8 MB), then ship the registry once and each nearby pair once; keep the drives and rows whole.
