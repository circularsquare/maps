# T-7989: opening a big save doesn't run the browser out of connections

Written 12-27 by reading; no game run. Diagnosis: notes/market-zones-loads-2026-12-27.md. The city and market counts below come from the game's own functions on the save files (scratch script).

## 1. The rule

**Every download of a city pack, a market pack or a slice of market-zones.bin takes one of 64 places in one line, and the line is ordered by what the player is looking at. A failure is forgotten only when the file arrives or nobody wants it any more.**

- One small class, `FetchLine` (new file workers/fetchLine.ts, about 35 lines): `run(rank: () => number, job)` and `pump()`. `DemandClientPacks` owns the only one the demand client uses. A place is held for one try at one file, never while waiting before a retry, unpacking, or waiting for the drives table (`detoursAt`).
- `reopenSlot`, `reopenBusy`, `reopenQueue` and `REOPEN_FETCHES` go: a replacement worker's downloads stand in the same line. Two lines nested in each other could block each other.
- **Not market-zones.bin whole**: it ends only the slices. On the save below that is 583 of about 1,750 requests; the 1,167 for cities and markets stay. It also downloads 7.9 MB where the slices are about 1.2 MB (3,899 blocks, middle one 0.9 KB).
- **Not merged neighbor slices**: the same gap, and more code in marketRule.ts, which t7790 holds.

## 2. Places and order

**64.** R2 over HTTP/2 allows about 100 streams at once, and the clock worker's water masks use up to 32 (`WATER_FETCHES`); 64 + 32 leaves a few for the city in view. Our notes put Chrome's refusals at roughly 2,700 requests open in one tab, workers included (T-3448: 2,755 asked, just over 50 refused; T-3604: about 6,500 asked, about 4,000 refused). The diagnosis's "about 256" has no source here. On 8800 (HTTP/1.1) only 6 travel at once whatever we choose.

**Order**, read again each time a place frees, so a pan moves a city up:
0. the city in view, 1. the selected city (`firstZones`), 2. cities beside the view (`nearbyZones`), 3. other cities, 4. market packs, slices, market-rows.json. Equal ranks go in the order asked.
- **Ranks 0 and 1 never wait**: they start at once, past the 64 (at most 4 files). `ensure` calls `pump()`, so a city panned to starts then too. `fetchPack` works out `high` when the try starts, not when it is asked.
- Today the markets are asked before the other cities. Behind them is no later for a player: `postMarkets` holds every market until the last city pack is in. The cities then come sooner and the workers open them meanwhile.

**What limits a load today:** the line speed, then opening packs and calculating. A 216-city save downloaded 557 MB in 3,100 requests and had its trips after 290 s (perf_bench, 12-18). The one possible cost is the small files: about 2,000 requests, 64 at a time at 100 ms each, is about 3 s against 2 s at 100 streams, on a load of minutes. When the line speed is the limit, nothing changes.

**The loading card's time left must not get worse** (T-7916): `dataLeft` (demandProgress.ts) adds up only files that have started. Today all start at once; with a line it would see 64 of them. A file not started counts as the average size of those started, so the total is right from the first second (about 4 lines).

## 3. Retries, and what the player sees

- `retried` stays (0.5, 1.5, 4 s), each wait times a random 0.75 to 1. Each try joins the line again.
- **Tries are kept.** New `misses: Map<item, tries>`, raised in `unreachable`, cleared in `recovered`. `broken` keeps its meaning (left out for now, with a timer), so its 14 readers don't change. The waits then really are 10, 30, 60, 60 s, as docs/architecture.md already says, times 0.75 to 1 so they never pass "within a minute".
- One `again(items)` for the timer and for `retryBroken`: take the items out of `broken`, `ensure()`, then call `recovered` for any that nothing fetches now, since nobody wants it.
- **Focus and online** (main.ts `retryDownloads`): still at once, but through the line, 64 at a time. The tries are kept, so another failure waits longer.
- **On screen, unchanged:** the tag says "{name} could not load" for the city in view, with the reason in its hover, until the file arrives. `recovered` must look at `misses`, not `broken`: today a city pack that arrives clears the message while its market is being retried.
- **Why this matters in 0.5.2:** a refused pack counts as done for the load (`loadedBy`), so the game opens without that city or its longer trips, and the figures change when it arrives.

## 4. What relies on a download starting at once

| Place | With the line |
|---|---|
| `fetching`, `fetchingBare`, `fetchingUndecided`, `prefetched`, `auxFetching`, `ffetching` (demandAside) | Set when asked, as now. Readers (`solveNeed`, `quietIn`, `reopen`, `packsDownloading`) mean "asked, not in". No change |
| `packsInFlight`, `kept` | The first is set when asked, so a second asker joins one still in line; the second fills on arrival and ends after the load's solve. No change |
| `marketPack` | **Shared the same way** (one helper with `downloadPack`; joiners get copies). So a replacement worker that is itself replaced finds its downloads under way, and the `stale` test isn't needed |
| `applyRedeal` asking for markets again during a load | Two `fetchMarket` of one zone can now end together. `marketsHeld` must keep one entry per zone: `demandWorkerPacks` checks for doubles only against earlier messages |
| `timed` / `oldestDownload` ("Internet connection seems slow", `quietWhat`, `diagnosis`) | Goes inside the place, so time in line isn't a slow connection. Same for `patientFetch`'s 45 s, which today also counts time in the browser's own line (seen in T-4051) |
| `auxMiss`, `bareMiss` | Already keep their tries until the pack opens. No change; their downloads go through `downloadPack` |
| `nearbyWaits`, `openCopies`; `levels` reopening a zone, `prefetchViewed`, `openCrossed` | The first two still wait for the load's last download; the rest ask for a few files. No change |
| Pool stopped (`h.failed`) | A job whose turn comes then ends with an error; `unreachable` already ignores it |
| Another game opened during a load | Players always get a new page (T-7920), which drops everything, as closing it does. Our tools: the old game's waiting files still download and are not sent, as now |
| Dead connection after sleep | Up to 64 places can wait out the 45 s; the city in view doesn't. Today the same files wait as long |

Left alone, with reasons: drives table and corridor file (one file each, own retries); boundary files (428 at once on the save below, before any other pack, never seen refused); the clock worker's own line of 32 for masks and diagram.worker's (other threads, working).

## 5. Proof

- **Unit test**, new workers/fetchLine.test.ts, with a fake `fetch` that refuses the 101st open request, on the real `DemandClientPacks` with the stub client of cityBubbles.test.ts: 300 city packs and 600 market packs asked at once all arrive, none refused, at most 68 open; a city made the view after the rest starts at once; a file that always fails waits 10, 30, 60 s (record the waits: bubbleTestEnv shortens timers); its message goes when it arrives; a market pack asked twice is downloaded once and sent once. Slices share the path and are proved by the game run.
- **Game run**: `C:/Users/anita/Downloads/trainsworld-north-america-day-875.save`, where the fault was seen: **292 cities reached, 583 market zones**, the most of the saves I counted. The others: Asia day 678 258 / 563, Asia day 633 216 / 476, player-big 96 / 108, player-typical 3 / 11. The held saves are far smaller files; I did not count them.
  A scratch script wraps the page's `fetch` before load (all pack downloads run there) and counts /packs/ requests: open at once, refused, asked per file. Stop when every pack is in; no need for the final. The tree once on its own Vite; master once, a linked copy of 8800's build behind checks/static-serve.mjs. Expect master about 1,750 open at once, the tree at most 68 with 0 refused and the same files. If master refuses none that day, say so: the count open at once is then the proof.
- **perf_bench**, typical save, once (the "Loading, memory" row): bytes and memory as master's.

## Production files
trainworld/app/src/workers/fetchLine.ts
trainworld/app/src/workers/fetchLine.test.ts
trainworld/app/src/workers/demandClientPacks.ts#ensure
trainworld/app/src/workers/demandClientPacks.ts#retried
trainworld/app/src/workers/demandClientPacks.ts#downloadPack
trainworld/app/src/workers/demandClientPacks.ts#fetchPack
trainworld/app/src/workers/demandClientPacks.ts#fetchPackFile
trainworld/app/src/workers/demandClientPacks.ts#marketPack
trainworld/app/src/workers/demandClientPacks.ts#fetchMarket
trainworld/app/src/workers/demandClientPacks.ts#unreachable
trainworld/app/src/workers/demandClientPacks.ts#retryBroken
trainworld/app/src/workers/demandClientMemory.ts#reopen
trainworld/app/src/workers/demandClientCores.ts
trainworld/app/src/workers/demandProgress.ts#dataLeft
trainworld/docs/architecture.md

## 7. Strings, changelog, size

- **Files:** none of t7790's are needed (marketRule.ts keeps `detoursAt` as it is), and no open tree has uncommitted changes to the ones above. Also touched in demandClientPacks.ts: `download`, `marketRows`, `recovered`.
- **Strings:** none new or changed. **Changelog:** `--area performance --fix`: "fixed some cities on very big saves loading late or showing "could not load" when the save opens".
- **Size:** about 100 lines added and 45 removed in the app, 80 of test, a paragraph in docs/architecture.md. One landing, about 35 minutes, most of it the two big loads and perf_bench. **Model: Opus.** The plan settles the design, but a mistake in sharing or order would be quiet (a market counted twice, a copy detached).

## 8. Can players on 0.5.2 hit it?

**The code is in 0.5.2; no report shows it happening, and our counts couldn't show it.** T-7520 is in ef1135a2e with the same uncapped calls and the same reset of the tries. City and market packs were uncapped before that too; the slices add up to half again.
- **Crash counts** (12-26 17:05): 0.5.2 has 7 rows in 398 plays, all graphics. A pack that can't be downloaded sends no row (crashCount.ts watches whole failures only), so their silence says nothing.
- **Feedback reports** do carry "zones failed ...". In 72 threads (12-24 17:28 to 12-27 02:24, then the server's rate limit) 10 are from 0.5.2 and none has it. One 0.5.1.1 report does (`hao`), from a file of the wrong length, not a refusal.
- **T-7937's rows** (stalled downloads of the game's own files at the start) come before any pack is asked for: another fault.
- **Who:** likely only saves reaching a few hundred cities. player-big, near the 90th percentile, asks for about 400 files at once, and a 46-city save on 0.5.2's data ran clean on 12-26. The refusals seen were on a local server, 6 at a time, where requests pile up longer than on R2. So: possible, rare, not proven on the live site.

## Fixes from the check (T-7989-check.md, 12-27; they win over the text above)

1. **Measure the cause first, before any code.** The counts above (about 1,750 packs, about 60 others) don't reach the 2,700 where our notes put the refusals. One load of master on trainsworld-north-america-day-875.save with `fetch` wrapped for every address, on the page and in the workers: how many requests are open at the first refusal, for what, and whether a timeout, a reopen or a re-deal came before it. Refused for another reason than the number of open pack downloads, or no refusal at all: stop and report. A refusal after our own 45 s wait ran out (its clock starts when the request is queued) counts as the same fault: then a place in the line must start that clock, which this plan's line does.
2. `fetchPack` asks for a city's header a second time after its two files. That second read goes ahead of cities that haven't started (its own rank just before theirs); otherwise no city opens until all of them are down.
3. The shared `marketPack` is async and hands every caller its own slice, as `downloadPack` does: the first caller's transfer to a worker would empty the bytes for the others.
4. A queued job checks `h.failed` when its turn comes and throws, so a stopped pool downloads nothing more.
5. The top comment of the new test cites the heading "Loading, panics and memory" in docs/architecture.md. Its command: `npm run test:ts --prefix trainworld/app src/workers/fetchLine.test.ts`. Master's build for the comparison is served with `node trainworld/checks/static-serve.mjs <dir> <port>`.
