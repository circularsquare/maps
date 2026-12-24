# T-5382 plan: keep distant regions near constant memory

Read-only exploration; nothing was edited or run. I could not write the plan file because this session has no write tool, so the plan is this message.

## Where memory is today

Measured on her Asia save, 1 solving worker, 30 s after the final, 4,268 MB in all (`notes/T-3917.md:128-137`):

| Bucket | MB | Grows with | Source |
|---|---|---|---|
| Solving worker WASM | 1,489 (1,232 in use) | zones reached, market packs open | cities about 572, market about 662 (`notes/T-3373-B-plan.md:221`) |
| Aux worker WASM | 225 (385 on North America) | a commute copy of every open zone | `docs/demand-runtime.md:136`, `memoryCheck.ts:35-38` |
| Clock worker | 581 (JS 124, buffers 168, WASM 289) | stations, track, trains | T-3917 |
| Page JS + ArrayBuffers | 462, rising to 860-1,200 in play | results, bubble sums, drawn network | T-3917, `notes/T-3493.md` |
| GPU process | 426, rising to 1,030 in 15 min | map tiles while flying between cities | T-3917 |
| Other workers | 209-326 | not broken down | T-3917 |
| Renderer in no heap | 780-1,170 | not broken down | T-3917 |

Per-unit rates from the notes:
- **A reached zone:** median 3.0 MB in a solving worker, Shanghai 30 (`notes/T-1169.md:80`). Coarse is only 0.7 of fine (`demandLod.ts:34`).
- **A market pack:** 2.0 MB each, about 2.2 open per reached zone (`T-1169.md:82-84`).
- **Whole tab:** about 0.8 GB per 1,000 stations (`notes/T-3757.md:42`).

Three facts shape the design:

1. **Big saves are one cluster.** Asia has 120 of 123 zones in one cluster, all-China 170 of 171 (`T-3373-B-plan.md:226`). "Park clusters no edit touches" (T-3071 option D) therefore frees almost nothing as it stands.
2. **About half the growth is outside the demand workers and unexplained.** The 7,070-station player save takes 7.7 GB with only 2.36 GB of demand WASM (`T-3757.md:31`, `:102`). No note breaks down the other 5.3 GB; `liveMemory.ts:7-11` is a fit. This needs a live heap measurement before anything is sized.
3. **WASM never shrinks.** 400-470 MB of Asia's solving worker sits empty once zones go coarse (`T-3917.md:141`), and a restart to return it costs a 4-5 minute whole re-solve, so it is put off (`demandClientMemory.ts:478-485`).

The save itself is tiny and holds no demand data (`T-3071.md:9`), so shedding demand memory cannot corrupt a save.

## The invariant, and the design that follows

A line's figures are the sum of each population's contribution on its route nodes. That contribution is a few small arrays per period (`SnapPeriod`, `demandShown.ts:40-69`), and since T-3373 stage 2 the sums are exact in any order.

So a distant zone can be held as a "ghost": its pack closed, its last solved contribution kept (tens of KB, estimated). Lines, stations, money and trains keep reading it. The pieces mostly exist:
- frozen loads in the local solve (`demandWorkerTools.ts:423`)
- the store of figures on screen (`ShownStore`, `demandShown.ts:247`)
- carrying route nodes to a new network (`remapKept`)
- per-zone measured memory in the save header (`demandCosts`, T-3373 stage 8)

T-1206 stage 6 already names the idea: "coarse zones solved one at a time against the others' loads, keeping only their results (memory flat however many zones)" (`T-1206.md:251`).

A ghost is refreshed when the network inside its reach changes past the existing tolerances. The refresh runs in a short-lived worker: open, solve against frozen loads, store, terminate. Memory then really returns.

## Stages

Hours are uncalibrated; I could not run `agent_tokens.py`. They are anchored on T-3373's stages, which took 1-2 h each.

| # | Stage | Saves (est. unless marked) | Risk | Effort |
|---|---|---|---|---|
| 0 | Measure: heap by holder on Asia and the 7,070-station class; a "far build" harness | none | none | 2-3 h |
| 1 | Aux worker holds only zones on or near screen | 200-350 MB on big saves (measured sizes) | low; a new city's bubbles wait a few seconds | 2-3 h |
| 2 | Cap MapLibre's tile cache | up to 0.5 GB of play growth | low | 1 h plus a measure |
| 3 | Ghost zones in the running game: a third level below coarse in `planFine` | most of the 570-730 MB of city parts | medium; figure staleness rules | 8-12 h, 4-5 stages |
| 4 | Rolling load: a save opens a few zones at a time and ghosts the rest, so the load's peak is bounded | the load peak, which is what refuses saves | medium-high | 6-10 h |
| 5 | The market for distant places: open market packs only near focus, far pairs frozen | part of 0.5-0.7 GB | high; needs Rust accounting first (T-2496 was never done) | design first |
| 6 | Whatever stage 0 finds in the clock worker, page and drawn network | unknown | unknown | after stage 0 |

- **Stage 2:** I found no cache setting in `app/src` by grep. Confirm at the map's constructor.
- **Stage 4:** `memoryRefusal` (`memoryCheck.ts:85`) would then judge the focus set, not every zone.
- **After stage 3:** a planned restart reopens only the focus zones, so the empty WASM can be returned cheaply.

## What must not break

- **Save and load:** the clock worker keeps the whole network and world. Nothing in it is evicted, only caches.
- **Money and trains:** ghost loads keep feeding the boarding account, so distant lines keep earning.
- **Stars:** only from fine finals, as today (`T-1206.md:178`). A ghost never awards one.
- **Figures across pool sizes:** ghost plus live sums must stay the same at 1, 2 and 3 workers. The exact sums give this.
- **Lines across focus and distance:** the market still solves on the whole cluster until stage 5.
- **Line Inspector on a distant line:** instant, since all contributions are held.
- **Station riders by origin, selections:** these need the population, so they wait for a refine, as coarse zones do today.
- **Non-default settings:** intercity off, 1 worker, the phone's shared aux (`demandClient.ts:854`), "Calculate trips with less detail".

## Relation to other tasks

- **T-3373 B** is the base, not superseded: the holding plan, exact sums and saved costs are what ghosts stand on. Close it first.
- **2026-12-24, T-7656:** `ShownStore` and the rest of T-4220 are deleted; git keeps them at b35c2121f. Stage 3 needs a store of its own.
- **T-4220 drift:** `snapOn()` returns false under the split pool (`demandClientSolve.ts:401`), and the split is now on by default. The store of figures on screen may never fill on multi-worker pools. Read from code, not run; check it before stage 3 reuses the store.
- **Folded in or closed:** T-3071 option D and T-1206 stage 6 are this task. T-4744's "third, much coarser level" is stage 3. T-1240 and T-361 lose most of their value.
- **Open neighbours:** T-2136 and T-2496 feed stages 5 and 6.

## Measuring success

`perf_bench` already records `tabPeak`, `chromePeak`, `demandWasmSum`, `clockWasm` and `pageHeap` (`notes/T-4025.md:66-74`). Add one harness: the same focus city alone, then inside a big save (New York alone against North America day 491; Seoul against Asia). The number to judge is MB above the city-alone run, settled and at the load's peak.

VERDICT: PASS (exploration complete, no diff reviewed; one drift to check, the `snapOn()` guard under the split pool)

**For Anita**

Questions
- While you work in one city, may distant cities' riders and income stay frozen at their last calculated values until you visit, or until a line near them changes? I'd say yes, refreshed one city at a time in the background.
- May a save open showing distant cities' figures from the last session, even after a game update, until each is recalculated? This is what lets huge saves open at all. I'd say yes.
- What should the target be? I'd propose that a big save focused on one city settles within 1 GB of that city alone.
- A station click in a distant city would wait a few seconds while it is worked out, as coarse cities do today. OK?


## Anita's decisions (2026-12-04)
- **Stage 0:** Yes — run the full memory breakdown measurement now and record it as a permanent general reference doc (`docs/memory-breakdown.md`).
- **Stages 1 & 2:** Approved as long as audited to make sense.
- **Stages 3–5 (Ghosting):** Must be an **opt-in player setting** (people should be able to enable it). When enabled, freezing distant cities at their last calculated riders/income is good.
- **Save load & game updates:** Opening a huge save showing distant figures from the previous session is best; **after a game update, do a full refresh** (rather than keeping stale figures permanently; still bounded/rolling so memory stays safe).
- **Target:** Working toward **within ~1 GB of the focused city alone** sounds reasonable (maybe ambitious — work toward it without blindly sacrificing other things).
- **Distant station clicks:** Waiting a few seconds to load detail makes sense.
- **Timing:** Approved starting Stage 0 now and working on later phases in parallel alongside v0.5 track rework rather than waiting until after 0.5 publish.

## Stage 1 + Stage 2 NYC pan verification (2026-12-05, master `193a191fe`)

`perf-ledger.jsonl` had no `--pan` runs, so verification used the exact Stage 0 baseline harness: `node trainworld/checks/memory-breakdown.mjs nyc --focus nyc --pan na --label stage1-verify-nyc --port 6127` (dev server, 4 cores, 3 solving + 1 aux, `errors: 0`, 5m31s, artifact `artifacts/trainworld/t5382/stage1-verify-nyc.json`), compared via `memory-breakdown.mjs compare` against Stage 0 `nyc-alone` (2026-12-04) and Stage 2 `nyc-stage2-tilecache` (2026-12-04).

| Bucket (MB) | Stage 0 settled -> pan (`nyc-alone`) | Stage 2 settled -> pan (`nyc-stage2-tilecache`) | Master post-Stage 1 (`stage1-verify-nyc`) | After-pan vs Stage 0 |
|---|---|---|---|---|
| **All processes** | 2,487 -> 3,289 (+802) | 2,321 -> 2,658 (+337) | 2,696 -> 2,996 (+300) | **-293 MB** |
| Renderer (the tab) | 1,917 -> 2,508 (+591) | 1,766 -> 2,002 (+236) | 2,133 -> 2,335 (+202) | **-173 MB** |
| GPU process | 495 -> 693 (+198) | 480 -> 568 (+88) | 488 -> 573 (+85) | **-120 MB** |
| GPU `malloc/allocated_objects` | 52 -> 85 (+33) | — | 52 -> 64 (+12) | **-21 MB** |
| Renderer `malloc/allocated_objects` | 80 -> 301 (+221) | — | 78 -> 81 (+3) | **-220 MB** |
| Page ArrayBuffers | 145 -> 242 (+97) | 141 -> 163 (+22) | 141 -> 161 (+20) | **-81 MB** |
| Aux WASM (live allocator) | 65 (21) -> 97 (35) | 65 (21) -> 65 (35) | 65 (15) -> 65 (27) | **-32 MB (-8 live)** |
| Solving WASM (live allocator) | 701 (455) -> 701 (455) | 547 (357) -> 547 (357) | 874 (634) -> 874 (634) | +173 MB (+179 live) |
| Renderer outside heaps (V8 used) | 496 -> 745 (+249) | 512 -> 523 (+11) | 500 -> 593 (+93) | **-152 MB** |

- Stage 1 (`1a55d995e`, `04c0301b6`) holds aux WASM flat at 65 MB across the 6-city NA flight (vs 97 MB in Stage 0, -32 MB; live allocator 27 vs 35 MB) and preserves Stage 2 + 6a's pan drop (GPU pan growth +198 -> +85 MB, renderer pan growth +591 -> +202 MB, renderer `malloc` +221 -> +3 MB).
- Note: solving WASM sits at 874 MB (same as pre-R2 `stage1-nyc`), +173 MB above `nyc-alone` (701 MB), which accounts for the settled total being +209 MB while after-pan total is still -293 MB.
- `node trainworld/checks/t5382-aux-invariants.mjs --game --port 6127`: passed (`unit: ok`, `game: ok`, `placedBy: []`, `nowhere: false`, `auxReopenedBos: true`, 0 errors, 34 s).
- `T-5382` stays open for Stages 3-5 (ghosting) after core cleanup.

## Her idea, 12-22: switch cities off from a list
Her words: "add a feature where we show all the currently built cities and then let people deactivate them. basically deleting all the stations in them. so that they can build and do stuff in other cities without lagigng."
- What it could save at most (12-04 figures, one city alone against the big save it sits in): New York 2.5 against 4.4 GB, first final figures 90 against 270 s; Tokyo 2.7 against 4.1 GB, 160 against 316 s (Tokyo alone also had one more solving worker). Edit waits not compared.
- An edit already leaves untouched cities' own figures alone; an intercity line ties its cities into one market, which is worked out again.
- My lean, not decided: a pause per city in the Cities list, not deletion. Riders and income stay at their last figures, its trains stop and aren't drawn, stations and track stay. This is the opt-in freeze she OK'd on 12-04 with the player choosing the cities.
- Open: lines between a paused and a running city; points and leaderboards; not before or in 0.5.1 (no new modes).
- **Her answer, 12-22:** "yeah sorry what i meant was pause. like in effect its deleting temporarily." So the model to design is: a paused city's network counts as not there (no trips, trains, income or running costs) until it is switched on again, and nothing the player built is lost. That replaces "riders and income stay at their last figures" above; the design says what each would do to money.
