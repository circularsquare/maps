# T-7187 plan: a re-deal after load downloads no pack again

**Call made mid-build, 12-19 18:45 (orchestrator, to t7187):** review findings: artifacts/trainworld/gemini/t7187-review.md (Neon, VERDICT: FAIL, three defects, none changes the plan's model). Fix all three: 1) call packs.endKeeping() in the gameLoadSeq effect in demandClient.ts so a switch to a new game or a 0-station save mid-load frees kept; 2) in shrink, move the n <= 1 endKeeping to after applyRedeal so the re-deal's re-opens still find kept; 3) store a .bin in kept only after unpackBin has validated it. Rerun your focused check, typecheck and gates. The NYC perf_bench and Tokyo checks are mine to schedule after: don't run them. Report with Fate: done if all three are fixed.

Written against master b47977bbf, revised after Neon's check (notes/T-7187-check.md; every gap in it is folded in below). Nothing was run. Diagnosis: notes/packs-twice-2026-12-19.md. No track rules are involved: 0 rows added, 0 removed. Goals: serves the Loading goal (a load downloads each pack once); no refusal or rollback; the plan does what the task asks.

## Simplest model and invariant
- **Invariant: the page downloads each pack at most once per load that can re-deal. `downloadPack`'s download path is the one owner: from the moment a load has a plan to deal (`stationsAhead`, more than one worker, a `Holding`) until the first re-deal decision, it keeps each pack's header and its `.bin` as served (packed). A pack asked for again in that window is rebuilt from the kept bytes. Anywhere no re-deal can happen, nothing is kept at all.**
- Keeping starts only where a re-deal exists, so there is no leak to cover: with no `Holding` (phones, a non-plan split), one worker, or no save loading (a bare new game, panning zones), `keeping` is never set.
- Why nothing simpler works:
  - A worker handing its bytes back on `close` needs a new message and a transfer path, and the worker's copy is not the page's buffer once parsed.
  - Adding the download ms to `maybeRedeal`'s move cost makes re-deals rarer and still downloads on each one.
  - The browser's HTTP cache is not something the page can rely on: the load check counts requests at the server. Not tried.
- **Packed, not raw** (Neon's check: on a 160-zone, multi-worker save raw adds 300-500 MB at the load peak, memory-breakdown.md:46,51; packed is 2-3x smaller). A hit pays an inflate (`unpackBin`, the same call the download already makes) for only the zones moved. `unpackBin` reads its input and writes a new array, so the hit needs no copy of the kept bytes and a drop during an inflate is harmless.

## The places that change
All in `trainworld/app/src/workers/`.
- `demandClientPacks.ts#fetchPack`: when `keeping`, store `[header, packed bin, z]` in a `kept` map before unpacking (for a raw pack with no `bin_gz`, store a `slice()`, since the caller gets the array itself). Nothing else about the download changes; the in-flight sharing stays.
- `demandClientPacks.ts#downloadPack`: a hit in `kept` returns `[header.slice(), z ? unpackBin(packed, z) : packed.slice()]`, made synchronously at the call. The header is copied for the same reason the .bin is: callers transfer or keep it. A hit and an in-flight download are one rule: shared while in flight or kept.
- `demandClientPacks.ts#stationsAhead`: first `endKeeping()` (a second save loaded into the same `DemandClient` starts clean; `gameLoadSeq` reuse, demandClient.ts:273-283), then set `keeping = true` only inside the existing `this.h.holding && this.h.computeN > 1 && zones.length` branch (after `capAhead`, since `capAhead` can cut the pool to one worker first).
- `demandClientPacks.ts#endKeeping` (new, three lines): `keeping = false`, empty `kept`.
- `endKeeping()` is called from: `demandClientPublish.ts#solveDone` (below); `demandClientMemory.ts#shrink` when the new count is 1 (no re-deal after that); `demandClient.ts#fail` (the pool is dead). That makes three exits and one arming point.
- `demandClientPublish.ts#solveDone`: the first non-rough solve with `unitMs` is the decision.
  - If the inner guard fails (waiting, solving, a respawn pending, one worker), `endKeeping()` there. `holding` null never reaches it, and never kept anything.
  - If it passes, `endKeeping()` in a finally at the end of the `inOrder` callback, after `applyRedeal` has issued its `fetchCity` calls (they call `downloadPack` synchronously and have their copies). Early returns in the callback are covered by the finally.
  - A rough solve, or one without `unitMs`, ends nothing.
- Comments "the page keeps no copy" in `demandClientPacks.ts#fetchCity` and `demandClientMemory.ts#reopen`: reword to "until the load's first re-deal decision".
- Docs: `docs/demand-runtime.md` line 111 (the doc sentence on the page keeping no copy; Neon found it): update it to say the copy is kept until the first re-deal decision.

## Readers of what is shared (every caller of `downloadPack`; each gets its own copy and owns it)
- `demandClientPacks.ts:879` (`fetchCity`; load, re-deal, a bare pack reached later) transfers its copy
- `demandClientPacks.ts:978` (`fetchAux`) transfers its copy
- `demandClientMemory.ts:284` (`reopen`, a respawned worker) slices again
- `demandAside.ts:514` (side pool, `asideOpen`) and `demandAside.ts:853` (focus pool, `focusSoon`)
- Owner of `kept`: `DemandClientPacks`. Nothing else reads it. `bytes`, `ackedBy`, `opened`, `packAcks` are untouched.
- Not covered, on purpose: market packs. `applyRedeal` moving `MARKET_UNIT` calls `fetchMarket`, which uses `download(<id>.market.json)` directly (demandClientPacks.ts:1065), bypassing `downloadPack`. The diagnosed run fetched no `.market.json` again, and the market is one unit, so it is left as today (a scope limit; routing it through the same keep is a later task if a check ever shows it). A bare pack reached after the window, or a respawn or memory restart after it, also downloads again as today.

## Deletes
Nothing. The two "the page keeps no copy" comments and the docs line are reworded.

## What the player will see
Nothing new. After a load a re-deal still moves zones, but moved zones open from the page's copy: no download of about 6 MB (Tokyo) and the next edit's solve does not wait for them to be fetched. No new text, no changelog item.
Not asked for: none.

## Memory cost and how long
- Cost: the page holds the packed `.bin` and header of every pack the load fetched, only on a load with more than one worker and a plan. Packed is about 2-3x smaller than raw. I did not find the real saves' totals; perf_bench NYC gives peak page memory against master's. A hit holds the inflated copy only until the worker has it.
- For how long: from the save's `stationsAhead` to the first final solve's decision plus one tick, typically seconds after the load's final; then freed, so steady state is as before. The changelog must not claim "uses less memory".
- Nothing is kept on phones, with one worker, or when `capAhead` cuts to one; `shrink` to one and a failed pool also free it.

## Edit time
No whole-world scan, no loop over stops, pairs or lines, no per-edit work. A `Map` get per download.

## Derived state
None: the map holds the downloaded bytes themselves. One flag (`keeping`) with one arming point and three exits.

## Production files
- `trainworld/app/src/workers/demandClientPacks.ts#fetchPack#downloadPack#stationsAhead#endKeeping#fetchCity`
- `trainworld/app/src/workers/demandClientPublish.ts#solveDone`
- `trainworld/app/src/workers/demandClientMemory.ts#shrink#reopen`
- `trainworld/app/src/workers/demandClient.ts#fail`
- `trainworld/docs/demand-runtime.md`

## Done command and tests
- `npm run check --prefix trainworld/app`, then `node trainworld/checks/gates.mjs --change fix`.
- Loading budget row: one `perf_bench` NYC run on the tree under the core hold, judged on bytes first (downloaded bytes against master's in the same run) then memory (peak page memory against master's); the orchestrator starts that builder.
- One game check: `node trainworld/checks/load-invariants.mjs run --saves tokyo` ok, and the same run with the re-deal forced (lower `maybeRedeal`'s threshold in a scratchpad copy only) shows each `.bin` requested once.
- One unit test only if cheap: a kept pack asked for again gives bytes equal to the first, in a different buffer; after `endKeeping` the next ask fetches; with `keeping` never set nothing is stored.
- Stop rule: if the forced re-deal still counts a second `.bin` for a moved zone, another path fetched it; find that path before adding anything.

## Estimate
About 30 min of one agent (the task's 20-30, a little more for the packed hit and three exits; similar small worker fixes in landings.jsonl: T-7120, T-7170), plus one perf_bench NYC run by the orchestrator's builder. Builder: Astra (app).

VERDICT: simplest
