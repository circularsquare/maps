**Faults**
1. **One misfit pack can still drop the whole batch.** `sim/src/demand/intercity/build.rs:418` refuses a pack whose country or landmass (`road`) differs from its row. That check still runs in `build_for`, not in `add`. The pack passes `check_pack` (`:98`), then `market()` fails and `demandWorkerPacks.ts:87` removes and refuses every pack added with it. The error gives only a place number. The player sees what T-8428 saw: every market in that load refused, then one retry together. The plan's rule isn't met.
2. **A pack for another town can slip in, and then order matters.** `check_pack` compares only the zone count and never `self.zone` with the row's `zone`. T-8428 found 43 zones with new place numbers, and equal counts are common (rows 50 and 55 of `market-rows.json` both have 37 zones).
   - A stale pack X holding Y's old number, with the same count, country and landmass, is inserted at Y's place (`:771`). If Y came first, X replaces it; if Y comes later, Y replaces X. Both report as opened.
   - The worker ignores the place `add` returns, and closes by `MARKET_OF[id]`, so closing X leaves its pack in Y's place. The player sees Y with X's homes and trips, and no error. This was there before, but it is the wrong match that step 4 of the plan rules out.

**One fix for both:** in `add`, check the pack against its place's row: zone id, country, landmass and zone count. Keep a place-to-row index in place of `counts`, or beside it. Leave `:418` for direct compositions. Test a wrong country and a wrong id, each beside a good pack.

**The six questions**
- (1) Counts and trip targets are checked against the world's rows, never against earlier packs. Order matters only through fault 2.
- (2) I found no valid pack newly refused. A refused replacement leaves the old pack and its detours in place. Late packs, closed realms, `near_for` and direct compositions keep their old checks. Without rows, counts still come from the packs at composition (tools and tests only).
- (3) For packs refused in `add`: one zone message, one log line per attempt, one retry alone after 7.5-10 s, then final. No loop; the others compose and calculate.
- (4) Same to the bit by reading: offsets, order of additions and float expressions are unchanged. I ran nothing, so the loads hash still has to confirm it.
- (5) About 47 KB a worker (11,724 x 4 bytes). Trips are checked once per `add`, no longer on every recomposition.
- (6) Close to the least code; the shared check is right. "On the edge": the fifth `build_for` argument, which only saves rechecking.

**Not blocking:** malformed packs (`:203-213`, `:252`, `:267`, `:284`, `:300`, `:350`) also still refuse the batch; `market_check.py` covers some of these. The comment at `demandWorkerPacks.ts:85` is out of date: the zone count is now checked in `add`.

VERDICT: FIX 2
