# T-7392 plan: close without code (warm-start crowding after edits)

**Recommendation — propose closing T-7392 without code.** This differs from what T-7392 asked (build warm-start crowding from T-7355 idea 4): T-7355 judged idea 4 by reading `api/setup.rs` alone and missed that warm-start crowding was already built, measured, and rejected twice on this exact MSA solver — **T-436** ([notes/T-436.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-436.md), edits on real NYC and Tokyo) and **T-3938** ([notes/T-3938.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3938.md), full NYC save with market + capacity cap). Nothing in master's crowding math has changed since; the only way to keep warm-start drift small is to converge both cold and warm to equilibrium, which takes 4–6+ rounds on NYC — **more rounds than master runs today (3)**.

## Why figures after a warm-started edit differ from loading the save (from master's code)

1. **Free flow is averaged in at weight 1/4.** On master, a cold load runs round 0 at free flow (`fac = 1.0`, `rn_left = rn_span`) in [api/solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/solve.rs#L40-L66), [everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L2186-L2236), and [intercity/exports.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/exports.rs#L399-L401), then up to `ROUNDS = 3` ([demandLoadModel.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandLoadModel.ts#L20)) MSA rounds at weight `1 / (round + 1)` ([assign.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/assign.rs#L716-L719), [api/solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/solve.rs#L152-L163), [everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L2321-L2350), [intercity/exports.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/exports.rs#L436-L468)). Dropping pass 0 removes the 1/4 free-flow term permanently; even on an unchanged network, a warm solve cannot match a cold load.
2. **MSA has not converged at round 3.** Rounds stop early only when `settled()` sees `< 3%` L1 shift vs the prior round's `seg` (`SETTLED = 0.03`, [stalls.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/stalls.rs#L152-L172); always false on round 1) or when `uniform && fac == st.fac && left == st.g.rn_left` (uncrowded, [api/solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/solve.rs#L138)). On NYC, round 3 is still 20 lines >2% (largest 9.5%) from equilibrium and raw passes still ring by 3.6–6.9% ([notes/T-434.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-434.md#L30-L35)). Averaging 1–2 warm passes near equilibrium gives each ringing pass weight 1/2 or 1/3.
3. **Capacity cap reads free-flow boardings.** After round 3, `cap_with_external` ([demandWorkerSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerSolve.ts#L188-L233), [stalls.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/stalls.rs#L200-L282)) takes `come = max(free_flow_board, round_3_board)`. A warm start has no free-flow pass for edited/new stops, shifting the platform queue cap.
4. **How crowding runs on master across the three cases:**
   - **First load (`runBarrier` -> `step`):** [demandWorkerSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerSolve.ts#L791-L877), [demandWorkerSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerSolve.ts#L125-L235). Runs round 0 (`solve`) + rounds 1–3 (`crowd_with_external` on frozen summed `[seg, board, alight]`) + `cap_with_external`. Deterministic to the bit across starts (`exactSum`, `inOrder`).
   - **Edit (`runEditLocal` / `runEarly`):** `set_network` clears `self.per[q] = None` for every period with `same_periods` bit 0 ([api/setup.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/setup.rs#L264-L273), [api/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/service.rs#L509-L532)). Touched cities first run `localSolve` ([demandWorkerTools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerTools.ts#L390-L605)) from round 0 free flow against frozen untouched `trail` loads; full recalc (`runEarly`, [demandWorkerSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerSolve.ts#L588-L789)) runs rounds 0–3 from free flow.
   - **Edit while a solve is running:** [demandClientSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientSolve.ts#L172-L181) restarts if `< RESTART_SHARE` (0.4, [demandClientCores.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCores.ts#L505)) elapsed. [demand.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demand.worker.ts#L106) sets `state.pending`, aborting `step`/`localSolve` at the next `yieldNow()` ([demandWorkerSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerSolve.ts#L184-L185)) before `solved()` runs — leaving `self.per[q]` in WASM half-finished (mixed rounds across periods/populations, some capped under `byPeriod`, some `None`, partial `trail`).

## Size of the shift, bounds, and undo

- **Master's spread between two starts:** **0.0% (bit-identical)** ([notes/T-3938.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3938.md#L56-L74)).
- **Measured warm-start shift:**
  - **T-436 (edits on NYC & Tokyo):** Warm vs cold on NYC `k=1` (-45% passes) moved **55–70 of 101 lines >2%, 25–38 >5%, worst +68%** (NJT HBLR); `k=2` (-20% passes) still moved **50–54 lines >2%, 20–21 >5%, worst +35%**. Drift on untouched lines exceeded the edit's own effect (13–22 lines >2%). Tokyo `k=1`: 21–26 of 128 lines >2%, worst +40%.
  - **T-3938 (full NYC save + market + cap, `k=1`):** **59–62 of 92 big lines >1%, 15–18 >5%** (NEC -18.7%, PATH +14.6%, HBLR +13.8%). A second warm solve of the **same network** flipped PATH (32) from **-9.6% to +26.4%**.
- **What bounds it:** Nothing tight at 1–2 warm rounds; the floor is cold round 3's distance from equilibrium (~10–25% on contested corridors) plus 1–2 pass MSA ringing (up to 68%). Carrying old loads into the average damps ringing only by leaking deleted/old riders into the new network.
- **Undo:** **Does not restore old figures.** In T-436, undoing edit 2 differed from the warm state before edit 2 by **64/101 lines >2% (worst -26%)** at `k=1` and **46/101 (-14%)** at `k=2`; undoing both edits differed from cold by **65/101 (+56%)**. Reloading the save runs cold and jumps figures back.

## 1. Simplest model and invariant

- **Invariant:** A network's settled figures are a pure function of its inputs (identical across reloads, two players, and undo), produced by cold free flow + up to 3 MSA rounds (`SETTLED = 0.03`).
- **Why nothing simpler works:** Warm-starting breaks this invariant unless both cold and warm converge to equilibrium (4–6+ rounds, slower than master). Keeping master's cold solve (closing T-7392) is the simplest model.
- **Track rules:** 0 rows added, 0 removed (no track code touched).
- **Goals ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)):** None further away. (Performance 1 & 2 are better served by exact speedups like T-7355 Idea 1 leaf destinations, which have zero figure drift.)

## 2. Optional verification gate (only if Anita/orchestrator wants a re-check on `t7355-measure` before closing)

Before writing any production code, run a scratch-only count on `artifacts/trainworld/scratch/t7355-measure` (`nyc-10.json`, `ber-10.json`, `bel-all.json`) via native `demand_mem` (`--rounds 3 --app-order`) comparing cold vs warm (`k=1, 2`) for: (a) a small edit (halving one busy line's `tph`, then undoing it) and (b) a large edit (adding/removing 3–10 bus lines, then undoing it).
- **Stop rule (written before running):** Compare warm-vs-cold and undo-vs-before line boardings (lines >= 1,000/day) against **master's own spread between two starts (0.0% — bit-identical)**. Stop and close T-7392 if **either** (1) any line shifts past Anita's 1% aim (or >2% on any untouched line, or undo fails to match before within 1%) at `k` that saves at least 1 round/period, **or** (2) reaching <=1% requires as many total passes as master's cold solve. Based on T-436/T-3938, this gate will fail immediately on `nyc-10` and `ber-10`.

## 3. Readers, from a search (for the code inspected)

Single owner of crowding-round execution in Rust: `crowd_in` / `crowd_with_external` per population; single owner in app: `demandWorkerSolve.ts` (`step`) and `demandWorkerTools.ts` (`localSolve`).
- `crowd_with_external`: `sim/src/demand/api/solve.rs:127`, `sim/src/demand/everyday.rs:2308`, `sim/src/demand/intercity/exports.rs:415`, `app/src/workers/crowdRefusal.ts:103,110,113,121,125`.
- `settled` / `round_costs`: `sim/src/demand/kernel/stalls.rs:135,158` (called from `api/solve.rs:134,138`, `everyday.rs:2316,2322`, `intercity/exports.rs:420,425`).
- `same_periods`: `sim/src/demand/api/service.rs:509` (called from `api/setup.rs:267`).
- `ROUNDS`: `app/src/workers/demandLoadModel.ts:20` (read across `demandClientSolve.ts`, `demandAside.ts`, `demandProgress.ts`, `demandQueries.ts`).

## 4. Deletes

None (closing without code; no existing system replaced).

## 5. What the player will see

Nothing changes if T-7392 is closed. Players keep identical trips across reloads, saves shared between players, and undo.

### Not asked for
- None. (If Anita wants faster edits on crowded rail + bus saves with zero figure drift, T-7355 Idea 1 — leaf destinations, -19% to -31% searches — is the clean next task.)

## 6. Edit time & 7. Derived state

- **Edit time:** ok (no code added).
- **Derived state:** none. (Warm-starting would have required storing a separate last-completed uncapped load snapshot + free-flow boardings per cluster/period to stay safe across mid-solve restarts, adding derived state that must stay in sync with `set_network` and `state.pending`.)

## 8. Production files

None (propose closing T-7392 without code; if the optional Stage 0 verification runs, only a scratch script + `notes/T-7392.md`).

## 9. Done command, tests, fixture, budget

- **If closed directly:** no build or test run needed; link `notes/T-436.md` and `notes/T-3938.md` in the close outcome.
- **If optional Stage 0 count runs:** native release `demand_mem` on `artifacts/trainworld/scratch/t7355-measure/{nyc-10,ber-10,bel-all}.json`; budget row "Trip figures, sim" (count only, no timed run).

## 10. Estimate

- **Close without code:** 0 min (no worker run).
- **Optional Stage 0 verification count:** ~35–45 min, 1 worker (similar to `T-7355`'s measurement run).

VERDICT: simplest
