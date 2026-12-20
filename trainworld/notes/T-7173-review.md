# T-7173 review (tree t7173): all five checks PASS

The change does what the plan says. Demand no longer stops on a refused crowding or capacity call. I found no way recovery can loop or get stuck, and the "recovered" message never reaches the watchdog. What's left is four nits, plus one optional PLAN CHANGE that removes dead code. Nothing was run: this review only read the code.

## Check 1: all six throws gone, every call goes through the helper: PASS
Searching `app/src` for "layout disagrees" finds nothing. The only direct calls to `crowd_with_external`, `cap_with_external` and `solve_crowded` left are inside `crowdRefusal.ts`. The six call sites now:
- `demandWorkerSolve.ts:178`: `crowdOr(..., "whole")` (was :155)
- `demandWorkerSolve.ts:221`: `capOr(..., "whole")` (was :195)
- `demandWorkerTools.ts:452`: `crowdOr(..., "local")` (was :417)
- `demandWorkerTools.ts:580`: `solveCrowdedOr(...)` (was :527)
- `demandWorkerTools.ts:601`: `crowdOr(..., "window")` (was :538)
- `demandWorkerTools.ts:655`: `capOr(..., "local")` (was :582)

## Check 2: recovery can't loop: PASS
- In Rust, a refusal happens before anything changes: `crowd_in` at `solve.rs:133-134`, `everyday.rs:2324-2330`, `exports.rs:424-427`, and the capacity functions likewise. So a retry starts from an unchanged population.
- The most calls any path makes:
  - `crowdOr`: 3 crowding calls and 1 `solve`.
  - `capOr`: 2 capacity calls.
  - `solveCrowdedOr`: 2 calls, then `solve`.
- Each path ends in free flow for crowding, or uncapped loads for capacity.
- Under the split, the loads messages are still sent after a recovery (`step` at :189-195, `tell` at :465), so no peer waits forever.

## Check 3: "recovered" is not a sign of life: PASS
- `demandClientSolve.ts:385` returns before `heard[i]`, `markAlive()` and `markStep()` (:386, :398-399).
- `demandFocus.ts:133` returns before `hooks.message`.
- The only other listener is the once-only first-message flag at `demandClientMemory.ts:156`, which "recovered" can never be first to set.

## Check 4: the twstats line: PASS
- The line is English and has no digits or quotes, so `failureLine` leaves it unchanged. The test checks this.
- It is sent once per page load under kind "recovered" (`crashCount.ts:44-46, 54`).
- It names the fault, the block and the source.

## Check 5: nothing new per frame or per edit: PASS
- Classifying and looking up the source run only after a refusal.
- `sendFrozen` adds one `fullTrail` length check per population and period. Its per-round sums are the same work as before.

## Findings, most important first
1. **PLAN CHANGE (optional, nit): `capOr`'s bad-load case can never happen.** `capacity_fit` (`stalls.rs:203`) refuses only on a length mismatch or `period_hours <= 0`. It never refuses for a NaN or a negative load. Rust's `max(0.0)` and `min(1.0)` (`stalls.rs:224-275`) turn those into fits between 0 and 1. So three pieces of code never run:
   - the zeroed retry at `crowdRefusal.ts:153-155`;
   - the source lookup at `demandWorkerSolve.ts:221-229`;
   - the source lookup at `demandWorkerTools.ts:655-669`, including the search through the window's loads.

   Simpler: `capOr` checks "period not solved", then "layout differs", else "unknown refusal", with no retry and no source lookup. The plan assumed capacity refuses on bad loads the way `round_costs` does.
2. **On the edge (simplicity): the block-and-pad index rule is copied six times.** The `effB = b === 1 && pads.includes(loc) ? 0 : b` rule appears at `demandWorkerSolve.ts:151-153`, `demandWorkerTools.ts:508-510`, :581-582, :602-603 and :663-664, with the "coming riders" step copied twice more. The copies agree today, but this mapping is the only thing the landing produces. Since every total is the sum of known parts, one helper in `crowdRefusal.ts` could take the view and a list of named parts and return the first part that is bad at that index. That is folding duplicates, not repairing derived state, so I'm not failing on it. Finding 1 deletes three of the copies anyway.
3. **Nit: Infinity is reported as "load not a number"** (`crowdRefusal.ts:42, 69`; the test asserts this at :174). An overflow and a NaN usually have different owners in the second landing. "Load not finite", or a separate wording for infinity, would keep them apart.
4. **Nit: the source lookup reads live loads, not the refused input.** `step`'s `sourceOf` calls `ownLoads()` (`demandWorkerSolve.ts:154`) after earlier populations in `solveOrder` have already run this round. The fresh-population check in `localSolve` (`demandWorkerTools.ts:521-525`) has the same issue. The first refusal in a round still names the right source, because a refused call changes nothing, and only the first line per page load is sent. Reading the trail entry that `keepTrail(a, q, round - 1)` just wrote would match the refused input exactly.
5. **Lead for the second landing, not a defect here.** If the line says "own loads", the bad value is in the population's running average. The averaging in `solve.rs:155` and `everyday.rs:2341` keeps a NaN once it's there. So every later round refuses again, and that period's figures carry the NaN until the next free-flow solve. Demand still doesn't stop. Capacity doesn't spread the NaN further (finding 1).

## Behaviour changes I checked and found harmless
- **`sendFrozen` with an incomplete trail:** this used to be the TypeError path. It now sends the ended loads scaled by `capRatio`, using the same rule as `prepQ`. The signature passed is the same as `localSolve`'s (`e.sig` or `c.sig`).
- **`sendFrozen` adding order:** it now adds in the shared order. Under exact sums the order doesn't change any figure.
- **`prepQ` ended loads:** the market part is now left out when `sh` is set. That part has no result for that period then (`sharedOf`, `demandWorkerTools.ts:335`), so it was adding zero before. No figure changes.

VERDICT: PASS (optional PLAN CHANGE: drop capOr's bad-load retry and source lookups, since capacity_fit never refuses a bad load)
