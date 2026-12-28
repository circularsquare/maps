# T-7754 plan: a charge is split between regions where it is booked

By reading master b11793f8c. Nothing was run.

**Proposal: build, but not as titled.** The title wants the sim to say where each part of a charge was spent. It can't for every kind of edit, and it needn't: since T-5494 the clock thread keeps the same world of the network that the page does.

**Why not the sim** (the review's open question):
- It keeps a price per piece and per station (`Kept::exact_costs`, wasm/kept.rs:1514), but passages, bus roads and BRT lanes come as one lump (`other_cost_parts`).
- Some charges are a price quoted before the edit (`EditPrice::Fixed`, wasm/edits.rs:127), and the itemized bill exists only for Construct all's trial (`ConstructionBill`, net/costs.rs).
- It knows no region outlines. The clock thread does (game/zonePlace.ts).

## Now
The clock thread books a charge under no region and keeps it in `heldCharges`. The page finds the network before and after that edit (`ChargeShareTracker`: patches, early answers, states), works out the split (`chargeShares`) and posts it back. The clock thread then moves the money.

## The rule
**Charges booked since the clock thread last rebuilt its world are split by what that world gained.** No message, no matching of edits to worlds.

Two paid edits in one rebuild share one split. Construction is split by cost, so each region's sum still comes out right: $10M in one city and $90M in another, each split 10 to 90, add up to 10 and 90.

## Changes
1. `workers/clockWorked.ts`: `holdCharge(day, hour, build, trains, paid)` keeps the charge and, if none is held, the world as it is before the edit (`worldNow()`). `work`, straight after its `worldNow()` and before the `st.on` return, splits what is held and moves it from "" to its regions (the body of today's `chargeShares` message handler). `workedState` also calls `soon()` while a charge is held, so it works before the first trip figures.
2. `game/regionMoney.ts` to `game/regionRules.ts`: `chargeShares` moves, because regionMoney.ts reads the page's signals. It takes the money terms (bus and BRT price per km) and the line shares as arguments; the clock thread passes `termsNow()` and `cs.lineShares`. Its rules don't change.
3. `workers/clockDemand.ts` `bookCharge` takes `paid` in place of `seq` and calls `holdCharge`. `clock.worker.ts` passes `paidFor(op)`.
4. `clock.worker.ts` `handleEdit`: the wait for a non-empty patch on paid edits (`charge <= 0 || patch.edges.length + ...`) and `shares` in `rest` go. Both exist only so the page could find its two worlds.

## What else reads the same thing
```
game/regionMoney.ts:66-130          chargeShares, moves
workers/clockClient.ts:983,1064,1095,1373,1385   the tracker, goes
workers/clock.worker.ts:652,674,815 bookCharge's callers
workers/clock.worker.ts:775         paid on the edit's answer, goes
workers/clock.worker.ts:854,865     shares, goes
workers/clock.worker.ts:1072        the message handler, moves
workers/clockSaveOpen.ts:398,479    heldCharges.clear, goes: forgetWorked drops them at a load
workers/clockFollowUpOrder.ts:51    the message's row, goes
workers/protocolEdits.ts:509, protocolState.ts:824   the message and the field, go
```
The regions' ledgers, the Money tab and the save read only the result.

## The review's traps
- **BRT through several regions, upgrades, buildings, new trains by where the line runs:** the same function on the same kind of world, so as today.
- **Outlines not loaded:** as today, what can't be placed stays under no region.
- **A save written in between:** a charge still held is saved under no region, as today, for a shorter time.
- **A charge booked while a save is written** (`finalizeBeforeSave`, clock.worker.ts:674) is numbered 0 and no answer follows, so the page never splits it. Now it is split. This is the one figure that changes.

## Deletes
- `app/src/workers/clockShares.ts` (63 lines) and `clockShares.test.ts` (82)
- `heldCharges`, the `chargeShares` message, `paid` on the answer
About 190 lines out, 45 in, and the moved function.

## What the player will see
Nothing. No text, no changelog. A paid bus, BRT or building edit made with a map click may be answered a moment sooner.

Edit time: the page no longer compares two networks after a paid edit. The clock thread compares the worlds it already builds. The first paid edit before any trip figures builds that world once, inside the edit. Read that edit's worker time on the big save; if it is over 100 ms, build the world at the first state after a load instead.
Derived state: one held list and one world reference, dropped at the next rebuild. Two are gone (`patched`, `early`).

## Production files
- `trainworld/app/src/workers/clockWorked.ts#holdCharge#work#workedState`
- `trainworld/app/src/workers/clockDemand.ts#bookCharge`
- `trainworld/app/src/workers/clock.worker.ts#settingEdit#finalizeBeforeSave#handleEdit#chargeShares`
- `trainworld/app/src/workers/clockEdits.ts#paidFor`
- `trainworld/app/src/workers/clockSaveOpen.ts`
- `trainworld/app/src/workers/clockState.ts#heldCharges`
- `trainworld/app/src/workers/clockFollowUpOrder.ts`
- `trainworld/app/src/workers/protocolEdits.ts`
- `trainworld/app/src/workers/protocolState.ts`
- `trainworld/app/src/workers/clockClient.ts`
- `trainworld/app/src/workers/clockShares.ts#*`
- `trainworld/app/src/workers/clockShares.test.ts#*`
- `trainworld/app/src/game/regionMoney.ts#chargeShares#chargeSharesOf`
- `trainworld/app/src/game/regionRules.ts#chargeShares#chargeSharesOf`
- `trainworld/docs/architecture.md` (line 155: a charge's split)

## Done when
- Typecheck.
- One game run on the typical save, in the tree and on master: construct track in one city, then at once in another, upgrade a station, switch a bus line to BRT, buy trains on a line through two regions. Each region's construction and trains for that day match master's, and nothing is left under "".
- No new test. The one deleted tested only the matching of edits to worlds.

## Estimate
50 minutes, **Sonnet**. Waits for t7795 (clock.worker.ts, clockSaveOpen.ts, clockWorked.ts), t7781 and t8115p (clockClient.ts, clockEdits.ts, protocolEdits.ts). T-7236, which it was said to wait for, is closed. Not urgent: no player has a fault from this.

Suggested new title: "A charge is split between regions where it is booked".

VERDICT: simplest
edit time ok, one number to read
derived state: one held list in place of three
visible: nothing
