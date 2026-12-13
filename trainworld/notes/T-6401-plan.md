# T-6401 plan: asking for a number of cars gives each train that many, at the price shown

Task: TASKS.md T-6401 [P2] {L:small-fixes}. Found by T-6340's game run 12-13: asking for 15 cars lengthened the platforms,
but trains went from 5 to 6 cars; the Expand hover said US$75M for the extra cars, the purchase charged US$7.5M.
Written against master 6b0f778fb. Paths are under `trainworld/app/src/` unless they start otherwise. Nothing here was run.

## What master does (read, confirmed)
- **Typing 15 with platforms that fit 5:** `TrainLength.typed` calls `stepLineCars(id, 5, cap 5, by 15 - 5)`. That clamps to
  the cap, sends nothing, and opens the `LongerPlatforms` row offering 15.
- **Expand all:** `LongerPlatforms.go` lengthens each short platform, then calls `stepLineCars(l.id, cars, to, 1, false)`:
  a step of **one car** from the 5 shown. `stepLineCars` works out `to = min(15, 5 + 1) = 6` and sends `lineCars` 6.
  That is the 5 to 6.
- **The price:** the hover's "Extra cars cost" is `LongerPlatforms`' own formula,
  `max(0, (to - cars) * trains - spare) * carPrice`, priced for 10 more cars a train (US$75M). The worker charges what
  the edit really asks for (`pay_owed_step`: `cars_needed` after, minus the fleet owned, times the car price), so it
  charged for one more car a train (US$7.5M). The two figures differed because the charge was for 6 cars and the hover
  for 15. But they are also two calculations of one rule: the hover's formula, and `carShortfall` in game/money.ts, which
  the cash check before a train-length or train-count edit uses. They agree today, apart from small differences:
  - the hover takes `cars` (pending, or the cap), while the check takes `st.cars`;
  - the hover's spare is clamped at 0 (`trainKind`), while the check isn't, so it also pays a shortfall from before,
    as the worker does.

## Simplest model and invariant
- **Invariant: a train-length request carries the number of cars asked for, and the price shown for it, the cash check
  before it, and the edit sent all start from that one number through one function each.**
  - `setLineCars(id, shown, cap, to)` in game/world.ts is the only place a length is clamped, checked for cash and sent.
    The stepper's +/- becomes `to = now ± 1` through it. Typed lengths and Expand pass their target directly. No caller
    turns a target into a delta and back.
  - `carsCost(id, more)` in game/money.ts is the only place the app prices `more` cars for a line: the cars beyond what
    the network owns and the running lines need, times the price for the line's kind (ordinary, high speed, tram, bus,
    boat), 0 when the line isn't running. `carShortfall` compares it with the cash. The Expand hover shows it for
    `(to - st.cars) * fleetOf(st)` cars, the same count `setLineCars` checks.
- **Why nothing simpler works:** passing `to - cars` instead of `1` in `go` fixes this click. But it leaves three callers
  doing delta arithmetic against a pending value that `stepLineCars` reads again, and two price formulas that can drift.
  One target-taking function and one price function make the class of bug go away. The app keeps its estimate (the
  worker stays the one that charges), as T-1797 decided. Asking the worker for a trial price for every hover would be
  a new query per render, for a figure the formula already gets right.

## Changes
1. **game/world.ts**
   - New `setLineCars(id, shown, cap, to, checkCash = true)`: today's body of `stepLineCars`, with `to` given. It clamps
     `to` to 1..cap, returns false when that equals `now` (pending, else `shown`), runs the cash check through
     `carBuyCheck` for `(to - st.cars) * fleetOf(st)` cars, then sends with `sendCars`.
   - `stepLineCars(id, shown, cap, by)` stays as a wrapper. It reads `now` from `pendingCars` as today (rapid clicks count
     from the pending value, T-1526) and calls `setLineCars` with `now + by`.
   - Docs on both say which to use.
2. **game/money.ts:** new exported `carsCost(id, more)` (US$M), the price half of `carShortfall`'s body. `carShortfall`
   keeps its gates (sandbox, `more > 0`) and becomes `carsCost` compared with `liveMoney` cash.
3. **ui/inspector/LineInspector.tsx**
   - `TrainLength`:
     - `step` calls `stepLineCars` as today.
     - `typed` calls `setLineCars(l.id, min(st.cars, cap), cap, to)` and drops `to - cars`.
   - `LongerPlatforms`:
     - `carsPrice` = `carsCost(l.id, (to - st.cars) * fleetOf(st))`.
     - `go` calls `setLineCars(l.id, cars, to, to, false)`, since the cash was checked above, as today. At `to == cap`,
       `sendCars` stores 0, "the most that fits", so the trains follow the new platforms (ui-inspectors.md's rule).
4. **docs/ui-inspectors.md**, Train length paragraph: "then steps the trains up" becomes "then sets the trains to that
   length". Add that the cars' price in the hover is the one the cash check uses.

## Readers, from a search (owner in bold)
- **Train length request (owner after: world.ts `setLineCars`):** world.ts:383 `stepLineCars` (def);
  LineInspector.tsx:427 (`step`), :435 (`typed`), :485 (`go`). No checks/ or test file calls it.
- **Pending length (owner: world.ts `sendCars`/`folded`):** world.ts:374, :375, :384; LineInspector.tsx:418. Unchanged.
- **Price of more cars (owner after: money.ts `carsCost`):**
  - money.ts:53 `carShortfall` (def), :49 (`trainShortfall`), :62 (`setCarBuyCheck`); world.ts:366-369 (`carBuyCheck`), :388.
  - LineInspector.tsx:461-463 (`carsPrice`), read at :470 (`go`'s cash check) and :495 (`extraCars` hover).
- **What the worker charges (read only):** sim/src/track/wasm/edits.rs:134-143 (`pay_owed_step`), :364-371;
  sim/src/track/wasm/money.rs:607-633 (`cars_needed_with`). Unchanged.
- **Other copies of the buy rule, left as they are** (named for the code health review, not folded here):
  ui/inspector/schedule.tsx:61-65 (`buys`, `carsBought`), :70-78 (`stockOf`), :93 (`changeTip`); LineInspector.tsx:510-513
  (`TrainType` tip). They price train counts and the high-speed switch, use `trainKind`'s clamped spare, and show a count
  as well as a price. Folding them onto `carsCost` is a small follow-up only if a mismatch is ever seen.

## Deletes
- `LongerPlatforms`' own price formula (`k.spare`, `k.carPrice`, the `trains` local) in favour of `carsCost`.
- The `to - cars` delta in `TrainLength.typed`, and the one-car step in `LongerPlatforms.go`.
- `carShortfall`'s inline price arithmetic, which moves into `carsCost`.

## What the player will see
After Expand all for a longer train, every train on the line has the number of cars asked for, not one more than before.
The cash goes down by what the button and its hover said: the platforms, plus the "Extra cars cost" figure. Typing a
length the platforms fit, and the +/- buttons, work as before. No new text. Changelog: one `--fix` item, area lines:
"Expand all for longer trains sets the trains to the length asked for and charges what its hover showed."

## Edit time
Nothing new per edit or preview. `carsCost` is a few multiplies on figures already in `moneyState`. The hover reads it
once per render, as it does its own formula today.

## Derived state
None. The pending length stays in `pendingCars`, cleared when the edit lands, as today.

## Production files
- `trainworld/app/src/game/world.ts#stepLineCars#setLineCars`
- `trainworld/app/src/game/money.ts#carShortfall#carsCost`
- `trainworld/app/src/ui/inspector/LineInspector.tsx#TrainLength#LongerPlatforms`
- `trainworld/docs/ui-inspectors.md` (Train length paragraph)

## Done command, tests, fixture
- `npm run check --prefix trainworld/app`
- **One game run** (budget row "App logic": typecheck plus one game run, no benchmarks), with the real save
  `trainworld/T-007-real-nyc.save` in the tree's own Vite through `node trainworld/checks/play.mjs`, not sandbox mode:
  1. Select a running rail line and read its Train length and the cap in the label's hover ("fits N cars").
  2. Type a length 2-10 cars over the cap (fewer if the cash can't cover it), read the Expand button's price, the hover's
     "Extra cars cost", and the cash.
  3. Press Expand, wait for the edits.
  - It must show:
    - Train length equal to the length typed. On master it is the old length plus 1.
    - The cash dropped by the button's price plus the extra cars figure, within US$0.1M (the hourly running cost can tick
      in between: pause the clock first).
  - If the line runs fewer trains on weekdays than at weekends, the worker charges for the weekend count. Pick another
    line; the plan does not change that rule.
- No new unit test. The fix makes one function own each half, so a test would only restate it. The game run shows the
  player's path.
- `node trainworld/checks/gates.mjs --change fix`
- Report: benchmark runs 0, game check minutes used.

## Estimate
Similar finished Astra app-logic fixes: T-6346 (+40/-15, 3.4 min), T-6389 (+68/-45, 5.4 min), T-6331 (+55/-46,
10.7 min). This is about +40/-25 lines, plus one game run on the real save (about 30 s to load, a few calls).
**About 15-20 min**, builder Astra (codex_agent.py).

## Overlap
Nothing running edits these files, per notes/handoff.md "Running": t6348 (runs.rs), t6269/t6403 (lineBands, ribbonSlots),
t6400 (sim), t6317 (money docs). Check the launch's overlap list anyway.

VERDICT: simplest
edit time ok
derived state: none
visible: Expand gives the asked length and charges the shown price
gaps: the schedule tips' buy rule stays a separate copy (schedule.tsx `buys`), and the app's fleet count reads weekday
rows while the worker counts weekends too (an old T-1797 approximation); both named, neither in scope
