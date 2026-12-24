# T-7586 and T-7587: an Exact line keeps its trains and its placed times

**Added while building landing 1** (reviewed and accepted by the orchestrator, 12-24):
- `hand_over`: a departure no train waits for takes the first train ready within the 30 s. Queueing every train 30 s early would make one vanish while the train ahead still holds the place. Simple lines never reach it.
- The switch picks departures on the pattern's own times and applies the player's moves after, so a moved train is never left out.

This is a plan only. I read the code, pictures and scripts and ran nothing. I have no write tool here, so this message is the only copy.

## 1. Why trains are added

**Simple's count is the one to keep.** Exact's count is wrong in two ways, and both show on Single B (1 train became 3). Its seconds below are worked out from the pictures and `daily.rs`. They reproduce the 121 daily trains and the 19:51 and 19:58 departures on screen.

One trip with its turn takes about 357 s, so one train leaves each end every 714 s. It has no time to spare.

| Cause | On Single B | Trains |
|---|---|---|
| **Rounding to 15 s** (`daily.rs:261`) | 357 s isn't a multiple of 15, so about 1 trip in 5 gets back 12 s after its next departure. That happens at both ends, and each end then needs a spare. | 1 → 3 |
| **A departure Simple never runs** | High ends with a 19:51:31 departure and Medium starts at 19:58:31. The train is only back at 20:03:25. Simple skips the 19:58 and its 20:04 return (`service.rs:1357`), but the switch copies them. | 1 → 2 on its own |

- **Together they give 3**, because the 19:58 can use a spare the rounding already added.
- **Counting both directions apart isn't a cause.** Exact counts the two ends together.
- **A third gap, not seen in play:** Exact never lets a parked train run empty to the other end when both directions have equal counts. With 4 or 5 periods, a train parked at one end at midday can't serve the other end in the afternoon.
- **Exact A (4 → 5):** its High headway is exactly 240 s, so rounding can't hurt there. The extra comes from Medium, Low or a period change. I didn't trace which.

**What the player pays**
- The switch buys the missing cars at $2.5M each, after using any spare ones. With 5-car trains that is up to $25M for Single B and $12.5M for Exact A. It is refused if cash is short. The playtest was a sandbox, so this didn't show.
- Neither switching back nor undo refunds it. The cars stay as spares for other lines.

## 2. The rule for trains

**An Exact line's own count decides which of Simple's departures it takes over, limited to the trains the line already has.**

| Option | Single B | A line edited afterwards |
|---|---|---|
| Whole seconds only | 2 | No change |
| Simple's own runs only | Still 3, from rounding | No change |
| A tolerance only | 2 | A small nudge doesn't buy a train |
| **Simple's runs plus a tolerance (chosen)** | **1** | A small nudge is free; a real overlap still buys a train |

**Build**
1. **One count** replaces the two helpers in `daily.rs`. It walks the day in order and repeats until a day adds no train. Each departure takes:
   - the train that most recently became ready at that end,
   - else one from the other end that has time to run over empty,
   - else a new train.

   Loops keep their single pool.
2. **Tolerance:** a train may leave up to 30 s before its full turn is over, capped at a quarter of the turn. Turns are 120 s or more by default. Saving a whole train would take a headway under 60 s, so the count shouldn't drop below Simple's. The drawing code (`hand_over`) uses the same figure, so the map doesn't swap trains at an end.
3. **The switch** takes Simple's departures in whole seconds and leaves out any that the line's trains can't make. It repeats until the count fits. This also covers headway lines, where Simple briefly runs more trains than it counts.

**One exception:** a train the player moved by more than about 30 s in Simple can still cost one more train, because Exact needs the full turn. The alternative is dropping a departure or undoing the move, and both are worse.

## 3. + and - (T-7587, item 2)

**Changing the count never moves a train. Only "Space evenly" does.**

- **+** adds one train each way, in the middle of the widest gap between that direction's first and last trains. It never uses the overnight gap. An empty day starts at 8:00, then 17:00.
- **-** takes out the last train + added, each way. If there is none, it takes out the one closest to its neighbours, never the first or last while others remain.
- **Typing a number** repeats + or - until each way has that many.
- **Space evenly** is a new button that does what + and - do today, with each way keeping its own count. It doesn't ask first, since the button says what it does and undo restores it.

The "last added" list lives with the schedule, so undo and redo follow it. It isn't saved. After a reload, - uses the closest-neighbour rule.

A simpler choice is to keep today's spacing and ask first. I passed on it because every + on a placed timetable would raise a question.

## 4. The count and the chart (items 3 and 4)

- **Count:** it reads one direction only, both in the window (`SchedulePanel.tsx:273`) and in the side panel (`stateRowsParts.ts:242`). Both will show "10" when the ways match and "10 + 11" when they don't.
- **Chart:** until the player zooms, the zoom is worked out again from the closest trains after every edit (`TrainTable.tsx:512` and `:522`). In the playtest the drag left trains at 9:33 and 9:37, so it zoomed to an hour. The fix is that a drag, nudge, add, remove, + or - keeps the current zoom as the player's own. Typing a count or pressing Space evenly can still refit it.

## 5. What stays untouched

- **Saves:** the format and stored times don't change. Lines already on Exact should need the same or fewer trains, and any extra cars become spares.
- **Undo and redo:** each press is still one step.
- **Simple lines, buses and boats:** no change. The drawing tolerance applies to Exact lines only.

## 6. Landings

Both wait for 0.5.1 and for t7505 to land. The minutes are rough: the only close record I found is T-7585 at 16 minutes.

**Landing 1, T-7586: about 45 minutes**
- **The player sees:** pressing Exact keeps the train count and costs nothing. Daily trains can be one or two lower than the copied list was (Single B: 120, not 121).
- **Tests:**
  - A 1-train line, a 4/3/2 line, a 5-period line with two peaks, and a headway line each keep their count after the switch settles, with no charge.
  - Existing expected results in `daily.rs` stay. By hand, the count tests still give the same numbers.
  - If `exact_daily_draws_no_more_than_it_bought` fails, stop and report.
- **Checks:** full Rust suite, the save checks, and one game run on both playtest lines.
- **Main risk:** trip times can shift when the line settles after the switch. The 30 s should absorb that, but it is unmeasured, most of all on full track like Exact A's.

**Landing 2, T-7587: about 45 minutes**
- **The player sees:** + and - leave placed trains alone, there is a Space evenly button, the count covers both ways, and the chart stays put after a drag.
- **Tests:** + then - restores the list; + never moves a train; undo and redo work across both.
- **Checks:** typecheck, and one game run with a drag, + and -.

**Where t7505 meets this**
- **Landing 1:** `service.rs` and `money.rs`
- **Landing 2:** `schedule.tsx`, `types.ts`, `protocolEdits.ts` and `en.json`

## Production files

Landing 1
- trainworld/sim/src/track/daily.rs
- trainworld/sim/src/track/service.rs
- trainworld/sim/src/track/service/lattice.rs
- trainworld/sim/src/track/wasm/schedule.rs
- trainworld/sim/src/track/wasm/money.rs
- trainworld/docs/track-and-service.md

Landing 2
- trainworld/sim/src/track/daily.rs
- trainworld/sim/src/track/wasm/schedule.rs
- trainworld/app/src/workers/protocolEdits.ts
- trainworld/app/src/workers/clockEdits.ts
- trainworld/app/src/workers/editTraits.ts
- trainworld/app/src/workers/protocolState.ts
- trainworld/app/src/workers/stateRowsParts.ts
- trainworld/app/src/game/types.ts
- trainworld/app/src/ui/inspector/SchedulePanel.tsx
- trainworld/app/src/ui/inspector/TrainTable.tsx
- trainworld/app/src/ui/inspector/schedule.tsx
- trainworld/app/src/i18n/messages/en.json
- trainworld/app/src/i18n/context.json
- trainworld/docs/track-and-service.md

## Wording (all in Landing 2)

| Where | Old | New |
|---|---|---|
| Button beside Daily trains | none | Space evenly |
| Its hover | none | Moves every train, including ones you placed |
| Hover on "Daily trains" | Exact count of trains each way per day, spaced evenly | Trains each way per day |
| The count, when the ways differ | 10 | 10 + 11 |
| Hover on that count | none | 10 to Tompkins Av, 11 to Boerum Pl |

**Ack for Anita (no wait):** in Exact, + and - now add or take out single trains and leave the rest alone. Spacing the day evenly becomes its own button.

VERDICT: PASS (one count decides both the switch and the trains needed; one button moves trains)

## Settled after the check (12-23, orchestrator)

- "The save checks" goes: the Rust suite has the Exact save test, and saves don't change.
- The game run uses artifacts/trainworld/scratch/exactmode/exact.save (lines Exact A and Single B). If a count can't be reproduced in 2 runs, stop and report.
- The 30 s goes through one place that `hand_over`, `line_window_as`, `ref_trips` and the trip key (tripkey.rs) all read; `handover_tests.rs` calls it directly.
- "Space evenly" is a new button: an ack to Anita at landing 2.
