**Diagnosis: Exact schedule on Line 1 (read-only; nothing was run, so the cause comes from the code plus the picture)**

**Short answer:** She was editing a tram that had already left. The first press works, but the table keeps drawing that tram as it ran. The next press looks for a time no longer in the timetable and is refused.

**1. Path, refusing check, and why**

The app paths below are under `trainworld/app/src`, the sim paths under `trainworld/sim/src/track`.
- **+ / −:** `ui/inspector/TrainMove.tsx:150` → `game/trainMove.ts:68` (`moveTrain`) → `workers/clockEdits.ts:562` → `wasm/schedule.rs:133` → `move_train.rs:261-295`. Refused at `move_train.rs:281` when no stored departure is within 2 s of the time shown (`NoTrain`).
- **Remove tram:** `TrainTable.tsx:832-838` → `SchedulePanel.tsx:360` → `clockEdits.ts:557` → `schedule.rs:603`. Refused at `schedule.rs:621`, the same 2 s test.
- **Add tram:** the button only arms the chart (`SchedulePanel.tsx:362`). A click on the chart goes `MareyChart.tsx:632` → `TrainTable.tsx:860` → `schedule.rs:580`. Refused at `schedule.rs:592` if that way has 1,440 trams or one at that exact second.

**Why this line:**
- In the picture the now line is near 12:53 and the picked tram is the 11:27:48, so it left 85 minutes ago.
- After any schedule edit, the game keeps the old pattern for departures before the edit (`service/eras.rs:303-307`, read at `service.rs:1367-1373`). The table and chart read those trips.
- First +: accepted, and the stored time becomes 11:28:48. The table still draws 11:27:48, and the pick snaps back to it (`trainPick.ts`, nearest train).
- Second +: 11:27:48 is 60 s from the stored time, so it is refused. `NoTrain` has no words (`TrainMove.tsx:36`) and the edit is sent quiet, so no reason appears. Later presses that way stop in the panel (`TrainMove.tsx:150`).
- Remove after a + is refused the same way. Remove on an untouched past tram works, but the tram stays drawn, and a second Remove gives the message.
- Add in the past is accepted and never drawn. A click on the timetable, not the chart, adds nothing and says nothing.
- A tram added ahead of now is drawn and can be removed until it leaves. After that it behaves like the 11:27.
- The number of trams, the 6 min spacing and "same as weekdays" play no part.

**Everything that ends in "Trains per hour cannot be negative"** (`issues.ts:86`):

| Where | Real meaning |
|---|---|
| `schedule.rs:618, 622` | no such departure to remove |
| `schedule.rs:593` | that way is full, or a tram already leaves at that second |
| `schedule.rs:635` (chart drag) | departure not found, or the new time is taken |
| `schedule.rs:583, 606, 654` | line is not on Exact |
| `schedule.rs:587, 609` | no such direction |
| `schedule.rs:384, 394`; `net/service.rs:444` | a period under 2 hours |
| `schedule.rs:273, 280`; `net/edit.rs:770` | periods not 3 to 5 |
| `schedule.rs:303, 325, 467`; `wasm/lines.rs:288` | wrong number of rows sent |
| `wasm/bus.rs:197`, `wasm/ferry.rs:97`, `wasm/money.rs:525` | bus size, boat or train kind not allowed |
| `net/edit.rs:604, 729, 786` | a negative or broken rate, the only true use (604 also covers bad periods) |

**Recent landings:** none of the five caused it.
- The fault dates from c31c15ff7 (Dec 1), which added Exact.
- T-7791 and T-8351 added the chart drag, which has the same fault. T-8370, T-8373 and T-8188 don't touch this path.
- T-8023 (Dec 28) fixed this for trains that had left, but only on Simple.
- Master is the same as her build here. t8314 keeps the fault and adds two more uses of the message (`set_stop_time`), though its box shows its own errors inside the panel.

**What settles it:** pick a tram right of the now line and press + twice. Both should move it. Then press + once on a past tram with the board set to Yitian Rd: tomorrow's row changes while the column stays.

**2. The click sound**
- The success pop plays only for an accepted edit (`world.ts:244-249`). A refusal plays the knock (`world.ts:76`, `trainMove.ts:71`). So the pop she heard was the first press being accepted with nothing visible changing.
- There is one real sound fault: an edit that changes nothing also returns "ok" and pops, such as − at 0 (`schedule.rs:706`) or a move to the same time (`schedule.rs:638`).

**3. 243 and 241**
- They are the stored departures per day each way (`schedule.rs:513`, `SchedulePanel.tsx:278`, `schedule.tsx:96`). The first is the way out from the line's first stop. Nothing on screen says so, and the direction tabs can be in the other order.
- Different numbers are allowed. Switching to Exact drops departures the trams can't make, each way separately (`daily.rs:271`). Add and Remove change one way only, while the − / + beside the count changes both.
- Her accepted but invisible edits may have caused some of the gap. The picture can't show how much; undo would.
- The numbers are right. The label is the fault.

**4. Other windows that hide their refusals**

The notice is drawn only in the map corner (`ToolNotes.tsx:237`), and these windows cover it:
- **Schedule window:** both modes, including Simple's "not enough money" (`world.ts:387`). Only auto-space has its own line inside.
- **Line crowding and upgrades:** Build all and Remove all, successes too (`CrowdingUpgrades.tsx:55-72`).
- **Advanced fares:** fares, by city, reference country (`AdvancedFares.tsx:81, 150, 218, 267`).
- Ctrl+Z in all three sends undo quiet, so a refused undo says nothing anywhere.
- The station timetable, the mode list and the left/right side list send no game edits. I did not trace the saves, community and account windows fully.

**5. The fix, simplest first**
1. **On Exact, show the stored timetable, not what past trams ran.** Give the trip query a `stored` option that skips the old patterns and live shifts, and use it for an Exact line's own table and chart. The 24 hours then show each departure once, so every tram drawn can be edited and every edit shows. The board already works this way. The cost: on Exact, the past hour shows the timetable, not how trams ran.
2. **One notice, drawn in the window on top.** Move the notice text into a small component. The three windows draw it under their heading, and the corner skips it while one is open. Moves send their reason through it too.
3. **Sound only on a change.** Return `noop` when nothing changed, and skip the pop on it.
4. **Separate reasons** in place of the shared one.

**Deleted:** the auto-space message state, its 7 s timer and the `alert` prop. The 2 s nearest search can become an exact match.

**Wording:**

| For | Proposed |
|---|---|
| time taken | A tram already leaves at {time}. |
| way full | Can't add more than 1,440 trams each way per day. |
| departure gone | That tram is not in the timetable any more. |
| short period | Each period needs at least 2 hours. |
| anything the app should never send | That schedule change didn't work. |
| unequal counts | 243 to Shangbu Middle Rd, 241 to Yitian Rd (example; order from the line) |

The tram strings need the usual tram/train pair. `issues.lineSchedule` goes, in all languages.

**Files:** `wasm/service.rs`, `service.rs`, `wasm/schedule.rs`, `net.rs`, `clockQueries.ts`, `clockEdits.ts`, `protocolEdits.ts`, `TrainTable.tsx`, `MareyChart.tsx`, `TrainMove.tsx`, `trainMove.ts`, `SchedulePanel.tsx`, `CrowdingPanel.tsx`, `AdvancedFares.tsx`, `ToolNotes.tsx`, `world.ts`, `issues.ts`, `buildSound.ts`, `en.json`.

**One test** (extend `wasm/move_tests.rs`): an Exact line at 12:53. Move the 11:27 tram +1 min twice, then remove it. Each step returns 0, and the stored trips match the list after each.

**Wait for T-8314:** it changes `service.rs`, `schedule.rs`, `SchedulePanel.tsx`, `clockQueries.ts`, `clockEdits.ts`, `protocolEdits.ts` and `buildSound.ts`, so steps 1, 3 and 4 wait. Its two new refusals need their own reasons. Step 2 can start now in `ToolNotes.tsx`, `CrowdingPanel.tsx` and `AdvancedFares.tsx`.

VERDICT: FAIL - redo simpler: on Exact, the table and chart draw the stored departure list, so no pick has to be matched back to a tram that already left
