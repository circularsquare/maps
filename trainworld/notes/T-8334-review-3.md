The rates mend covers every case you listed. It also brought in one small new fault, in undo after a line is deleted. I only read the code; I ran no tests and haven't reproduced the fault in a game.

## 1. Is the rates mend complete?

`RestoreLine` (`sim/src/track/world/ops.rs:817-827`) reads each slot from the right place. `line_data` fills both halves from the current `line_tph` (`net/store.rs:646, 668`), so an older stored `x.tph` can't get in.

| Case | Result |
|---|---|
| Refused trial, also when called off during rerouting | Mended: `apply_raw(inv)` at `history.rs:1558` puts the exact slots back |
| Early stop | Mended: `roll_back` at `history.rs:1445` |
| Sketch and unsketch in `construct_batch` | Mended: it uses the same inverse, and the trial's snapshot is now taken from unflattened rates |
| Undo and redo | Mended while the game's time slots are the same as when the edit was made; see fault 1 for the exception |
| Line with no weekend times of its own | Mended on every price path: its weekend rates aren't touched before the services run. Fault 1 can hit it on undo |
| Old save | Fine: loading writes lines with `set_line`, `mend.rs:118-120` keeps its own protection, and undo isn't saved |
| Line deleted and restored | Fine. If it was the only 5-row line, `seed_slots` overwrites the midday and afternoon slots, then the recorded rates go back (`load.rs:773-775`), as on master |

A player's own edit still spreads its rows over the slots, as you asked.

## 2. Anything left over, or a price that differs from the charge?

I found nothing.
- **Same edit:** the price and Construct both build it through `construct_with` and `construct_batch`, now from the same unflattened rates.
- **Called-off price:** it returns empty before the refusal pricing (`money.rs:482`). Its crossover ids are released and `drawn_xos` is cleared.
- **Price on screen:** the last price stays until the new one arrives, as planned. Construct charges what the worker works out at that moment.

## 3. Fault from this round

**Fault 1: undo can put rates into time slots the game no longer uses.** `sim/src/track/world/ops.rs:824-826`

The mend writes all five slots whatever the game currently uses. The old code went through `places_in`, which leaves unused slots at 0 (`net/service.rs:600-602`). The rest of the code relies on that ("never written or read", `service.rs:582-583`).

**A player's path:**
1. One line has 5 rows and every other line has 3. Some line has weekend times of its own, and line X doesn't.
2. The player deletes the 5-row line. Its train work is owed, and the map state is sent first (`clockFollowUp.ts:126-130`).
3. Before that work starts, they place a station on X's track. The inverse saves X with midday and afternoon rates, because five slots are still in use.
4. The work runs, the game drops to three slots, and X's two extra slots go to 0.
5. They undo the station. This click was a later one in the run, so its undo settles as a new edit (`history.rs:1137`) and doesn't put recorded rates back. `RestoreLine` writes the two old rates into the unused slots, and the settle never clears them because it only steps slots in use.

**What goes wrong:** `runs_own_weekend` compares all five slots (`service.rs:799-801`). X's weekday extras no longer match its weekend zeros, so X counts as having its own weekend. `place_weekend` (`load.rs:907-932`) then places its weekend departures separately, so they can differ from its weekday ones. On master those slots stay 0.

It needs two quick clicks and that mix of lines, so it will be rare. It gives no error.

**Fix:** in `RestoreLine`, write a slot only if `slot_worked(s)`, otherwise 0. The slots in use don't change during a sketch, trial or refusal, so the rest of the mend stays exact. Add one test with the path above that checks X's unused slots are 0 after the undo.

## Tests
- The combined scene (bus route with planned lanes, plus a station that reaches a built crossover) closes the gap from the last review. It is cut at every look and also run to the end.
- The refused price and the refused Construct all are both compared with an unquoted twin.
- The bus rates are now set before the last edit, and undo is compared with the twin, so undo is really tested.
- No test changes the number of slots between an edit and its undo, which is why fault 1 gets through.

VERDICT: FIX 1
