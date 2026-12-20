I found one blocking issue. A train can now move hours, but the trip numbers (riders, crowding, fares) still count it at its old time. Fixing that, or accepting it, changes what the plan specifies, so the overall verdict is PLAN CHANGE. The five areas you asked about all pass, both strings read right, and there are two smaller existing bugs that this change makes easier to hit.

Below, "the boarding account" is the part of the sim that works out riders per train.

## Findings, most severe first

**1. PLAN CHANGE: the boarding account runs moved trains at their unmoved times.** (important, confirmed by reading the code)
- `boarding.rs:1744`, `:1755` and `:1760` order and time the trains by `Trip::dep`, the time before any move, never by `draw`.
- Before, a move was at most 30 min, so this was a small error nobody would notice. Moved by hours, it shows: a train moved from 08:00 to 13:00 still carries the 08:00 riders, crowding and fares, and 13:00 gets no extra train.
- That undercuts what she asked for: moving a train to catch a busier hour changes no rider figures.
- The waits at shared stops do follow the move (`span/gaps.rs:67`), so waits and loads now disagree by hours.
- PLAN CHANGE: either the account runs moved trains at `draw`, which changes figures, or the plan names this error at its new size and asks Anita.

**2. On the edge, PLAN CHANGE if folded in: the end-of-trip fix-up in `hand_over` exists only to undo `run_deps_with`.**
- `run_deps_with` (`service.rs:1091-1100`) holds a moved trip's end no earlier than its unmoved end, `ready`. The new pass in `hand_over` (`service.rs:1209-1216`) then puts it back to the moved end.
- The pairing in `hand_over` reads `ready` and `from`, never `end` (`:1122`, `:1128-1140`, `:1149`). So the plan's reason for keeping that floor ("it lets a train moved earlier still take its next departure") is wrong.
- Every moved trip's `end` is either replaced with its next departure (`:1200`) or rewritten by the new pass. So the floor, and the "moved later stands less" branch beside it, are dead for every trip that goes through `hand_over`.
- The boarding account (`boarding.rs:1715`) is the only production caller that skips `hand_over`, and it never reads `end`.
- Simpler model: `end = draw + len` for every trip in `run_deps_with`, and apply the era floor at `:1141-1143` only where `f > ready`. Output is the same, the new pass and the dead branch go, and one place sets the end.
- What was built matches the plan and is correct, so this is not a FAIL.

**3. Existing bug, made worse: retime counts a move as lost turnaround time even when the train leaves service.**
- `train_lost` (`timing.rs:840-853`) always pairs a train with the nearest departure of the other run and counts `m.max(0)` as stand lost, even when there is no handover.
- `floor` (`timing.rs:745`) then drops the train's timed variant (its wait to let an express pass) when the move is longer than the wait at the end (`at_end`).
- At 30 min this already hit the last train of a count line. Now it also hits sparse headway lines: one train every 4 h, moved more than about 1.8 h.
- The fix is the same rule `move_range` now uses: a train going into or out of service has no stand to lose. This is plausible from the code; I did not run it.

**4. Existing bug, made worse: a train moved across midnight escapes the 90 s gap check.**
- The gap model is one reference day with no wrap. Trains are picked by unmoved departure (`gap_pass.rs:684-686`), and only that day's trains get stop times (`:721`). Times are compared as absolute seconds (`:800`).
- So a 22:00 train moved to 02:00 is never compared with other lines' trains around 02:00.
- This is the same family as the Friday-to-Saturday bug the plan leaves out. Hours of move make it far easier to hit. File it with that one.

## The five areas

1. **Lookup windows: PASS.**
   - These readers widen by the line's own moves, with the right sides: `line_window_as` `:1278-1281` (start by the later reach, end by the earlier), `prune_eras` `:331-332`, `lattice_deps_moved` and `lattice_deps_local_moved` `:358-371`, `train_lost` `:816-820`, `move_range` `:99-100`.
   - Plain reads use only the player's moves (`service.rs:858-861`), matching `run_deps_with` `:1061`. `build_row` `:679-680` passes plain and no eras.
   - Gap 1 (a timed partner moved more than 2 h): `group` `:190-191` widens by the partner line's reach, so the partner is still found. I checked this by reading only; no test covers it.
   - `move_dep`'s ±7200 s is around the unmoved key, so it is right as it is.
2. **Trip end and `run_deps_with`'s floor: PASS.** A trip with no next departure ends at its moved end, and the floor is still there (see finding 2).
3. **Limits: PASS.** `SHIFT_MAX_S` = 1800 covers every old gap-pass use. Space trains evenly keeps its 6 min (`REACH_S`). Count-line middle trains are still held to the turnaround by rule 1.
4. **Edit time: PASS.** No whole-world scan. The wide second lookup (±12 h and a bit) runs only when a same-run neighbour is missing: a first or last train of the day, or a sparse line.
5. **Saves: PASS.** The save format and `saveable` are unchanged. Old moves are at most 1800 s, so they clamp the same. The only change on old saves is the drawn end of a moved trip with no next departure (drawing only). The held-saves check (`held-saves.mjs`) is cheap if wanted.

**Tests:** both new tests check what they claim. Removing line `c` in the first test is a setup change, not a change to an expected result.

## Strings
- `trainMove.arrives`: "Its train gets to {station} at {time}" -> "Its train only gets to {station} at {time}, so it can't leave earlier". Reads right and follows her "hasn't arrived yet, so it can't leave that early". The "only" nearly carries it alone, so trimming the ", so it can't leave earlier" clause is optional.
- `trainMove.far`: "30 min at most" -> "12 h at most". Reads right.

Area verdicts: windows PASS; trip end PASS; limits PASS; edit time PASS; saves PASS; rider figures FAIL.

VERDICT: PLAN CHANGE: the boarding account runs moved trains at their unmoved times (`boarding.rs:1744`), so a train moved hours keeps its old hour's riders and fares. Either run it at `draw` or name the error and ask Anita. Optional: drop `run_deps_with`'s floor at `ready` in favour of the end-of-trip pass in `hand_over`.
