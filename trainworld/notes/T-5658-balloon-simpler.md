# T-5658: a simpler model for balloon loops (design round)

## Summary for Anita

1. A line that goes out along a stem, around a loop and back is today a third kind of line, between an ordinary line and a ring. Half of the planned loop rules exist only for it, and it does not need to be a kind.
2. The idea from the review, "an ordinary line whose far end runs around the loop", already works in the route finder and the line writer. It is not the same service though: riders have to get off at the last loop station (a downtown loop with several stations stops carrying people around it), every round trip gets 150 seconds longer at default settings, and a loop served both ways becomes two lines.
3. A second way keeps what trains and riders do today: save the same loop line starting at its loop station, not at its stem end. Every loop line is then a ring that runs straight through its first stop, and the stem end is a stop where trains reverse, which the game already handles. Same track, trains and round trip, and both ways around stays one line.
4. What you would see with the second way: the stop list of such a line starts at the loop, and its stem end is marked as a place where trains reverse, not as the end of the line. Older saves are converted once as they load.
5. Work is about the same as the current plan: 6 landings, about 80 minutes more in all. The finished balloon task (T-5695) is not landed, one delete landing is added, and the two riskiest planned stages get simpler. Three of the eleven planned loop rules go and three get shorter.
6. I would build the second way. It was found in this round and nothing was run, so a test-only task of 20 to 30 minutes proves it first on the existing test layout. The finished balloon task stays held until that passes.

## About this note

Read-only, 2026-12-07, against master `f717bf99f`. Only this note was written; nothing was built or run; T-5695's tree was not read. Rule numbers (L1 to L11, F1 to F21) are `notes/T-5658-design.md`'s. The advisor was called twice (see the report).

**The invariant both models share.** A loop line's lap closes by a through move onto the entry it left on. A train never turns back at a loop line's first stop, so no loop line has a run end, and "which kind of loop" is never asked.

## Model A, the review's: an ordinary line whose far end runs around the loop

- **Router: works as it is.** At run 0's last stop the search offers every through move beside the turn (`net/cycle.rs:621` `next`, `:712`, `:776`), run 1 may pass back through the end station, and a waypoint in run 1's first hop is a layer of its own (`:383`). `docs/track-and-service.md:1786` already tells players to do this with a waypoint.
- **Checks and writer: work as they are.** `steps_on` takes a through move where the runs join (`net/validate.rs:327`, `runs_join` `:431`). It is an open line, so T-5659 to T-5661 write it with no loop branch, and its stem end gets end crossovers and Terminal scissors as any end does. The cause of T-5619's 19 tests is gone.
- **Cost alone does not go around.** Turning at the end stop is free once the turnaround is stood, and T-5233 (`DECISIONS.md:175`) prefers a crossover to a far loop. The right click would have to save a waypoint on the loop: dropped silently when unreachable (E5), and met on the partner track too (`vias.rs:89`).
- **The far end stands the turnaround though the train carries on** (`cycle.rs:712`, `service.rs:323`): 150 s more a round trip at defaults (180 minus 30), 90 s on trams. The right click's "no slower than now" test (`wasm/route_search.rs:356`) would never pass and needs a new rule.
- **Riders do not ride past the far end.** Only a ring carries riders through the end of its list (`boarding.rs:1767`, `demand/network.rs:583`). With two or more loop stations run 1 skips the earlier ones (one-way stops, by my read of `runs.rs:559` and `network.rs:566`), so riders from them toward the stem change at the far-end stop. Today they stay aboard.
- **Also:** the far end is a terminus for capacity (15 an hour, 30 with a Terminal, `capacity.rs:797`), and both ways around is two lines.

## Model B, recommended: a loop line starts on its loop (beyond the brief)

- **What is stored.** [First, Mid, K, Mid, First] becomes [K, Mid, First, Mid, K]: stops, run stops and lap rotated, the inverse of `branch_end` (`net/edit.rs:308`). With no station on the loop it starts at the stem stop nearest the loop ([M, B, A, B, M] for `wasm/turn_tests.rs:116`): a lap that closes straight through M can only leave toward the loop, because the closing step must be a through move onto the start entry (`cycle.rs:764`).
- **Why existing code covers it.** Circle mode already reverses at a stop, with crossover candidates there (`cycle.rs:729-742`). The service stands the turnaround at any reversal (`service/build.rs:133`), capacity turns there as at an end and pools a Terminal (`capacity.rs:744`, `:475`). A both-ways ring with one branch runs this way today (`wasm/stop_pass_tests.rs:288`). The timetable code already treats balloons as loops (`is_loop()`, `timing.rs:383`, `:550`, `:664`). Lap 1's mirror keeps both exceptions, landed in T-5666a.
- **The right click is kept by the list itself.** A ring stored from K cannot close without going around the loop, and circle mode may not reverse off a stop on the stretches touching K. No kind to keep, no "no partway reversal" switch, no waypoint.
- **One writer rule in place of L2 and L5's kind half.** The list as given; if no lap closes straight through its first stop, the list restarted at each later stop in order; none: the line is broken (R33). It sits under E10: no lap, restarted or not, may reverse partway more often than the stored one, so a ring cut by a deletion is broken, not turned into a shuttle. `turn_end` and the load step hand over lists already restarted, so the rule is a backstop for stop edits.
- **What differs from today.** The list order. The stem end counts as a reversal (`line_reversals` 1), which undoes T-3141 for one-way lines. Riders may stay aboard through the first stop. The router prices the stem-end reversal dwell + 60 s, not the turnaround (route choice only; the service still stands the turnaround), and a turn on track behind the stem-end stop 60 s, as any ring's track-end reversal: the design's question 1 wanted that priced as an open line's end, and B gives that up. A ring holds one waiting train where a balloon's Terminal end held two (`service.rs:331`), and `move_train.rs:90` and `gap_pass.rs:727` read "circle". A hand-set closed list no longer picks "turn at the first stop" by cost (F11): it takes the ring from its given start if one closes.

## Rules and tasks

| Rule or task | A, ordinary line | B, starts on its loop |
|---|---|---|
| L1, L6, L7, L8, L10, L11, D3, E9 | stay, for rings | stay (L6 whole: a branch on double track needs both exceptions) |
| L2 kind read from the lap | gone | gone |
| L3 first stop priced and counted as a run end | gone | gone: a reversal at a stop is priced and counted already |
| L4 two search modes | circle mode only | circle mode only |
| L5 keeps kind and reversal count | kind half gone; a waypoint keeps the right click | kind half gone; adds the restart rule |
| L9 first stop is a line end for crossovers | gone | becomes "`line_turns` reads the stops where a lap turns back", so D2 holds as written |
| E10 | "a ring routed again reverses partway no more often" | same |
| T-5695 (65 min, finished) | not landed | not landed |
| T-5667 (65) | rings only, about 55 | ring writer, restart rule, rotation helper, `line_turns`; `branch_end` off and its test flipped (it would restart every such line at its branch again, `edit.rs:373`, `saves.rs:51`); `turns_of` and `unturn_branch` rotate the list in and out so the second right click and the un-turn marker keep working: about 80, or two landings |
| T-5619 (50) | 19 tests rewritten as ordinary lines, round trips move by 150 s: about 70 | switched on, lists and kinds asserted again, times unchanged: about 55 |
| T-5662 (70) | unchanged | unchanged, but its load pass leaves a saved balloon as saved until T-5668 |
| T-5668 (70) | its mend, plus a landing of its own (about 75) turning saved balloons into open lines | plus restarting saved balloons, in the same landing as the mend |
| T-5682 (75) | right click writes a waypoint; new offer rule | the offers keyed on "a ring with one reversal at a stop", not on the balloon kind (`route_search.rs:401`, `:424`, app `turnedLine.ts:15`); the offer test itself unchanged |
| New: delete landing (about 60) | yes | yes |

**Landings.** Current plan: 6 (T-5695's audit and landing, then 5 of 50 to 75 minutes, 330 in all). B: 6, about 410 minutes (7 if T-5667 splits). A: 7, about 475. B ends with rules L2, L3 and L9 gone, L4, L5 and E10 shorter, and no balloon kind in the readers.

**The delete landing** comes after T-5668, when no save holds a balloon: `LoopKind::Balloon` (5 Rust files, 6 app files: `LineInspector.tsx:198`, `schedule.tsx:629`, `turnedLine.ts:15`, `capLoad.ts:39`, `clockSnapshot.ts:564`, `TrainMove.tsx`), `LapMode`, `lap_kind`, `by_first_stop`, `lap_price`'s balloon half, `branch_end`, and the balloon-mode tests T-5666a landed in `net/cycle_tests.rs`. The `teardrop_tail` scene stays as B's proof scene.

**T-5695.** Judged from the design's "T-5666b in detail", not from its tree. Its three parts all serve the kind: `loop_kind` by L2, the run-end helper's four readers, `run_ins` for a balloon lap. Under A or B none has a reader, so it is dropped, not landed in part. Two things to ask its owner first: whether moving `mid_run_reversals` to `Network` stands alone, and whether it found an open line's tail turn standing its turnaround twice (the design said to report that). Either is its own small task.

**Older saves, B.** One step behind a new save level, in T-5668 beside the mend: each saved loop line whose lap turns back into its first entry is restarted at `open_prefix`'s stop (`route_search.rs:415`). Nothing is routed and a both-ways balloon keeps both laps. The turn it never stored at its stem end (F4) moves from the wrap, which the line check skips (F2), into the lap, which it reads. So the same landing writes the line through the ring writer and lays the mend crossover where there is none (F20: a new level, since level 73's gate misses newer saves); split over two landings, those lines would load stopped. Pasting an old clip needs the same step.

**Older saves, A.** `open_prefix` gives the open stop list; the lap is cut at the far-end stop, earlier loop stations become one-way stops, a waypoint goes on the loop, and a both-ways balloon keeps one way around, named in the load report. The stem end still needs the mend.

## Not checked

- Nothing was run. A test-only task now (20 to 30 minutes, `net/cycle_tests.rs`, circle mode as live callers ask for it): the restarted list on `teardrop_tail` one way and both ways, on the stub layout (`teardrop_stub`), and on a loop with no station. T-5695 stays held until it passes; if it fails, land T-5695 and keep the current plan.
- Growing the stem by clicking past its end: `best_slot` tries before the first stop and after the last, and under B the stem end is in the middle of the list.
- A ring with a branch has no mirror test yet (the design's table says "none yet"); only `stop_pass_tests.rs:288` pins the shape.
- What the trip model charges for changing onto the same line at A's far end, and how many saved balloons run both ways or have two or more loop stations (the real-save check at T-5667 counts them).
- Whether `open_loop` and `unturn_branch` read a restarted list well (`open_prefix` gives the open line listed from the loop end).

Ask Anita: a line with a loop at its far end: save it as a ring that starts at its loop station and reverses at its stem end? Trains and riders do what they do today; its stop list starts at the loop and the stem end reads "reverse". The other way (an ordinary line) makes riders get off at the last loop station and adds 150 seconds a round trip. I would save it as a ring.
Ask Anita: that undoes T-3141 (11-10), which started a one-way ring with one branch at the branch so its trains "turn back" there. Under the ring model they "reverse" there. OK? T-5667 waits on this answer.
