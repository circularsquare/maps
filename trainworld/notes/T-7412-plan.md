# T-7412 plan: each train is spaced against its own next trip

**Call made mid-build, 12-22 03:51 (orchestrator, answering t7412's question 1):** Yes, (a), one more run on master's code. Print the gap between the two ends for every companion you try, over 3 and 4 stops, so one run settles it, and add one shape that is even both ways by construction: the companion sharing only the middle stop. Take the first where both ends leave within half a second AND the pass really shifts a train of the two-train line; without a shift the test proves nothing, so print that too. If none qualifies, keep test 2 and test 3, drop test 1, and still make the build_row change, since it deletes the second matching rule; say in the notes that the automatic half was shown by reading only. Then finish: full suite, gates, report 'Code written' for the review. Question: "T-7412 test 1 needs a small change of shape. State: test 2 (earlier limit) fails on master code as planned (limit -226.99 s becomes -286.99 s when the wrong train moves). Test 1 has used 2 runs and both stopped at its own first assert (both ends leave within half a second), so the code being tested was never reached. With the 11 minute line on the same five stops the two-train line has its ends 4.6 s apart, because the waits behind the other line are not the same each way. With the 11 minute line on only the first 4 or first 3 of the stops they are 1.04 to 1.09 s apart, about one 2.1 s wait in"

**Call made mid-build, 12-22 04:16 (orchestrator, to t7412):** Review passed (C:\Users\anita\projects\maps\artifacts\trainworld\review\t7412-T-7412-code-written-20261222041047520689-neon.md). Finish the tests, notes and changelog.

**Call made mid-build, 12-22 04:16 (orchestrator, to t7412):** Review PASS (C:/Users/anita/projects/maps/artifacts/trainworld/review/t7412-T-7412-code-written-20261222041047520689-neon.md). Before the closing steps, one more try at test 1 with the shape the review names under question 3: a companion with identical schedules both ways, so its waits are equal each way. Exact daily with the same departure times both ways is best, since it is fixed and the two-train line has to shift. At most 2 runs on master's build_row and 1 on yours. If it shows the fault, keep the test and the changelog item. If not, leave test 1 out and reword item t7412-1 to the half that is proven: fixed how much earlier a train can be moved sometimes being wrong. Then rebase, the full suite, gates --change fix, and end with Fate: done and an archive outcome under 60 words. The New York --gaps comparison is mine.

**Fix from its check (notes/T-7412-check.md):** the changelog area is `--area scheduling --fix`.

I had no write tool, so no plan file was saved: this message is the plan. Nothing was run; "by reading" marks what the tests must confirm.

## Context: the fault is real, but not on loops
Both places still match a train's next trip by time alone. T-7409's follow-up and the task's Context blame two-way loops, and the code says otherwise.

| Line | `move_range` | Automatic spacing (`build_row`) |
|---|---|---|
| Loop, two-way or one-way | can't: refuses circles | can't: every circle train is `fixed` |
| Balloon loop | can't: one direction only | can't: same |
| Exact daily line | can't: refused | can't: `fixed` |
| Two lines sharing track, or a line in a group | no mix-up: trips are read one line at a time | same |
| **Ordinary line with two ends** | **can**, when both ends leave at exactly the same time | **can**, when both ends leave within half a second |

By reading, both ends leave together when the trips each way take the same time to about a second and the line runs an even number of trains. A Headway line also needs its spare time split equally between its ends.

Differs from the task as filed: its Context should say "both ends of a line", not "both directions of a loop". No goal becomes less true, and there is no new kind of refusal.

## Simplest model and invariant
**Invariant: trip A hands its train to trip B only if B leaves at A's `next` and runs the direction in A's `next_prof`.**
- T-7409 already stores both values. One new method, `Trip::takes`, compares them, and both places call it.
- Nothing simpler works: time alone is the fault, and a direction test in each place would be two copies of one rule.
- Track rules: 0 rows added, 0 removed.

## Places that change
- **`service.rs`**: new `Trip::takes`. The comment on `next_prof` says "both runs of a line", not only of a loop.
- **`move_train.rs` `move_range`**: the "earlier" limit finds the previous trip with `takes`.
- **`gap_pass.rs` `build_row`**: finds the next trip with `takes`, among the trips leaving at that time. The trips are already sorted by drawn time, so it searches them directly.
- **`move_train/tests.rs`**: three existing lookups by time use `takes`. Expected results stay.

## Readers (from a search)
Owner of the pairing: `Service::hand_over`. Owner of the match: `Trip::takes`.

| Reader | After |
|---|---|
| move_train.rs:146; gap_pass.rs:751-769 | `takes` |
| move_train/tests.rs:78, :462, :573 | `takes` |
| gap_pass.rs:192-198, :403 (`Tr::next`, `prev`, `room`) | unchanged, now the right train |
| timing.rs:893 | unchanged: already matches direction and time |
| service.rs:573; move_train.rs:139; wasm/service.rs:161, :879 | unchanged: no matching |

## Deletes
- the `by_draw` list and its half-second tolerance in `build_row`
- the time-only match and its "not itself" test in `move_range`

No save change, and no old path is kept.

## What the player will see
On such a line, the game could move a train to leave the end before the train that runs it had its minute there, or before it arrived. The arriving train is then cut off early. After the fix it always gets its minute, or the stand it had if that was shorter. The furthest a player can move a train earlier is also right when the train leaving the other end was moved.

Some pairs now under 90 s may stay under, because the shift that cleared them wasn't possible. A stored player move may run a little shorter or longer.

No new text. One changelog item, `--area schedule --fix`: "fixed trains sometimes leaving the end of a line too soon after arriving, to keep clear of another line".

**Not asked for:** nothing.

## Which automatic departures could shift
Only the 90 s gap's and "Space trains evenly" moves, on lines whose two ends leave together, and on lines sharing stops or timed trains with them. All others stay exactly as before.

**New York, by the orchestrator at landing:** the `figures` command in docs/orchestrator/landing.md with `--gaps` added, on master and on the tree, same file. Compare:
- the printed "gap moves, auto-space moves, pairs left under 90 s" line
- total rail trips, and the lines that move most

If all are identical, New York has no such line, which is a valid result. A line that moves without fitting the paragraph above is a fault.

## Edit time and derived state
Edit time ok: one list and one sort fewer per line, same cache, no new input to its key. Derived state: none.

## Tests (write 1 and 2 first and run them before the fix: both must fail)
1. **`gap_pass_tests.rs`, `t7412_a_shifted_train_keeps_its_stand`.** Use `five_stops`, an 11 minute `headway_line`, and a line of two trains all day (`new_line` in track/tests.rs) with auto-space on. It must show:
   - both ends of the second line leave within half a second (assert this first)
   - after the pass, every train stands its minute before its own next trip, or as long as before the pass if that was shorter
   - no train enters or leaves service
2. **`move_train/tests.rs`, `t7412_earlier_limit_is_its_own_trains`.** Use a `headway_line` with an even number of trains, trying 10, 15 and 20 minutes. It must show:
   - both ends leave at exactly the same time (assert this first)
   - moving the opposite train a minute earlier leaves this train's earlier limit unchanged, with reason `Arrives`
3. **`service/handover_tests.rs`, `t7412_one_trip_takes_each_train`.** This is the "exactly as before" test. Where only one trip leaves at that time, `takes` and time alone find the same trip. Where two do, `takes` finds exactly one.

If test 1 or 2 doesn't fail on master's code in 2 runs, stop and report the shape needed. Also stop if an existing test's expected result changes.

## Production files
- `trainworld/sim/src/track/service.rs#Trip#takes` (`takes` is new)
- `trainworld/sim/src/track/move_train.rs#move_range`
- `trainworld/sim/src/track/gap_pass.rs#build_row`
- `trainworld/sim/src/track/move_train/tests.rs#a_train_on_a_count_line_moves_two_minutes_either_way#a_train_moves_as_far_as_it_stands#a_moved_local_keeps_its_own_waits#t7412_earlier_limit_is_its_own_trains` (last is new)
- `trainworld/sim/src/track/gap_pass_tests.rs#t7412_a_shifted_train_keeps_its_stand` (new)
- `trainworld/sim/src/track/service/handover_tests.rs#t7412_one_trip_takes_each_train` (new)

No docs change: docs/track-and-service.md already states the rule. All three test files are exempt from rule keys.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then once with `--full`
- `node trainworld/checks/gates.mjs --change fix`

Budget row "Trip figures, sim": no game run, no timed run.

## Estimate
**25-40 minutes**, one Opus builder. T-7409 took 22 minutes and T-6569, in the same pass, 35 (agent-tokens.jsonl).

VERDICT: simplest
