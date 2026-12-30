# T-8419: a Terminal where two double tracks meet reaches every platform

Written 2026-12-30 by the track lead, from the count in `T-8379.md` (scenes 21, 22, 24) and the code of `claude/t-8370` (20c7a5e4a). Checked 12-30 (`T-8419-check.md`, pass with fixes, all worked in). **Starts once T-8370 is on master.** Opus, or Astra with an Opus review.

## What is wrong

At a Terminal reached by two double tracks, a line coming by one of them gets 3 of 4 or 3 of 6 picked platforms. The game says "No room to fit a crossover", but there is room, on the double the line itself comes by. A player would call it a bug.

`Network::turn_tries` (`net/turn_end.rs`) lists the places to try. All lie on the platform tracks or on the line's two tracks before another track joins: `throat_start` stops at the first joint (`joined`), and it is asked only for a platform that has one of its two ways (`half`).

## The invariant

**"No room" is said only when the line's own double has no room either.** This is D1 as it stands ("can't turn back on a platform it uses without them") and R80's 450 m. No rule row is added or changed.

## The change

`turn_tries` is the one list of places. `lay_lit_turns` (`wasm/turns.rs`) lays from it, and `end_turn` (`net/turn_end.rs`) reads it to tell "no room" from "needs a crossover". The new place goes into the list, so both know it.

1. **The place, last in the list.** After every try of today: walk the line's two runs out from the station within `THROAT_MAX_M`. For each place where a track the line doesn't run on joins either of its two tracks, one try at the nearest spot further out where both runs lie side by side on one piece (`start_beside` gives the start), nearest first. Crossovers are no joint. No joint within reach: no try.
2. **Such a try is both crossovers at once**, one each way (a field on `TurnTry`), because in scenes 22 and 30 no single one opens a way. `lay_lit_turns` lays the two with `lay_turn` and keeps them by the test the loop has: fewer ways missing than before, else `unlay_to`. `on_dropped` holds for both. If only one fits, that one is tried alone.
3. **Neither is taken off here.** The line's own way is written after this step and may move onto the other one. `lay_used` already drops a crossover that no way uses, once the line is laid; `drop_turnback_ops` would leave `laid.specs` and `laid.singles` at different lengths.
4. `end_turn`'s `lacks_room` says "no room" only if this try has no spot either. With automatic crossovers off, the panel then says a crossover is missing where one fits on the approach.

**Last, never first.** With the approach tried first, scenes 23 and 25 lose 630 s a round trip on the second line. As the step runs only where the game refuses today, every other layout stays exactly as it is.

**Not in this task:** crossovers left over from earlier clicks (T-8420), and that three platforms cost US$40M where US$21M would do (scenes 6, 7, 9: same number, seconds and trains).

## What the player will see

At a station where two double tracks meet, clicking a further platform adds it, and an X is drawn on the double their line comes in on. Before, the platform was refused for lack of room.

**Not asked for:** nothing. **Stops and waypoints:** no waypoint is touched. **Goals:** none less true; no new refusal.
**Edit time:** only at an end that is refused today: one short walk, and for each joint in reach (almost always one) two crossovers laid and the ways asked once more. **Derived state:** none.

## Done

- **The count again**, in the tree and not landed: write `wasm/terminal_count_tests.rs` from `git show origin/claude/t-8379:trainworld/sim/src/track/wasm/terminal_count_tests.rs`, and make `lay_turn` and `lit_ways` visible to it for the run. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --lib terminal_crossovers_against_the_fewest --ignored --nocapture`, about 2 minutes on 4 cores. Run it before the change and after, and put both "Laid" columns in the report.
  - Scenes 1 to 20 and 23, 25 to 28: laid, price, platforms, seconds and trains the same as before.
  - 21: 4 of 4. 24: 6 of 6. 22: 4 of 4 for both lines. If 22 stays at 3, report the ways it lacks and go on.
  - 30: report what it reaches. No target.
  - 29 (the game refuses to take the first platform off a line there): after the change, say whether it still refuses and which step does. Report only, no fix.
- One lasting case, added to `t6215_any_two_platforms_of_four_get_their_crossovers` in `wasm/turns_tests.rs` (D1 has as many tests as it may): scene 21's track (copy `drawn` for `TwoDoubles`, 4 tracks, one line), all four platforms clicked one at a time and reached. With automatic crossovers off, the reason for the platform lacking a way is the missing crossover.
- Rust tests, then `edit-work.mjs` once with `--saves typical` and once with `--saves big`: no edit does more work than on master, or the report names it.
- `docs/track-and-service.md`, the paragraph "Crossovers" on `lay_lit_turns`: one sentence for the last step. One changelog item, area track. No new strings.
- The landing's save check: opening an old save lays these crossovers too (`relay_old_ends`). A line that loses over 1% of its trains, or an end platform, comes to the track lead.

Stop and report if scenes 1 to 20 change at all, or if the step has to run before one of today's tries to work.

## Deletes

None. The step adds a place to today's list and replaces nothing.

## After the check (this wins over the steps)
- **The place, step 1:** the last joint within 450 m of the station, both ways of measuring from the station, never 450 m from the place itself (`turn_ways` looks no further). If clear double lies between two joints and past the last one there is none, take the clear stretch nearest the station that has room. `start_beside` wants both runs on one piece and searches the whole other run: bound it to the 450 m, and where the runs come in on two single pieces side by side, say in the report that it finds nothing there.
- **Laying two, step 2:** the first crossover cuts the piece, so look the place up again before the second one.
- **Taking one off, step 3:** compare with the ways after both were laid, not with those before, or a way the pair opened is lost. `unlay_to` takes off in reverse order only: to drop the first, take off both and lay the second again.
- `on_dropped` is asked for each of the two on its own.
- **"No room" has one answer:** `end_turn` decides `EndWhy::NoRoom` from `turn_tries` alone, so the inspector would still say no room with automatic crossovers off. Both ask the same function for the new place.
- **When it runs:** also on ordinary edits of lines whose Terminal has an unreached platform (`lay_line`, `relay_broken`, `lay_way_out`), not only at a refused click. That is wanted; count it with `edit-work` at the landing.
- **Test:** D1 and R80 have their five tests each. Extend one of theirs with scene 21, no new `#[test]`.

## Production files

- trainworld/sim/src/track/net/turn_end.rs#TurnTry#turn_tries#end_turn
- trainworld/sim/src/track/wasm/turns.rs#lay_lit_turns
- trainworld/sim/src/track/wasm/turns_tests.rs
- trainworld/docs/track-and-service.md
- trainworld/changelog/next.json

VERDICT: simplest
