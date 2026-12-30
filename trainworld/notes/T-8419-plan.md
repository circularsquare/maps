# T-8419: a Terminal where two double tracks meet reaches every platform

Written 2026-12-30 by the track lead, from the count in `T-8379.md` (scenes 21, 22, 24) and the code of `claude/t-8370` (20c7a5e4a). **Starts once T-8370 is on master.** Opus, or Astra with an Opus review.

## What is wrong

At a Terminal reached by two double tracks, a line coming by one of them gets 3 of 4 or 3 of 6 picked platforms. The game says "No room to fit a crossover", but there is room, on the double the line itself comes by. A player would call it a bug.

`Network::turn_tries` (`net/turn_end.rs`) lists the places to try. All lie on the platform tracks or on the line's two tracks before another track joins: `throat_start` stops at the first joint (`joined`), and it is asked only for a platform that has one of its two ways (`half`).

## The invariant

**"No room" is said only when the line's own double has no room either.** This is D1 as it stands ("can't turn back on a platform it uses without them") and R80's 450 m. No rule row is added or changed.

## The change

One more step in `lay_lit_turns` (`wasm/turns.rs`), used only where no try of `turn_tries` opened a way and a picked platform still lacks one:

1. **The place.** A new function beside `throat_start`: walk the line's two runs out from the station to the first place past the last joint within `THROAT_MAX_M` where both run side by side on one piece (`start_beside` gives the start). "Joint" is where a track the line doesn't run on joins either of its two tracks; crossovers are no joint. None within reach: as today, refused with the same words.
2. **Lay both crossovers there**, one each way, with `lay_turn` as the other tries do. Both together, because in scenes 22 and 30 no single crossover opens a way.
3. **Keep them only if fewer ways are missing than before**, by the test the loop has (`missing`). Then take off each of the two that can go without a way being lost. If nothing opened, both come off again (`unlay_to`).
4. The loop goes on as today: with the approach open, `turn_tries` may find places it didn't have before. The step runs at most once for each end.

`on_dropped` holds for both: a crossover the player took off at that spot isn't laid again.

**Last, never first.** With the approach tried first, scenes 23 and 25 lose 630 s a round trip on the second line. As the step runs only where the game refuses today, every other layout stays exactly as it is.

**Not in this task:** crossovers left over from earlier clicks (T-8420), and that three platforms cost US$40M where US$21M would do (scenes 6, 7, 9: same number, seconds and trains).

## What the player will see

At a station where two double tracks meet, clicking a further platform adds it, and an X is drawn on the double their line comes in on. Before, the platform was refused for lack of room.

**Not asked for:** nothing. **Stops and waypoints:** no waypoint is touched. **Goals:** none less true; no new refusal.
**Edit time:** one more laying and one more look at the ways, only at an end that is refused today. **Derived state:** none.

## Done

- **The count again**, in the tree and not landed: take `wasm/terminal_count_tests.rs` from `origin/claude/t-8379` (5d4ee17f6; how to run it is at the end of `T-8379.md`, about 2 minutes on 4 cores). Run it before the change and after, and put both "Laid" columns in the report.
  - Scenes 1 to 20 and 23, 25 to 28: laid, price, platforms, seconds and trains the same as before.
  - 21: 4 of 4. 24: 6 of 6. 22: 4 of 4 for both lines. If 22 stays at 3, report the ways it lacks and go on.
  - 30: report what it reaches. No target.
  - 29 (the game refuses to take the first platform off a line there): after the change, say whether it still refuses and which step does. Report only, no fix.
- One lasting test in `wasm/turns_tests.rs`: scene 21's track (copy `drawn` for `TwoDoubles`, 4 tracks, one line), all four platforms clicked one at a time, each one reached and no crossover beyond what the count laid.
- Rust tests, then `edit-work.mjs` once with `--saves typical` and once with `--saves big`: no edit does more work than on master, or the report names it.
- `docs/track-and-service.md`, the paragraph "Crossovers" on `lay_lit_turns`: one sentence for the last step. One changelog item, area track. No new strings.
- The landing's save check: opening an old save lays these crossovers too (`relay_old_ends`). A line that loses over 1% of its trains, or an end platform, comes to the track lead.

Stop and report if scenes 1 to 20 change at all, or if the step has to run before one of today's tries to work.

## Deletes

None. The step adds a place to today's list and replaces nothing.

## Production files

- trainworld/sim/src/track/net/turn_end.rs#turn_tries#throat_start
- trainworld/sim/src/track/wasm/turns.rs#lay_lit_turns
- trainworld/sim/src/track/wasm/turns_tests.rs
- trainworld/docs/track-and-service.md
- trainworld/changelog/next.json

VERDICT: simplest
