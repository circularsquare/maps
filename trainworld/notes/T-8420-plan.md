# T-8420: platforms clicked one at a time get what the same platforms get when picked at once

Written 2026-12-30 by the track lead, from the counts in `T-8379.md` (table, and "Other orders tried") and `T-8419.md`, and the code of `claude/t-8419` (f9bf08b0c). Checked 12-30 (`T-8420-check.md`, pass with fixes, all worked in). **Starts once T-8419 is in.** Opus, or Astra with an Opus review.

## What is wrong

At a Terminal the platforms are clicked one after another, and each click lays on top of what the clicks before it laid. Two things go wrong:

- **Refused.** Scene 24 (two doubles, 6 platforms): clicking 1 before 2 lays a long crossover from track 4 to track 1. After that nothing fits beside 5 and 6, and both are refused. 14 of the 24 click orders end short of six.
- **One too many.** Scenes 16, 17 and 19 (one double, 6 platforms): the first crossover, beside the platforms, stays though the two laid later on the double serve all six alone. US$42M where US$21M does.

Picked in one edit, the same platforms come out right: 24 reaches 6 of 6, and 16, 17 and 19 get 2.

## The invariant

**After each click, the line has at least the platforms, and no more unbuilt crossovers, than the platforms picked at that moment would give when laid at once.** Laying at once isn't always better (6, 7, 9 and 27 get one more that way), so both are tried and today's stays unless the other is better. A set of platforms that can't be reached even when laid at once is refused as today.

This is D1 as it stands. No rule row is added or changed. The crossovers in question are the game's own, unbuilt, and used by no other line; `lay_used` already replaces such ones within one click.

## The change

In `lay_edit` (`wasm/turns.rs`), after its `lay_used`, one second laying. It is only tried where all of these hold:

- the edit changed which platforms are picked at a Terminal end of the line (`end_ways` before the edit, which `run_line_turnbacks_core` has as `before`, against after it);
- the line has unbuilt automatic crossovers from earlier edits at that end that no other line uses or waits for. `run_line_turnbacks_core` reads them with `droppable(id)` beside `old_xos`, **before** `base_op` is sketched (a line sent without a way has none any more), and passes them in with `before`. "At that end" is on the end's own runs within `THROAT_MAX_M` or on a way of one of its platforms (`lit_ways`): scene 24's crossover from 4 to 1 is only on platform 1's way;
- the first laying left a picked platform there without a way in or out, or laid a crossover there itself.

The second laying, in this order:

1. Take the first back (`unlay_to`) and take those earlier crossovers off (`drop_turnback_ops`).
2. Leave their ids out of `laid.from.own` while it runs. The next piece laid gets a freed id and would pass for one of the line's own; put them back if the first laying returns.
3. Read the line's data now, after the pieces were joined again, so waypoints on them are carried over (as `drop_auto_crossover` does), and sketch it through `unrouted` (`platforms.rs`): stops, platforms, waypoints and `xo_drops` kept, no way. A spot the player cleared stays clear (R63).
4. Run the same `lay_used` again.

A hover that is already paused (`hover.paused()`) doesn't start it.

**Keep the second only if** every platform that has its ways after the first laying has them after the second too, the round trip is at most `XO_TIE_S` (20 s) longer (or the first had none), and either more picked platforms have their ways, or as many with fewer unbuilt crossovers. Count those with `line_crossovers(l)`, the unbuilt automatic ones at that end, in both results; `laid.singles` misses the earlier ones. Otherwise the first goes back as it was: `unlay_to`, then `lay_back`. The first laying's own answer (`res`) is replaced only when the second is kept.

The other caller of `lay_edit` (an accepted offer) passes no `before` and never tries it.

**Untouched:** built crossovers, ones the player drew, ones another line uses, the line's other end, load repairs, and everything with automatic crossovers off.

**Not in this task:** scene 29's refusal (the search finds no way back and no crossover is asked for), and that three platforms on one double cost US$40M where US$21M would do (6, 7, 9).

## What the player will see

While you plan, clicking a further platform at a Terminal can move a blueprint crossover the game laid for that line a click before. In return the platform is reached, or there is one crossover fewer to pay for. Built crossovers and the ones you drew never move.

**Not asked for:** nothing; hers 12-29: 4 crossovers for one platform are "way too many". **Stops and waypoints:** both are kept as they are in the second laying; a waypoint on a piece a crossover had cut is carried over as `drop_auto_crossover` does it.
**Goals:** none less true. **Derived state:** none, both results are asked fresh and nothing is stored.
**Edit time:** at most one laying more, only on a click that changes a Terminal's platforms while the line has unbuilt crossovers there. No other edit does anything new, and a hover on such a platform does the same as its click.

## Done

- **First, the cost.** On the typical and the big save, count the work of a third, fourth and fifth platform clicked at a Terminal of a line with unbuilt crossovers there: a scratch script over `checks/lib/edit-steps.mjs` and `checks/lib/wasm-count.mjs` (`edit-work.mjs` itself only compares with master), the tree's WASM with and without the second laying. If one of these clicks does over half more work, build it only for a picked platform left without a way (drop "or laid a crossover there itself"), say so in the report and go on: 16, 17 and 19 then keep their one too many.
- **The count again**, in the tree and not landed, the way `T-8419-plan.md` says. "Laid" before and after for all 30 scenes, and scene 24 in all 24 click orders:
  - 16, 17, 19: 2 crossovers, US$21M, same platforms, seconds and trains.
  - 24: 6 of 6 in every order. An order that ends short is reported with the click that was refused.
  - All other scenes: the same, or better by the test above. List each one that differs.
- One lasting case each for scene 16 and scene 24 (1 clicked before 2), added to `t6215_any_two_platforms_of_four_get_their_crossovers` in `wasm/turns_tests.rs` (D1 has as many tests as it may). In the second one: undo after the last click gives back exactly the crossovers from before it.
- Rust tests, then `edit-work.mjs` with `--saves typical` and `--saves big`: no edit there does more work than on master.
- `docs/track-and-service.md`, the paragraph "Crossovers": one sentence after the one on `lay_used`. One changelog item, area track. No new strings.

Stop and report if a scene loses a platform or gets slower by more than 20 s, or if the second laying moves anything at the line's other end.

## Deletes

None. `spares` and `beside_shared` stay: they do this inside one laying, and without them scenes laid at once get more.

## Production files

- trainworld/sim/src/track/wasm/turns.rs#lay_edit
- trainworld/sim/src/track/wasm/crossovers.rs#run_line_turnbacks_core
- trainworld/sim/src/track/wasm/platforms.rs#unrouted
- trainworld/sim/src/track/wasm/turns_tests.rs
- trainworld/docs/track-and-service.md
- trainworld/changelog/next.json

VERDICT: simplest
