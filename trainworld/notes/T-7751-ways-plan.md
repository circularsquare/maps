# T-7751, small landing: a direction change doesn't warn about a line it fixes

**Built and on master. Nothing here is left to launch.**

Written 2026-12-25 by the track lead. One landing, about 30 min, Claude Sonnet. Found by the tester on 8800 (89e84d208). Everything else in T-7751 stays open.

## What is wrong

A line is broken because its track runs one way. The player sets that track back to both ways. The game asks "Run trains both ways on this track?" and lists "Line 2 takes another way", though the line is broken and the change makes it run.

Replayed on master's build of 12-25 19:49 (`artifacts/trainworld/scratch/livevsnew/wayback.mjs`: single track, stops A and B, the piece between them set one way and back):

| Step | `track_way_effects` | Line |
|---|---|---|
| asked about one way | line 0, kind 0 (it stops) | runs |
| set one way | | broken |
| asked about both ways | line 0, kind 1 ("takes another way") | broken |
| set both ways | | runs |

`oneway_effects_many` answers the same, since both go through `effect_rows`.

Cause: `effect_rows` (`sim/src/track/wasm/oneway.rs`) counts every kind of row but `Broken` and `StopMoved` as moved, `Impact::Mended` too. The dialog for removing track (`wasm/links.rs`) already leaves `Mended` out.

## The change

In `effect_rows`: a line with an `Impact::Mended` row gives no rows at all, whatever else is listed for it. It didn't run before the change, so nothing about how it ran can get worse.

What the player sees: with no other line affected, the page asks nothing and makes the change at once (`confirmWays` in `app/src/game/oneWay.ts` does that already when there are no rows). With other lines affected it asks about those only.

No app change, no string change. R34 ("a removal or direction change that changes a line asks first") keeps its words: removal already reads it this way.

## Production files

- trainworld/sim/src/track/wasm/oneway.rs#effect_rows, trainworld/sim/src/track/wasm/oneway_tests.rs

No tree had `oneway.rs` changed on 12-25.

## Tests

Steps added to `a_line_with_no_other_way_breaks_it_naming_the_line` (`wasm/oneway_tests.rs`), no new test: its line is already broken by one-way track. Then ask about both ways: no rows, from `track_way_effects` and from `oneway_effects_many`; set both ways: the line runs. If that test's scene can't hold it, stop and say so.
Then `agent_cargo.py test --full` and the typecheck, and one game run: the same scene, a click on the track, both ways: no dialog, the line runs. A screenshot.
No changelog item: too small, and the dialog's other cases are as they were. Rule rows: 0.
Goals: none less true.
