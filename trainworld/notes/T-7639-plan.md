# T-7639 plan: the far-end crossover is tried at the nearest spot, then stops

Written 12-24. Read and tried in a scratch copy of the crate (master at a61369336, with T-7618's trial patch on it), measured natively on a busy
machine: counts are exact, seconds are rough. Nothing in the shared trees was changed. Lands before or with T-7618.

## In plain words

When a line's train runs far past its last stop to turn around, the game tries to add one crossover nearer the stop (`lay_far_end`, `wasm/turns.rs`). It goes through
every place along that stretch, nearest first. At each one it really lays the crossover, routes the whole line again, and takes the crossover up again unless
the trip got more than 20 s quicker. On Connor's line 245 the first crossover saves 21 minutes. Then it looks once more, at places before the stop, and they all save nothing.

**The choice: on each side of the stop, only the nearest place that fits is tried.** Rule R80 already says it: "else at the nearest fitting spot". The code tried all the others too.

## The four questions

1. **Why about 290 times?** Line 245 comes in over a double track where no crossover fits until 27 km before the stop. From there back, every piece where the way in and the way out
   run on different tracks is a place. Nothing rules one out before it is laid. Laying and taking up is about 0.8 s, routing about 0.2 s. The whole hover does it about 290 times; I traced
   the first 150 one by one. The first saved 21 minutes, the 149 after it nothing.
2. **Can one search rank them?** None is needed, since nearer is always at least as good.
   - *Past the stop:* a train that turns at a farther place runs the same way there and back, and more.
   - *Before the stop:* the train crosses over and runs in against the track's way. That run ends at the first station it meets (`stub_walk`, `stubturn.rs`). From a farther place it covers all of the
     nearer place's run and more. So if the nearest can't be used, or saves too little, no farther one can do better.
3. **What is left?** The table below.
4. **Is "next best when the picked place can't be built" in the same loop?** No. That is `add_stop_with` and `best_runs` in `lines.rs`, around the whole edit. It stays in T-7618's plan.

## Simplest model first

- **Delete `lay_far_end`.** Then the lines of T-6705 run far past their last stop again. Line 245 would lose 21 minutes a round trip.
- **Let the ordinary search offer these places** (`far_cand` looks 450 m past the platform; let it look further). That would delete `lay_far_end`, `far_end_turns` and its call in `mend.rs`. But every search of every
  place in every click would carry the extra choices, and the walk ends where the two tracks part, which is just where these ends lie. Slower everywhere, to save about 60 lines. Not chosen.
- **Try the nearest on each side.** Chosen. No new state, no list to rank, no number to tune. It deletes the retry over farther places.

## The change

In `lay_far_end`, keep the list and its order. Remember for each side (past the stop, before it) whether a crossover has been laid and judged. Once one has, skip that side's other places.

- A place where nothing fits doesn't count: go on to the next.
- A place the player removed a crossover from (`on_dropped`) doesn't count either: go on to the next.
- `lay_input` still calls it again after a success, so the other end, or the other side, gets its turn. That is at most two crossovers laid for nothing per end and round.

## Seconds before and after

One Connor click, line 245 to station 4961, in seconds:

| | Hover | Click after it | |
|---|---|---|---|
| Master | 31 to 33 | 0.3 | then the line is stopped |
| T-7618 alone | 284 | not measured | the line runs |
| Both | 12 to 15 | 5.5 to 6.1 | the line runs, same route as with T-7618 alone |

40 random stop clicks per save, both plans against master, hover and click together:

| | Total, master | Both | Clicks 0.3 s or more faster | Slower |
|---|---|---|---|---|
| Connor | 384 | 239 | 24 | 6 |
| Seoul (level 94) | 182 | 175 | 10 | 18 |

On all 80 clicks the routes are the same as when every place is tried.

**How far this is proved.** The argument is under question 2. In the runs, line 245 is the only far end where a crossover was laid and kept: its first try won, and none of the 149 later ones I traced saved anything.
In the `track::` suite the code tries 214 ends and keeps none. Loading eight saves with the old-save repair on never tried one, so the saves can't confirm it further.

## What is left

**"No click slower than on master" isn't fully met.** This plan ends the one click that got far slower. What stays comes from T-7618, where searches now finish instead of being cut off:

- **14 Yongsan's hover: 7 s, 3 to 4 on master.** It never comes to `lay_far_end`. First pick 2.4 s, finding that its place can't be built 2.4, second pick 1.1, building it 0.7. To get lower, the first failed try has to go.
- **14 Daebang: the hover goes from 2.7 to 0.6 s, but the click after it from 0.6 to 21 s**, when it comes after the other three Seoul clicks. A better stop order needs five new crossovers, and `lay_input` lays one,
  searches the whole line again up to three times, then lays the next. I tried laying all of a proposal's crossovers that sit on different pieces in one round: 21 -> 12 s, 15 Yongsan 9.7 -> 7.4,
  all trip times the same, a few routes differ by 2 to 4 pieces. It is a change of its own with its own risk, so I would file it as a follow-up.
- **Connor, slower:** 106 to 4887 3.1 -> 6.5 (master stops the line, now it runs), 57 to 3625 8.7 -> 11.8 (its trip is now 14 minutes quicker), 249 to 2213 7.8 -> 8.7, 95 to 7542 8.8 -> 9.7, 111 to 21067 2.8 -> 3.3.
  241 to 931 was 0.6 -> 1.8 and is back to 0.5 with T-7618's `joined` check.
- **Seoul, slower:** 2 to 134 1.5 -> 4.3 and 2 to 471 1.2 -> 2.9 (master stops both, now they run), 2 to 799 1.1 -> 2.2, and 15 more by 0.3 to 0.8 s.

## Production files

- trainworld/sim/src/track/wasm/turns.rs#lay_far_end
- trainworld/sim/src/track/wasm/turns_tests.rs
- trainworld/docs/track-rules.md

**Open trees (12-24).** t7617 changes neither file's part: in track-rules.md it rewrites row R6 only. It does change what a planned crossover looks like (`crossovers.rs`,
`manual_crossover.rs`, sideways shift at the ends), which `lay_on_part` uses, so run the tests again on whichever lands second. No other open tree touches `turns.rs`. T-7618 doesn't either.
t6366 changes `mend.rs`, which only asks `far_end_turns` which lines to look at.

**Builder:** Claude Sonnet. One function, one test, and the answer is settled here.

## Tests

- **Expected results that change: none.** The whole `track::` suite passes with the change, except `t6342`, which is T-7618's.
- **T-6705's own tests are gone** (cut in T-6794), so nothing in the suite keeps a far-end crossover any more. Bring one scene back from 023e16043 as `t7639_the_nearest_spot_on_each_side_decides` in `turns_tests.rs`:
  `split_beyond_end(false, true)`, with the room past the stop. It still works: the game lays one at x 3854 and the trip falls by 145 s, the same under both rules. Then count the crossovers tried at an end where none
  saves enough: at most one a side. T-6705's scene with the room before the stop no longer comes here, since the ordinary search now lays that crossover; don't bring it back.
  My working copy is `x7639_scenes.rs.txt` in the scratch folder.
- **Rule row:** R80, wording unchanged. It is full (5 tests), so take `t7112_her_day56_gets_an_auto_crossover` off it; that test stays on R12.

## The check that shows the goal is met

- In the tree: the new test's count (at most one crossover tried a side), and `node trainworld/checks/edit-work.mjs <tree>` once, New York against master.
- At landing, by the orchestrator, with T-7618: the hover and click of line 245 to station 4961 on Connor's save, and of 14 to 91 on the Seoul save, against master, in one run on the same machine.
  The goal is met for line 245 when hover and click together take less than master's 31 s. For 14 Yongsan it isn't fully met, see "What is left".
