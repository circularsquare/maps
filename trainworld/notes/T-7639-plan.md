# T-7639 plan: the far-end crossover is tried at the nearest spot, then stops

Written 12-24, revised twice the same day, the second time after the joint check (notes/T-7618-check3.md). Read and tried in a scratch copy of the crate with T-7618's trial patch on it, measured natively on a busy machine: counts are exact, seconds are rough.
Master and the trial were both measured on 80fbad913 (T-7617 in). Nothing in the shared trees was changed. Lands with T-7618.

**Goal (orchestrator, 12-24):** no trip longer than master's, no hover over 10 s, no click more than about twice master's. Exceptions are named under "What is left".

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

**Tried and dropped: laying all of a trip's crossovers in one round** (`lay_input`; today it lays one, searches the whole line again, then lays the next). The search after each one is needed: the first crossover can make the others pointless.

- It breaks two tests that pass without it: `t7112_her_day56_gets_an_auto_crossover` (two crossovers where one is enough) and `t7329_reload_two_way_and_twice_and_between_ends` (a crossover left in the way of a platform).
- Without T-7618's step 6 it also makes a trip longer: Connor's 52 to 12481, 15,149 -> 15,800 s. With step 6 the trips on the 80 clicks are equal.
- It is hardly needed any more. It was meant for 14 Daebang's 21 s click, and T-7618's step 6 alone brings that to 1.8 s. What it still saves is 7% of the search steps.

## Seconds before and after

Connor's line 245 to station 4961, in seconds:

| | Hover | Click after it | |
|---|---|---|---|
| Master | 26 to 33 | 0.3 to 0.5 | then the line is stopped |
| T-7618 without this | 284 | not measured | the line runs |
| Both | 12 | 5 | the line runs, same route |

40 random stop clicks per save, both plans against master:

| | Hovers, master | Both | Clicks after them, master | Both | Trips longer | Shorter | Run now, stopped by master's click |
|---|---|---|---|---|---|---|---|
| Connor | 320 | 187 | 70 | 72 | 0 | 7 | 6 |
| Seoul (level 94) | 153 | 160 | 52 | 59 | 0 | 13 | 2 |

The nearest-spot rule changes no route on any of the 80 clicks.

**How far this is proved.** The argument is under question 2. In the runs, line 245 is the only far end where a crossover was laid and kept: its first try won, and none of the 149 later ones I traced saved anything.
In the `track::` suite the code tries 214 ends and keeps none. Loading eight saves never tried one, so the saves can't confirm it further.

## What is left

- **Line 245 to 4961: hover 12 s, click 5 s.** Named exception: master takes 26 s and then stops the line.
- The other hovers over 10 s and clicks over twice master's don't come through this code. They are listed in T-7618's plan.

## Production files

- trainworld/sim/src/track/wasm/turns.rs#lay_far_end
- trainworld/sim/src/track/wasm/turns_tests.rs
- trainworld/docs/track-rules.md

**Open trees (12-24).** T-7618 changes `lay_edit` in the same file, so one builder should do both in one tree. No other open tree touches `turns.rs`. t7631 changes track-rules.md. T-7617 is in the base. The build rebases onto
T-7645 (d5a32f27e, cycle.rs), which only acts while a 0.4 save converts and shares nothing here.

**Builder:** T-7618's (Claude Opus), in the same tree.

## Tests

- **Expected results that change: none.** The whole `track::` suite passes with this change. The five tests that change with T-7618 are listed there.
- **T-6705's own tests are gone** (cut in T-6794), so nothing in the suite keeps a far-end crossover any more. Bring one scene back from 023e16043 as `t7639_the_nearest_spot_on_each_side_decides` in `turns_tests.rs`:
  `split_beyond_end()`, with the room past the stop. It still works: the game lays one at x 3854 and the trip falls by 145 s, the same under both rules. Then count the crossovers tried at an end where none
  saves enough: at most one a side. T-6705's scene with the room before the stop no longer comes here, since the ordinary search now lays that crossover; don't bring it back.
  The scene is below. The rest of the test: `set_auto_crossovers(true)`, then
  `set_line_with_trains(0, &stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into())`.
- **Rule row:** R80, wording unchanged. It is full (5 tests), so take `t7112_her_day56_gets_an_auto_crossover` off it. No row names that test then
  (R12 names another one, `t7112_her_day56_crossover_changes_no_way`), but it stays in the suite and runs as before. It shows that a crossover is laid, and the row's other tests show that already.

The scene, for `turns_tests.rs` (`free`, `node_near`, `draw_xo`, `singles` and `mid_x` are there already):

```rust
/// Two doubles joined by two bowed singles, with a single tail west of A: no crossover fits at the end E, and the
/// nearest room past it is 850 m on. For line A, E the ordinary search finds none there.
fn split_beyond_end() -> (TrackApi, [u32; 2]) {
    use crate::track::wasm::stubturn_tests::station;
    use crate::track::wasm::test_util::{api_no_auto, at_node, ends};
    let mut a = api_no_auto();
    let draw = |a: &mut TrackApi, way: Vec<f64>, bends: &[f64], tracks: u8| assert_eq!(a.add_route(&way, bends, tracks, false), 0, "{}", a.issues());
    draw(&mut a, ends(free(2782.0, 0.0), free(3080.0, 0.0)), &[], 2);
    let west = a.route_end();
    draw(&mut a, ends(free(3680.0, 0.0), free(6680.0, 0.0)), &[], 2);
    let east = node_near(&a, 3680.0);
    // Separate bends keep the two singles from merging into one double.
    for (sign, way) in [(-1.0, 1), (1.0, 2)] {
        a.set_route_join(&[3080.0, sign * 2.0, 3680.0, sign * 2.0]);
        a.set_route_ways(&[way]);
        let way = ends(at_node(&a, west), at_node(&a, east));
        draw(&mut a, way, &[3380.0, sign * 50.0, 400.0, 0.0], 1);
    }
    a.set_route_ways(&[]);
    a.set_route_join(&[]);
    let way = ends(at_node(&a, node_near(&a, 2782.0)), free(2600.0, 0.0));
    draw(&mut a, way, &[], 1);
    let stops = [station(&mut a, 2862.0, "A"), station(&mut a, 3000.0, "E")];
    station(&mut a, 3760.0, "D");
    draw_xo(&mut a, 6425.0, -2.0, 6575.0, 2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    (a, stops)
}
```

## The check that shows the goal is met

- In the tree: the new test's count (at most one crossover tried a side), and `node trainworld/checks/edit-work.mjs <tree>` once, New York against master.
- At landing, by the orchestrator, with T-7618: the clicks of the tables in both plans, on Connor's and the Seoul save, against master, in one run on the same machine.
  The goal is met when no trip is longer than master's and only the exceptions named in the two plans are over the time limits.
