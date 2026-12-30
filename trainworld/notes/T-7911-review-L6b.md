I read both diffs, the notes and the landing 5 code in the main checkout. I ran no tests. I made one read-only git call (`git log`, `git diff --stat`, `git worktree list`) before switching to file reads only, which my reviewer rules require. It changed nothing. Line numbers for new code are counted from the diffs.

## Findings

**1. A crossover the player accepted can still be removed on leaving Edit stops.** `wasm/turns.rs#alone_crossovers` (`t7911-m6.diff:2077`)
- **Cause:** with `among` given, an end is skipped unless `turn_ways_reach` says one of the crossovers is near. That check covers about 450 m plus the platform, or as far as the line's own turn (`net/turn_end.rs:197-209`). `on_platform_alone` searches the whole round trip, so its route can use a crossover farther out, or one at the line's other end. The planner behind the offer can lay those (`turns.rs#lay_on_part`, `#lay_far_end`), and marks them as the game's own.
- **Player's path:** automatic crossovers off, and a Terminal whose last 450 m is full. Click another platform and accept a crossover laid 600 m out. Leave Edit stops: the cleanup at `crossovers.rs:1051` removes it. Come back and take the other platforms off: the game asks for it again.
- **Fix:** drop the `turn_ways_reach` test here. `lines_near` already limits the lines asked.
- **Certainty:** the wrong filter is certain. That a layout hits it is likely, not shown. The new test only has crossovers near the end.

**2. "No room for a turnback crossover" is shown for lines broken somewhere else.** `wasm/platforms.rs#platform_stop_in` (`t7911-m6.diff:1109-1113`)
- **Cause:** the comment says the line already runs to this end, but nothing checks it. A broken line can keep its stored route (`edit_table_tests.rs:726-727`), and `plan_click` only asks that the route isn't empty (`platforms.rs:1525`). The search then fails because of the break, `commit_order_body` returns `NoRoute` (line 1468), and this code turns that into "no room".
- **Player's path:** set a single track in the middle of a line one way, so the line breaks. In Edit stops, point at or click another platform at its Terminal. It says "No room for a turnback crossover at East.", but the fault is in the middle.
- **Fix:** give the new reason only where the line wasn't broken before the click.
- **Certainty:** certain in code with automatic crossovers off, and very likely with them on.

**3. Leaving Edit stops searches a route for every listed platform, even when nothing is unbuilt.** `wasm/crossovers.rs#finalize_line_crossovers` (`t7911-m6.diff:1071`)
- **Cause:** it calls `alone_crossovers(line, None)`, which has no filter. The result is then cut down to unbuilt automatic crossovers, usually none. The notes say it searches "only while an unused blueprint crossover near the end is left", which is true only of the other caller.
- **Player's path:** automatic crossovers off, a big network, all built, a line with six platforms at each end. Every exit from Edit stops runs 12 whole route searches with no time limit. So does a save made while editing (`clock.worker.ts:668`).
- **Fix:** collect the unbuilt automatic crossovers not already in `xos`, and skip the call where there are none.
- **Certainty:** certain. I didn't measure the time.

## Your questions

1. **The six points and (a) to (d)**

| Point | State |
|---|---|
| 1, slow wrong-way route | Fixed at the cause: the mark is now taken before the first `lit_turns` |
| 2, old saves | Fixed: `lit_turns` returns at once on a load repair |
| 3, leaving Edit stops | Fixed for crossovers near the end only (finding 1) |
| 4, hover cost | Fixed: a hover stops after one search. It can promise an offer where the click then finds no crossover that fits and just adds the platform. The notes admit the missing warning. |
| 5, `lay_used` | Fixed |
| 6, rows and changelog | Fixed. The `c185` clash is harmless, since the landing gives the item a new id. |
| (a) West's crossover | Laid and used, by the code and the builder's figures (724 s to 534 s) |
| (b) the two tests | The West crossovers are out of both |
| (c) the trip check | Added before Construct, against plain stations |
| (d) the click says why | Done, but finding 2 makes it say so wrongly elsewhere |

2. **`alone_crossovers`**
   - **Adding, taking off and undo:** I found no fault near one end. Each edit asks again from the network as it is.
   - **Leaving and returning:** finding 1.
   - **Two lines:** each nearby line is asked, so one line's exit keeps the other's crossovers, within the limit in finding 1.
   - **Construct:** constructing just the line doesn't include these crossovers (`links.rs:382`). They stay blueprint until the next exit from Edit stops, which then charges for them. The price is right, only late.
   - **Terminals at both ends:** each end is asked with the other end's platforms all free. Bringing both down to one platform can still ask for another crossover. That is an offer, not a refusal.
   - **Cost:** in the cleanup, one search per listed platform, for lines within 2 km, only while a crossover is still unclaimed. On exit, finding 3.
3. **The new reason:** not true in every case (finding 2). For a running line whose remaining platform lacks a crossover, it is right.
4. **`lay_used`:** I found no case where it refuses or keeps too much. It counts only platforms still in the list that worked after the first laying. On a refusal the first laying goes back as it was.
5. **Tests:** nothing weakened.
   - `light_all_ends` now accepts only the no-room refusal.
   - `light_all_ends_bare` does what `light_all_ends` did before this landing.
   - `t7226` lost its own `#[test]` but still runs from inside `t7227_one_drawn_leg_gets_its_x`, so an earlier failure there hides it.
   - The changed count (0 to 1) is the one the track lead approved.
6. **Anything new broken:** nothing found for built track, undo or old saves. For money, only the late charge under Construct.

**Simpler model: on the edge.** `alone_crossovers` works out again, by route search, something the player already decided by accepting the offer. With automatic crossovers off, accepted mid-run crossovers are already treated as the player's own and never cleaned up (`crossovers.rs:988-991`). Doing the same for these would remove the function, and findings 1 and 3 with it. The cost is that they would wait for Construct instead of being built on leaving Edit stops, and would stay when the platform is taken off. That changes what the player sees, so it is the track lead's call, and I don't fail the landing on it.

VERDICT: FIX 3
