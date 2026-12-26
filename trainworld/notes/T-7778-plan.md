# T-7778: a platform click for a stop is quick

Written 2026-12-26 by the track lead, from the code on master b075429d7 and `net/cut_off.rs` in tree t7777c. T-7778-check.md's four fixes are in. One landing, Claude Opus, about 60 min. **After T-7777 landing 2** (makes `cut_off`). It shares no function with T-7727 landing 2.

## Worth it on its own beside T-7805: yes

Both ask `cut_off` before pricing, but at two places in two files: T-7805 for a waypoint's track (`wasm/vias.rs` `via_slot`), this one for a platform (`wasm/platforms.rs` `plan_click`). Whichever lands second takes the other's way of naming where a train starts.
What a player sees: clicking a platform circle of a station the line doesn't stop at yet, on a long line, holds the game for 20 s to over a minute, and the answer is that trains can't get there. Not only on the biggest save: Connor's Boston, 45 stops, does it too.

## Cause, read

`plan_click`, step 3 (a normal line, a station not on it):
1. It finds the quickest place for the station served freely (`places.choose`), then pins the clicked platform there and prices those runs. Quick since T-7724.
2. Where that gives nothing, it pins the platform at **every** place and prices them all together (`places.all().flat_map(pinned)`, `quickest`). Every place is filled in, each gives two lines, and where none works there is never a best trip to stop at, so every one is searched to its end.

Step 2 is needed: the platform can work in another place. But it runs in two cases where nothing can work:

| Case | Example | Counted |
|---|---|---|
| **A. Trains can't get to the station at all** | big save, line 28 at 621, Auto-build off | 1,134 G for a click on each side, about 1,000 searches a click (12-25). T-7777 landing 2 made its hover 0.70 G; `choose` says no at once, and step 2 then prices everything all the same |
| **B. They can, but not onto the clicked platform** | Connor's Boston, line 50 at 4991, a one-way station | 220 G, 256 searches, about 20 s for the one click on side 1, Auto-build on or off (12-26, tree t7777c's build, and 8800's for the time). The stop goes in and the line has no route. Side 0, Auto-build off, has a route and takes 0.3 s |

`quickest` also serves the two other shapes of the same click, a loop or exact line (`ring.insertions`) and the inserts further down (`run_inserts`), with the same fault.

## The rule

**No place is priced for a clicked platform that trains can't come to from any stop of the line, or can't go on from to any. The answers don't change.**

## The change (paths under `trainworld/sim/src/track/`)

1. `net/cut_off.rs` `cut_off` takes the stop as a `RunStop`: with `Pin::Pinned`, a train stops there only by an arrival that serves that side and place, else by any arrival, as now. The test for one arrival is `stand_at`, which the search's `Pass::stops` asks too. Don't call `Pass::stops` itself: a `Pass::bare` has no `plats`, so it panics for a stop that isn't pinned.
   It must keep erring towards "there may be a way":
   - **arriving**: an arrival that serves the pinned platform, or, with new crossovers, any arrival from which `into_cands` could cross in behind it. `into_cands` needs only the stop's `stand` from its layer, so split off a helper that takes the `stand`. Don't count every arrival at the station instead: case B would then never be proved;
   - **leaving**: from those arrivals, and, with new crossovers, from every entry leaving the station (a train that crossed in behind a platform leaves without having arrived on the track it leaves on), as today.
   `StopPlaces::choose` passes the free stop: same answers and work as before.
2. `plan_click`: `quickest` asks it once, before anything is filled in, for `new_stop`. `with` is the new crossovers of `StopPlaces::choose`, since the pricing may offer them with Auto-build off too. Where the answer is no, it goes straight to what it does today when nothing has a route: `nearest_runs` over the same candidates, and only when `left_out` is empty.
   For that, the four callers (`ring.insertions`, step 3, `pair_cands`, `run_inserts`) hand `quickest` a way to make the candidates, not the finished list. Step 3's own search (`unpassed_one_way_places`, `choose`) comes after the question, and its call of `quickest` gets that answer and doesn't ask again: once a click.
3. `nearest_runs` sorts every candidate by straight-line length and tries them in turn, so it still needs the places filled in. **Count what is left after 1 and 2**, then stop there if the goal is met. If filling in is most of it: work out each candidate's exact key first, then fill in one at a time. The key isn't the stop order's length: an inside place takes the stop out of the other run, an end place keeps it in both, and the line may have one-way stops already. Under `Bound::Check`, assert that the pick equals `nearest_runs`' over all filled-in candidates, ties too.

No strings, no rule rows, nothing a player reads. About 40 lines in, 15 out.

## Not in it

- A platform that can be reached, but only at a slow place: step 2 still prices the places, with floors that end the search, as today.
- **Laying a crossover, a slowness of its own (found here 12-26):** with Auto-build on, a click on 4991's good side takes 22 s too (227 G, 89 searches). By a profile, nearly all of it is in the commit, not in picking the place: `run_line_turnbacks_kind` -> `lay_line` -> `lay_input`, about half in searches for the next crossover and half in working the network out again after each one. One crossover is left at the end. The same for the station itself, not only its platforms. Needs its own task and a trace.
- `unpassed_one_way_places`, exact lines' own order search (`order_table.rs`) and `click_visit`.

## Production files

- trainworld/sim/src/track/net/cut_off.rs#cut_off#gets_to
- trainworld/sim/src/track/wasm/stop_places.rs#choose
- trainworld/sim/src/track/wasm/platforms.rs#plan_click#best_or_nearest#nearest_runs
- trainworld/sim/src/track/wasm/stop_edit_tests.rs#t7618_a_bound_drops_no_winner
- trainworld/changelog/next.json

## Checks

- **First, before coding**, on the tree's own WASM: `node artifacts/trainworld/scratch/t7727/many.mjs connor 50:4991p1 trainworld/app/src/wasm/track`, and `big` with `28:621p0` and `28:621p1` (it needs a build with function names, as a tree's is; 8800's has none). Each takes a few minutes: run two at a time, in the background. Run it from your tree's root with the build's relative path, `trainworld/app/src/wasm/track`. No timed runs.
- `Bound::Check` prices the candidates where `cut_off` says no and asserts that none has a route, as `choose` does. That covers every platform click in the suite.
- `t7618_a_bound_drops_no_winner` gains two clicks in scenes it has: a platform on track joined to nothing, and at a one-way station the side trains can't come in by. For both, no place is priced and the line is the one master commits.
- `agent_cargo.py test --full`, `track-rules.mjs`, `agent_cargo.py wasm`; then the three counts and `connor 50:4991p0` (8.4 G, has a route) again, with the same answers (`many.mjs` compares two builds when given both), `edit-work.mjs <tree> --saves typical`, then `--saves big`: no step does more work.
- Changelog, one item: `tools/changelog.py add "clicking a platform that trains can't reach no longer takes up to a minute on huge saves" --area performance --task T-7778` (check the area's name in `AREAS`).

**Done:** each of the three clicks takes at most 16 G (about 2 s), with the same answer, stops and route.
**Stop** if any answer changes, if a click that has a route does over 5% more work, or if `cut_off` can't prove case B: land A, and report which step on the way it takes for possible.
