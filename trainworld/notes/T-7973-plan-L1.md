# T-7973: pointing at a platform is quick

Calls made mid-build, 2026-12-26 (orchestrator): "goes nowhere" is kept as the line with the stop in each place, since filling the places in was about 30 G of 9506's 104. `stop_pick` takes `platform`, and a platform skips the station's `cut_off`, which its own already answers. `try_places` copies the hover's memory for waypoints too. The changelog line says "another platform of the same station", because the first pointing is as slow as before. Landing 1 leaves the goal open: landing 2 is notes/T-7973-plan-L2.md.

Track lead, 12-26, from the code in tree t7778 (T-7778 in) and counts on its WASM. **Landing 1** below can be built as soon as T-7778 is on master: Claude Opus, about 90 min, half of it the reading in section 4. Landing 2 gets its plan from that reading. Nothing here touches T-7959's files.

## 1. What the counts say

Billions of WASM instructions, Auto-build off, one platform at a time (`artifacts/trainworld/scratch/shorelead/t7973/tree.mjs`: prints every search over 0.5 G as a tree).

| Pointing at | All | Pick the station's place | Price the platform | Trial build |
|---|---|---|---|---|
| big save, line 28 at 573, each of two platforms | 339 | 286 | 50 | 1 |
| Boston, line 52 at 9506, each of two | 104 | 48 | 53 | 4 |
| Boston, line 60 at 5515, platform 0:3 | 158 | 47 | 37 | 68 |
| the same, platform 1:0 | 300 | 47 | 74 | 174 |

"Every place is priced" is true of the first two only, and they are **two different faults**:

- **A. No place works, and each one is searched to its end** (573, 9506). Without a place that works there is never a trip to beat, so no search stops early. 573: 100 places, two to four searches each, 0.5 to 4.5 G a search. `cut_off` (T-7778) says "there may be a way", since trains can get in from some stop and out to some stop. Both lines run today and neither is broken.
  - 9506: a line of only two stops, 9506 and one of line 52's own, has no route for any of the 11 tried.
  - 573: such a two-stop line has a route for each of the 12 tried, a very long one (about 500 pieces, line 28 has 71). Line 28 is a loop.
- **B. A place works, over a new crossover, and each search for one is dear** (5515). Only 4 places are priced before the rest are ruled out, but a search with new crossovers is 8 to 25 G. The trial build then searches the same again: 12.85 twice and 12.77 on 0:3, 25 four times on 1:0. That part is T-7969's and T-7970's.

**C. And one fault in all of them: the first column is worked out again for every platform.** It asks where the *station* goes, so it is the same for each of its platforms, and the station's own hover has asked it already and kept the answer (`stop_memo.pick`, `best_runs`). `plan_click` doesn't look there.

## 2. The rule

**Where a station goes on a line is worked out once, by whichever hover or click asks first, and kept until something changes.** "It goes nowhere" is kept the same way.

## 3. Landing 1

1. In `stop_places.rs`, the part of `best_runs` that prices and keeps (`price`, the key, `stop_memo.pick`) becomes one function that gives the kept or fresh `StopPick`. `best_runs` and `plan_click`'s step 3 both call it; `plan_click` no longer builds and prices `StopPlaces` on its own for this.
   - `plan_click` needs the routed line where the winner runs on existing track (`ld` in its `quickest(..)` call, for the order after a loop is split): read it from the pick's `route` where `price.on_track`. If that isn't the same line, keep it on `StopPick`.
   - **A pick with `retried` set isn't the station's quickest place** (a click replaced it with one that could be built). `plan_click` takes only one that isn't, and works it out afresh otherwise, without overwriting the kept one.
   - The guards of `best_runs` stay: only with nothing tried yet and the line as stored. The kept answer is dropped where it is today (`kept.rs`, `load.rs`); add no new place.
2. `plan_click` asks `cut_off` for the pinned stop before it, as T-7778 left it. The station's own `cut_off` is part of the kept answer.
3. The check mode (`Bound::Check`) compares the kept pick with a fresh one, as `best_runs` does now; it moves into the shared function.

Same answers everywhere. By the counts, after the station has been pointed at: 573 339 to about 52 G, 9506 104 to 57, 5515 158 to 111 and 300 to 253. The station's own hover isn't quicker yet.

## 4. The reading (same builder, after landing 1 is written; prints only, taken out again)

For 573 on line 28 and 9506 on line 52, for **every** place, pinned ones too, one line each:

1. The floor `price_slots` sorts by.
2. For each search (`route_base`, `propose_cycle_under`): open line or loop, which lap, circle or balloon; how it ended (nothing left to try, the label cap `CYCLE_SETTLE_MAX`, or `ub`); labels held; and `reached`, the last stop it got to, against the stop before and after the new one.
3. Where a search did find a trip that was then refused: by what (`lap_kind`, `lap 1 == lap 0`, `on_track_ok`, `new_dup_refused`, `passes`).

And for 5515: for the second and later `propose_cycle_under`, whether its first pass over built track (which has no limit, by its comment) went past the limit it was given, and by how much work.

Send that table to the track lead, in `notes/T-7973.md`. **Don't fix anything from it.** What I will decide from it:

- If all places fail at the new station itself, the question is asked once: from any stop, into the station, **and on from the way the train then stands**, to any stop. `cut_off` asks the two halves apart, so a train may "arrive" on one track and "leave" from another.
- If they fail at different stops, the ways in and out are found once for the station, and only places between two stops that have them are priced.
- If they end at the cap, the search is too wide there, and neither question helps.
- If the unlimited first pass is what costs on 5515, it gets the limit, and the full pass only where one over unbuilt track would win.

No rule that stops after a number of places: it would refuse a click that works today, and nothing on screen would say why.

## 5. Tests and done

- `stop_edit_tests.rs`, beside the tests that read `stop_memo`: point at a station, then each of its platforms, with the searches counted (`SEARCH_COUNTS`): the platforms ask for no place again. Click the second platform: same line as with nothing kept. Once with a station that has no place. Once after a click whose first place couldn't be built.
- `agent_cargo.py test --full`. No expected result changes; one that does is a stop.
- `tree.mjs` on the four hovers above after a station hover, tree against master: same answers, the first column gone. `edit-work.mjs` on both saves, no step over 5% more.
- Typecheck; no app change, so no game run.
- Changelog: "pointing at a station's platforms is faster on big saves", `--area performance`.

## Production files

- `trainworld/sim/src/track/wasm/stop_places.rs#best_runs#StopPlaces`
- `trainworld/sim/src/track/wasm/platforms.rs#plan_click#StopPick`
- `trainworld/sim/src/track/world.rs#StopMemo`
- `trainworld/sim/src/track/wasm/stop_edit_tests.rs`
- `trainworld/docs/track-and-service.md`, only if it says what a hover keeps

## Fixes from the check (T-7973-check.md, 12-26; they win over the text above)

1. **Whether the kept answer has a route is kept on its own**, not read off `price.on_track`: that one is false for a route on existing track whose cost runs past the stop, while the line kept with it is still the routed one. Keep a flag, or the routed line itself, in `StopPick`.
2. **The new cases extend an existing test of the hover's memory** (`t6972_accepted_click_after_hover_replays_its_op` or `t6972_refused_click_after_hover_skips_search`); no new test name, so the count of unnamed track tests stays.
3. **Commands:** build the tree's WASM (`venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`) before `tree.mjs` and `edit-work.mjs`. `WHAT=hover,point` before `node` is refused to you: make a small copy of `tree.mjs` in your scratch folder that takes `hover` as an argument. Give master's WASM by its full path.
4. The prints of section 4 come out before the last WASM build, the full tests and both counts.
