**T-7193, third review: the test is right and the code is wrong. Three fixes.** I only read the code and ran nothing. Paths are under `.tw-trees/t7193/trainworld/sim/src/track/`.

## Why the planned station moves the express

1. **The branch at 2,000 m** only marks a planned joint on the built piece (`Cut::Plan`, `wasm/draw.rs:133`). Nothing is renumbered, so the express stays.
2. **The station at 4,000 m** goes on the same built piece. A new station on a piece with a planned joint makes that joint a real cut (`world/ops.rs:622-633`, `:643-646`). Half the built piece gets a new id. No track changes.
3. **The express's route is renamed to match**, by `Op::CarryLine` (`world/ops.rs:85`), which means "runs where it did, under other piece numbers" (`world.rs:64-66`).
4. **That op is kept out of `route_lines`** (`world/ops.rs:778`, `:814`), **but not out of `backs`**. The stored return now names the new piece, so `net/edit.rs:608` lists the line there.
5. **`passing_stations_touched` accepts either list** (`passing.rs:180`). It then compares old and new routes with cut *parts* removed but not *piece ids* (`:152-156`, `:182-184`). They differ, so the express counts as rerouted.
6. **Every built passing station on its route is sorted** (`:191-202`), including the middle one.

**Did the removed local matter?** Yes.
- The local had pushed the express inside. Deleting a line deliberately starts no sort, so `[2, 1]` was a leftover.
- The next sort finds the express alone. A lone stop takes the passing track (`:276`, `:283`), which gives `[3, 0]`.
- `outer_plat_ops` is correct. Only the trigger is wrong.

**The rule:** sort a running line only when a built line's stops, platform choices, route or train type change, when a line starts running, or when built track or platforms at the station change. New ids are never a change. Planning never sorts. The test asserts this, so leave its expectation alone.

## Fixes, worst first

**1. A renamed route counts as a changed one (the failing test).**
- **Where:** `world/ops.rs:778` and `:814`.
- **Fix:** for `CarryLine`, note the length of `touch.backs` as well as `route_lines`, and cut both back afterwards.
- **Why it is safe:** the line stays in `touch.lines`, which the broken-line check (`net/derive.rs:351`) and the service rebuild (`world/history.rs:1784`) both read. The one reader that changes is `named` (`history.rs:1673`). A renamed two-way line can now be left alone there, as T-7517 intended, and `test_left_alone` guards that.
- **Also covers joins.** When two built pieces become one, ids, track keys and directions can all change. Mapping cut ids back in `passing.rs` (`cut_roots`) would fix this test but miss joins.

**2. The track and station half of the trigger has the same fault, and is too broad.**
- **Forced cuts (`passing.rs:148`, `:175-178`):** both halves of a forced cut land in `built_edges`, and the joint lands in `built_nodes`.
  - Player's case: a four-track line fed by double track, with a planned crossover on the station's own piece. Placing a planned station on that piece sorts the built station there, even after fix 1.
  - I am less sure of this case than of fix 1. A planned ordinary branch there seems to make the station stop counting as passing, which hides the fault.
- **Station comparison (`:170-171`):** it includes `upgrades`, platform length, and each platform's piece and position.
  - Buying park and ride at the middle station would therefore move the lone express.
  - A cut or join that renames the station's piece would too.
- **Fix:**
  - In `apply_host_edit`, note the built pieces and nodes before the forced cuts at `world/ops.rs:643`. Pass on only those, plus the new half of any piece already listed.
  - At `passing.rs:170`, compare only `built`, `one`, and each laid platform's track key and face.
- **Test:** repeat the planned-station step on a four-track piece with a planned crossover, and buy park and ride at the middle station.

**3. Changing a line to Fast trains does not sort it.**
- **Where:** `passing.rs:182-184` compares stops, platform choices and routes, not the train type. The ranking uses the type (`:268`).
- **Player's case:** two lines within 10% of each other in stops per km share a passing station. One is switched to Fast trains. It should now have the inner track, but nothing moves until some later edit.
- **Fix:** comes free with the list version below, because `same_route` includes the type (`net.rs:721-724`).
- **Test:** two equal lines, switch one to Fast trains, check both platforms.

## The builder's idea: use the edit's own lists

**Right for lines, and the cleaner fix. Not enough for stations.**
- **Lines:** after fix 1 the set is `route_lines` + `backs` + newly running lines. The `RestoreLine` arm and the `tracks` helper go (`passing.rs:151-156`, `:179-187`). That fixes 1 and 3 together, so do it now, not as a follow-up.
- **One side effect:** `same_route` also includes the speed limit and one-way setting, so changing those sorts the line too. I would accept that, since it is an edit to a running line.
- **Stations:** `built_nodes` also fires on a rename or fare change (`net/stations.rs:29-34`), so the list alone would break the rename step of this test. Keep the small station comparison, narrowed as in fix 2.
- **Without fix 1 the idea fails the same way**, because `backs` is the list that is wrong.

## Rest of the diff

- **Saves opened twice: holds.** The sort runs only below level 132, after `light_old_ends` (`wasm/saves.rs:388-394`). Edits during a load don't sort (`passing.rs:146`). 132 is still right against master today (59 + 72 files + this one). Landing must recheck it.
- **Terminal lists and pins: hold.** Only stops that are `Auto` with no list move (`passing.rs:324`).
- **Waypoints: hold.** Only the stop on the waypoint's own track is held back. The line's other stops still move, and a partial result is kept.
- **Undo and redo: hold.** The move is folded into the stored inverse (`reroute.rs:289-291`), and undo never sorts.
- **Construct: holds.** Newly running lines are found through `frozen.built` (`reroute.rs:279`). The docs now say that Ctrl+Z can't take that move back.
- **Work per edit, 6,000 stations:** no step scans every station.
  - A line edit reads its own route once, the lines at the passing stations on it, and all stored returns once.
  - The square growth in `through_places` is gone.
  - What remains is lines × passing stations × stops per line (`passing.rs:258`). On a long four-track trunk every station counts as passing, and previews pay it too.
  - By reading I see no blocker, but both `edit-work` counts must run before landing.
  - Today every planned station that forces a cut under a trunk sorts all its lines. Fix 1 removes that.

## Tests

- **Would fail without the change:** both drawing orders, one-way legs, load below the level, the waypoint case, fast here and slow there, the 10% band.
- **Passes on master too:** the old Terminal case. It guards the load order added in the first review, so keep it.
- **Not yet run past the failure:** pin and preview, waypoint, mixed ranking, 10% band, all lines turning, old Terminal. I found no wrong expectation in them, but a pass is still unproven.
- **Missing:** the tests named in fixes 2 and 3. For fix 1, also add a two-way line to `a_renamed_line_is_not_rerouted` (`world_tests.rs:226`) and assert that `backs` is empty after the split.

**Simplicity:** the model is right: one owner, with the result stored in the stop. The extra complexity was in working out again what the edit had already recorded, and fixes 1 and 3 remove most of it.

VERDICT: FIX 3
