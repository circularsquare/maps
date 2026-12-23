**Old plan, not to be built (12-23): its cause was already fixed by T-7478; see notes/T-7451.md.**

# T-7451: a line that loops back beside itself is two chains

Planned with T-7453 (notes/T-7453-plan.md), which lands first. Check: notes/T-7453-check.md, landing B.

## Cause
**T-7451, Hoboken: proven, printed on master in notes/T-7375.md.**
- Line 31 is one chain that loops at the terminal and comes back 17-20 px beside itself.
- `add_run` (`bundle.rs:1689-1708`) keeps a chain's nearest hit, and others only within 1.5 px. No bundle owns the return leg for about 280 m, so it is drawn on its own track under a 13-line bundle.


## 3. Landing B: T-7451

**Rule: a chain never runs back beside itself; a line that loops back is two chains that meet in the loop.**

Simplest model: bundles, ownership and the zoomed-in look already handle a line with two tracks, so they need no change. Keeping both hits in `add_run` is worse, because `own_look` groups by chain (`slots.rs:216-222`) and would pull the return leg onto the first.

1. Print line 31's strokes and joints at Hoboken. **Stop and report** if no joint lies inside the loop, since a stroke would then need splitting.
2. `near.rs`, `Tracks::from_polylines` (chains at 513-568): when a chain comes back beside an earlier part of itself, running the opposite way and within bundling distance, end it at the joint nearest the middle of the loop. Pick that joint by geometry, never by row order.
3. Keep the two ends in the same joint so no gap opens, and record the cut as a `Tie` so `strays` (`bundle.rs:1879`) knows about it.
4. List every chain cut in New York and Warsaw. **Stop** if ordinary curves or whole circle lines are cut.

**Test that fails first** (`places_tests.rs`): several parallel lines, plus one line whose single chain runs in, loops and returns 17-20 px away at zoom 15. The bundle owns the return leg, and nothing overlaps outside the loop. Shuffled and reversed rows give the same answer.

**Done when:** no part of line 31's return leg at Hoboken is without a bundle at zoom 15, shown in one picture.

**Order:** after A, since both edit `near.rs`. It can go beside T-7437.

**Estimate:** about 50 minutes, Opus.

### Production files (landing B)
- `trainworld/sim/src/track/places/near.rs#from_polylines`

## 4. Stop conditions for both
- Measure on the same tree just before the change, because T-7374, T-7375 and T-7437 move the numbers. Copy `count.mjs` to your own folder first: it overwrites its output.
- **Stop** if short crosses, hidden km or overlaps rise in New York or Warsaw at 13.4, 14.4, 15 or 16.5, or if Woodside or Jamaica looks worse.
- Last counts, for scale:

| | Short crosses | Hidden km |
|---|---|---|
| New York | 16 / 11 / 11 / 194 | 58 / 25 / 10 / 3 |
| Warsaw | 0 / 1 / 1 / 1 | 2.6 / 0.8 / 0.7 / 0 |

- Run `agent_cargo.py test places`, then these with `--ignored`: `places_real_save_settled_lines_dont_overlap`, `places_nyc_woodside_is_one_bundle_until_it_opens`, `places_nyc_table_closes_every_joint_and_eases_the_swap`, `places_warsaw_lone_line_stays_out_of_bundles`. Then the full suite, `wasm`, one game run and `gates.mjs --change fix`.
- Goals: A makes Lines 2 truer, B makes Lines 3 truer, and none gets less true.

## The orchestrator's calls, 12-22 (after the check; these win)
- **Counting:** copy `count.mjs`, `grab.mjs`, `places.json` and the `names-*.json` from `artifacts/trainworld/scratch/t7437b/` into your own scratch folder with `worker_copy.py`. `grab.mjs` before and after on New York and Warsaw (four short game loads) is allowed on top of the one game run.
- **The failing test:** if it doesn't fail in two runs, stop and report the shape you need.
- `add_run`'s 1.5 px filter is `SAME_TRACK_D_PX` in `bundle.rs`; look it up by name, the line numbers here are old.
- Starts after T-7453 (both edit `near.rs`).

VERDICT: simplest
