# T-7453: Warsaw's gap where a double meets its singles

Planned together with T-7451 (notes/T-7451-plan.md) and T-7452 (section 5). Check: notes/T-7453-check.md.

## 1. Causes

**T-7453, Warsaw's red banner: the gap is real on screen.**
- The check already measures the new drawing. `drawnJoins.ts:82-114` (`drawnEnd`) uses `placeAt`, the share and the spread `* (1 - share)`, as the shader does (`rendererShaders.ts:304-361`). The word "banded" in the message is fixed text.
- 27.09 px at 7.73 px per metre is 3.5 m, half of a 7 m wide double. `PAIR_COVER_M` is 7 m (`params.rs:61`), where `pair_crossings` (`polylines.rs:641`) cuts a double into two singles. Its stroke ends in the middle and each single starts 3.5 m to the side.
- `find_joints` (`near.rs:241`) only joins ends within `JOINT_M`, 3 m (`mod.rs:31`). These ends therefore share no place, share or ease. This is proven from code and arithmetic.
- Guess: the double there is narrowed to one slot (share 1) by a line beside it. That fits the 27 px, but I have no printed share.
- Possible second hole: at ordinary 2 m joints, `ease_left` (`slots.rs:38`) moves the single back to its own rail while ignoring how narrow the double is. That would leave about 15 px in Warsaw at zoom 18.5. **Against it:** T-7373's New York run showed no banner. Step 1 of A settles it.
- Tests miss both holes because `wider_px` (`places_tests.rs:1536`) lets ends be as far apart as they are on the ground.

**T-7451, Hoboken: proven, printed on master in notes/T-7375.md.**
- Line 31 is one chain that loops at the terminal and comes back 17-20 px beside itself.
- `add_run` (`bundle.rs:1689-1708`) keeps a chain's nearest hit, and others only within 1.5 px. No bundle owns the return leg for about 280 m, so it is drawn on its own track under a 13-line bundle.

**T-7452, Douglaston and Radburn: proven by arithmetic. The bundle is caught halfway through opening.**
- Lines change from slots to their own tracks over 0.2 of a zoom (`HALF_SWAP`, `table.rs:26`). The saved picture at 16.5 falls inside that change at both places.
- In the slot order, line 62 (Douglaston) and line 102 (Radburn) are on the far side of two lines from their own tracks, so they pass over them as the bundle opens.
- A mix of 35% slots and 65% own tracks gives all four Douglaston positions within about 0.2 px. About 24.5% slots gives all three at Radburn.

| Douglaston line | 62 | 63 | 64 | 61 |
|---|---|---|---|---|
| Slots, px | 8.1 | -5.6 | 1.3 | 15.0 |
| Own tracks, px | -5.4 | 1.4 | 8.3 | 15.1 |
| Drawn, px | -0.90 | -1.03 | 5.89 | 15.02 |

- The other hidden spots at 16.5 (Broadway 22/30, 16/18, 50/51) are probably the same. That is a guess.

## 2. Landing A: T-7453

**Rule: where a line's double and single meet, both are drawn from one place, and the single stays as near the middle as the double is narrow.**

Simplest model: one definition of "these ends meet", using the double's stored rail gap. No repair stage.

1. Print Warsaw's 22 places: ground distance (3.5 m, 2 m, other), both shares, and whether the ends share a joint. **Stop and report** if any are neither 3.5 m nor 2 m.
2. `near.rs`, `find_joints`: a single's end also meets a double's end when it lies within half that double's rail gap there, plus a small tolerance. The gap is the lane column already read in `from_polylines`. Widen the search radius at line 231 to match. Leave `JOINT_M` alone, since `table.rs:176` uses it for something else.
3. Print the 22 again. If any gap is left, do step 4. If none is, skip it.
4. `table.rs`, `lift_px` (364) and its callers in `moves` (533) and `row` (746): the part of the ease kept becomes `1 - growth * (1 - share)`, using the share at that key. At share 0 this is today's rule. Do it without changing `slots.rs`.

**Test that fails first** (`places_tests.rs`): line 1 is a 7 m double that splits into singles 3.5 m either side, with line 2 on the same tracks. At every key zoom, the drawn gap minus half the double's drawn width stays under the check's own limit. Add a 4 m double if step 4 is needed. Make the real-save joint test measure the same gap.

**Must pass unchanged:** `places_table_eases_a_single_onto_a_double_until_its_rails_part`.

**Done when:** the Warsaw save (`artifacts/trainworld/scratch/t7428/her-warsaw-day382-2026-12-20.save`) opens with `?places=1&invariants=1` and no banner.

**Main risk:** with step 4, a single held nearer the middle may touch a neighbour near the joint. The overlap test catches it.

**Order:** after T-7374, which edits the same files. It can go beside T-7437 while it stays out of `slots.rs`; the only shared code file is then `places_tests.rs`, and the second to land rebases. If `slots.rs` must change, it waits for T-7437.

**Estimate:** about 60 minutes, Opus (T-7371, T-7373 and T-7372 took 47, 59 and 75).

### Production files (landing A)
- `trainworld/sim/src/track/places/near.rs#find_joints`
- `trainworld/sim/src/track/places/table.rs#lift_px`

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

## 5. Not worth doing: T-7452
- It shows only if you stop inside a 0.2 zoom step. All hidden track at 16.5 is 3.3 km, against 1,049 km in today's drawing. The build plan already accepts it.
- Changing the slot order to avoid it is what tangled Woodside in the stopped T-7437 build (crossings 261 to 401). T-7437 won't fix it either: these tracks are 8 m and 5.7 m apart, past its 5.5 m limit.
- **Before closing:** run the copied `count.mjs` on the saved strokes at 16.2 to 16.8 in steps of 0.1. Both places should clear within about 0.2 of a zoom. If either stays hidden, my cause is wrong and the task stays open.

**Counted 12-22** on the saved New York strokes, 16.2 to 16.8 in steps of 0.1 (scratch/orchestrator/t7452): Douglaston's line 62 is hidden at 16.5 and not at 16.4 or 16.6; Radburn's 101 and 102 only at 16.4 and 16.5. So the cause holds. Other places pass through the same moment at other zooms: hidden length is 2 to 19 km (18.9 at 16.4, two lines in New Jersey for 7 km each), never the same place for more than about 0.2 of a zoom. T-7452 closed as accepted.

## The orchestrator's calls, 12-22 (after the check; these win)
- **Counting:** copy `count.mjs`, `grab.mjs`, `places.json` and the `names-*.json` from `artifacts/trainworld/scratch/t7437b/` into your own scratch folder with `worker_copy.py`. `grab.mjs` before and after on New York and Warsaw (four short game loads) is allowed on top of the one game run.
- **The failing test:** if it doesn't fail in two runs, stop and report the shape you need.
- `pt_col_lane` holds the gap divided by `TRACK_PITCH_M`: half the rail gap in metres is `0.5 * lane * TRACK_PITCH_M`. If the gap is kept per end of a stroke, swap the ends where `canonicalize_dir` flips it.
- Step 4, if needed: in `moves` the share is worked out after `lift_px` is called today, so take it first; in `row` the stored share is scaled by `SCALE`.
- Starts after T-7374.

VERDICT: simplest

**After step 1 (orchestrator, 12-22 13:48):** Warsaw's gaps are all half the double's own rail gap: 60 at 3.5 m, 14 at 2 m, 2 at 3.00 m, 2 at 2.15 m. The rule covers all four. Step 4 is built as `1 - (1 - ease_left) * (1 - share)`, and step 2's tolerance is 0.1 m.
