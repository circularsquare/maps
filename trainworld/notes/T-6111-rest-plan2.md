# T-6111 rest plan 2: a split moves the centre line beside a narrowed corner (t6013, I3)

Written against master 08194fb60, read only; nothing run. Replaces T-6111-rest-plan.md's step 2 now that its step 1
(notes/T-6111.md, "Step 1 trace result") named candidate C. Paths are under `trainworld/sim/src/track/` unless they
start with `trainworld/`.

## What is known (the trace)
- t6013's dry platform click lays a crossover on piece 4: `Split(4, 20.1)` then `Split(14, 58.1)`. Piece 4 is
  end A, corner v1 (auto radius, fitted 1337.158 m), corner v2 (set 199.92 m), end B. v2's tangent does not fit
  in the leg it shares with v1, so `geom::fit_capped` (T-1895) narrows v2 to what v1 leaves: v2 is in `Fit::clamped`
  and is drawn tighter than its stored 199.92.
- `Network::split_plan_in` (net/paths.rs) cuts inside v1's arc. The new PI pi2 gets a set radius (the arc's). The
  `freeze` closure then stores the fitted radius only on a neighbour whose stored radius is 0 (auto), so v2 keeps
  199.92. Now both corners on that leg are set, `fit_capped` shares the leg between them in proportion to their
  unnarrowed tangents, both move, and the T-622 loop shrinks both by 0.05% a round for 10 rounds. Over the two
  splits v1's arc goes 1337 -> 1261 m and the centre line on part 15 moves 27.2 cm.
- `split_plan` is what `Op::Split` (world/ops.rs) applies, so real crossover edits move the rail too, not only
  previews. Candidates A (stale copy) and B (`end_ops`) are ruled out by the trace (no eases, no own offsets,
  ways kept, `Laid` only on the singles).

## Simplest model and invariant
- **Invariant (I3; track-rules R3, R7): splitting a piece never moves its centre line.** Each part, fitted alone,
  draws exactly the stretch of the whole piece it covers (to the millimetre grid).
- **One rule for radii, already used by joins:** a corner whose radius a re-fit of the part would change is stored
  at the radius the whole piece was fitted at. `world/join.rs concat_part_pis` already does this for joins ("freezing
  any corner radius that re-fitting would shift": compare the new fit with the wanted fitted radius, store the
  wanted one where they differ, auto or set alike). The split's `freeze` is a narrower copy of the same idea that
  skips set corners, which is the bug. Fix: one helper owns the rule, both split and join call it, `freeze` goes.
- The helper repeats fit-and-store until no corner changes (at most one round per corner): storing a narrowed
  corner's fitted radius can change the proportional share of a set corner on its other leg, so one pass is not
  always enough. Corners whose fit does not move keep what they store (an auto corner far from the cut stays auto;
  an unnarrowed set corner keeps the player's figure).
- **Why nothing simpler works:** loosening I3 hides a real move (R3). Freezing every corner of the piece turns far
  auto corners into set ones for no reason. Changing `fit_capped`'s sharing rule changes every narrowed pair in
  every save. Special-casing "clamped neighbour" in `freeze` is the second branch of a rule join already states once.

## Steps
1. **Shared rule.** Move `concat_part_pis`'s freeze loop into one `Network` method in net/paths.rs (call it
   `keep_radii`: vertex list plus each corner's wanted radius, returns after the fixed point above). Keep join's
   tolerance (a radius off by more than 1 cm counts as moved) and `quant` for the stored figure.
   `concat_part_pis` calls it; its behaviour changes only where one pass left a share moved.
2. **Split.** In `split_plan_in`, drop `freeze`; after p1 and p2 are built (both branches), call `keep_radii` on
   each part with wanted radii taken from the whole piece's fit `f.radius` mapped to the part's indices (pi1 and pi2
   want their own new radius; the node marker and ends want 0). Same place the `freeze` calls were, before the T-622
   loop and the ramp splices. Leave the T-622 loop and `hold_ramps` as they are. Update `split_plan`'s doc comment:
   every kept corner keeps the radius it is fitted at, not only the neighbours.
3. **Tests.** Un-ignore t6013 (done test). Add one focused test beside `split_keeps_geometry_and_times_and_undoes_exactly`
   in track/tests.rs, `t6111_a_split_beside_a_narrowed_corner_keeps_the_centre_line`: piece 4's shape from the trace
   (end (3400, 200), auto corner (3518.69, 270.138), set corner (3900, 400) r 199.92, end (3900, 0)); the set corner
   is in `fit(...).clamped` before; split inside the auto arc at 20.1 m, then the second part at 58.1 m, then once on
   the straight beside the narrowed corner (the `freeze` call in the straight branch). After each split, 60 centre
   line samples of the original lie within 1 mm of the parts (sampled as the existing test does) and undo restores
   the piece exactly.
4. Docs: R7's row in docs/track-rules.md says a split also keeps the centre line, names `net/paths.rs split_plan`
   as owner and the new test. No new rule.

Stop rule: before step 2, run the new test on the unfixed code: it must fail (master moves the line by centimetres).
After the fix, if it fails above 1 mm but under I3's 1 cm (`RAIL_KEPT_M`), stop and report the figure and which
corner moved; do not loosen it. Any other test newly failing on I3, or a split/join test comparing stored `pis`
(`offset_tests` `t5418_split_join_never_moves_rails`, `t5427_eased_split_then_join_is_the_piece`): stop at the
first and report test, expected, got.

## Readers (grep, master 08194fb60)
| Thing | Readers | Owner |
|---|---|---|
| `split_plan_in` | net/paths.rs:500 (`split_plan`), :567 (recursion via `split_plan`) | net/paths.rs |
| `split_plan` | world/ops.rs:804 (`Op::Split`, the real edit); wasm/crossovers.rs:696, :777, :914, :1296; wasm/draw.rs:47, :52, :90; wasm/edits.rs:445; wasm/flyover.rs:710; wasm/links.rs:1372, :1384; tests: derived_tests.rs:62, :300, :360; derived_route_tests.rs:299, :394; wasm/tests/stroke_tests.rs:128 | net/paths.rs |
| `freeze` (closure) | net/paths.rs:527 (def), :576, :577, :596, :599 | split_plan_in (deleted) |
| `concat_part_pis` | world/join.rs:77 (`joined_pis`); wasm/crossovers.rs:1162; wasm/route.rs:977; import wasm.rs:26 | world/join.rs (rule moves to net/paths.rs) |
| `fit_capped` (not edited) | geom.rs:274 (`fit_in`), :428 (`fit_min`), :451 (`design_radii`); trace.rs:137, :277, :334; wasm/beside.rs:110; wasm/flyover.rs:216; wasm/stroke.rs:623 | geom.rs |
| `Fit::clamped` | geom.rs:362 (set); net/paths.rs:637 (T-622 loop) | geom.rs |
| I3 | invariants.rs `rails_kept` (`RAIL_KEPT_M` 0.01) | invariants.rs |

## Deletes
- The `freeze` closure and its four calls in `split_plan_in`.
- The freeze loop body in `concat_part_pis` (moved into the shared helper).
- `#[ignore = "crossover preview moves piece 4 track 0 rail 27.2 cm (I3)"]` on t6013 (wasm/exact_tests.rs).

## What the player will see
Laying a crossover, a station, a junction or anything else that cuts a curved piece no longer shifts the track
beside it sideways, by up to about a quarter metre, where a corner set by the player is tighter than its stored
radius because its legs are short. The preview and the built track already agreed (both moved); now neither moves.
A corner like that now stores the radius it is drawn at. Real edits moved rails, so one changelog item, area track,
`--fix`, note "fixes T-6111's left part": "Laying a crossover on a curve no longer shifts the track beside it". No
new player text.

## Edit time
No scan. `keep_radii` fits one part (a handful of vertices) once when nothing moves, a few times at most in a
chain; per split op, not per piece of the world. The T-622 loop already fits each part at least once.

## Derived state
None. It removes a mismatch: a narrowed corner's stored radius no longer disagrees with what is drawn once split.

## Production files
- trainworld/sim/src/track/net/paths.rs#split_plan#split_plan_in#keep_radii
- trainworld/sim/src/track/world/join.rs#concat_part_pis
- trainworld/sim/src/track/tests.rs#t6111_a_split_beside_a_narrowed_corner_keeps_the_centre_line
- trainworld/sim/src/track/wasm/exact_tests.rs#t6013_circle_on_turned_exact_line_picks_its_leg (un-ignore)
- trainworld/docs/track-rules.md (R7 row)

## Done command and tests
- Fixture: piece 4's shape from the trace, built with track/tests.rs `world()`, `node`, `edge` (as
  `crossings_flat_separated_or_invalid` and `split_keeps_geometry_and_times_and_undoes_exactly` do). t6013 keeps
  its own scene (`turn_tests::teardrop`).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6111_a_split_beside` (before and after the fix),
  then `t6013_circle_on_turned_exact_line_picks_its_leg`, `split_keeps_geometry`, `offset_tests`, `crossover_`,
  `invariants_tests`, `join`, then `agent_cargo.py test --full` (a split's radii move routes and lengths a hair:
  her 12-08 "Trip figures, sim" row).
- `node trainworld/checks/gates.mjs --change fix`.

## The loose-node test
`lane_preview_tests::t6111_loose_node_side_by_side_doubles_survive_reload` failing on `free(1900.0, 0.0)` is an old
note (T-6111 rerun 2), fixed in the same tree before landing: master's test draws from `free(2100.0, 0.0)` and
checks the two live pairs (landed in 309587ced). It passed in T-6111's last full run (1792 passed, only t6013
failed) and in the newest landing's (T-5834: 1802 passed, 0 failed, 20 ignored), both containing 309587ced. Not
run by this planner (no cargo). Nothing to do.

## Overlap with open trees
- t6070 (ends.rs, world/load.rs, save): no shared code file. Both touch docs/track-rules.md, different rows (R8
  there, R7 here): a one-line rebase at most.
- t6127 (wasm/turns.rs, net.rs `Issue`, app): no shared code file; it adds a track-rules row beside R63. Same note.

## Estimate and builder
About 50 min: helper and split change 15, focused test 10, runs and gates 25 (the `--full` run dominates). Similar
in size to the single-writer fixes T-6118 and T-6115. Builder: Gemini Neon (track work).

VERDICT: simplest. One rule (store the fitted radius of any corner a re-fit would move) already owned by joins,
now shared by splits; no special case, nothing derived, I3 untouched.
