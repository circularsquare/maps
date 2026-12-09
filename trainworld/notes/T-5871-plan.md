I couldn't save the plan file because the Write tool is disabled in this session, so the whole plan is below.

# T-5871 plan: the outer-platform move reads runs the edit has settled

Written 12-09 against master cf64e4926. Paths are under `trainworld/sim/src/track/` unless they start with `docs/` or `notes/`. Nothing here was run.

## Context: most of T-5871 already landed with T-5675
T-5675's plan filed this task (notes/T-5675-plan.md:73-74). The landing, 12c10ae6b, then went further than that plan:
- **It added `Why::Settle` to the edit pass** (world/impact.rs:226-241, :266-270, :318-331). Every line with a stop at a station the edit touched is settled in the same edit.
  - Construct and every planned-track edit re-derive the piece, and the derive lists the stations on it (net/derive.rs:126-131).
  - So real edits already leave settled runs.
- **It deleted `line_places`**: there are no hits in sim/src.

What is left is one place that still settles a copy from the path: `outer_plat_ops` (passing.rs:352).
- **Two callers**: laying passing tracks (passing.rs:219-221) and Construct building planned ones (wasm/links.rs:224-230).
- **Both apply their batch raw**, without the edit pass, then read, then undo.
- **So it settles twice**: the reader settles a scratch copy of each stopping line's runs (passing.rs:403-414), and the writer settles again before writing (:459-462).
- **The quotes repeat it**: the same apply and undo runs inside the Build tab's Construct quote (wasm/money.rs:562) and the line panel's build cost (wasm.rs:655).

The task's Goal should be rewritten at launch: "After any platform edit, every reader of a line's platforms reads its stored runs, and the outer-platform move's own settles go."

## 1. Simplest model and invariant
- **Invariant**: a line's stored runs are settled once, by the edit pass of the edit that changes the track under them. Every reader of a stop's platform reads the stored runs after that pass, never a copy settled again from the path. This enforces rows R20 and R23.
- **Model**: the outer-platform move becomes one step of the edit pass, run right after its settle.
  - The two callers stop applying and undoing. Instead they add a marker op, `Op::Outer { stations, through }`.
  - This is the same pattern as `Op::Laid` (world.rs:106-109, T-5724): applying the marker changes nothing.
  - `apply_rerouted_inner` collects the markers before applying the op, as it does `marked` (reroute.rs:91). After the pass's ops are in (:159-164), it calls `outer_plat_ops` on the settled state and applies the result in the same edit.
- **Why nothing simpler works**:
  - **Read the stored runs inside the raw trial**: wrong. The pass hasn't run yet, so places and sides can be stale (T-5679's `place None` against place 2, and the side renumbering at passing.rs:459-460).
  - **Make the trial run the full pass (`dry_apply`)**: this keeps the apply, read and undo, and runs the pass twice per Construct and per quote. It would also carry the trial's reroutes into the final batch, where `follows` (impact.rs:162-172) could count the line as the player's edit.
  - **Decide from the path alone**: that is exactly the reading this task removes.
  - **A routing rule that "locals take the outer platform"**: this changes the game and moves figures, so it needs her word.
- **The marker is not repair**: it is the caller's intent, stated once in the op. It is never stored on the network or in a save.

## 2. Steps
1. **world.rs `enum Op`** (beside `Laid`): add `Outer { stations: Vec<u32>, through: bool }`. Its doc says applying it changes nothing, and that a forward edit moves the Auto stopping lines there onto their outer platforms once its pass has settled them.
2. **world/ops.rs:787**: add `Op::Outer { .. } => Op::Batch(vec![])`.
3. **world/history.rs:1469** `has_other_cost_op`: add `Op::Outer { .. }` to the `false` arm. Otherwise `_ => true` switches off the trial's partial pricing.
4. **world/reroute.rs**:
   - `marked` (:380-395) also collects `Outer` markers, merged per `through` value, at :91.
   - A new step inside `if let Some((frozen, info)) = pre`, after :164 and before `via_ops` (:166), runs `outer_plat_ops` for each `through` value.
   - Each result is applied with `apply_and_derive_with(.., watch, !trial)`, then `merge_derived`, with its inverse folded into `inv`.
   - The lines it sets join `aff_ids`. It adds no rows of its own: `diff_impact` still reports `StopMoved`.
5. **passing.rs `passing_ops`** (:215-228):
   - Drop the trial apply (:219-223).
   - When `!built_planned`, push `Op::Outer { stations: vec![n], through: false }`.
   - The raw apply of `splits` (:207, undone at :230) stays.
6. **passing.rs `outer_plat_ops`**:
   - Delete the scratch `settled` map (:403-414).
   - For a line with `line_stops(l).contains(&n)`, read `runs_places(net.line_runs(l))`. The path test for through lines (:424-433) stays.
   - Delete the writer's settle (:459-462).
   - Add a line to the doc at :348-351.
7. **wasm/links.rs `construct_batch`** (:224-230): replace the trial with `if !pass_st.is_empty() { ops.push(Op::Outer { stations: pass_st, through: true }); }`.
8. **world/impact.rs:109-110**: drop the `outer_plat_ops` example from `unkept`'s doc. `unkept` itself stays, since it is the general rule.
9. **overtake/tests.rs**: add a helper, `assert_settled(w, l)`, that runs `settle_auto` on a clone of the runs over the line's path and back, and asserts nothing changed. Call it in three tests:
   - `passing_tracks_not_reoffered_and_local_moves_to_outer` (:451), the Construct path;
   - `construct_preserves_lone_stopping_line_and_existing_picks` (:473);
   - `t4858_shared_stop_at_passing_station_separates_local_to_outer` (:675), the button path.
10. **docs/track-and-service.md:974**: add "as a step of the edit that lays or builds the passing tracks, once it has settled the lines' stops".
11. **docs/track-rules.md R23** (:99): the Code column adds `world/impact.rs` `rederive_ops` and `passing.rs` `outer_plat_ops`; the Check column adds `overtake/tests.rs`.
12. **notes/T-5871.md**: the Deletes block below, plus one line on what T-5675 already did.

## 3. Readers, from a search (owner first)
- **`outer_plat_ops`** (passing.rs:352):
  - passing.rs:220 and wasm/links.rs:226 are removed; world/reroute.rs is the new caller.
  - Mentions: impact.rs:109 (step 8). compile.rs:1001 and addtrack_tests.rs:732 are still true. docs/track-and-service.md:974 (step 10).
- **`construct_batch`** (wasm/links.rs:201):
  - Callers: links.rs:193; wasm.rs:655, the line panel; wasm/money.rs:562, the Build tab.
  - The two quotes run the step through `trial` and `trial_with`, which use the same `apply_rerouted_inner` (history.rs:1086-1090).
- **`passing_ops`** (passing.rs:189):
  - wasm/upgrades.rs:272 sketches raw, where the marker does nothing, then runs the whole batch once.
  - passing.rs:505 `lay_old_passing` goes through `apply_rerouted(.., true)`, so the step runs. Its rollback at :512 carries the step's inverse.
  - overtake/tests.rs:50 sketches raw, then `w.apply` runs the full pass.
  - wasm/offset_tests.rs:2253 reads only `Split` and `Edge` ops.
- **`settle_auto`** (runs.rs:552):
  - Goes: passing.rs:411 and :462.
  - Stays: cycle.rs:167; impact.rs:322 and :340; load.rs:167; runs.rs:726; onetrack.rs:264; lines.rs:160; tests at cycle_tests.rs:431 and :489, and balloon_tests.rs:364.
- **`runs_places`** (runs.rs:650):
  - Callers: passing.rs:412; runs.rs:856; wasm/platforms.rs:222, which already reads the stored runs and is now settled after every edit; overtake/tests.rs:481, :488, :490 and :492.
- **`Op` matches that name `Laid`**: ops.rs:787, history.rs:1469 and reroute.rs:384 are covered by steps 2-4. Every other match has a `_` arm: impact.rs:138, invariants.rs:312 and :321, and route.rs:1461 and :2589.

## 4. Deletes
```
## Deletes
symbols: (none: outer_plat_ops and settle_auto stay)
net lines: <= 0
```
What goes:
- the trial apply and undo in `passing_ops` and `construct_batch`;
- the scratch `settled` map;
- the writer's settle;
- the second route of a moved line (the pass's `Why::Kept`, reached through `unkept`).

## 5. What the player will see
Nothing, in the usual case. Laying passing tracks, or building planned ones, still moves stopping lines onto the outer platforms by the same rules. Construct and both Construct quotes skip one trial apply and undo while planned passing tracks wait, which is too small to notice. The choice now sees the station as the whole edit leaves it (its spread, moved anchors and rekeyed lines) instead of the raw batch. Where those differed, a stopping line takes the platform the finished edit offers. There is no new player text and no changelog item.

## 6. Edit time
- **No new scan**: nothing scans the whole world inside a loop over stops, pairs or lines.
- **Runs rarely**: the step runs only on edits that carry the marker: passing tracks laid, Construct with planned passing tracks, and old saves' passing tracks on load.
- **Same per-station cost as before**: `lines_on_edge`, one `runs_places` per stopping line, and one `on_track` per line moved.
- **Less work overall**:
  - one raw apply, derive and undo goes per click, per Construct and per quote (the Build tab quote runs on every refresh);
  - two `settle_auto` calls per stopping line go;
  - the second route of a moved line goes.
- **Nothing else added**: no cache is skipped, and there is no whole-save work per edit or preview.

## 7. Derived state
- **None new.** The stored runs stay the one copy. The marker's inverse is empty, and undo and redo replay the concrete line ops.
- **On the edge**: a line whose route fails in the pass is not settled. That is Broken, or RingLap1 without a route (impact.rs:301-316, :335), or a line already broken at load.
  - The step reads its stored places, where before it read a scratch re-settle.
  - Such a line runs no trains, and `on_track` refuses it (passing.rs:478).
  - It still counts toward "only stopping line" and the fastest-line rank, as before.

## 8. Production files
- **Code**: world.rs, world/ops.rs, world/history.rs, world/reroute.rs, passing.rs, wasm/links.rs, and world/impact.rs (doc only).
- **Tests**: overtake/tests.rs.
- **Docs and notes**: docs/track-and-service.md, docs/track-rules.md, notes/T-5871.md.

## 9. Done command and fixtures
- **Commands**:
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, because the platform a line uses can move overtakes and capacity (her 12-08).
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`, because old saves' passing tracks go through `lay_old_passing`.
  - `node trainworld/checks/deletes.mjs trainworld/notes/T-5871.md`
  - `node trainworld/checks/line-limit.mjs`
  - `node trainworld/checks/gates.mjs --change refactor`
- **Fixtures**: no scene in docs/test-scenes.md has passing tracks. Use:
  - `shinkansen()` (overtake/tests.rs:16), through the three tests in step 9;
  - `scene(true)` in wasm/addtrack_tests.rs:733-740, where the quote equals the paid charge with planned passing tracks. That shows the quote and Construct run the same step.
- **Stop rules**:
  - `assert_settled` fails on a line the passing tracks don't touch: stop and report the shape. That is a separate gap.
  - More than 10 tests fail on the first `--full` run: write the cause table and hand back.
- **Budget**: the "Trip figures, sim" row. No WASM build and no boot-smoke. The orchestrator's NYC figure diff should show no change.
- **Overlap with open trees**:
  - **t5860** (T-5860) widens `anchor_of` to `home_of` in passing.rs, including `outer_for` (:355). Launch T-5871 after it lands.
  - **t5917** should cost only a rebase: these fixtures build their own worlds.

## 10. Estimate and builder
- **Similar finished tasks**:

  | Task | Minutes | Lines |
  |---|---|---|
  | T-5672 | 32 | +77/-60 |
  | T-5673 | 40 | +68/-76 |
  | T-5676 | 53 | +65/-113 |
  | T-5866 | 75 | +112/-98 |

- **This one**: about +40/-45, so **about 55 minutes, Gemini Neon**, in one landing. No split.

VERDICT: simplest
edit time ok (the trial apply and undo goes from passing-track clicks, Construct and both Construct quotes)
derived state: none new (on the edge: a line whose route fails in the pass is read as stored)
visible: nothing; stopping lines still move to the outer platforms when passing tracks are laid or built
gaps: TASKS.md's Context and Goal for T-5871 are stale (T-5675's landing already settled planned-track edits and deleted `line_places`), so rewrite them at launch; `set_line_exact`'s settle before pinning (wasm/lines.rs:156-160) has its own cause and is out of scope
