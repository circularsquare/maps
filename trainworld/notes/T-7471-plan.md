# T-7471 plan: every crossover cuts track through one function

**Added while building (12-22, settled by the orchestrator), over anything below:** a second cut in the same piece is measured from the first node as laid (rounded), not from its exact place, for real and planned cuts alike (`split_at` in draw.rs). It holds for every caller that cuts one piece twice. Without it a node lands 1 mm off and an exact tie between two equal routes can swap. The files crossovers.rs, draw.rs and manual_crossover.rs belong to the change.

Written from reading code and git; no tests were run. Short paths are under `trainworld/sim/src/track/`.

## Context
- **Worth a landing: yes.** The copies haven't shrunk. Three track commits touched these files since tree t7229 branched, and none changed the cutting code.
- **Net lines (my estimate):** about 280-300 fewer in production, about 15 fewer in tests.
- **Why not the task's 350:** the tree got there partly by planning automatic crossovers instead of cutting them. That part is held.

## 1. The model
**One function cuts a piece for a crossover end, and one joins the crossover to what was cut. The caller says whether the cut is real or may stay planned.**

- **Simpler option, rejected:** plan every crossover, then split it, as `lay_join` does. It hands out piece numbers in another order, and diagnosis 3 lists five tests that hang on that order. It also changes what `plan_crossover` returns to its test callers.
- **Track rules:** none added, removed or reworded.

## 2. Today's copies
There are eight cutting places, not five, and three copies of the joining code.

| # | Where on master | What it does differently |
|---|---|---|
| 1 | `wasm/crossovers.rs:363-423` `plan_crossover` | Two real splits, own sketch, own joining |
| 2 | `wasm/crossovers.rs:427-529` `plan_crossover_across` | The same across two single tracks, with its own curve |
| 3, 4 | `wasm/manual_crossover.rs:356-388`, `:399-426` | Low and high cut on one piece |
| 5, 6 | `:433-469`, `:477-513` | One end at a node, the other cut (and mirrored) |
| 7, 8 | `:536-560`, `:572-596` | First and last piece of a longer chain |

### Wanted differences, kept
| Difference | How |
|---|---|
| Automatic crossovers always split. Drawn ones stay planned on built track | Named argument `XoCut::Real` / `XoCut::Planned` |
| Automatic ones have their own room check (`crossover_span`), with other lengths and refusals | Stays in the caller, before the shared part |
| The curve between two single tracks | Stays in `plan_crossover_across`, passed in as the finished single |
| Low end cut first on one piece | Kept, so new piece and node numbers match today's |

### Accidental differences, removed
| Difference | What a player could notice |
|---|---|
| `plan_crossover` finds its first cut by projecting the node back (good to about 0.2 mm). The shared cut uses the exact place | Nothing: the second end could land 1 mm away on a curve |
| Track offsets are read after the split in 1, before it in 2-8 | Nothing: the stored middle could round 1 cm differently |
| `crossover_s` and `crossover_s_along` draw the same preview curve | Nothing: about a millimetre in the preview |
| Track end ids are numbered in another order | Nothing: the readers I checked (`linked_target`, `linked_ends_at`) test membership, not order |
| Only 4, 5 and 6 refuse a crossover whose two ends are one node | Nothing: `net/edit.rs:329` already refuses such a piece |

## 3. What changes
Start a fresh tree from master and copy from t7229 by hand. Don't rebase t7229.

1. **`wasm/draw.rs`:** move the last part of `cut_at` (from `let mut target = e`) into `split_at`. `cut_at` calls it, and so does a real crossover cut.
2. **`wasm/manual_crossover.rs`:**
   - Take `XoMeet`, `XoCuts`, `XoSingle`, `cut_ends`, `cut_end`, `join_crossover` and the shorter `wire_crossover_end` from the tree.
   - Add the `XoCut` argument. `Real` goes straight to `split_at`, skipping reuse of planned junctions and the 15-junction limit.
   - Add `lay_along`: it builds the single from `stretch_plan`, cuts both ends and joins. `plan_manual_crossover` keeps all its checks, then calls it with `Planned`.
3. **`wasm/crossovers.rs`:**
   - `plan_crossover` keeps `crossover_span`, then calls `lay_along` with `Real`. It must not call `plan_manual_crossover`, whose extra checks could refuse a very tight spot that master accepts. Pass the raw chainages, as today's splits use.
   - `plan_crossover_across` keeps its checks and curve, then calls `cut_end` twice with `Real`, then `join_crossover`.
4. **Tests:** `lay_test_turnback` and `oneleg_tests.rs` read `halves`. One small test helper sets the stub two-way inside the plan's own ops. The stub is the original piece, or the last split's new piece. Don't take the tree's version, which adds a second commit.

### Leave in the tree
- `apply_repair` and the removal of `split_planned`: these keep automatic crossovers planned.
- `snapped_cut`: its tighter room check can lose a spot.
- The window order changes in `net.rs` and `net/cycle.rs`. Diagnosis 3 says they could land here. I disagree: they can change which of two equal routes a line takes.
- All the tree's new tests and changes to `answer_tests.rs`, `kept_tests.rs` and `turns_tests.rs`.

### Not folded
- **`lay_join`** (`wasm/turns.rs:486`) already cuts through `plan_manual_crossover`, then splits. It stays, because the node it starts from can itself be a planned junction.
- **`drawn_tail_merge`** (`wasm/route.rs:862-887`) cuts for a merge, not a crossover, and joins by other rules. Folding it would save about 15 lines, so it isn't worth a task.

## 4. Deletes
`assemble_crossover`, `crossover_s`, `PlannedCrossover::halves` and `halves_data`, the splits and sketches inside copies 1 and 2, and the six blocks in `plan_manual_crossover`. No old path is kept, and saves need no conversion.

## 5. Production files
- trainworld/sim/src/track/wasm/draw.rs#cut_at#split_at
- trainworld/sim/src/track/wasm/manual_crossover.rs#plan_manual_crossover#wire_crossover_end#lay_along#cut_ends#cut_end#join_crossover
- trainworld/sim/src/track/wasm/crossovers.rs#plan_crossover#plan_crossover_across#PlannedCrossover#assemble_crossover#crossover_s#lay_test_turnback

Test file: `trainworld/sim/src/track/wasm/oneleg_tests.rs`.

**Callers, all unchanged:**
- `plan_crossover`: `wasm/turns.rs:480`, `:611`; `wasm/crossovers.rs:1639`; tests
- `plan_crossover_across`: `wasm/turns.rs:622`; `wasm/crossovers.rs:1641`
- `plan_manual_crossover`: `wasm/turns.rs:502`, `:640`; `wasm/route.rs:630`
- `cut_at`: `wasm/draw.rs:189`; `wasm/route.rs:870`

## 6. Overlap and when to land

| Task | Its functions | Overlap |
|---|---|---|
| T-7500 | `sync_stops` in `runs.rs`; `vias_to_passing_run`, `vias_now` in `vias.rs` | None |
| T-7502 | `pick_alt` in `runs.rs` | None |
| T-7501 | `mend_old_cycles` in `wasm/mend.rs`, `load` in `wasm/saves.rs` | No shared function. Its retries can lay crossovers through this code |
| T-7503 | `MidRun` use in `wasm/mend.rs` | The same, and more often |
| T-7493 | `load`, `load_changes`, `MendOut` | None |
| Tasks in `net/cycle.rs` (T-7460, T-7487) | Route search | None |
| T-7496 | `wasm/lines.rs`, `wasm/platforms.rs` | None |

**Best moment:** build now, and land right after T-7500, before T-7501 and T-7503. Those two make loading lay more crossovers, so their before and after surveys should both run on the shared cut. If this isn't ready when T-7501 is, land it after T-7503 instead of between them.

## 7. Checks
No new test: existing ones cover all three planners.

1. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
2. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
3. `node trainworld/checks/held-saves.mjs --landing`, compared with a fresh master result. T-7500's plan says day 324 already has L5, L7, L26, L63 and L85 off.
4. `node trainworld/checks/gates.mjs --change refactor`
5. The orchestrator runs the New York comparison at landing. Expect no change, since loading that save shouldn't lay a crossover.

I didn't run these through `worker_allowlist.py`.

**Stop and report if** any expected result, held route or New York figure changes. Don't adjust the test. First suspects: the cut place (0.2 mm), then the offset rounding.

- **Edit time:** no added scan or sketch. An automatic crossover still sketches its cuts once.
- **Derived state:** none.
- **Player text, changelog, docs:** none.
- **Goals:** none further away. No new refusal.

## 8. Estimate
**About 50-60 minutes, one Opus agent.** T-7454 and T-7465 took 36 minutes each. T-7443 took 113, so a test that flips could double this. Diagnosis 3's 30-45 minutes left out the real/planned argument.

After it lands, tree t7229 is no longer needed for this task. Its notes stay for T-7229.

**Questions for Anita:** none.

VERDICT: PASS - one cut and one join function, with real or planned as a named argument
