# Brief: fixture-builders (T-5490 Stage A, run 3)

You are `fixture-builders`, an Opus worker on T-5490, in tree `.tw-trees/fixture-builders`. Read trainworld/CLAUDE.md
first, then `notes/T-5490-run3-diagnosis.md` (the plan: its Stage A brief is yours), `notes/T-5490-plan.md` and
`notes/T-5490-pinning-audit.md` as needed. Track rules: `docs/track-rules.md`.

## What to do (test-only)

Stage A of T-5490, in this order, as the diagnosis note lays out:

1. Shared fixture builders that lay each piece at its final track count when created (today `tests::edge` always lays
   double track and 31 test files retrack it with a raw `Op::Edge`, which re-centres the rail). Move those tests onto
   the builders; they check other things and stay. The 7 that set joins or eases on purpose (offset_tests, the derived
   merge t5427 test, spread t4941) get a look, not a blind move.
2. Make the Terminal fixture (`terminals_at_dead_ends`) buy the Terminal the player's way so its D2 scissors are laid.
3. The Bucket A deletes from the pinning audit, including `t5244_build_pending...` and `t5393_exact_end_side...`.
4. Fold the ~152 helper copies into `wasm/tests/util.rs`.
5. One measuring run with the parked run-2 patch (`artifacts/trainworld/t5490/run2-parked-sim.patch`) applied and
   then reversed: record how many invariant failures are left, grouped by the diagnosis note's causes. Don't keep it.

Invariants stay **off** in this stage. Production code: none, except the one `wasm.rs` line the fold needs.

**Leave alone** (T-5544 is editing them in another tree right now): `offset_tests.rs`, `invariants_tests.rs`, the
inline tests in `tracks.rs`, and every production file (`wasm/rebuild.rs`, `loops.rs`, `passing.rs`,
`wasm/flyover.rs`, `invariants.rs`, `app/src/game/oneTrack.ts`). Fold T-5544's must-pass test files last. Add new
tests next to related ones, not at the end of a file.

## Before go (the five questions)

1. Done: `python trainworld/tools/agent_cargo.py test` all green, plus `node trainworld/checks/line-limit.mjs` and
   `deletes.mjs`. You may run these.
2. Blast radius: about 84 test files plus the 31 fixture files; zero production behaviour change.
3. Fixture: copy the player-path setup in `exact_tests` (`Op::Line` + `Op::Back`) where a line is needed. A fixture
   you can't build at its final track count in 2 tries: leave it as is and list it with the shape you'd need.
4. Order: builders first, then move tests onto them, then deletes, then the fold.
5. Model: Opus (fixture work).

## Stop rule

At most 3 full `agent_cargo.py test` runs (use filtered runs while iterating). Stop and report if a fixture change
turns a test red for a reason that isn't the fixture, or if you'd need a production edit.

## Report

10-30 lines to the orchestrator: what moved, counts (tests moved, deleted, helper copies folded, lines net), the
measuring run's failure table, any fixtures left and why. Budget row: Rust tests only; no game runs, no benchmarks.
Landing waits for T-5544 to land first; you don't need to rebase for it.
