# T-6604 plan: old saves keep their lines' routes after T-6551's load

Diagnosis: artifacts/trainworld/review/T-6604-paths-2026-12-14.md and the plan check notes/T-6604-check.md (read both).

## Mid-build calls (orchestrator; earlier ones: the run folder's messages.jsonl)

- 01:50, orchestrator 1: no new mend stage for lines settling breaks (a third repair step). Either settle_old_joins keeps
  every join a loaded line's route passes through (one condition, no new pass), or day 324's lines 0, 1 and 132 shift and
  are listed in notes/T-6604.md (line, fan, before/after length, why the model refuses it). The latter if the former isn't small.

## Plan check findings (first check, FAIL)

- Nothing on the load path deletes a crossover. The "missing" crossovers (game-day-212 e135, Polska beside e981, 20 on
  game-day-324, 3 each on World Sandbox and game-day-212) are turnback crossovers that master's load lays for a line
  (`mend_old_cycles` -> `mend_one`, wasm/mend.rs) and that fail to be laid, or are rolled back, after T-6551's
  `settle_old_joins` (net/conns.rs) has run. Folded: the model below.
- Crossovers the load lays for `link_broken` lines (Helsinki days 118/121, Shanghai) are wanted (T-6551 plan), so the
  first plan's "no crossover added" was wrong. Folded.
- Readers, done commands and a regression test were missing. Folded.

## Plan check findings (second check, PASS WITH FIXES), folded

- "Master" below means master before T-6551: commit 95c17db60, the diagnosis's baseline WASM ead7812584be.
- `keeps_mend` is also called by the interactive `retry_legacy` (wasm/mend.rs:375, with its tests): a change to it must
  keep that caller's behaviour.
- Comparison scripts: artifacts/trainworld/scratch/t6604/ (the diagnosis's per-line and crossover scripts, classes.tsv)
  for the 41 saves; artifacts/trainworld/scratch/hotfix0503/check.mjs and compare.mjs for sections 2-4.

## Model

Invariant: after settling joins, the load's line mending lays every turnback crossover that master's load lays for the
same save, and each line keeps the route master gives it, except where it used a fake sideways link (moves to the real
crossover or the next platform track, goal T3).

Cause to confirm first, in mend_one (wasm/mend.rs, around keeps_mend's opened_spreads gate, store_joins_ops running after
keeps_mend, and lay_line on joints already converted): why the lay fails or rolls back once joins are stored. Fix it there
(order of steps, or the gate reading stored joins), with no pass that repairs routes afterwards.

## Readers (from the check, file:line on master bf663ae76)

- `settle_old_joins`: wasm/saves.rs load path; wasm/copy.rs:163 (paste of old data)
- `conns_old`: passing.rs:369, world/reroute.rs:104, wasm/mend.rs:82 and :102
- `mend_old_cycles`, `mend_one`, `keeps_mend`, `relay_load_lines`: wasm/mend.rs:119-311

## Done when

- A regression test (mend_tests.rs) on the smallest case: game-day-212's crossover 135 at n797-n798 (or a fixture copying
  its shape) is laid on load after settling, and its line keeps master's route.
- On the 41 held saves (artifacts/trainworld/scratch/hotfix0503/held.json), every turnback crossover master's load lays
  is laid, and the 56 faulty lines of the diagnosis (artifacts/trainworld/scratch/t6604/classes.tsv) keep master's
  route and length within 1%; the 75 fake-link lines may still change as the diagnosis describes; link_broken lines still run.
- `agent_cargo.py test --full`, `node trainworld/checks/gates.mjs --change fix`, `agent_cargo.py wasm` pass; the
  before/after check's sections 2-4 stay as on master (Berlin steps 0 faulty, add table 0, passing tracks 37).

## Production files

- trainworld/sim/src/track/wasm/mend.rs#mend_one#keeps_mend#mend_old_cycles
- trainworld/sim/src/track/net/conns.rs#settle_old_joins
- trainworld/sim/src/track/wasm/mend_tests.rs#*

Builder: Astra. Estimate 45-60 min.

VERDICT: simplest
