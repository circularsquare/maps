# T-6266 plan: one round-averaging function for demand loads

Written against master 3fab14956 from the Fable survey (artifacts/trainworld/claude-reviews/refactor-survey-2026-12-12.md #2). Paths are under `trainworld/sim/src/demand/`. Nothing here was run.

## The survey's claims, checked
- api/solve.rs:158-169 (`crowd_in`) averages the 9 `Loads` vectors, then `dropped` at :169 with an f64 weight: right.
- everyday.rs:2341-2347 (`crowd_with_external`) averages 7 and skips `board`, `alight` and `dropped`: right. Its `board` and `alight` have no reader (the API reads `rn_board`/`rn_alight` at :2492-2502; `.loads.` reads in the file are seg, rn_board, rn_alight, entry :976, exit, rn_fare_x, rn_base_x, dropped :2484).
- bench.rs:168-170 (`recompute`) averages 3: right. `Outcome.loads` (:191) is read nowhere in bench.rs; `crowd_factors` reads the averaged loads.
- `impl Loads` at kernel/assign.rs:33, `msa` at :591: right.
- **Missed:** a fourth full copy, intercity/exports.rs:464-473 (`crowd_with_external`), all 9 vectors through `msa_w(.., wf)` plus `dropped` at :473. `wf = 1 / ((round as f64 + 1) as f32)` (:433-435) is the same f32 as `msa`'s `1 / (round as f32 + 1)` for any round under 2^24, so `msa` gives the same bits there.
- **Missed:** three 3-field copies (seg, rn_board, rn_alight) in the same function: `r_avg` :436-441, `c_avg` :446-448, `e_avg` :451-457 (all `Loads`). everyday.rs:2349-2353 averages its `Part`s (a struct of those three, :463) the same way.

## Simplest model and invariant
- **Invariant:** loads are averaged between rounds by `Loads::msa` alone; each vector it averages gets the element-wise arithmetic it got before, so every figure that is read is bit-identical.
- `impl Loads` (assign.rs) gains:
  - `msa_lines(&mut self, new: &Loads, round: usize)`: seg, rn_board, rn_alight, through the free `msa`;
  - `msa(&mut self, new: &Loads, round: usize)`: `msa_lines`, then board, alight, entry, exit, rn_fare_x, rn_base_x.
- `pax_min` and `dropped` are not averaged by it: `dropped` keeps its own line in solve.rs and exports.rs, so everyday stays as it is.
- Callers: solve.rs:158-166 and exports.rs:464-472 become `st.avg.msa(&l, r)`; everyday.rs:2341-2347 `st.loads.msa(&loads, st.round)`; bench.rs:168-170 `avg_loads.msa(&l, round)`; exports.rs's r/c/e copies `msa_lines`.
- Newly averaged, read by nothing: everyday's board and alight; bench's other six. The free `msa` and `msa_w` stay (xfer, probability, c_frac and others use them).
- everyday's `Part` keeps its three lines: folding it means making `Part` a `Loads`, which holds four more vectors per purpose.

## Left as is, for world data
everyday's `dropped` is round 0's for as long as the period is solved (never averaged), while commutes (solve.rs:169) and intercity (exports.rs:473) report the round average. `dropped(q)` (everyday.rs:2483) reports it. Not changed here: it is a diagnostic (T-3923) and changing it is a figure change; a question for world data whether to average it.

## Readers, from a search
- msa (free fn): solve.rs:157-167, everyday.rs:2338-2353, bench.rs:168-170
- msa_w: intercity/exports.rs:438-472
- Loads fields after averaging: everyday.rs:2484-2522, :2542; api.rs:78 (`avg: Loads`); intercity/logsum.rs:344-375 (`avg`, `c_avg`, `e_avg`)

## Deletes
- The 9 + 7 + 9 + 3 hand-written `msa` lines, and the 3 + 3 + 3 three-field ones in exports.rs.

## What the player will see
Nothing. Every figure read is the same to the bit.

## Edit time and derived state
- Edit time: everyday now averages two station-length vectors it skipped (board, alight) each round; small beside a pass. No scan added.
- Derived state: none.

## Production files
- sim/src/demand/kernel/assign.rs#Loads
- sim/src/demand/api/solve.rs#crowd_in
- sim/src/demand/everyday.rs#crowd_with_external
- sim/src/demand/intercity/exports.rs#crowd_with_external
- sim/src/demand/bench.rs#recompute

## Done command and tests (budget: Trip figures, sim, without `--full`: nothing moves routes or capacity)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand` (both suites; the demand tests' figures must not move)
- `node trainworld/checks/gates.mjs --change refactor`
- NYC figure diff at landing must show no change (the orchestrator's run, beside the landing).

## Estimate and builder
- Survey: 30 min for about 30 lines; the fourth copy adds about 10 lines: **30-35 min**.
- Builder: Neon (gemini-4-neon-medium) until 04:02, Astra after; the orchestrator picks.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing
gaps: everyday's `dropped` is round 0's, not averaged (for world data); everyday's `Part` keeps its own three lines
