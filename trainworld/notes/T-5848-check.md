1. Simplest model and rule

VERDICT: simplest
- Every solved pack already stores `zone_col`/`zone_row` and a `gravity.joint` header block ([pack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/pack.rs#L160-L173), written by [joint_solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_solve.rs#L833-L863)), so reusing `pg.col` needs no new file, flag or cache and lets us delete the unused `--init` flag ([joint_solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_solve.rs#L112-L139)).
- The cold-start retry on `b.err >= tol` is an internal numerical safeguard (a few lines in `solve`), not a second model or old-save fallback.
- rule: An offline country commute solve starts each previously joint-solved pack from its saved column factors (and any pack without a `joint` block from its jobs scaled by the warm packs' jobs-weighted mean of column over jobs), retrying from raw jobs only if a warm group fails to settle under `--tol`; exceptions: none (players never meet this rule directly).

2. edit time ok
- `demand::joint_solve` and `demand::joint_balance` are native-only (`#[cfg(not(target_arch = "wasm32"))]`, [mod.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/mod.rs#L37-L41)), never compiled into WASM or invoked during game edits.

3. derived state: none
- No new cache, table or sidecar state is added; `solve` reads `pg.joint` and `pg.col` that packs already carry for runtime gravity ([pack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/pack.rs#L160-L173)).

4. visible: as asked; controls: none new
- Offline solver change only; no UI, text or control additions. The one behavioral subtlety (two solves of the same country can differ within the existing 0.5% tolerance) is explicitly surfaced as an `Ask Anita:` item ([T-5848-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5848-plan.md#L68-L72)) and noted as waiting on her yes in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L568).

5. limits: ok
- No fixed speed or memory stop rules: the Romania verification compares step count and mean distance from a `1e-4` solve against master in the same run ([T-5848-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5848-plan.md#L89-L92)).
- No penalty, rule, test limit or refusal is removed or loosened, and no track rule rows are touched.

6. gaps: none
- Deleted `--init` / `init`: `git grep -- "--init" trainworld/` confirms zero callers outside [joint_solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_solve.rs#L112-L139), [joint_solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_solve.rs#L598-L604) (`--hold-report`), and [joint_gravity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/joint_gravity.rs#L6-L13).
- Master claims verified: `tier0 --jobs` only rewrites `jobs`/`commute_work` and leaves `gravity.joint` intact ([tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L1194)); [zones.md](file:///C:/Users/anita/projects/maps/trainworld/docs/zones.md#L478-L480) still says `1e-8` while [intercity.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/intercity.py#L46) uses `SETTLED = 0.005`; [demand-runtime.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-runtime.md#L119) has `"Balance"`; `trainworld/data/undo/T-791` and `artifacts/trainworld/scratch/t5848/{rows.json,batches.json,warm-waj.txt}` exist.
- Budget and tests: matches the "Trip figures, sim" row (Rust tests via `agent_cargo.py`, with the Romania real-program check assigned to the orchestrator); the new test `warm_start_reaches_the_cold_answer` extends the pattern of [listed_commute_reach_sets_pair_and_written_curves](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_solve.rs#L1071-L1073) and should cite `docs/zones.md "4. Commutes between zones"` ([zones.md](file:///C:/Users/anita/projects/maps/trainworld/docs/zones.md#L427)).

## Goals

- No goal tag is listed in T-5848's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L567)).
- goals: none further away (checked all Track, Lines, Performance, Saves, and Demand goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L58); offline warm-starting keeps the same inputs, border slices/factors, and 0.5% tolerance with cold-start retry on non-convergence).

CHECK: PASS
