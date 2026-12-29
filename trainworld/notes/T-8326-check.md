1.
VERDICT: simplest
rule: unchanged — an edit reports a lost stop whenever a station a line called at before the edit is no longer called at after it; exceptions: none.
- Reading pre-edit `LineData` from `inv` (`Op::RestoreLine`) and deleting `Frozen.stops` ([impact.rs], [L69]) avoids a second pre-edit snapshot, cache, or trial/edit split (preserving delete hover via `removal_report` at [links.rs] and one-way previews at [oneway.rs], [L249-L285]).
- Inverse coverage verified: during edits, `line_stops` and `line_circuit` are mutated only in `Network::write_line_with_service` ([edit.rs]), called in production only via [ops.rs] and [ops.rs], which always emit `Op::RestoreLine { id, data: old }`. Every step in `apply_rerouted_inner` folds its inverse into `inv = Op::Batch(vec![inv2, inv])` ([reroute.rs]), so last-write-wins in forward undo order gives the original pre-edit `LineData` (same invariant `Left::read` already uses in [put_back.rs]). The only direct `line_circuit` writes ([derive.rs], [remap.rs], `save/blocks/late.rs`, `save/migrate_runs.rs`) run only on save load. No fallback snapshot is needed.

2. edit time ok
- Removes the O(all live rail lines) stop-list collection from `Frozen::capture` ([impact.rs]) on every hover and edit, replacing it with walking `inv` and comparing stops only for lines in `pool` that were actually written. Non-touching hovers (`open`, `crossing`, `busway` in [edit-steps.mjs]) have no rail `RestoreLine` in `inv` and skip stop comparison completely. Collect the `id -> &LineData` lookup from `inv` once when `!pool.is_empty()` so `diff_impact` is O(|inv| + |pool|), not O(|pool| × |inv|).

3. derived state: none
- Deletes the pre-edit derived copy `Frozen.stops` and reads the existing `inv` already built for undo/rollback.

4. visible: as asked
- Purely internal speed fix; notices and UI are unchanged ([TASKS.md]).

5. limits: ok
- No fixed speed or memory threshold (compares hover instruction counts within 1% of master before T-8252). No penalty, refusal, rule, or test limit is loosened or removed, and no track rule row is changed.

6. gaps: plan hygiene fixes needed before launch:
- **Readers check (ok):** `Frozen.stops` is only written in `Frozen::capture` ([impact.rs]) and read in `diff_impact` ([impact.rs]). `diff_impact` has one caller ([reroute.rs]); `Frozen::capture` has two ([reroute.rs], test helper at [impact.rs]).
- **Fix 1 — Depends on T-8252 / master line drift:** [T-8326-plan.md], [L19] was written against `stack67` (T-8252 is not yet on master; see [handoff.md]). On master today, `served_stations` does not exist in `impact.rs` (`impact.rs:69` still clones `net.line_stops(l)`), `diff_impact` is at [impact.rs] (not `609-634`), and `op_info`/`affected_lines` are at [impact.rs], [L327-L438] (not `281-298, 339-365, 439-450`). Launch T-8326 after T-8252 lands.
- **Fix 2 — Drop the fallback clause:** Remove the uncertain fallback at [T-8326-plan.md] ("If any bypasses it, retain the full snapshot for that case until understood") now that inverse coverage is verified, and note building the `inv` map once before looping over `pool`.
- **Fix 3 — Complete Check commands and pre-T-8252 baseline:** Both `agent_cargo.py` and `node trainworld/checks/edit-work.mjs` are allowed by [worker_allowlist.py], [L588-L591] and fit the `Edit speed` budget row ([CLAUDE.md]), but [T-8326-plan.md] omits `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` before `edit-work.mjs` and omits the exact `agent_cargo.py test` commands (`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5496_removal_report_parity` and `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`). Also record the pre-T-8252 master hover figures in the plan so the worker can check "within 1% of master before T-8252" once T-8252 is on master.

## Goals
- T-8326 has no `GOALS.md` tag in its head line ([TASKS.md]).
- goals: none further away

CHECK: PASS WITH FIXES
