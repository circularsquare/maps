# T-8435 plan: a demand solve covers every origin

**Call made mid-build, 12-30 09:21 (orchestrator, to t8435):** Opus reviewed the diff: PASS, no faults (C:/Users/anita/projects/maps/trainworld/notes/T-8435-review.md). Now your closing checks: the demand module's tests (agent_cargo.py test demand), typecheck, gates. The full suite and the byte comparison of figures are the landing's, not yours. Then report Fate: done.

T-1543 let several workers each solve a share of one period's origins, set with `set_part(k, n)`. The app stopped doing that. Nothing in app/src, checks, tools or sim/src/bin calls `set_part` now, only one test and its helper, so the part is always (0, 1), "all of them". The code for shares still runs through the commute and everyday solves.

**Rule.** `solve` covers every origin and every pair. A period has no part.

**Steps** (all in sim/src/demand; every branch keeps what it does for (0, 1))
1. Remove `set_part` from `DemandApi` (api/solve.rs) and `EverydayApi` (everyday.rs), the `part` field of `DemandApi` and of both `Period` structs, with their comments, and where they are filled (api/setup.rs, api/readers.rs, both `solve` and `estimate`).
2. kernel/mode.rs: `mode_choice` and `mode_choice_with` lose the part argument and the two `if n > 1 && oi as u32 % n != k` skips. Mind the names: `k` and `n` are also used for other things in there. Pass.rs, `mode_choice_all` and the tests in api/tests.rs and trip/tests.rs lose the argument.
3. everyday.rs: the skip in `pass`; `mode_totals` loses its argument and **keeps the branch that stops walking and "no way" at 0** (`rest.map(|v| v.max(0.0))`); `summary` counts `self.pairs.len()`; `trip_lengths_day`, `trip_lengths_kinds_day` and `modes_flow` lose their tests on the part.
4. api/solve.rs `summary` always works out the crowding figures; api/views.rs `trip_lengths_day` always takes the share.
5. everyday/selection.rs: `SelectionPeriod` then holds only `probability`, so the struct goes and `Shown.periods` and `selection_figures` hold the probabilities themselves.
6. Tests: `parts_against_whole` and `origin_parts_add_up_to_the_period` go (everyday/lod_tests.rs 202-316), with the `(1, 2)` row in api/tests.rs near 1573. The test's other half, that a period solved again after an estimate is the same to the bit, stays in `estimate_keeps_trips_and_solve_replaces_it`.
7. Stale words: docs/demand-runtime.md near 1224 cites notes/T-1543.md (drop that citation). app/src/workers/solveGot.ts:22 says "T-1543" of `partsIn`: that map is live (the split plan of T-3373 uses it), so only the task number changes.

Leave alone: `Parts`, `sz.part`, `parted` and `routes.rs` `part` (land parts, T-2214), and the everyday `parts` (local and central lines). They are other things with the same word.

**What proves nothing changed.** The Rust demand tests pass with no expected figure edited. The landing's figure comparison on both player saves must show no difference at all, not a small one: no sum changes its order. A difference means a wrong branch was kept.

**Lines gone:** about 45 of production Rust and 115 of tests. No strings, no changelog item.

**Held files:** none of the functions here. Tree t4248 changes one line in everyday.rs, in `air_sites`, so name the functions at launch.

Budget: sim

## Production files

- `trainworld/sim/src/demand/api.rs`
- `trainworld/sim/src/demand/api/solve.rs`
- `trainworld/sim/src/demand/api/pass.rs`
- `trainworld/sim/src/demand/api/setup.rs`
- `trainworld/sim/src/demand/api/readers.rs`
- `trainworld/sim/src/demand/api/views.rs`
- `trainworld/sim/src/demand/kernel/mode.rs`
- `trainworld/sim/src/demand/everyday.rs#Period#Shown#pass#mode_totals#solve#estimate#set_part#crowd_with_external#cap_with_external#summary#trip_lengths_day#trip_lengths_kinds_day#modes_flow`
- `trainworld/sim/src/demand/everyday/selection.rs`
- `trainworld/app/src/workers/solveGot.ts`
