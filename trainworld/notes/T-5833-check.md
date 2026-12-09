VERDICT: simplest
edit time ok
derived state: none
visible: as asked
gaps: done command #4 (`node C:/Users/anita/projects/maps/trainworld/checks/boot-smoke.mjs --port <brief's port> --city nyc`) is refused by `worker_allowlist.py` for Neon (and Claude), and its premise that `.tw-trees/t5833` lacks `boot-smoke.mjs` is false; all readers (`clockInvariants.ts:37`, `railPolylines.ts:6,44,87`, `clock.worker.ts:265`, `polylines_tests.rs`, `mend_tests.rs:63,344`, `invariants_tests.rs:426-460,522`, and `line_windows` callers in `lines.rs:733`, `runrows.rs:99`, `snapshot.rs:359`) and the fixture (`polylines_tests.rs:686-756` + `T-007-real-nyc.save` / `tallinn-repro-day77.save`) are covered.

Findings to fix before launch:
- Done command #4 (`artifacts/trainworld/review/t5833-design2-2026-12-08.md:82`): `node C:/Users/anita/projects/maps/trainworld/checks/boot-smoke.mjs --port <brief's port> --city nyc` is refused by `trainworld/tools/worker_allowlist.py:163-165` (`agy_checks` only allows relative `node trainworld/checks/<name>.mjs ...`) and `:185-187` (absolute `node` paths only under `artifacts/trainworld/scratch/<tree>/`).
- `.tw-trees/t5833/trainworld/checks/boot-smoke.mjs` exists in the tree. Replace #4's boot-smoke command with `node trainworld/checks/boot-smoke.mjs --city nyc` (or add `--port <brief's port>` only if launched with `--game`), which `agy_checks` allows (`backstop_rules` in `agy_session.py:101` denies only `checks/smoke.mjs`) and which starts the tree's own `dev-nowatch.mjs` when run without `--port`.
- Done commands #2 and #4 (`t5833-design2-2026-12-08.md:80,82`): spell out the `venv/Scripts/python.exe trainworld/tools/agent_cargo.py` prefix (as in #1) so Neon doesn't try bare `agent_cargo.py`.
- Minor path typo in `t5833-design2-2026-12-08.md:7`: `service/build.rs` is `trainworld/sim/src/track/service/build.rs` (confirmed `:81-83` stores `net.d_entry(p)?` in `run.segs`, `:69-75,350` for whole lines, and `paths.rs:462-485` for `part_back` steps 1-3).
- `trainworld/TASKS.md:686` still says "I5 joins spine rows by node"; note in the brief that `design2` overrides this (metre-only joins in `join_gaps` and `i5Breaks`).

FAIL
