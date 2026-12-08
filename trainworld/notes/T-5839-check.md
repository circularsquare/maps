VERDICT: simplest
The worker emits `Fate: done` or `Fate: left: ...` once, [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L875) enforces it at `done` (reused by [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1288) via `--dry-run`, matching `--left`), and the daily audit is one `JOBS` row in [recurring.py](file:///C:/Users/anita/projects/maps/trainworld/tools/recurring.py#L29-L45).

edit time ok
Tooling only (`tasks.py`, `brief.py`, `agent-tree.mjs`, `recurring.py`, docs/tests); touches no sim or app edit path.

derived state: none
Reads existing report JSONs, `notes/T-<id>.md`, and `TASKS.md` on demand; `notes/recurring.json` is existing `recurring.py` state.

visible: as asked
No player-facing change; matches Anita's 12-08 go in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L246-L247).

gaps: missing done command, `--dry-run` lock bug, `test_request_dismiss.py` Namespace, worktree `## Deletes`, and `JOBS` order
Callers of `finish`/`tasks.py done`: [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1301-L1305), [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1471), [test_request_dismiss.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_request_dismiss.py#L66) (passes `Namespace` without `rest`/`dry_run`—use `getattr`); move `done` under `not a.dry_run` in `tasks.py:1305` so `done --dry-run` does not lock or call `refresh_board`.
In `parseFinish` ([agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1325-L1340)), check the worktree's `notes/T-<id>.md` (not only main) for auto `## Deletes`; append `close-audit` at the end of `JOBS` so [test_recurring.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_recurring.py#L63-L67) (`T-42`/`T-43`) still passes.
Done command (not in plan): workers are refused `tasks.py` and `agent-tree.mjs finish` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L32-L33), [L70](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L70)), so run `venv/Scripts/python.exe -m unittest trainworld/tools/test_<new>.py trainworld/tools/test_recurring.py trainworld/tools/test_brief.py trainworld/tools/test_request_dismiss.py`, `node --check trainworld/checks/agent-tree.mjs`, and `node trainworld/checks/gates.mjs --change tooling` (all allowed).
