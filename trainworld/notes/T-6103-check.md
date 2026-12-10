VERDICT: simplest
- `notes/asks-log.jsonl` + open `notes/asks.json` (`asks.py:53, 114`) already record every filed ask, so deriving "filed" from them avoids a second synced flag on reports.
- Sharing one `unfiled_refusal` helper across the three `Box.mark_read` paths (`reports.py:557, 618`; `tasks.py:1105`) is needed because `tasks.py finish` must refuse before `--dry-run` and before mutating `ARCHIVE.md`/`TASKS.md` (`tasks.py:1015-1052`), while `hook` silently leaves helper reports unread.
- Checking `DECISIONS.md` sources in `tasks.py:1362-1369` reuses the existing date-gated loop (`DECISIONS_LEGACY_BEFORE`).

2. edit time ok
- Tooling only (`reports.py`, `tasks.py`, unit tests, docs); no game or edit-path code is touched.

3. derived state: none
- "Filed" is read from `notes/asks-log.jsonl` and `notes/asks.json` on each call; no new fields or state files are stored.

4. visible: as asked
- Tooling/orchestrator only; nothing in the game changes, matching her 12-10 yes on `T-6103` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L734-L736)).

4b. limits: ok
- No speed/memory stop rules. The only relaxed behavior (`--file-asks` filing report lines only, not `notes/T-*.md`, and `ask_line` replacing `\bask anita\b`) is explicitly named with its reason and test update (`test_reports_asks.py:68-77`).

5. gaps: two done commands are refused for a Neon worker, one minor readers-table omission, and one date-parsing guard to make explicit:
- **Done command (`worker_allowlist.py`):** `tasks.py` and `reports.py` are both in `REFUSED_SCRIPTS` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L72)), so a Gemini Neon worker cannot run `tasks.py --root <tree>/trainworld check` or `reports.py --root <tree>/trainworld list` from the plan's Done section ([T-6103-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6103-plan.md#L117-L120)). Move those two smoke checks to the orchestrator at landing (the `python -m unittest` and `gates.mjs` commands are allowed at [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L62) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L235)).
- **Readers table:** `ASK_ANITA`/`anita_asks`/`file_asks`/`print_asks` ([reports.py](file:///C:/Users/anita/projects/maps/trainworld/tools/reports.py#L267-L312), [test_reports_asks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_reports_asks.py#L51-L77)), `Box.mark_read`/`read_task` ([reports.py](file:///C:/Users/anita/projects/maps/trainworld/tools/reports.py#L182-L200), [reports.py](file:///C:/Users/anita/projects/maps/trainworld/tools/reports.py#L557), [reports.py](file:///C:/Users/anita/projects/maps/trainworld/tools/reports.py#L618), [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1105)), and `DECISIONS` checks ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1362-L1374), [doc_lint.py](file:///C:/Users/anita/projects/maps/trainworld/checks/doc_lint.py#L153-L157)) all match the codebase. One omitted reader of `asks-log.jsonl`: [actions.py](file:///C:/Users/anita/projects/maps/trainworld/board/actions.py#L83) (and [test_actions.py](file:///C:/Users/anita/projects/maps/trainworld/board/test_actions.py#L101))—unaffected since the log format is unchanged.
- **`DECISIONS.md` date check:** [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1366) uses a bare slice `l[2:12] < DECISIONS_LEGACY_BEFORE`; for `>= DECISIONS_SOURCE_FROM`, match `^- (\d{4}-\d{2}-\d{2})\b` so any non-dated `- ` bullet is not falsely flagged.
- **`file_asks` title stripping:** [reports.py](file:///C:/Users/anita/projects/maps/trainworld/tools/reports.py#L298) strips `ASK_ANITA` and `.strip(" :-*")`; when replacing `ASK_ANITA`, also strip leading `>` and `` ` `` from `title` (and ensure `hook` at [reports.py](file:///C:/Users/anita/projects/maps/trainworld/tools/reports.py#L556-L559) does not fall through to `box.announce(rec)` when skipping `mark_read` for a helper with unfiled asks).
- **Fixtures and callers:** the temp-root fixtures in `test_reports_asks.py`, `test_done_guard.py`, and `test_decisions_check.py` (whose existing `DECISIONS_LEGACY_BEFORE` entry at line 39 predates `DECISIONS_SOURCE_FROM`) and `agent-tree.mjs` calling `tasks.py done --dry-run` ([agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1316-L1323)) all fit the plan.

CHECK: PASS WITH FIXES
