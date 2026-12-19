1.
VERDICT: simplest
- Deleting `"agy-cli.log"` from `RUN_LOGS` ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1417)) and deleting `tree_mtime` ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1471-L1491)) reduces `quiet_minutes` to `max(started, run_log_mtime)` with no new signal or parsing.
- Keeping `runner.txt` is sound: `say()` in [gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L787-L791) and [codex_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/codex_agent.py#L290-L292) writes only on lifecycle events, never on a timer.
- Leaving the unused `claude_agent.py` fallback out of `RUN_LOGS` is simpler than switching it to `stream-json` ([claude_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/claude_agent.py#L431), [claude_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/claude_agent.py#L485)), and matches the orchestrator's note.

2. edit time ok
- Agent tooling only; no game code touched. Removing `tree_mtime` also drops a `git ls-files` subprocess call per stale agent in `watch.py`'s 5-minute pass ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1478)).

3. derived state: none
- `quiet_minutes` reads `started` and `os.path.getmtime` on `RUN_LOGS` on each look ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1463), [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1499-L1506)); `watch-state.json`'s `told` set is unchanged ([watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L197-L198)).

4. visible: as asked
- Nothing visible to the player; the orchestrator gets `[watch, automatic] quiet:` lines for a hung Gemini worker within 45–50 minutes of its last session step, as T-7167 asks ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1188-L1190)).

4b. limits: ok
- No fixed speed or memory stop rule, no penalty/rule/test limit removed, and 0 track rule rows added or edited.

5. gaps: none
- Readers verified by `git grep` match the plan: `RUN_LOGS` ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1417), [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1424)), `run_log_mtime` ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1422), [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1503)), `tree_mtime` ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1471), [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1505) only), `quiet_minutes` ([watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L191), [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1633), [test_quiet.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_quiet.py#L75-L88)), `STALE_MIN` ([tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L97), [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1504), [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1634), [watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L192), [test_quiet.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_quiet.py#L76), [test_quiet.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_quiet.py#L83)).
- Nothing parses the quiet line wording ([watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L194), [tasks.py](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L1635)): [test_quiet.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_quiet.py#L101-L109) checks agent names only, and [test_watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/test_watch.py#L285-L300) mocks `quiet_lines`.
- Done commands (`unittest` on `test_quiet.py` and `test_watch.py`, plus `gates.mjs --change tooling`) and fixture (`_make_root` in [test_quiet.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_quiet.py#L32-L40)) are right; no off-by-default option or edit-pricing step is added.

6. goals: none further away
- [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1188) carries no `{goal:...}` tag; tooling-only change does not move any goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md).

CHECK: PASS
