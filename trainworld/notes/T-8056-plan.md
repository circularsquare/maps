# T-8056 plan: the idle nudge lists every task that can start

The design is part A of `idle-slots-2026-12-27.md`; its check is `idle-slots-check.md` (part A passes, part B, the Stop hook, waits until
part A has been tried for two days). Sonnet, about 40 minutes.

Settled on top of the design:
- Every gap the check names for part A goes in: the board's "Waiting on you" column only for `{waits:Anita}`; the tests that mock removed
  names; `run_history.ALL_RUN_DIRS`; of two queued tasks holding the same file only the first is listed; agents are counted as the launch
  counts them; `hold` and `unhold` leave `{waits:Anita}` alone.
- No `start-now.json`, no `pause`, no Stop hook.
- The nudge also names plans to write or check, as work that can start.
- Doc rule wordings go to Anita first: the exact old and new text in the report, no edit.
- The nudge runs in under 2 seconds.

## Production files

- `trainworld/tools/tasks.py`
- `trainworld/board/watch.py`
- `trainworld/board/build.py`
- `trainworld/tools/brief.py`
- `trainworld/tools/test_upnext_short.py`
- `trainworld/tools/test_running_now.py`
