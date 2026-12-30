# T-8436 plan: one start and one finish for the three agent runners

**Call made mid-build, 12-30 08:46 (orchestrator, to t8436):** Opus reviewed it (C:/Users/anita/projects/maps/trainworld/notes/T-8436-review.md): the code is right, one gap in the tests. In the three new tests assert exactly one release_cores call with the tree's name, that pid is os.getpid(), and the saved values of account and effort, not only their names. Also a resume of a run that ended with an unanswered question, if it is a few lines. And drop the leftover 'import win_pin as win_pin' in claude_agent.py by patching gemini_agent.win_pin. Then report done.

`gemini_agent.py`, `claude_agent.py` and `codex_agent.py` (trainworld/tools) each carry their own copy of how a run opens and how it closes. Since 10-20, 15 commits touched the codex runner, and 11 of those touched all three files.

**Rule.** A run is opened and closed by one pair of functions in gemini_agent.py, where the shared helpers already are. A runner file holds only what its own program needs.

**Steps**
1. `open_run(a, runs_dir, aside, **extra)` in gemini_agent.py, returning a small object with `run_dir`, `state_path`, `state`, `changed_before`, `say`, `t0` and the open log. It does what gemini `run` 872-895, claude 430-466 and codex 278-315 do: pin the process, make the folder, fill the state, on a resume reopen the old state and set the earlier files aside, save, open runner.txt. `aside` is the runner's own list of files; `extra` is its own state fields (`trial`; `account` and the effort default; `hook`).
2. `finish_run(run, a, tree, text, status, ...)` in gemini_agent.py for what is the same in gemini 1025-1052, claude 584-621 and codex 476-527: `runner_report`, report.md, the inbox entry, the last state, `announce`, the log line, close. Takes the foot, the inbox kind, session, agent id and description, and the state fields to add.
3. `end_work(run, a, tree, before, started)` for the part before the foot is written: close the game, release the cores, fill `state["changed"]`, give the minutes. Codex keeps `cleanup_rules` before it and `close_extra_games`, the rollout and token records after it.
4. `dispatch(a, start, run, resume, stop, say)` for the `main()` tail the three share.

Keep as they are: each runner's middle part (session, prompt, wrap-up), its foot, codex's exit code 3 for a usage limit, gemini's steps.txt and `migrate_count` (called on the old state before it is reopened), and `hook` missing from gemini's state.

Two differences to settle on the way:
- Gemini names a run folder to the minute and the others to the second, so two direct `run`s of one name in a minute share a folder (`start` already uses seconds). Use seconds for all.
- Codex calls `runner_report` without `state, say`. **No fault today**: they matter only for a diagnosis, which the codex runner refuses. With one function the difference goes.

The tests replace `gemini_agent.close_game`, `release_cores`, `sh` and `runner_report`'s helpers by name, so the new functions must live in gemini_agent.py and call them as module functions. No new file.

**What proves nothing changed.** `test_gemini_agent.py`, `test_claude_agent.py`, `test_codex_agent.py`, `test_worker_messages.py` and `test_close_check.py` pass with no expected result edited. `--dry-run` of claude and codex prints the same as master's. Compare the keys of a state.json written in each runner's test before and after: `list`, `stop`, `resume` and the board read them. Runs already going keep the code they loaded; a `resume` after the landing reads the old state.json, whose format stays.

**Lines gone:** about 75 net. The survey said 110-130, but it didn't count the calls and the arguments the three still need. The gain is that the next change to a run's start or end is made once.

**Held files:** none.

Budget: tooling

## Production files

- `trainworld/tools/gemini_agent.py`
- `trainworld/tools/claude_agent.py`
- `trainworld/tools/codex_agent.py`

## From the plan check (12-30, notes/T-8436-check.md): these win over the text above

1. `hook` is no fresh-only field: it is set after the resume branch when the runner uses it, so a resumed old run gets it too. Keep it apart from `trial`, `account` and `effort`.
2. A worker can't run `claude_agent.py` or `codex_agent.py`, not even with `--dry-run`: leave that step out. The orchestrator does the dry runs of all three before the landing.
3. Tests first, before the code moves, and passing on the old code: `gemini_agent.run(resume=True)` with an old `state.json` (fields kept, no `hook`), a question answered in a Codex run, and a run whose worker process died, for Claude and Codex. They must pass unchanged after the move.
4. Runs started with the old code are resumed with the new one: state, report header and inbox record keep their fields.
