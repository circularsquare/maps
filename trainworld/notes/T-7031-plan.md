# T-7031 plan: commits on master wait while a landing holds `landing.lock`

Written against master as of 2026-12-18. Tooling only: no game, app, or sim changes; no `GOALS.md` goal is affected; 0 rows added or removed in `docs/track-rules.md`.

## Simplest model and invariant
- **Invariant:** Every automated or orchestrator commit on `master` acquires `trainworld/data/work/landing.lock` *before* touching the main working tree or `.git/index`, and releases it after the commit finishes. Lock order is strictly `landing.lock -> tasks.lock / .git/index.lock` (never wait on `landing.lock` while holding `.git/index.lock` or `tasks.lock`).
- **One owner per runtime** of `trainworld/data/work/landing.lock`:
  - **Node (`checks/agent-tree.mjs`):** already owns `takeLock`, `holdLanding`, and `releaseLanding`, and `node trainworld/checks/agent-tree.mjs:*` is already in `.claude/settings.json`'s Bash and PowerShell allowlists. Adding `agent-tree.mjs commit -m "<msg>" [-- <paths...>]` gives both Claude and Gemini orchestrators one waiting commit path with zero `.claude/settings.json` edits.
  - **Python (`pipeline/shared_lock.py`):** already owns `lock_file_live` and `wait_landing`. Moving `landing_lock` (and `LandingLockRefused`) here from `pipeline/run_commit.py` makes `shared_lock.py` the single Python owner, shared by `pipeline/run_commit.py` and `tools/tasks.py` (`add_plan_call`, the single commit path for `gemini_agent.py`, `codex_agent.py`, and `claude_agent.py` `say` and `resume --note`).
- **Why nothing simpler works:**
  - A Git `pre-commit` hook AB-BA deadlocks: `git commit` locks `.git/index.lock` before invoking `pre-commit`, while `agent-tree.mjs` holds `landing.lock` and needs `.git/index.lock` for `git merge --ff-only`. `.git/hooks/` is also untracked, and `core.hooksPath` would displace the repo's Git LFS hooks.
  - A Claude `PreToolUse` hook alone cannot wait out a landing (10 s timeout in `.claude/settings.json`), does not cover Gemini orchestrators, and lives outside `trainworld/` (cannot land via `agent-tree.mjs finish`).
  - A new standalone Python commit script would require editing uncommitted `.claude/settings.json` to avoid permission prompts, whereas `agent-tree.mjs` is already allowlisted.

## Places that change
- **`trainworld/pipeline/shared_lock.py`** (`LandingLockRefused`, `landing_lock`):
  - Add `LandingLockRefused(Exception)` and context manager `landing_lock(root, what, wait_s=30 * 60, sleep=3, say=None)` using the exact `data/work/landing.lock` protocol (`open(..., "x")` with `{pid, since, what}`, immediate refusal on a live merge window `until`, stale-lock removal only after confirming the raw file content did not change, one waiting message via `say`, and PID-checked unlink on exit).
- **`trainworld/pipeline/run_commit.py`** (`_sync`, `commit`, `Refused`):
  - Call `shared_lock.landing_lock` instead of its local copy; catch `(Refused, shared_lock.LandingLockRefused)` so callers and exit messages stay unchanged.
- **`trainworld/tools/tasks.py`** (`add_plan_call`):
  - Check `branch = git_out(r.root, "rev-parse", "--abbrev-ref", "HEAD").strip()` before writing.
  - When `branch != "master"`, keep current behaviour (write under `FileLock(r.lock)` without taking `landing.lock`, return the "not on master" line) so non-master and non-git unit tests keep passing.
  - When `branch == "master"`, acquire `shared_lock.landing_lock(r.root, f"plan call {tid}", say=print)` *before* `FileLock(r.lock)`, write the plan file, stage if untracked, and commit; catch `shared_lock.LandingLockRefused` in the existing `except` block so a merge window or timeout leaves `say`/`resume` intact (the worker already got its message) and prints the existing fallback hint.
- **`trainworld/checks/agent-tree.mjs`** (`commitOnMaster`, `main` CLI dispatch, header usage comment):
  - Add exported `commitOnMaster({ messages, paths, pollMs })` and `commit` subcommand: `node trainworld/checks/agent-tree.mjs commit -m "<sentence>" [-m "<extra>"] [-- <paths...>]`.
  - Refuse if `HEAD` is not `master`, if no `-m` message is given, or if an unknown flag is passed.
  - Acquire `holdLanding([], pollMs)` and release in `finally`. With `-- <paths...>`, stage any untracked files among `<paths...>` under the lock and run `git commit` with `-m` flags and `-- <paths...>`. Without `-- <paths...>` (after `keep_hunks.py`), refuse if nothing is staged, then commit staged changes. Print the new commit's short hash and subject.
  - Keep `landTree`'s existing `notesOnlyMove` / `LAND_ATTEMPTS` retry as a safety net for manual commits.
- **`trainworld/docs/orchestrator/landing.md`** (`## Commits`):
  - Update the commit habit to use `node trainworld/checks/agent-tree.mjs commit -m "..." -- <paths>` (and without `-- <paths>` after `keep_hunks.py`), noting that it stages new files and waits for `landing.lock`.
- **Tests:**
  - `trainworld/checks/landings.test.mjs`: show `commitOnMaster` waits while a live `landing.lock` is held and commits once released, auto-stages a new file under `-- <paths>`, commits pre-staged hunks with no `--`, and refuses immediately on a live merge window (`until`) or off `master`.
  - `trainworld/tools/test_worker_messages.py`: show `say_cmd` / `tasks.add_plan_call` waits while a live `landing.lock` is held (and does not dirty the plan file until the lock frees), then writes and commits; and refuses cleanly without dirtying the plan file during a live merge window.
  - `trainworld/pipeline/test_freeze_carry.py` (or a new test method in it): confirm `run_commit` still waits on `shared_lock.landing_lock` and refuses on a merge window after deleting its local copy.
- **Stop rule:** All listed tests and `gates.mjs --change tooling` pass; no existing test in `test_brief.py`, `test_worker_messages.py`, `test_freeze_carry.py`, `landings.test.mjs`, or `t5149-locks-settle.mjs` regresses.

## Readers, from a search
- **`data/work/landing.lock`** (one on-disk protocol: Node owner `checks/agent-tree.mjs`, Python owner `pipeline/shared_lock.py`):
  - `trainworld/checks/agent-tree.mjs:1104` (owner: `readLock`, `liveHolder`, `takeLock`, `holdLanding`, `releaseLanding`, `hold`, `release`)
  - `trainworld/pipeline/shared_lock.py:313, :327` (Python owner: `wait_landing`, `app_busy`, and now `landing_lock`)
  - `trainworld/pipeline/run_commit.py:67, :281, :388` (moves to `shared_lock.landing_lock`)
  - `trainworld/pipeline/simbin.py:235` (reads via `shared_lock.wait_landing` / `lock_file_live`)
  - `trainworld/tools/rebuildq.py:500` (reads via `shared_lock.lock_file_live`)
  - `trainworld/board/build.py:304` (reads JSON `pid`/`until`/`tree`; ignores `agent-tree.mjs commit` and `{pid, since, what}` without `tree`)
  - `trainworld/board/watch.py:260` (checks existence; holds off `land together` during the short commit)
  - `trainworld/tools/handoff.py:160` (reads JSON `pid`/`since`/`until` for status line)
  - `trainworld/checks/t5149-locks-settle.mjs:470`, `trainworld/checks/tree-links.test.mjs:16, :38-39, :71`, `trainworld/board/test_running_now.py:82, :157, :232`, `trainworld/board/test_watch.py:108`, `trainworld/tools/ops/test_orch_watchdog.py:76`, `trainworld/tools/test_orch_status.py:124` (tests)
- **`tasks.add_plan_call` / `worker_messages.record_message`** (one owner: `tools/tasks.py`):
  - `trainworld/tools/worker_messages.py:324, :354` (`record_message`, `say_cmd`)
  - `trainworld/tools/gemini_agent.py:1035, :1073` (`resume_run`, `say_cmd`)
  - `trainworld/tools/codex_agent.py:521, :547` (via `gemini_agent.resume_run` and `worker_messages.say_cmd`)
  - `trainworld/tools/claude_agent.py:616, :643` (via `gemini_agent.resume_run` and `worker_messages.say_cmd`)
  - `trainworld/tools/test_brief.py:147, :160` (tests; non-master / non-git)
  - `trainworld/tools/test_worker_messages.py:47, :81` (tests; master git repo)

## Deletes
- `trainworld/pipeline/run_commit.py`: delete duplicate `landing_lock` and its helper `_read` (folded into `trainworld/pipeline/shared_lock.py`).

## What the player will see
Nothing. This is internal agent and orchestrator tooling; no game code, player text, or changelog item changes.

## Not asked for
- **Backstop for raw `git commit` in Claude orchestrators?** Should we also add a fast (<50 ms) check in `.claude/hooks/orchestrator.py` (`code_guard`) that refuses raw `git commit` on master while `landing.lock` is live and points to `agent-tree.mjs commit`? Out of this build because `.claude/` sits outside `trainworld/` (cannot land via `agent-tree.mjs finish`) and wasn't asked for; easy follow-up by hand if wanted.

## Edit time and derived state
- **Edit time:** N/A (tooling only; touches no game, sim, or app code).
- **Derived state:** None.

## Production files
- `trainworld/pipeline/shared_lock.py`
- `trainworld/pipeline/run_commit.py`
- `trainworld/tools/tasks.py`
- `trainworld/checks/agent-tree.mjs`
- `trainworld/checks/landings.test.mjs`
- `trainworld/tools/test_worker_messages.py`
- `trainworld/pipeline/test_freeze_carry.py`
- `trainworld/docs/orchestrator/landing.md`

## Done command, fixtures, and budget
- **Commands (tooling only; no game runs, no Rust/WASM builds):**
  - `node --test trainworld/checks/landings.test.mjs`
  - `node trainworld/checks/t5149-locks-settle.mjs`
  - `venv/Scripts/python.exe -m unittest trainworld/tools/test_worker_messages.py trainworld/tools/test_brief.py trainworld/pipeline/test_freeze_carry.py`
  - `node trainworld/checks/gates.mjs --change tooling`
- **Fixtures to copy:** temp git repo + `TW_TEST_ROOT` pattern in `trainworld/checks/landings.test.mjs` (`all trees prepare before the first lock`); temp git repo + `testroot.make(self)` pattern in `trainworld/tools/test_worker_messages.py` (`test_say_commits_answer_then_correction_on_each_plan_separately`).

## Estimate and builder
- **Similar tooling landings (`notes/landings.jsonl` & `launches.jsonl`):** T-7041 (+144/-18 lines, ~63 min), T-6922 (+123/-58 lines, ~49 min), T-6985 (+18/-10 lines, ~4 min).
- **Estimate:** ~100 lines added, ~35 removed across 5 code/test files + 1 doc: **30–45 min**.
- **Builder:** Gemini Neon.

VERDICT: simplest
