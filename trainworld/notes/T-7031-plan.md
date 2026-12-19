# T-7031 plan: retry `landTree` fast-forward merge on transient `.git/index.lock`

**Call before build (orchestrator 19, 12-18 20:45):** fold in every fix in notes/T-7031-check.md (PASS WITH FIXES); where one conflicts with the plan below, the check wins.

Written against master as of 2026-12-18. Tooling only: no game, app, or sim changes; T-7031 has no `{goal:...}` tag and no `GOALS.md` goal is affected; 0 rows added or removed in `docs/track-rules.md`.

## Simplest model and invariant
- **Invariant:** A landing's `git merge --ff-only` into `master` never fails immediately on a transient `.git/index.lock` while `master` is unchanged; it retries a bounded number of times, a few seconds apart, and hands off any `master` move that lands meanwhile to `landTree`'s existing `notesOnlyMove` rebase path.
- **One owner:** `trainworld/checks/agent-tree.mjs` (`ffMerge`, called by `landTree`). No other script or lock protocol changes.
- **Why nothing simpler works:**
  - `finish-t6574-20261218T233733.log` (lines 462–480) shows `landTree` already handled master moving by notes-only (rebased and kept checks without spending an attempt), then failed on the second `git merge --ff-only` because another git process briefly held `.git/index.lock` (`Unable to create '.../.git/index.lock': File exists`) while `master` had not moved.
  - Routing commits through `landing.lock` is strictly more complex and still misses non-commit index writers (`git add`, `checks/keep_hunks.py`, `git stash`, raw `git commit`), blocks orchestrator and `add_plan_call` commits for up to 120-minute merge windows, and blocks `say`/`resume` behind 10–30 minute landings.
  - Auto-deleting `.git/index.lock` is unsafe because a live git process may own it. A bounded retry of the merge in `landTree` is the smallest change that covers every writer to the main tree's index.

## Places that change
- **`trainworld/checks/agent-tree.mjs`** (`ffMerge`, `landTree`, exports):
  - Add exported helper `ffMerge(root, branch, base, { attempts, waitMs, sleep, onRetry } = {})` (defaults: e.g. 5 attempts, 2000–3000 ms apart via existing `sleepMs`) that runs `git -C <root> merge -q --ff-only <branch>` with captured stdout/stderr (writing to `LOG` when `LOG` is set, so stderr is always inspectable in both `finish` and `land` modes — `gitLoud` currently uses `stdio: 'inherit'` when `!LOG`, which hides stderr from the caught error).
  - On non-zero exit:
    1. Check `git(root, 'rev-parse', 'master') !== base`. If `master` moved (before or during a retry wait), stop immediately and return `{ ok: false, moved: true }`.
    2. If `master` is unchanged and git's output names `index.lock` (e.g. `Unable to create ...index.lock` / `index.lock.*File exists`) and attempts remain, log a one-line retry note via `say` (or `onRetry`), sleep `waitMs`, and retry the merge.
    3. If attempts are exhausted on `index.lock`, return `{ ok: false, moved: false, locked: true, detail }` without deleting `.git/index.lock`.
    4. For any other error, stop on the first try without sleeping and return `{ ok: false, moved: false, locked: false, detail }`.
  - Update `landTree` (replacing the single `gitLoud(maps, 'merge', '-q', '--ff-only', branch)` `try`/`catch`) to call `ffMerge(maps, branch, base)`:
    - On `moved`: keep the existing `previous = base; continue;` (which triggers `notesOnlyMove` re-use when the concurrent commit touched only notes/docs).
    - On `locked`: fail with a message naming `.git/index.lock` (and that the commit waits on the branch, nothing of master was changed; land again).
    - Otherwise: run the existing `mainBlockers` check and existing refusal message.
- **Tests (`trainworld/checks/landings.test.mjs`):**
  - Add a test suite for `ffMerge` against a real temp git repo (short `waitMs`) showing:
    1. A transient `.git/index.lock` removed before retries run out succeeds and fast-forwards `master` to `branch`.
    2. If `.git/index.lock` clears and `master` advances to another commit before the retry, `ffMerge` stops retrying and returns `moved: true`.
    3. A persistent `.git/index.lock` stops after the bounded attempts, returns `locked: true`, and leaves `.git/index.lock` untouched.
    4. A non-lock merge failure (e.g. an untracked/dirty conflicting file while `master` is unchanged) fails on attempt 1 with no retries and `locked: false`.
- **Stop rule:** `node --test trainworld/checks/landings.test.mjs` and `node trainworld/checks/gates.mjs --change tooling` pass with zero regressions.

## Readers, from a search
- **`landTree`** (one owner: `trainworld/checks/agent-tree.mjs`):
  - `trainworld/checks/agent-tree.mjs:1023` (definition; `:1074` is the only `git merge --ff-only` into `maps`)
  - `trainworld/checks/agent-tree.mjs:1630` (`finishRound`, `finish` subcommand)
  - `trainworld/checks/agent-tree.mjs:1901` (`main`, `land` subcommand)
- **`ffMerge`** (new export from `trainworld/checks/agent-tree.mjs`):
  - `trainworld/checks/agent-tree.mjs` (`landTree`)
  - `trainworld/checks/landings.test.mjs` (new unit test)

## Check gaps resolved (from `trainworld/notes/T-7031-check.md`)
- **Wrong cause:** Fixed — targets the transient `.git/index.lock` failure in `finish-t6574-20261218T233733.log:473-480` and leans on existing `notesOnlyMove` re-use.
- **Merge windows blocking orchestrator / `add_plan_call` commits:** Removed — commits never take `landing.lock`.
- **Long blocking in `say`/`resume` and Bash timeout leaving a held lock:** Removed — no `landing.lock` wait in `say`, `resume`, or a commit wrapper.
- **`keep_hunks.py`, `git add`, and raw Gemini commits uncovered:** Removed — retrying the merge on `.git/index.lock` covers every writer to the main tree's index.
- **Worker allowlist for done commands:** Checked in `trainworld/tools/worker_allowlist.py` — both Gemini and Claude workers are allowed to run both done commands (`node_test_form` at `:208-210`, `agy_more_allow` at `:368`, `checks_scripts`/`agy_checks` at `:289, :299`, `claude_allow` at `:561`).

## Deletes
None.

## What the player will see
Nothing. This is internal landing tooling; no game code, player text, or changelog item changes.

## Not asked for
None. (Auto-deleting a stale `.git/index.lock` is intentionally omitted because removing a live git process's lock risks index corruption.)

## Edit time and derived state
- **Edit time:** N/A (tooling only; touches no game, sim, or app code).
- **Derived state:** None.

## Production files
- `trainworld/checks/agent-tree.mjs`
- `trainworld/checks/landings.test.mjs`

## Done command, fixtures, and budget
- **Commands (both allowed for Gemini and Claude workers per `trainworld/tools/worker_allowlist.py`; tooling only, no game runs or Rust/WASM builds):**
  - `node --test trainworld/checks/landings.test.mjs`
  - `node trainworld/checks/gates.mjs --change tooling`
- **Fixture to copy:** temp git repo helper pattern in `trainworld/checks/landings.test.mjs` (`continue stages only resolved conflicts and checks the staged version on retry`).

## Estimate and builder
- **Similar tooling landings (`notes/landings.jsonl`):** T-6985 (+18/-10 lines, ~4 min), T-6922 (+123/-58 lines, ~49 min).
- **Estimate:** ~40–60 lines added across 2 files (`agent-tree.mjs` and `landings.test.mjs`): **15–25 min**.
- **Builder:** Gemini Neon.

VERDICT: simplest
