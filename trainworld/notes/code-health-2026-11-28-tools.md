# Code health review 2026-11-28: tools, checks, board

Area: `trainworld/tools` (about 100 files: orchestrator tooling, benches, deploy, AWS, Gemini, country helpers), `trainworld/checks` (377 files: 326 task-named checks, about 44 standing tools, `lib/`, fixtures, 52 retired in `old/`) and `trainworld/board` (7 files). About 86k lines in all, 45.6k of them task checks. The state is fair. The pieces are small, mostly well commented and each has a clear owner, and the checks all share one plumbing file (`checks/lib.mjs`, imported by 331 files). The costs are in three places. The task file (TASKS.md) and the core ledger are read by many tools that each have their own parser, so a format change has to be found and made several times (T-4645 today was one). Nobody knows which of the 326 checks still pass. And a few small leftovers send agents the wrong way: tools that were replaced, a merge rule for docs that are no longer append-only, a lint written for the old task format. Track rework (tw/track) was skipped as asked. Only the landing tool's tw/track support is mentioned, as code that goes dead once T-4521 merges.

Method: line counts, `git log` since 2026-10-28, `rg` across the area, reading the hot files. No runs. Sizes are minutes of one agent.

## 1. The task file is parsed in eight places, and task status is worked out three ways

- **What**: TASKS.md's head line (`- T-### [P#] {tags} title (taking, date, agent x)`) has its own regex in `tools/tasks.py` (HEAD, TAKING, LTAG), `board/build.py` (TASK_RE, PRI_RE, TAG_RE, TAKING_RE, FIELD_RE; the most tolerant one), `board/watch.py` (HEAD), `tools/restructure_tasks.py`, `checks/mark_taking.py`, `checks/doc_lint.py`, `tools/brief.py` and `tools/agent_tokens.py` (`{L:}` by hand). Whether a task is open, ready or parked is worked out separately in `board/build.py` (`task_status` plus `p4 = P4 and status in (ready, after)`), `board/history.py` (P4 **or under Someday**, same statuses) and `board/watch.py` (`idle_line`: P1-P3 with no `(taking`, `{waits:` or `{after:` substring). The same problems are checked twice: duplicate ids, a line tag LINES.md doesn't have, open and archived at once (tasks.py `check`, build.py warnings, doc_lint `both`).
- **Cost**: T-4645 (today) changed how the taking mark sits in titles and had to touch tasks.py, build.py and board.js. The ten-word title cap lives in tasks.py only, so the board and watch count words differently if they ever need to. A small bug of this kind is already there: `watch.py idle_line` builds `onboard = {a.get("task")}` from the whole `"T-1, T-2"` string, so an agent holding two tasks never matches either. It is harmless today only because the `(taking` test catches those tasks first.
- **Fix**: one module, `tools/taskfile.py`, with build.py's parser (head, tags, fields, section, taking mark), `status(task, board)`, `counted(task)` (the parked rule, once) and the mark's format. tasks.py, build.py, history.py, watch.py, brief.py and agent_tokens.py import it. tasks.py `check` stays the one validator, and build.py's warnings call it. Delete mark_taking.py and restructure_tasks.py (finding 8).
- **Size**: 75 min. **P2**.

## 2. Nobody knows which of the 326 checks still pass

- **What**: `checks/` holds 326 task-named checks (45.6k lines). `checks/INDEX.md` counts runs from transcripts: since 2026-11-01, 23 never ran, 87 ran at most twice and 179 at most five times. 103 were last committed before 11-10. Its BROKEN column comes from a hand-kept dict in `tools/checks_index.py` that is empty, so INDEX shows nothing broken because nobody has looked. Only 19 run in smoke. Most checks drive the game through internals (about 3,000 `window.tw.*` / `window.twDemand.*` references in 291 files). Only 20 use the player-path harness `checks/lib/play.mjs` that CLAUDE.md points new checks at. `old/` keeps 52 retired checks (7.2k lines) in the tree.
- **Cost**: CLAUDE.md asks agents to grep INDEX.md before writing a check. An agent that finds one there can't tell whether it works, so it either trusts a dead check or writes a new one. A refactor of an internal (`tw.world`, `tw.client`) breaks checks quietly, and nothing reports it until someone runs that one check. Track rework will change many of the internals these checks read. (A static scan of the `window.tw.a.b` paths the checks use found only 2 of 112 names missing from `app/src`. Plain name rot is small. The unknown is behaviour.)
- **Fix**: a sweep mode in checks_index.py (or a small `checks/sweep.mjs`) that runs every non-smoke check once on master, each with a time limit, and writes the result into INDEX's BROKEN column, replacing the hand list. Run it as part of the batch review or release breadth (docs/orchestrator.md), not in trees. A check broken in two sweeps in a row moves to `old/` with its reason. Delete `old/` from the tree (git keeps it). After T-4521 merges, run the first sweep on master before filing track fixes.
- **Size**: 45 min for the tool. The sweep itself is a long background run (Playwright, claims its own cores). **P2**.

## 3. Atomic file writes are copied about 15 times, and only some retry on Windows

- **What**: write to `.tmp`, then `os.replace` is written out by hand in `tools/tasks.py` (twice: `write` and `save_board`), `tools/reports.py` (three times, one of them board-live.json), `tools/asks.py`, `tools/changelog.py`, `tools/agent_tokens.py`, `board/build.py`, `board/history.py` (twice), `tools/gemini_agent.py`, `tools/agy_session.py`, `tools/deploy.py` and others. Windows refuses the replace while another process has the file open. `tasks.py write` retries (added in d66ec7f14 after it happened), and `pipeline/shared_lock.write_atomic` retries 80 times. Every other copy, including tasks.py's own `save_board` for `notes/board-live.json`, fails on the first refusal.
- **Cost**: board-live.json, data.json and the changelog are read all the time by serve.py, the board page (it polls every 15 s), watch.py and the hooks. A refused replace leaves the `.tmp` file behind and makes the tool exit with a traceback partway through a bookkeeping step (`tasks.py start` has already written TASKS.md by the time `save_board` runs, so the two files disagree and `tasks.py check` flags it).
- **Fix**: `tools/fileio.py` with `write_atomic(path, text)` (retrying like shared_lock's), `read_json` and `FileLock` (moved from filelock.py, kept importable), used by every tool above. Or import `pipeline/shared_lock` if tools may depend on pipeline/; the pipeline area's reviewer may prefer one copy for both.
- **Size**: 40 min. **P2**.

## 4. The core ledger has about 12 hand-written clients, and four regexes read its printed list

- **What**: `cores.py list` prints a line meant for people (`claimed 11 of cap 14 (machine 16), free 3`). `board/build.py` (two regexes, including one for each claim row), `board/watch.py` (two different ones, `of cap (\d+).*?free (\d+)` and `claimed (\d+) of cap (\d+)`), `tools/bench_gate.mjs` and `tools/handoff.py` scrape it. `claim()` and `release()` are copied word for word in `tools/edit_bench.mjs` and `tools/perf_bench.mjs` (including the `TW_CORE_HOLD` shortcut), while `checks/cores.mjs` already has a claim for checks. More claim and release calls sit in gemini_agent.py, snaptrack.py, agent_cargo.py and bench_hold.ps1.
- **Cost**: rewording that one line of cores.py output would quietly turn off the board's ledger panel, watch.py's idle nudge (it then reads "cores unknown" and holds back) and the busy line, and the benches' NOISY stamp. None of these fail loudly. The `regex` returns None and the caller carries on.
- **Fix**: `cores.py list --json` (claims, claimed, cap, machine, free), read by build.py, watch.py, handoff.py and bench_gate.mjs. edit_bench and perf_bench import claim and release from bench_gate.mjs (or checks/cores.mjs). cores.py sits at the maps root, so the `--json` flag is a small change outside this area. Name it in the task.
- **Size**: 35 min. **P3**.

## 5. Docs and notes are merged as if they were append-only

- **What**: `checks/agent-tree.mjs` `APPEND_ONLY = /DECISIONS.md|ARCHIVE.md|notes/*.md|research/*.md/`. On a rebase or sync conflict in those files it keeps both sides (master's first) and lands without a word. ARCHIVE.md really is add-only. DECISIONS.md is now rewritten in place by area (its header, 11-28). notes/ is "move, merge, delete" (CLAUDE.md). A task note's sections are rewritten as a task goes on.
- **Cost**: when both sides rewrote the same DECISIONS entry or note section, the landed file has both versions, the old one included. Nothing in the finish log says so. notes/T-4120.md listed this a few days ago ("a branch that replaced an entry can land with the old one too"). It is not fixed and has no task.
- **Fix**: keep the automatic keep-both only for ARCHIVE.md. For DECISIONS.md, notes/ and research/, keep both but print a WARNING naming each file in the finish line and log, so the orchestrator reads the result before reporting. Or stop on those files as on any other conflict.
- **Size**: 20 min. **P2** (the failure is silent).

## 6. agent-tree.mjs: the landing tool's biggest function, and support for tw/track that goes dead soon

- **What**: `checks/agent-tree.mjs` (759 lines, 11 commits in a month) lands every tree. `finishTree` is 151 lines and runs five steps with the dry run on its own branch inside step 2. The dry run re-states the landing preconditions (nothing outside trainworld/, nothing to land, the target checkout clean) instead of calling the checks `landTree` uses, so the two can drift. About 80 lines (`--into`, `intoOf`, `syncTrack` at 120 lines, `next-track.json` parking) exist only for the tw/track branch. The 30-line header comment is the only usage doc and mixes in history (T-2631, T-3665, T-4180).
- **Cost**: the two bugs that lost or nearly lost work this month (T-4180: merges on a branch were dropped; T-4571: the WASM rebuild raced a world run) were both in this file. Each fix had to be made on both the master and track paths.
- **Fix**: after T-4521 merges, remove the tw/track support (sync-track, `--into`, next-track.json). Split finishTree into one function per step, with the dry run calling the same precondition checks. Cut the header to usage. Since this is a tool and not a check, it could move to `tools/` then (allowlists and docs name the path, so only together with that cleanup).
- **Size**: 60 min, after T-4521. **P3**.

## 7. doc_lint.py checks the old task format and is not on any routine

- **What**: `checks/doc_lint.py` was last changed 11-09, before the structured task format (T-3394, 11-16). Its `unblocked` and `stages-done` kinds read prose ("waits on T-x", "stages T-x to T-y"). TASKS.md has none of that now and has 145 `{after:}` tags. `for-anita` reads notes/for-anita.md, which no longer exists. `both` repeats tasks.py `check`. Its DECISIONS limit is 80 words where tasks.py says 50 (noted in notes/T-4120.md, not fixed). CLAUDE.md and docs/orchestrator.md don't mention it. Its doc half (dead-name, key, dead-link, long-section, update) is useful and nothing else does it.
- **Cost**: the two limits disagree, and a run reports the 80-word one as the rule. Tasks whose `{after:}` task is already archived go unflagged (the `unblocked` check would have caught them under the old format).
- **Fix**: delete the task kinds from doc_lint. Add one rule to tasks.py `check`: an `{after:T-x}` whose T-x is archived. Make doc_lint docs-only and put it on the release or weekly chore list in docs/orchestrator.md.
- **Size**: 30 min. **P3**.

## 8. Finished one-offs and a replaced tool are still in the tree

- **What**: `tools/restructure_tasks.py` (279 lines, the T-3394 migration, done), `tools/split_track.py` (the T-3873 file split, done) and `checks/mark_taking.py`. mark_taking was replaced by `tasks.py start`. It writes TASKS.md without `notes/tasks.lock` and without adding the agent to board-live.json, so every mark it makes fails `tasks.py check` ("taking mark for agent ... who is not in board-live.json"). It is still allowlisted four times in `.claude/settings.json` and listed in `docs/code-map.md`. Also `checks/old/` (finding 2).
- **Cost**: an agent grepping for how to mark a task finds the allowlisted script first. The one-offs add 400 lines to every grep of tools/.
- **Fix**: delete the three files. Remove their settings.json allowlist lines, the code-map line and the opensource EXCLUDE entries. settings.json is outside this area, so name it in the task and leave the change to the orchestrator.
- **Size**: 15 min. **P3**.

## 9. board.js is one 2,600-line script with three views

- **What**: `board/board.js` (2,626 lines) is the hottest file in the area (27 commits since 10-28). It is one plain script holding the board, requests and changelog views, about 40 module-level mutable variables (`DATA`, `VIEW`, `INBOX`, `panel`, `CL`, `REQ`, `groupForm`, ...) and shared helpers (`el`, `md`, `inline`, `images`, `resizable`). The functions themselves are small (the biggest is 90 lines). `board/board.css` (694 lines) changes alongside it.
- **Cost**: every board task (T-3424 to T-4645, roughly one every two days) reads or greps the whole file to find its view, and the shared globals make it hard to tell what a change to `panel` or `VIEW` reaches.
- **Fix**: ES modules loaded from index.html: `common.js` (el, md, inline, images, resizable, load and poll), `board-view.js`, `requests.js`, `changelog.js` (clItem to drawChangelog, about 2200-2550 now). Each view keeps its own state object. Only moves, no behaviour change.
- **Size**: 75 min. **P3**.

## Not findings (looked at, fine for now)

- `checks/pack_gate.py` (1,379 lines) is long but split into functions under 120 lines, and only 8 commits this month. `tools/deploy.py` (747) and `tools/ops/check_resources.py` (`main` is 274 lines) are the next to watch if they keep growing.
- `tools/feedback-inbox/index.html` copies `el` and `ago` from board.js. It is a separate page served separately, not worth a shared file.
- About 44 files in checks/ are tools, not checks (agent-tree, dev-nowatch, wait, play, l10n, pack_gate, keep_hunks, token_usage). This is only confusing. Moving them means changing allowlists and docs, so do it only alongside findings 6 and 8.
- The Gemini tooling (`gemini_agent.py`, `agy_session.py`, `gemini_audit.py`) has its own protected-file list next to `tools/ops/tree_guard.py`'s. The two serve different purposes (agy's file tools versus a Claude hook), so they are not a duplicate yet.

## Next time

- Split this area in two: checks/ alone is 377 files. "Orchestrator tooling and board" and "checks and benches" would each fit one agent with time to read code.
- `tools/checks_index.py` could also write JSON (kind, runs, last commit, broken), so the review doesn't parse INDEX.md. With finding 2's sweep, the BROKEN column would be real data.
- Dead end, so it isn't repeated: scanning `window.__x` in checks finds the checks' own scratch globals, not app hooks (and took 2 minutes). The useful scan is `window.tw.a.b` paths against identifiers in `app/src`. It found almost nothing this time, so skip it unless a big refactor just landed.
- Give the next agent this file and the orchestrator's index, so it can check which findings were fixed and say how long the rest have waited.
- A list of tools/ by purpose (bookkeeping, benches, deploy, AWS, Gemini, country) at the top of docs/code-map.md's tools section would have saved the first several minutes.
