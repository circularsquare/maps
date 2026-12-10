VERDICT: simplest
The serving process that already writes `notes/board-inbox.jsonl` (`serve.py:409`) is the one place that sees every action; having it call `inbox.send` through a small `board/actions.py` announcer removes the polling batch loop (`board/watch.py:571-590`) and stores `role` once on `asks.py:107` and `tell.py:178` instead of guessing from free-text `by`/`from` fields.

On the 180 s quiet timer and 15 min repeat vs sending each action at once:
- **Sending each action at once has real cost.** Every pipe message arrives as a user turn (`trainworld/tools/inbox.py:55`) and costs a full Opus orchestrator turn (~500k-token context, `trainworld/tools/ops/next_orchestrator.py:1`), with the reply landing under Anita's last message (`artifacts/trainworld/review/instant-messaging-fable-2026-12-09.md:96`). On the board, Anita often chains `reorder`, `priority`, `move-task`, `answer`, and `ask-answer` clicks (`trainworld/notes/T-3391.md:54-65`); firing per click would wake the orchestrator and rebuild `data.json` N times in a row, break her `Withdraw` button (`T-3391.md:67`), and make `Send now` (`T-3391.md:65`) dead UI.
- **Two `threading.Timer` slots under one lock is the simplest model that preserves batching and T-5595's recovery.** Immediate actions (`send-now`, `pad-send`, `orch-reply`) still fire with delay 0; normal edits coalesce for 180 s; the 15 min repeat (~10 lines, zero polling loop) recovers from a pipe turn dropped to compaction or a partial handle (`trainworld/ARCHIVE.md:355`, `trainworld/board/watch.py:154`).

2. edit time ok
Tooling only; no game, sim, or save-path code changes. Each POST cancels/arms a timer, and each announcement reads four small files once.

3. derived state: none
`role` on asks (`trainworld/tools/asks.py:107`) and messages (`trainworld/tools/tell.py:178`) is stored once at creation. `notes/board-inbox.jsonl` stays the sole record of pending actions; the announcer's two timers hold no durable state and `started()` / `handoff.py status` recover across restarts.

4. visible: as asked
No player-facing change; Anita sees board actions reach the owning orchestrator directly (world answers without the two-hop relay) and the board page is untouched.

4b. limits: ok
Stop rules are behavioural (`inbox.send` callable from `serve.py`'s process; no existing `test_inbox`/`test_rebuildq` expectation changed). No penalty, rule, or test limit is removed.

5. gaps: none
Verified readers by `git grep`:
- `watch.state`, `rows`, `when`, `append`, `watch()`, `REPEAT_AFTER`, and `--idle` have no readers outside those listed in the plan (`trainworld/tools/handoff.py:358-359`, `trainworld/board/test_watch.py:81-116`, `trainworld/board/watch.py:571-640`; the other five `import watch` test files call only `idle_line`, `refill_line`, `quiet_lines`, `spinning_lines`). `--inbox` stays in `watch.py:608` for `pending`/`handled`.
- `tell.send_message` has only `trainworld/tools/tell.py:228`; `asks.cmd_add` has `asks.py:169`, `trainworld/tools/reports.py:268`, and `trainworld/tools/test_reports_asks.py:81`.
- Minor builder notes (non-blocking):
  - `trainworld/tools/ops/restart_serve.py:15` runs `serve.py` under system `C:\Python39\python.exe` (not the venv) with `stdout=DEVNULL, stderr=DEVNULL` (`:41`). All imported tools (`inbox.py`, `next_orchestrator.py`, `claude_audit.py`, `claude2.py`, `shared_lock.py`, `twpaths.py`, `tasks.py`, `tell.py`) are stdlib-only and 3.9-compatible; `board/actions.py` must stay Python 3.9 stdlib-only too (and its printed error lines will be silent under detached `restart_serve.py`, though `inbox-unsent.jsonl` and `handoff.py status` still catch unhandled actions).
  - `asks.Store.__init__` (`trainworld/tools/asks.py:29-32`) does not yet store `self.root`, and `serve.py:341-346` `self.inbox()` currently returns only `path` rather than the board name.
- Done command and fixture (`testroot.make`, patched `inbox.send`, fake timer, plus `gates.mjs --change tooling`) cover all changed modules.

CHECK: PASS
