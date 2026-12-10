# T-6034 plan: her board actions reach the orchestrator as direct messages

Read-only round (Opus, 2026-12-10), against master e775d6426. Builder: Gemini Neon (tooling; her ask lifts the
freeze). Source: case 2 of artifacts/trainworld/review/instant-messaging-fable-2026-12-09.md. T-6036 comes next and
also edits board/watch.py; this plan touches only her board actions there.

## 1. Simplest model and invariant

- **Model: the server that stores her action announces it.** serve.py already appends every board action to
  notes/board-inbox.jsonl. Right after the append it tells a small announcer (new board/actions.py), which sends
  through T-6002's `inbox.send` (the route T-6014's questions use) to the role that owns the action.
- **Invariant:** every pending action in the board inbox is announced to its owning orchestrator by the serving
  process, with no session's help:
  - at once for Send now, a pad-send or an orch-reply; else once 180 s pass with nothing new from her (today's quiet);
  - again every 15 minutes while any stays pending, as long as the last announcement reached a session (T-5595);
  - once when serve.py starts, if anything is pending (today's "watch start").
  - A message carries ids and kinds only, never her text. The inbox file stays the one record of what is pending;
    `watch.py pending` reads it and `watch.py handled` closes it, unchanged.
- **Owner, stored once rather than guessed:** an action is world data's when the thing it names is: its `ask` was
  filed by the world orchestrator, its `reply_to` message was sent by it, its `task` is on a world line
  (`tasks.world_task` on the open head line), or its `line` is in `tasks.WORLD_LINES`. Everything else (pad-send,
  text-ack, send-now, reorder of a non-world line) is trainworld's. For asks and messages that needs one stored
  field: `asks.py add` and `tell.py send` record `role` from the session that runs them (the same Orchestrator-line
  match `inbox.record` already does). An ask or message without `role` is trainworld's, as today.
- **The recipient is never stored with the action.** `inbox.send` reads the handoff files' Orchestrator line at send
  time, the same claim that sets the board's orchestrator name, so a handover needs nothing here.
- **Why nothing simpler works:** watch.py sending the message is still a loop someone arms in a session (the
  Monitor she asked to lose); a message per action costs a turn each and she often makes several in a row; the page
  must never hold the pipe token; sending all to trainworld keeps the two-hop world relay; an ask's owner guessed
  from its free `by` text ("maps-e4") fails quietly. The 15-minute repeat stays: it was her fix (T-5595), a pipe
  message can be lost to a compaction or an unloaded session, and it costs one timer, not a loop.

## 2. Places that change

**board/actions.py (new, about 130 lines): her board actions, owned in one place**
- Moved here unchanged from watch.py: `rows`, `when`, `state` (still the one pending rule), `append`.
- `owner(action, root, heads, asks, messages)`: "world" or "main", by the rule in section 1. The caller reads
  TASKS.md heads (`tasks.open_heads`), asks.json (with asks-log.jsonl add events as fallback) and
  orch-messages.jsonl (`tell.read_rows`) once per announcement, never per action.
- `Announcer(inbox_path, root, timer=threading.Timer)`: one quiet timer slot and one repeat timer slot, under a lock.
  - `posted(row)`: any line she posted (withdraws included) cancels the quiet timer; send-now, pad-send and
    orch-reply announce at once (on a timer thread with delay 0, so the HTTP reply never waits on a pipe); anything
    else re-arms the quiet timer at `QUIET_S = 180`.
  - `started()`: announce at once ("server start") if anything is pending.
  - `announce(why)`: `state()`, group pending ids by `owner`, one `inbox.send` per role that has any, roles
    `("world", "main")` for world ids and `("main", "world")` otherwise (the fallback note already says "pass it
    on"). Text: `[board, automatic] batch ready (<why>): N pending: <ids> | venv\Scripts\python.exe
    trainworld/board/watch.py pending`. If any send returned a role and ids remain pending, arm the repeat timer at
    `REPEAT_S = 900` with why "still unhandled after 15 min"; if every send went to the backlog, arm nothing.
  - Never raises into serve.py: errors print one line to serve's output.

**serve.py (maps root)**
- `post_inbox`: after `inbox_append`, for an inbox listed in a new `INBOX_ANNOUNCE` table (`twboard` only, pointing
  at trainworld/board), call that board's announcer `posted(stored)`. Lazy import, as `post_messages` imports
  tell.py; one Announcer per board name, kept in a module dict under a lock.
- `serve()`: after the history thread starts, call `started()` for each announcing board, inside a try: a broken
  trainworld import must never stop the maps server. The INBOXES comment gains one sentence.

**board/watch.py**
- The batch part of `watch()` goes (Deletes); every other look in the loop is untouched. `pending` and `handled`
  stay as commands here (the allowlist names watch.py) and call actions.py; `pending` adds `"owner"` to each line.
  The docstring's batch paragraph becomes one line: her actions come as `[board, automatic]` messages from serve.py.

**tools/inbox.py**: `session_roles(tw)`: the roles whose Orchestrator line names this session; `record()` uses it.

**tools/asks.py** `cmd_add` and **tools/tell.py** `send_message`/`cmd_send`: store `role` (first of
`inbox.session_roles`, else nothing). asks.py docstring's entry shape gains `role`.

**tools/handoff.py** `section_actions`: reads `actions.state`, and each line says `(world data)` when its owner is.

**Docs**
- docs/orchestrator.md "At takeover start": the Board inbox bullet becomes: her actions arrive as `[board,
  automatic] batch ready ...` messages; apply each id you own from `watch.py pending`, then `watch.py handled`
  (notes/T-3391.md "Stage 2"); the message only points at her actions, which stay hers. The Monitor line stays for
  the watch's other lines (until T-6038). "Pending board actions first": your own (owner main).
- docs/orchestrator.md "World data": board answers on world things no longer go through handoff-world.md; pad
  notes, reports and requests still do.
- docs/orchestrator-world.md "Beside the trainworld orchestrator": her board actions on world tasks, lines, asks
  and messages come to you directly; apply and mark them with `watch.py pending` / `handled`. "(never run watch.py)"
  becomes "never run the watch loop".
- notes/T-3391.md: the "watch.py reports a new pad-send at once" line names serve.py's announcement.

## 3. Readers, found by search (owner first)

| Thing | Owner | Readers |
|---|---|---|
| `state`, `rows`, `when` (move) | board/watch.py:97, :74, :90 -> actions.py | watch.py:571 (batch, goes), :630, :635 (pending, handled); tools/handoff.py:358-359; board/test_watch.py:105-116 |
| `append` (moves) | watch.py:594 | watch.py:640 |
| `watch(inbox, idle, poll, ...)` | watch.py:507 | watch.py:621; test_watch.py:81 (only the three batch tests :84-103, which go) |
| `REPEAT_AFTER`, `--idle` | watch.py:154, :606 | watch.py:585, :621 only |
| `watch.py pending` / `handled` output | watch.py:629-641 | docs/orchestrator.md:129, :132-133; handoff.py:363 (text); allowlist .claude/settings.json:36, :46, :56, :66 (`watch.py:*`, unchanged) |
| `post_inbox` | serve.py:393 | serve.py:574-576 (do_POST) |
| serve's own pending copy `inbox_state` | serve.py:123 | serve.py:623 (the board's GET). Left as is: a second copy of the pending rule, named for the code health review |
| `inbox.send(roles=)` | tools/inbox.py:83 | rebuildq.py:405, :449, :524, :696; gemini_agent.py:686; new actions.py |
| session-to-role match | inbox.py:139 (in `record`) -> `session_roles` | inbox.py `record`; new asks.py `cmd_add`, tell.py `cmd_send` |
| ask entry (+`role`) | asks.py:107 | board/build.py:159-174; handoff.py:342-351; asks.py:145; reports.py:255-268 (through `cmd_add`); test_reports_asks.py:72 |
| message record (+`role`) | tell.py:178 | tell.py:86-110 `state` (builds its own dict, ignores it); serve.py:388, :618 |
| `tasks.world_task`, `WORLD_LINES` | tasks.py:418, :101 | gemini_agent.py:459; new actions.py `owner` |

## Deletes

- watch.py: `watch()`'s batch block (pending/last/sent, `reported`, `seen_sent`, `starting`, the "batch ready"
  print), `REPEAT_AFTER`, the `inbox`/`idle` parameters, `--idle`; `rows`/`when`/`state`/`append` move out.
- test_watch.py: `run_watch` and the three batch tests (rewritten in test_actions.py); the handoff test moves too.
- docs: orchestrator.md's "On a batch line ..." sentence; orchestrator-world.md's board answers "over the same way".

## 4. What the player will see

Nothing; this is agent tooling. Anita sees her board actions picked up sooner: Send now, a pad Send for filing and a
reply in the messages feed reach the orchestrator within seconds, and other actions about 3 minutes after her last
one, even when no watch is armed or the orchestrator is mid-handover. An answer about world data goes straight to
the world-data orchestrator instead of waiting for trainworld to pass it on. The board page does not change. No
player text, no changelog item, no ack.

## 5. When the orchestrator is unloaded or between sessions

- **Unloaded session:** whether its pipe still opens is untested (T-6002's gap). If not, `inbox.send` tries the
  other role with "pass it on" (it can wake the first by SendMessage to its session id); if both fail, one line goes
  to inbox-unsent.jsonl, flushed at either orchestrator's next `handoff.py status`, and no repeat is armed (one
  backlog line per batch, not per quarter hour).
- **Between sessions:** before the claim, messages reach the old orchestrator, which passes them on (existing rule).
  After the claim and before the new one's first `handoff.py status`, the recorded sid no longer matches the line,
  so the batch goes to the other role or the backlog. That status, run right after claiming, records the pipe,
  flushes the backlog and lists every unhandled action.
- **serve.py restarted:** its timers die; `started()` announces whatever is pending.
- In every case the board inbox file stays the record: nothing is pending only in memory or in a message.

## 6. Edit time and derived state

- No game code. Each of her posts arms or cancels a timer; each announcement reads four small files once.
- Derived state: none new. `role` on asks and messages is stored once at filing. The announcer's timers hold no
  record; losing them loses at most one announcement, which `started()` and `handoff.py status` cover.

## 7. Production files

- New: trainworld/board/actions.py, trainworld/board/test_actions.py, trainworld/notes/T-6034.md.
- Changed: serve.py, trainworld/board/watch.py, trainworld/board/test_watch.py, trainworld/tools/inbox.py,
  trainworld/tools/test_inbox.py, trainworld/tools/asks.py, trainworld/tools/tell.py, trainworld/tools/handoff.py,
  trainworld/docs/orchestrator.md, trainworld/docs/orchestrator-world.md, trainworld/notes/T-3391.md.
- Untouched: board.js and the page, reports.py, rebuildq.py, gemini_agent.py, .claude/ (the allowlist already
  covers watch.py), docs/code-map.md (lists no board/ files).

## 8. Tests and done command

- **test_actions.py** (testroot root; `inbox.send` patched to a list returning a role; a fake timer that records its
  delay and runs on demand, replacing threading.Timer):
  - `owner`: a world-line task, a world line slug, an ask and a message with `role: world` give world; a trainworld
    task, pad-send, text-ack, and an ask or message without `role` give main.
  - at once: a send-now, pad-send or orch-reply announces with delay 0, one send per role with pending ids, roles
    ordered by owner. Quiet: two comments in a row leave one live 180 s timer; running it lists both.
  - repeat: a delivered send with ids left arms 900 s and re-sends "still unhandled after 15 min"; all handled, or a
    send that went to the backlog, arms nothing. Start: pending gives one "server start" message, none gives none.
  - ids only: an action whose text is "publish now" never appears in any sent text.
  - the moved `test_handoff_lists_unhandled_with_age`, plus a `(world data)` line; `asks.cmd_add` with
    `CLAUDE_CODE_SESSION_ID` on handoff-world.md's Orchestrator line stores `role: world`, without it no `role`.
- **test_inbox.py**: `session_roles` for a world-line sid, a main-line sid and none; the record tests pass unchanged.
- **test_watch.py**: the remaining tests pass with the new `watch()` signature.
- **Fixture:** `testroot.make` and the inbox rows of test_watch.py's `add`; T-6014's patched-`inbox.send` pattern
  (test_gemini_agent.py).
- **Done:** `venv/Scripts/python.exe -m unittest trainworld/board/test_actions.py trainworld/board/test_watch.py
  trainworld/tools/test_inbox.py trainworld/tools/test_reports_asks.py trainworld/tools/test_rebuildq.py`, then
  `node trainworld/checks/gates.mjs --change tooling`.
- **Stop rules:** if `inbox.send` cannot be called from serve.py's process as it is (an environment it needs), stop
  and report what is missing; don't copy the pipe logic. If an existing test_inbox or test_rebuildq test needs its
  expected text changed, stop and report: `inbox.send`'s behaviour does not change here.
- **At landing (orchestrator):** `tools/ops/restart_serve.py`; re-arm the watch Monitor (its batch lines are gone);
  then post one `comment` "T-6034 live check" and press Send now on the board: pass is a `[board, automatic]`
  message in the trainworld session within about 5 s; mark it handled. About 5 minutes.
- **Budget row:** tooling (unit tests and the gates; no game run, no benchmarks).

## 9. Estimate and builder

- Similar (landings.jsonl): T-6002 inbox +455/-141, about 60 min with 4 resumes; T-6014 +225/-23, planned 70;
  T-5595 repeat +48/-22. This one about +300/-120, half tests: **about 75 minutes**, one landing, plus the 5-minute
  live check. Builder **Gemini Neon**. T-6036 ({after:T-6034}) re-greps watch.py after this lands.

VERDICT: simplest
edit time ok (no game code)
derived state: none new (`role` stored once on asks and messages)
visible: none to players; Anita's board actions reach the owning orchestrator in seconds, world answers directly
gaps: an unloaded session's pipe is untested (backlog and `handoff.py status` catch it); a Gemini orchestrator has no
pipe (backlog); serve.py's own `inbox_state` stays a second copy of the pending rule, for the code health review
