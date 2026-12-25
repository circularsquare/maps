# Orchestrator: handing over and the successor

Read when you hand over, and before starting a successor. Both orchestrators, except the last section. When to hand over and how to
wind down: the `handoff` skill.

## No standbys

Both orchestrators go on through their compactions, so no standby session is kept or started. A successor is needed only when she asks for one, or
when a session breaks or gets muddled: `next_orchestrator.py trainworld` (`--role world` for the world role) prints the call.

- **An idle session missing from `ListAgents` is not gone**: message it by its session id from `list_sessions` (`SendMessage` to `local_...`), which wakes it.
- **Names**: a working orchestrator is named by its hour (step 3 of /takeover); one that has handed over renames itself
  `done: <its name>` as it winds down.

## Handing over

- **Worker trees are cleaned up every 12 hours** and at each handover: on the watch's `trees:` line, an agent goes through every tree with no
  agent on the board. It lands what is finished, files what is unfinished as a task that names the tree, and removes the rest with
  `agent-tree.mjs remove` after reading its diff. A tree it keeps is listed in the handoff with why.
  The successor files or removes any it finds left at takeover.
- **Nothing of hers gets lost at a handover**: SendMessage the successor every decision, answer and request she gave this session, verbatim, or
  the path of the her-words file. Before you pass the path, compare this chat's answers with the file and add what is missing.
- **Close what she answered in chat before handing over**: `asks.py answer` with her words, and the successor checks the open asks against
  the her-words file at takeover. An answer left only in chat is asked again.
- **A workaround written into the handoff files a task to remove it**, in the same step.
- **The handoff file** holds only what is true now; its shape is in the `handoff` skill.
- **A handed-over session still answers her questions**, in full in its own tab, passes what she said and what it answered to the successor, and
  starts no new work.

## Trainworld orchestrator only

1. **Start the successor.** `venv\Scripts\python.exe trainworld/tools/ops/next_orchestrator.py trainworld`, which starts it where "Current
   settings" says (it follows `PLACE` at its top, as do the watchdog and the questions tab). In the app it prints the
   `start_session` call to make; make it. The same when she asks for a handover.
2. **Move it to the top level.** The app nests the successor under you and wakes you at each of its turns: once it has claimed the handoff,
   `detach_session` (its id), so successors never nest one under another.
3. **Check on it an hour in**: start a one-hour background timer when you hand over; when it ends, read the successor's
   `handoff.py status --wake` and its last messages. If a routine step is stuck (often a command used differently from the usual form),
   SendMessage it the form that works (from `notes/launches.jsonl` or the docs). "Stalled" is broad: fewer than two agents working, or no
   landing or start in the hour, counts; find what holds it and help clear it. Then finish winding down.

**Watchdog**: the app's scheduled task "trainworld orchestrator watchdog" (hourly, `tools/ops/orch_watchdog.py --app`) takes over a stall in the app;
pause it in the app's Scheduled list. The Windows task of the same name is off at her word and is never turned back on without it; a
stall the app's task can't take waits for her. Last lines: `%TEMP%\claude-orchestrator\watchdog.json`.
