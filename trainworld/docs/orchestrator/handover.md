# Orchestrator: standbys, handing over and the successor

Read when a standby is used or missing, when you hand over, and before starting a successor. Both orchestrators, except the last
section. When to hand over and how to wind down: the `handoff` skill.

## Two standbys always (one for trainworld during the compaction trial)

The app refuses a session start from a turn an automatic event began, so standbys wait for each role: one for trainworld since its
orchestrator compacts instead of handing over (trial, 12-21; `docs/orchestrator.md` "Your own cycling"), two for world data.

- **What one is**: a session titled `standby: trainworld A` / `B` or `standby: world data A` / `B` (`set_session_title`). There is no list file:
  `list_sessions` shows them and their ids.
- **When one is used**, start its replacement on your next turn that she began, only if `list_sessions` then shows fewer than the
  role's number: `next_orchestrator.py trainworld --standby` prints the call (`--role world` too for the world role). Its prompt has it detach
  itself to the top level, take the free A/B name and read the orchestrator docs at once, so nothing waits on your next turn
  and a takeover starts without reading time (her 12-18). Start it yourself:
  never a proposal card for it, never an ask to her to start or click one (her 12-16, a repeat).
- **One missing from `ListAgents` is not gone**: the app unloads an idle session's process, and `ListAgents` and messages by name reach only
  loaded ones. Message a standby by its session id from `list_sessions` (`SendMessage` to `local_...`), which wakes it.
- **Names**: a working orchestrator is named by its hour (step 3 of /takeover); one that has handed over renames itself
  `done: <its name>` as it winds down.

## Handing over

- **Worker trees are cleaned up every 12 hours** (her 12-23) and at each handover (her 12-15): on the watch's `trees:` line, an agent goes through every
  tree with no agent on the board (`handoff.py status` lists them). It lands what is finished, files what is unfinished as a task that
  names the tree, and removes the rest with `agent-tree.mjs remove` after reading its diff. A tree it keeps is listed in the handoff
  with why. The successor files or removes any it finds left at takeover.

- **Nothing of hers gets lost at a handover**: SendMessage the successor every decision, answer and request she gave this session, verbatim,
  even what you think is already recorded; repeat it rather than assume it got through. Her words need no writing down as they come.
- **Close what she answered in chat before handing over**: each open ask (`asks.py list`) her words this session answer gets `asks.py
  answer` with her words, and the successor checks the open asks against the her-words file at takeover. An answer left only in chat
  stays on her list and she is asked again (12-14: the light fill, answered to orchestrator 15, was still open two sessions later:
  "you've asked me this before").
- **A workaround written into the handoff files a task to remove it**, in the same step (12-14: the sandbox's rebase staging, noted
  12-12 and done by hand until T-6584).
- **The handoff file** holds only what is true now: the plan in order, what waits and why, one stage line per running worker, and traps only
  a person knows. Never her words or lasting habits: a habit goes in these docs.
- **A handed-over session still answers her questions** (her 12-15: "please stop refusing my messages"; "a handed over tab can answer
  questions but should not start additional work"): it answers in full in its own tab, passes what she said and what it answered to
  the successor, and starts no new work (12-15: it started a track-rules trim the successor had already started).

## Trainworld orchestrator only

1. **Start the successor.** If `list_sessions` shows a `standby: trainworld A` or `B` (her messenger tab is never one), take A when there is
   one, else B, and SendMessage it by its session id "Please run /takeover trainworld now (Skill takeover, args trainworld)." Otherwise
   `venv\Scripts\python.exe trainworld/tools/ops/next_orchestrator.py trainworld`, which starts it where "Current
   settings" says (it follows `PLACE` and `APP_ACCOUNT` at its top, as do the watchdog and the questions tab). In the app it prints the
   `start_session` call to make; make it. The same when she asks for a handover.
2. **Move it to the top level.** The app nests the successor under you and wakes you at each of its turns: once it has claimed the handoff,
   `detach_session` (its id), so successors never nest one under another.
3. **Check on it an hour in**: start a one-hour background timer when you hand over; when it ends, read the successor's
   `handoff.py status --wake` and its last messages. If a routine step is stuck (often a command used differently from the usual form),
   SendMessage it the form that works (from `notes/launches.jsonl` or the docs). "Stalled" is broad: fewer than two agents working, or no
   landing or start in the hour, counts; find what holds it and help clear it. Then finish winding down.

A terminal successor starts on this session's account by default; `--account 1|2` picks the other login when this one runs low
(notes/T-4424.md, T-4581.md); the other account than the app's always starts in the terminal.

**Watchdog**, two hourly runs of `tools/ops/orch_watchdog.py` (its top says which stall each takes): the app's scheduled task "trainworld
orchestrator watchdog" (`--app`) takes over a stall in the app itself, and the Windows task of the same name keeps Gemini stalls, the app's
account running out, and app stalls once the app has been closed for 2 hours (a terminal tab). **The Windows task is off** (her 12-20,
after it opened an account-2 terminal successor when she started her computer: "they started in a terminal which i dont like, so could we
just have disable this automatic startup / accoutn swap so that i can have control over that?"): never turn it back on without her word;
a stall the app's task can't take (its account out of usage) waits for her. Pause the app's in its Scheduled list; the
Windows one with `schtasks /Change /TN "trainworld orchestrator watchdog" /DISABLE` (`/ENABLE` turns it on). Their last lines are in
`%TEMP%\claude-orchestrator\watchdog.json` (`last_run` the Windows one, `app_last_line` the app's).
