---
name: takeover
description: Start orchestrating a project (trainworld, isochrone, ...) from its live handoff file, while the previous orchestrator may still be finishing its in-flight work
argument-hint: <project> [role]
---

You are taking over as orchestrator of `$ARGUMENTS`. The previous orchestrator may still be
running: Anita starts a new one without waiting for the old one to wind down. You tell the old one,
it lands whatever it has in flight at its own pace and tells you when it is done, and meanwhile you
hold off on anything that would collide with it. These steps are guidelines; if one is clearly
wrong for the situation, do the sensible thing and say why in your first message.

**A role after the project** (`/takeover trainworld world`): when two words are given, the first is the project and
every project path below uses it alone (`trainworld/`, not `trainworld world/`). The role is a second orchestrator
beside the project's main one, with its own file `notes/handoff-<role>.md` (trainworld world:
`notes/handoff-world.md`; read docs/orchestrator-world.md "What you own" for what it owns). With a role:
read and claim that file wherever the steps say `notes/handoff.md`; skip the board's orchestrator name and
"At takeover start" (the main orchestrator's); steps 4-6 concern only a previous
session on that file's Orchestrator line (none: skip them). The main orchestrator is never told to wind down,
and both talk to Anita.

1. **Read** `$ARGUMENTS/CLAUDE.md`, then `$ARGUMENTS/docs/orchestrator.md` if it exists (the
   project's orchestrator procedures), then `$ARGUMENTS/notes/handoff.md`. If there is no
   `notes/handoff.md` yet, use the newest dated `notes/handoff-*.md` (not a role's file such as `handoff-world.md`) and create `notes/handoff.md` from it
   in step 3, moving the dated one to `notes/archive/`. Then `git status`, `git log --oneline -8`,
   and grep `TASKS.md` for `taking`. Read SPEC.md and other docs on demand, not up front.
2. **Read the live state.** trainworld: `venv\Scripts\python.exe trainworld/tools/handoff.py status` from the
   maps root (trees, agents, uncommitted paths, 8800 and master, open asks, core claims, world run, unpublished
   changelog, unread agent reports: those from the old session's agents are yours to act on); where it and the
   file disagree, trust the command. A project without a state command: check what
   the file claims before trusting it (each long run's liveness check, and that the commit it names for 8800 or
   master matches `git log`). Note anything stale. Trees with no agent that the old orchestrator left unlisted:
   file or remove them.
3. **Claim the file.** In the app, first make yourself a top-level session and name it (her 12-09): if you were
   started by another session, `detach_session` with "self" (a predecessor that stopped can't do it for you), then
   `set_session_title` "self" to `world data orch <hour you took over, 24 h>` for the world role (`world data orch 9`
   for 09:29), `<project> orchestrator <hour you took over, 24 h>` for a main orchestrator. Your session id is in the session-start context ("Session id: ..."); your
   name for messages is what `ListAgents` reports as "This session is <name>"; the same line names your account. Edit the top of
   `notes/handoff.md`:

       Orchestrator: session <your id>, name <your name>, account <1 or 2 (claude2)>, since <YYYY-MM-DD HH:MM>
       Previous: session <old id>, name <old name>, handed over <YYYY-MM-DD HH:MM>, finishing in-flight work
       Updated: <YYYY-MM-DD HH:MM>

   If the project has a board (trainworld), also set the orchestrator's name on it:
   `venv\Scripts\python.exe trainworld/tools/tasks.py set --orchestrator "<id short> (<name>)"`.
   trainworld: then run `venv\Scripts\python.exe trainworld/tools/handoff.py status` once more: it records your inbox
   only once the Orchestrator line names you, and until then every board report goes to world data
   (notes/board-routing-2026-12-12.md).
3b. **Replace the standby you were** (trainworld, both roles; her 12-16: "please ensure that whatever information you
   need to start handovers is read by all new orchestrators"). Every takeover uses up a standby. Read
   `trainworld/docs/orchestrator/handover.md` "Two standbys always" now. On her first turn after the takeover, check
   `list_sessions` and, if there are fewer than two for your role, start the replacement yourself with the call
   `venv\Scripts\python.exe trainworld/tools/ops/next_orchestrator.py trainworld [--role world] --standby` prints. A turn
   begun by a message or an automatic event can't start one, so wait for her turn. Never propose a card for it, and
   never ask her to start or click one.
4. **Tell the old session.** `SendMessage` to the name on the old Orchestrator line, something like:
   "I've taken over $ARGUMENTS as <your name>. No rush: wind down per /handoff (no new work, land
   what's in flight), then message me when you're done." If the old line has no name (an
   orchestrator from before names were recorded), check `ListAgents` for it; if you can't tell
   which session it is, ask Anita in your first message to tell the old tab. From now on new work and new questions to Anita are yours.
   The old tab only answers her if she writes to it, and passes you what she said. In trainworld its agents still running are yours to adopt
   from the board (`handoff.py status`): act on their reports as on your own (the board watch runs inside serve.py)
   (docs/orchestrator.md "Board inbox", docs/orchestrator/agents.md "Reports"). A project without a report inbox: the old tab passes agents' reports to you.
5. **While `Previous:` is there, hold off on shared work.** The old session is landing its
   work, so leave alone: landing worktrees or merges, commits, rebuilding or restarting what 8800
   serves, publishing, writes to shared build outputs (`data/packs` and the like), and long runs
   that would compete for the cores its runs hold. Fine meanwhile: reading, planning, filing tasks,
   and briefing and launching agents on tasks that are not in flight; queue their landings.
   Lines under "In flight" that name the old session are its to land: don't relaunch those tasks
   or edit their files. In trainworld the old session lands only what it was landing at the handover; its other
   agents' trees are yours to land once their reports arrive.
6. **The wait ends** when the old session messages you, or its `Previous:` line is gone. If
   neither happens within a couple of hours, look at it in `ListAgents` and the file: if it is idle
   or gone with lines still in flight, check that work directly (the task's notes, the working
   tree, `git log`), adopt it, delete the `Previous:` line and carry on. A `Stalled:` line under the Orchestrator line (written by the hourly watchdog) means the old session cannot act: adopt its work at once without waiting, and delete the line once adopted.
7. **Tell Anita in a few lines** what you picked up, anything stale from step 2, and what you will
   start on. Then work from "Next". If the system prompt shows you on Sonnet, say so in that
   message and in its For you block: "I'm on Sonnet; switch me to Opus with `/model opus`."

While orchestrating, keep `notes/handoff.md` current as you go (see the `handoff` skill), so that
the next takeover never has to wait for you.

**Keep the work moving.** There are times when there is a lot to work on and only a bit gets done at a time,
or work stops. Each time an agent reports,
and at least every couple of hours, look over what is not done (tasks, her open asks, follow-ups
agents filed) and start whatever can go ahead, up to the core cap and the files agents can own
without colliding. Hold back only for a stated reason: a run that must not be disturbed, a decision
only she can make, a cost she would want to weigh, or her
asking to go slow. When everything waits on her, tell her what you need. On the same sweep, archive
task lines that are already done.
