---
name: handoff
description: Bring an orchestrator's live handoff file (<project>/notes/handoff.md) up to date, or wind down after another session has taken over
argument-hint: "[project]"
---

`<project>/notes/handoff.md` is the orchestrator's live state: what a fresh orchestrator needs to
carry on if this session ended right now. Keep it current as you go, not only at the end, so Anita
can start a new orchestrator at any moment without waiting for this one. These are guidelines; if a
part of this is clearly unhelpful for your project or situation, adapt it and say so.

## When to touch it

In a project with a state command (trainworld: `venv\Scripts\python.exe trainworld/tools/handoff.py status`),
edit the file when the plan or her words change, not when an agent launches or lands: the command already shows
that. In a project without one, a small edit to the relevant line whenever something changes that a successor would
need: an agent launched or landed, a long run started or finished, a commit, a publish, a new standing ask from
Anita, a change of plan. One or two lines each time; rewrite a section only when it has drifted. Also run this skill when Anita asks.

## Cycling when the hook says 500k

These steps live here; other files point to them.

- Keep starting agents right up to the handover; the successor adopts them.
- Only when the hook's note says context passed 500k (never your own estimate: her 12-17, after a world handover at
  396k), day or night, don't wait for her: finish anything mid-landing, bring this
  file current, and start the successor with the project's command (trainworld's is in docs/orchestrator.md, "Your
  own cycling").
- Once the new orchestrator messages you, wind down as "After another session takes over" below says.

## Shape

**With a state command (trainworld):** within the caps `tasks.py check` enforces (HANDOFF_LINES and
HANDOFF_WORLD_LINES in trainworld/tools/tasks.py; never copy the numbers here), holding only what no command can
print: the plan and judgement. Live state (trees, agents, uncommitted paths, builds, asks, runs, core claims) comes from the
command; don't copy it in. Open asks are never written here: `trainworld/tools/asks.py add|answer|list` is their
only editor, and an ask she answers is `asks.py answer <id> --note "..."` in the same turn.
The Next section says only what is true now. Rewrite it in place: when something is done, delete or rewrite its
line; never add a dated entry on top of older ones. History lives in git and ARCHIVE.md.
Both files take this shape (her 12-16); `notes/handoff-world.md` has one "From trainworld" section in place of the
two "From" sections below:

    # Orchestrator handoff, <project>

    Orchestrator: session <id>, name <name for messages>, since <YYYY-MM-DD HH:MM>
    Updated: <YYYY-MM-DD HH:MM>

    ## Next
    1. In order, with task ids and rough durations; what to start, what to hold and why.

    ## From the questions tab

    ## From world data

State only. Her words go to the successor by message, lessons and rules go in docs/orchestrator/, never here.

**Without one:** keep it under about 60 lines. Pointers, not detail: task ids, notes/ paths, commands. Detail
belongs in `notes/T-###.md`, TASKS.md, DECISIONS.md. Procedures and lessons that outlast this run
go in `<project>/docs/orchestrator.md`; a standing ask that binds subagents goes in the project's
CLAUDE.md, since they never read this file. Finished work leaves "In flight" once it is committed.

    # Orchestrator handoff, <project>

    Orchestrator: session <id>, name <name for messages>, since <YYYY-MM-DD HH:MM>
    Updated: <YYYY-MM-DD HH:MM>

    Read <project>/CLAUDE.md and TASKS.md first.

    ## State
    What is true now: master's commit and what landed lately, what 8800 runs, what is published,
    servers deployed. Anything uncommitted and whose it is.

    ## In flight
    - T-### <one line>: agent <name or id>, session <id short>, worktree or files, started HH:MM.
      How to tell it is done if this session is gone (its notes file, its output path).

    ## Long runs
    - <what>: PID, log path, liveness check, restart command, what to do when it ends.

    ## Next
    1. In order, with task ids and rough durations.

    ## Anita's standing asks
    Ones that still hold today, in her words where short.

## After another session takes over

If the new orchestrator messages you, the `Previous:` line names this session, or the agent hook
refused a new agent, you are winding down. There is no rush, and the new orchestrator holds off on
commits, landings, publishing and 8800 until you are done, so land things properly:

- **With an agent report inbox (trainworld: `tools/reports.py`):** start no new work and finish only the landing
  you are in, apart from cleaning up worker trees (below). Agents still running are the new orchestrator's: their reports reach it from the inbox, so never pass
  one on. Each of your agents still wakes you when it finishes; end that turn with one word and no tool calls, and
  keep the tab open until they are done, since they run inside it. Then delete the `Previous:` line, update
  `Updated:`, message the new orchestrator once (what you landed, which agents are still running), send Anita the one
  line below, and stop.
- **Without one:** start no new work. Agents' reports that still reach you go to the new orchestrator by
  `SendMessage`, nothing else. Land what is in flight: review, smoke, commit as the project's CLAUDE.md says.
  An agent you genuinely need to finish in-flight work gets a description starting `in-flight:`.
- As each item lands, move its line from "In flight" into "State" (re-read the file first: the new
  orchestrator edits it too). With a state command, nothing to move: landed work shows there; delete its line
  from Next if it was there.
- **Clean up worker trees** (her 12-15), the one exception to "start no new work": go through every tree with no
  agent on the board (`handoff.py status` lists them); land what is finished, file what is unfinished as a task
  naming the tree, remove the rest with `node trainworld/checks/agent-tree.mjs remove <name>` after reading its diff;
  list any tree you keep in the handoff with why (trainworld/docs/orchestrator/handover.md, "Worker trees are
  cleaned up at each handover").
- When nothing of yours is left in flight, delete the `Previous:` line, update `Updated:`,
  `SendMessage` the new orchestrator (the name on its Orchestrator line) that you are done and what
  you landed. Tell Anita in one line that <new name> has taken over. If she writes to this tab after that, answer
  her questions here and pass what she said to the new orchestrator. Start no new work: anything she asks to have
  done goes to the new orchestrator.
- If an agent will run for hours more, don't wait for it: make sure its "In flight" line says how to
  check its result without you, delete your `Previous:` line, tell the new orchestrator it is
  theirs to adopt, send Anita the one line, and stop.
- **Every background job of yours gets a line by name** (her 12-07, after an unwatched timing script held 7 cores): each script, bench or subagent you or your helpers started, with its PID, its core claim, where its result goes and who reads it. A job nobody will read: stop it before you go.