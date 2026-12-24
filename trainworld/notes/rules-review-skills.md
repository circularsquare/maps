# T-7698: changes to the skills and the hook

For the session that may edit `.claude` (Anita 12-24: "yes make cuts", "yes keep going in one session"). Line numbers and old text are from
12-24, 15:00. Each new text replaces the old one whole. They go in after the new rule files: some lines below point at their text.

The skills keep the `account` field on the Orchestrator line: `tools/ops/orch_watchdog.py` reads it.

## `.claude/skills/takeover/SKILL.md`

### line 34

Old:

````
3. **Claim the file.** In the app, first make yourself a top-level session and name it (her 12-09): if you were
````

New:

````
3. **Claim the file.** In the app, first make yourself a top-level session and name it: if you were
````

### lines 50-56

"Fewer than two for your role" disagreed with handover.md: one for trainworld.

Old:

````
3b. **Replace the standby you were** (trainworld, both roles; her 12-16: "please ensure that whatever information you
   need to start handovers is read by all new orchestrators"). Every takeover uses up a standby. Read
   `trainworld/docs/orchestrator/handover.md` "Two standbys always" now. On her first turn after the takeover, check
   `list_sessions` and, if there are fewer than two for your role, start the replacement yourself with the call
   `venv\Scripts\python.exe trainworld/tools/ops/next_orchestrator.py trainworld [--role world] --standby` prints. A turn
   begun by a message or an automatic event can't start one, so wait for her turn. Never propose a card for it, and
   never ask her to start or click one.
````

New:

````
3b. **Replace the standby you were** (trainworld, both roles). Read `trainworld/docs/orchestrator/handover.md` "Two standbys always" now.
   On her first turn after the takeover, if `list_sessions` shows fewer than that file's number for your role (one for trainworld, two for
   world data), start the replacement with the call `venv\Scripts\python.exe trainworld/tools/ops/next_orchestrator.py trainworld
   [--role world] --standby` prints. A turn begun by a message or an automatic event can't start one. Never propose a card for it, and
   never ask her to start or click one.
````

### line 64

Old:

````
   (docs/orchestrator.md "Board inbox", docs/orchestrator/agents.md "Reports"). A project without a report inbox: the old tab passes agents' reports to you.
````

New:

````
   (docs/orchestrator.md "Pending board actions first", docs/orchestrator/agents.md "Reports"). A project without a report inbox: the old tab passes agents' reports to you.
````

### lines 81-91

Trainworld has this in docs/orchestrator.md "Choosing what to start" and "Up next".

Old:

````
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
````

New:

````
While orchestrating, keep `notes/handoff.md` current as you go (the `handoff` skill). A project with no orchestrator doc: at every report, and
at least every couple of hours, look over what is not done and start whatever can go ahead; hold back only for a stated reason, and
when everything waits on her, tell her what you need.
````

## `.claude/skills/handoff/SKILL.md`

### lines 20-30

The skill said to start the successor as "Your own cycling" describes, and that section says not to.

Old:

````
## Cycling when the hook says 500k

These steps live here; other files point to them.

- Keep starting agents right up to the handover; the successor adopts them.
- Only when the hook's note says context passed 500k (never your own estimate: her 12-17, after a world handover at
  396k), day or night, don't wait for her: finish anything mid-landing, bring this
  file current, and start the successor with the project's command (trainworld's is in docs/orchestrator.md, "Your
  own cycling").
- Once the new orchestrator messages you, wind down as "After another session takes over" below says.

````

New:

````
## Cycling when the hook says 500k

- Trainworld's own orchestrator doesn't: it goes on through its compactions and starts a fresh session about once a day
  (trainworld/docs/orchestrator.md "Your own cycling"). World data and other projects do.
- Only when the hook's note says so, never on your own estimate, and day or night without waiting for her: finish anything mid-landing,
  bring this file current, and start the successor with the project's command. Keep starting agents right up to then; the successor
  adopts them.
- Once the new orchestrator messages you, wind down as "After another session takes over" below says.

````

### line 40

Old:

````
Both files take this shape (her 12-16); `notes/handoff-world.md` has one "From trainworld" section in place of the
````

New:

````
Both files take this shape; `notes/handoff-world.md` has one "From trainworld" section in place of the
````

### lines 104-108

Old:

````
- **Clean up worker trees** (her 12-15), the one exception to "start no new work": go through every tree with no
  agent on the board (`handoff.py status` lists them); land what is finished, file what is unfinished as a task
  naming the tree, remove the rest with `node trainworld/checks/agent-tree.mjs remove <name>` after reading its diff;
  list any tree you keep in the handoff with why (trainworld/docs/orchestrator/handover.md, "Worker trees are
  cleaned up at each handover").
````

New:

````
- **Clean up worker trees**, the one exception to "start no new work": trainworld/docs/orchestrator/handover.md, "Worker trees are cleaned up".
````

### line 117

Old:

````
- **Every background job of yours gets a line by name** (her 12-07, after an unwatched timing script held 7 cores): each script, bench or subagent you or your helpers started, with its PID, its core claim, where its result goes and who reads it. A job nobody will read: stop it before you go.
````

New:

````
- **Every background job of yours gets a line by name**: each script, bench or subagent you or your helpers started, with its PID, its core claim, where its result goes and who reads it. A job nobody will read: stop it before you go.
````

## `.claude/hooks/orchestrator.py`

### the 500k note in `stop` (lines 259-268)

An offer, not a must: trainworld's orchestrator is told to hand over by a note it should ignore. The tests of the hook may quote the old text.

Old:

````
    # systemMessage goes to Anita's screen only (no new turn); the instruction itself is held for the session.
    print(json.dumps({"systemMessage": f"Context is at {k}k tokens. If this session orchestrates, it starts its successor now."}))
    hold(data, f"Context is at {k}k tokens, past the ~500k cycling point. If you are "
                                 "orchestrating: finish anything mid-landing, bring notes/handoff.md current "
                                 "(/handoff), then start your successor as your project's orchestrator doc "
                                 "describes (trainworld: docs/orchestrator.md, \"Your own cycling\": standby "
                                 "session first, else next_orchestrator.py with its flags), and wind down per "
                                 "/handoff once it messages you (Anita 2026-11-16). After handing over, tell her "
                                 "in one line who has taken over; after that, only answer her questions.", replace=True)

````

New:

````
    # systemMessage goes to Anita's screen only (no new turn); the instruction itself is held for the session.
    print(json.dumps({"systemMessage": f"Context is at {k}k tokens. A session that orchestrates world data or another project starts its successor now."}))
    hold(data, f"Context is at {k}k tokens, past the ~500k cycling point. If you are trainworld's main orchestrator, carry on: you "
                                 "keep going through compactions (docs/orchestrator.md, \"Your own cycling\"). If you orchestrate world "
                                 "data or another project: finish anything mid-landing, bring your handoff file current (/handoff), "
                                 "start your successor as your project's orchestrator doc describes (standby session first, else "
                                 "next_orchestrator.py with its flags), and wind down per /handoff once it messages you. Tell her in one "
                                 "line who has taken over; after that, only answer her questions.", replace=True)
````
