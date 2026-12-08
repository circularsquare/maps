I couldn't save the plan as a file because this session is read-only, so the whole plan is below. I didn't run `agent_tokens.py stats` (no shell here), so the minutes estimate is a judgement.

**T-5822 plan: one landing, about 120 lines fewer**

This is the simplest model I can see. There is one way to start a helper, and it is enforced at the point where helpers start. There is one plan check that asks every pre-build question once. The ask near-match is on the edge (part 2).

**1. Helpers start only through the read-only audit tools**

- **How helpers start today:**
  - The Agent tool: Explore, Plan or general-purpose.
  - `claude_audit.py`: Read, Grep and Glob only, in plan mode (`trainworld/tools/claude_audit.py:35-36`, `:352-361`).
  - `gemini_audit.py`: a read-only agy agent.
- **What is enforced today:**
  - The hook on the Agent tool (`.claude/settings.json:226-230`, which runs `agent_guard` at `.claude/hooks/orchestrator.py:473-488`) only stops a session that has been taken over.
  - `code_guard` keeps a subagent's Edit and Write inside notes, but "their shell commands are not judged" (`orchestrator.py:15-17`, `:448`).
  - So the rule naming "Explore or Plan" as read-only is wrong. Explore has a shell, and could have made the 58 GB copy.
- **Change:**
  - In `agent_guard`, refuse every Agent call from a session on trainworld's Orchestrator line, in `notes/handoff.md` and also in `handoff-world.md`, read directly so `code_guard`'s reach doesn't change. About 8 lines, with no "in-flight:" escape.
  - Refusal message (draft): "An orchestrator's helpers start only through the read-only audit tools (her 12-08): claude_audit.py --out <file>, or gemini_audit.py. Work that builds, runs the game, measures or deletes is a board worker: claude_agent.py or gemini_agent.py in its own tree."
- **Rule text it replaces:**
  - `orchestrator-ref.md:54`: "**Helpers are read-only** (her 12-08, after a measuring helper copied 58 GB of data): an orchestrator's helper only reads code and writes one notes or review file ... Run it with `claude_audit.py --out <file>` ... or the Agent tool's Explore or Plan type. Anything that builds, runs the game, measures ... or deletes is a board worker ..."
  - It shrinks to one line, for the Gemini orchestrator, which no Claude hook reaches: "A Gemini orchestrator starts helpers only with claude_audit.py or gemini_audit.py."
  - `orchestrator.md:138`: "its Agent-tool subagents are read-only helpers kept off the board" becomes "its helpers start through claude_audit.py". The words "the quiet-agent checks on Agent-tool subagents" go.
- **Dead code it frees (this is what makes the task net negative):**
  - In `tasks.py`, the transcript lookup for board agents goes: `SESSION_LINE` (`:966`) and the three functions after it (`first_prompt_head`, `orchestrator_sessions`, `transcripts_mtime`, `:996-1088`).
  - `quiet_minutes` (`:1167`) stops calling it.
  - These functions look for board agents among the orchestrator's own Agent-tool subagents. `claude_agent.py` workers are separate sessions and never show up there.
  - `agent_keys` stays, because `reports.py:208` uses it.
  - In `test_quiet.py`, `_write_transcript` and the tests that use it go.
  - Once the hook lands, no new Agent-tool board agent can start, so the deletion is safe even if one ran earlier today.

**2. `asks.py add` shows earlier answers and refuses a near match**

- **Rule lines it replaces: none in the docs.** "grep asks-log before asking" exists only as her words in `notes/handoff.md:39`: "(her earlier answer: grep asks-log before asking)". Her words stay, so this part only adds lines (about 18).
- **How it works:**
  - On add, read every add event in `asks-log.jsonl`, joined by id to its answer note.
  - A near match shares a task id (T-1234) in the title or text, or shares 2 or more title words of 5+ letters ("retry limit" matches "retry-limit counter").
  - Print the newest 5 matches: id, date, title, and her answer or "still open".
  - Without `--new`: exit 1 with "different question? rerun with --new".
  - With `--new`: add the ask, then print the matches after the "added" line.
- `reports.py:267` passes `new=True`, because it reads the id from the first line of output.
- On the edge: word overlap is a guess. The task-id match is the half that can be trusted.

**3. One plan check, with the design check and the "Before go" questions folded in**

- The check stays where `orchestrator-ref.md:23` puts it: the other model's read-only check of the plan that `upnext add` requires. It asks, in one list:
  1. Is this the simplest model? (as now)
  2. Edit time (as now)
  3. Readers: every reader of each thing the change moves or shares, found by a search and pasted in, and its one owner (was `orchestrator.md:97`)
  4. Done command, and whether this worker may run it (`worker_allowlist.py`) (Before go 1)
  5. What breaks: the tests and callers, from the readers list (Before go 2)
  6. Fixture to copy from the scene library; if there is none, stop after 2 runs (Before go 3)
  7. Money: when the change adds a step after an edit, each place that prices or charges that edit (Before go 6)
- **Verdict lines:** "simplest" or "simpler exists: ...", "edit time ok" or "edit time risk: ...", "gaps: none" or "gaps: ...".
- **Two "Before go" questions are dropped:**
  - Before go 4 (fix first, then tune the test) is already covered by `orchestrator.md:93`.
  - Before go 5 ("a new fixture or an invariant switch-on goes to Opus") contradicts `orchestrator.md:15`, where Neon has built track stages since 12-07 evening.
- **Lines that go:**
  - `orchestrator.md:97`: "**Design check before the first code run** ... any track task whose change has more than one reader of the same thing ... gets a short read-only design check naming every reader and the one owner, before its first build launch".
  - `orchestrator-ref.md:28-36`: "**Before "go"** (worker-supervision review 12-06), only when the task touches `sim/` track code ...: answer six questions in the brief through `--decisions`. (1) Done command ... (6) Money ... React to watch's `spinning:` lines with the 1-failure diagnosis; no check-ins." The last sentence repeats `orchestrator.md:91` and `:101`.
  - From `orchestrator.md:10`, the phrase "each structural stage gets a short simplest-model design check just before it starts, her 12-07".
  - The readers sentence at the end of `orchestrator.md:96` moves into the list.
- **Optional, about 4 lines:** `plan_problem` (`tasks.py:340`) also refuses a plan with no "simplest" verdict line, so the check is a refusal and not only a written rule. I'd take it.

**Size and how to run it**

- **Files:**
  - `.claude/hooks/orchestrator.py`
  - `trainworld/tools/asks.py`, `reports.py`, `tasks.py`, `test_quiet.py`
  - `trainworld/docs/orchestrator.md`, `trainworld/docs/orchestrator-ref.md`
- **Lines:**
  - About 32 added: hook 8, asks.py 18, `plan_problem` 4, ref:23 list 2.
  - About 150 deleted: `tasks.py` about 95, `test_quiet.py` about 45-60, docs about 12.
  - **Net about -120.** Without the `tasks.py` deletion it would be about +20, which breaks the freeze.
- **Time:** about 60 minutes of one agent (Fable's 45, plus the dead code).
- **Model:** Opus through `claude_agent.py`, because the work is rule wording plus a deletion that has to be judged correct. It is tooling, so no Neon audit before landing (`orchestrator.md:16`).
- **Before briefing:** confirm a worker may edit `.claude/hooks/orchestrator.py` (`tree_guard.py`, `worker_allowlist.py`).
- **Done command:**
  - `python -m unittest` on `test_quiet.py` and the reports tests.
  - `node trainworld/checks/gates.mjs --change tooling`.
  - A saved payload with the orchestrator's session id piped into `orchestrator.py agent-guard` prints a refusal.
  - `asks.py --root <testroot copy> add --title "retry limit" ...` refuses and shows the earlier answer.

**What it would miss**

- The Gemini (Antigravity) orchestrator: Claude hooks don't run there, so its helpers rest on the one remaining written line.
- Agent-tool helpers started by sessions not on the Orchestrator line, such as her messenger tab or a questions tab.
- `claude_audit.py` has no shell. A diagnosis that needs `git log` or a status command needs the orchestrator to dump the output to a file first; `--diff` already takes a file.
- The near-match check misses reworded questions, answers recorded only in DECISIONS.md or "Her words", and questions asked in chat without `asks.py`.
- The folded check is only as good as its reviewer, and `--trivial` skips it.
- Fable's other point, that scratch copies with links into shared data should be made and removed only by the worktree tool, is not in this task.

edit time ok

VERDICT: PASS - one landing

**For Anita** (to relay)

Questions
- Should the Agent-tool block also cover the world-data orchestrator (`notes/handoff-world.md`)? I'd include it, since the disk-heavy work is mostly there.
- Should `tasks.py upnext add` also refuse a plan with no "simplest" verdict line (about 4 lines)? I'd take it.


## Orchestrator amendment (maps-5d 12-08, after T-5814's stored-copy design passed two checks)
The one plan check also asks, as its own question: does the plan add anything worked out from other state that must be kept in sync after edits (a cache, a table, a copy with refresh or drop points)? If so, why storing or recomputing it is not simpler. Verdict line "derived state: none" or "derived state: <what, where it must be refreshed>".

- The plan check also requires one plain paragraph in every plan, "What the player will see" (Fable review 12-08: T-5543's jump reached Anita only after it was built). The check flags any visible behaviour her words didn't ask for; the orchestrator puts that one sentence to her before launch. Verdict line "visible: as asked" or "visible: <the sentence for her>".
