# T-6587 + T-6588 plan: Astra's report counts its refused calls, and its first runs say which permissions they lacked

Written 12-14 against master 4ca726836 (T-6586 landed). One landing for both: each adds to the end of `codex_agent.run`,
the question shows the refused list from the same reading, and one live check covers both. Paths are under
`trainworld/tools/` unless they say otherwise. The Claude side of the same gaps (refused count, permissions question)
is in T-6589's plan, since it edits claude_agent.run anyway; it uses `footer_parts` and the rounds file from here.

## Plan check findings (T-6587-check.md "5. gaps", each checked against the code)
1. **Two existing tests would reach the new permissions turn: right, folded.** test_codex_agent.py:215 and :254 run
   `codex_agent.run` to `done` with a thread id and mock neither `ASK_ROUNDS` nor `run_codex`. `CodexAgentTests.setUp`
   patches `worker_messages.ASK_ROUNDS` to 0; the new permissions tests set it back.
2. **The rounds file must follow the test root: right, folded.** testroot.make (:25-31) gives a temp maps root and
   twpaths.guard refuses writes outside it, so a module-level `TW / "notes"` path would fail in tests. It is
   `rounds_path()`: `twpaths.main() / "notes" / "agent-rounds.json"`, read at call time. gemini_agent's own `ROUNDS`
   (:110) had the same fault; it goes.
3. **The permissions turn needs a thread id: right, folded.** It runs only with `thread_id` set, as the write-up
   (codex_agent.py:396) does.

## What the logs show (all 218 Astra run folders, and ~/.codex/sessions)
- Our guards' refusals show in a failed command's output: cores.py "from inside the sandbox" (7 runs), twpaths "outside
  the folders this process may change" (3 runs). No `declined` command status was ever seen.
- Codex's own refusals never reached codex.jsonl. They are only in the rollout, as a tool-call output starting "Script
  error:" or "exec_command failed: CreateProcess" with "rejected by user approval settings" or "rejected: blocked by
  policy" (8 cases, none in a worker run yet). T-6586's table said codex.jsonl; the rollout is the place, and it also
  carries every `CommandExecution` item, so one file covers both kinds.

## Simplest model and invariant
- **Each refused call is counted once, by who refused it**: a failed command whose output carries a guard's refusal
  text, or a tool-call output that starts with Codex's error and says rejected. Read from the thread's rollout in the
  pass `read_rollout_stats` already makes; nothing is stored. Each guard exports its text as a constant it uses itself.
- **The permissions question has one owner**, worker_messages, keyed by runner kind: Neon and Astra share the text,
  the round count and the file. Copying Neon's block into codex_agent would be the second copy.

## Changes
- **twpaths.py**: `WRITE_REFUSED = "outside the folders this process may change"`, used in `refusal`'s message.
- **cores.py** (maps root): `SANDBOX_REFUSED = "from inside the sandbox"`, used in `Locked.__enter__`'s message.
- **codex_audit.py `read_rollout_stats`**: new keyword `since` (ISO time). The same pass also returns `refused`: short
  call texts (the command, or the first 60 characters of the tool call's input by `call_id`) for events at or after
  `since`, so a resumed run doesn't repeat an earlier one's. `REFUSAL_MARKS` (the two guard constants; import cores as
  win_pin.py does) and `CODEX_REJECTED` (the two phrases). Tokens and calls unchanged.
- **worker_messages.py**:
  - `footer_parts(refused, undelivered, questions)`: "N refused (a; b; c; d)", "N messages not delivered", "N questions
    (M answered)", moved out of `gemini_agent.summary`.
  - Moved from gemini_agent.py: `ANS_MARK`, `ASK_ROUNDS`, the question as `PERMISSIONS_ASK` ("the first few runs of each
    kind of agent", plus an optional line listing the refused calls), and `rounds_path()` (notes/agent-rounds.json under
    `twpaths.main()`, keyed by kind); `permissions_due(kind)`, `permissions_asked(kind, name, task)`.
- **notes/gemini-agent-rounds.json** moves to **notes/agent-rounds.json** as `{"gemini": <today's content>, "codex":
  {"asked": 0, "runs": []}}`, by hand in the landing, with no read fallback.
- **gemini_agent.py**: `summary` uses `footer_parts`; `run`'s question calls the moved functions with kind "gemini"
  (`--trial` still doesn't count). Docstring :41 names the new file.
- **codex_agent.py**:
  - `_read_only_turn(...)`: the read-only resume now inline in the write-up (codex_cmd read-only, events, rollout, a
    limit recorded, parsed with a given mark). The write-up and the question both call it.
  - `run`: a run ending `done`, with a thread id, while `permissions_due("codex")` gets one read-only turn with `PERMISSIONS_ASK` and the
    refused list, up to 10 minutes. The answer goes under "Permissions" ("(no answer)" if none); the round counts
    either way. `codex-perm.jsonl`, `-stderr.txt` and `-last.md` join the resume `set_aside` list.
  - Every `read_rollout_stats` call passes `since=started_iso`; `_summary` adds `footer_parts`.

## Readers, from a search
- `read_rollout_stats`: codex_audit.py:180, :221; codex_agent.py:360, :408, :444; test_codex_agent.py:240, :292-295,
  :353-357, :407 (the `lambda tid:` mocks must take `**kw`).
- `_summary` / `summary`: codex_agent.py:186, :453; gemini_agent.py:266, :859; test_gemini_agent.py:153-155, :565.
- Guard texts: cores.py:238; twpaths.py:260. Resume `set_aside`: codex_agent.py:281-286. Write-up: codex_agent.py:396-428.
- `ROUNDS` / `ASK_ROUNDS` / `QUESTION` / `ANS_MARK`: gemini_agent.py:41, :110, :121, :124, :209, :836-845;
  test_gemini_agent.py:819 (patch worker_messages.ASK_ROUNDS instead).
- Owners: codex_audit (the rollout), each guard (its text), worker_messages (footer parts, question, rounds).

## Deletes
- gemini_agent.py `ROUNDS`, `ASK_ROUNDS`, `ANS_MARK`, `QUESTION` and the inline footer parts; codex_agent.py's inline
  write-up exec; notes/gemini-agent-rounds.json (moved).

## What the player will see
Nothing. No game change, no player text, no changelog item.

## Edit time and derived state
- Not a game change. The rollout is read as often as before; the question is one short resume in three runs only.
- Derived state: none. The refused list is read each time; agent-rounds.json is the one stored count.

## Production files (for `--files`)
- trainworld/tools/codex_audit.py#read_rollout_stats#REFUSAL_MARKS#CODEX_REJECTED
- trainworld/tools/codex_agent.py#run#_summary#_read_only_turn
- trainworld/tools/worker_messages.py#footer_parts#permissions_due#permissions_asked#PERMISSIONS_ASK#ANS_MARK#ASK_ROUNDS#rounds_path
- trainworld/tools/gemini_agent.py#summary#run#ROUNDS#ASK_ROUNDS#ANS_MARK#QUESTION
- trainworld/tools/twpaths.py#WRITE_REFUSED#refusal; cores.py#SANDBOX_REFUSED#Locked
- trainworld/notes/agent-rounds.json (moved); tests: test_codex_audit.py, test_codex_agent.py, test_worker_messages.py, test_gemini_agent.py
- Docs: docs/orchestrator/agents.md "Worker permissions" (Astra's footer lists refused calls; its first three reports
  carry a Permissions answer to review for the allowlist), notes/T-6230.md.

## Done command and tests
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_codex_audit.py trainworld/tools/test_codex_agent.py trainworld/tools/test_worker_messages.py trainworld/tools/test_gemini_agent.py`, then `node trainworld/checks/gates.mjs --change tooling`.
- Tests must show: a rollout with a guard-refused failed command, a Codex "Script error ... rejected" output and a
  completed command printing a guard text lists exactly the first two; `since` drops an earlier one; the codex footer
  says "2 refused (...)"; Neon's footer is unchanged; a done Astra run with rounds left gets a Permissions section and
  bumps "codex" only (in the test root's notes/); with none left, or no thread id, no question turn runs.
- Fixtures: test_codex_agent.py's `self.sessions` rollouts and fake codex runs (:254-325); test_gemini_agent.py:810-830.
- Live check (orchestrator, ~5 min): an Astra run told to `Copy-Item` a file into `artifacts/trainworld/review/`; the
  footer names it and the report ends with a Permissions answer.

## Estimate and builder
- Similar: T-6584 (Astra, +29/-15, 4 min), T-6586 (+383/-258). About +150/-90: **35-45 min**, not a 20-minute trivial
  launch. Split, T-6587 alone would be about 20 min and T-6588 about 25. Builder: **Astra**, tooling.

VERDICT: simplest
