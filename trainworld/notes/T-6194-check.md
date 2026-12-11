VERDICT: simplest
Reuses the existing `stop_check` / `sess.busy` / `Session(conversation=cid)` restart path in [gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L878-L919) and folds message delivery into one `deliver()` helper; Probe A checks first whether `queuedMessages: "send-immediately"` avoids restarts altogether.

2. edit time ok
Tooling only (`gemini_agent.py`, `test_gemini_agent.py`, `docs/orchestrator-ref.md`); touches no game, app, or sim code.

3. derived state: none
Reuses `messages.jsonl` and `state["messages_delivered"]` ([gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L630-L631)) as the single delivery counter, with `sess.busy` ([agy_session.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agy_session.py#L212-L214)) unchanged.

4. visible: as asked
Player sees nothing; matches Anita's 12-11 ask for tooling ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L720-L722)).

4b. limits: ok
No fixed speed/memory stop rule; removes the 20 s `close()` grace on the warn restart (`grace=0`) and names what it held up (letting `agy` start a new tool call before `_end_job` kills it, [agy_session.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agy_session.py#L318-L331)).

5. gaps: two small fixes before/during implementation
- **Warn + message together (`check()` and restart branch):** In [gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L884-L890), if the unread-message test is an `elif` after `warn`, `why` only holds `["warn"]` when both are true at once. If the restart gates `deliver()` on `"message" in why`, the unread message is skipped and immediately triggers a second restart on the new session's first `stop_check` (failing test 3). Fix: always call `deliver()` on any warn/message restart (which also sweeps a message arriving during `sess.close(grace=0)`), use `INTERRUPTED` whenever `deliver()` returned parts, and guard the restart with `why and set(why) <= {"warn", "message"}` (since `set() <= ...` is `True`). Also call `deliver()` on the *new* `sess` after `sess = agy_session.Session(...)` (not the closed old `sess`).
- **Test fixture (`FakeRunSession`):** [test_gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_gemini_agent.py#L597-L614) defines `close(self)` without `grace=20` and has no `note(self, text)`. The existing timeout test won't break (it skips the restart branch), but the new `run()` restart tests must add `grace=20` and `note()` on their fake session.
- **Readers & done command verified:** `git grep` confirms all callers of `turn_end`, `messages_delivered`, `unread`, `say_cmd`, `stop_check`, `final_reply`, `agent_watch.py`, and `"next turn end"` / `"current turn ends"` match the plan's Readers table. Both done commands (`unittest` on `test_gemini_agent.py` / `test_claude_agent.py`, `gates.mjs --change tooling`) are valid and allowed for a Neon worker ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L62)).

CHECK: PASS WITH FIXES
