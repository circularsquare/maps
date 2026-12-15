VERDICT: simplest
Reading refused calls in the existing single pass of [codex_audit.py](file:///C:/Users/anita/projects/maps/trainworld/tools/codex_audit.py#L180-L216), exporting each guard's refusal phrase as a constant from [twpaths.py](file:///C:/Users/anita/projects/maps/trainworld/tools/twpaths.py#L260) and [cores.py](file:///C:/Users/anita/projects/maps/cores.py#L238), and sharing `footer_parts` and the permissions prompt/counter in [worker_messages.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_messages.py) avoids duplicating footer formatting or round tracking across runners.

2. edit time ok
Agent tooling only; no game, sim, or app code is touched. `read_rollout_stats` stays single-pass, and the permissions question adds one read-only resume on at most 3 done Astra runs.

3. derived state: none
Refused calls are parsed on demand from the rollout JSONL; `notes/agent-rounds.json` is the single stored round counter per runner kind (moved from [gemini-agent-rounds.json](file:///C:/Users/anita/projects/maps/trainworld/notes/gemini-agent-rounds.json) with no fallback copy).

4. visible: as asked
No game change, player text, or changelog item.

4b. limits: ok
No speed or memory stop rule, and no penalty, rule, or test limit is removed.

5. gaps: two test/path fixes needed before landing
- Existing `test_codex_agent.py` tests will break: `test_resumed_worker_delivers_a_late_message_in_the_same_thread` ([test_codex_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_codex_agent.py#L215-L252)) and `test_finished_run_records_largest_token_usage_and_cleans_rules` ([test_codex_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_codex_agent.py#L254-L325)) both run `codex_agent.run` to `status == "done"` with `thread_id == SEEN_THREAD_ID` without mocking `worker_messages.ASK_ROUNDS` or `codex_audit.run_codex`. With `codex.asked == 0`, both will enter the permissions turn and call real `run_codex`. Patch `worker_messages.ASK_ROUNDS` to `0` in those tests (or in `CodexAgentTests.setUp`, overriding in the new permissions tests).
- Resolve `notes/agent-rounds.json` dynamically via `twpaths.main() / "notes" / "agent-rounds.json"` (e.g. `rounds_path()` in `worker_messages.py`) instead of a static module-level `ROUNDS = TW / ...` like [gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L110). Under `testroot.make(self)` ([testroot.py](file:///C:/Users/anita/projects/maps/trainworld/tools/testroot.py#L25-L31)), `twpaths.guard()` refuses writes outside the temp root, so a static path into the repo would fail `permissions_asked` in tests and write to the wrong tree if run from a worktree.
- Guard the permissions `_read_only_turn` call on `thread_id` (matching the write-up guard at [codex_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/codex_agent.py#L396)).
- All other readers in the plan's table match `git grep` (`read_rollout_stats`, `gemini-agent-rounds`, `ASK_ROUNDS`, `ANS_MARK`, `ROUNDS`, `QUESTION`, `_summary`/`summary`, guard texts), and the done command and fixtures are accurate.

CHECK: PASS WITH FIXES
