# T-8222 plan

**Call made mid-build, 12-28 22:16 (orchestrator, answering t8222's question 1):** Go with the stub: a case in the existing checks/play-calls.test.mjs for a covered spot (moved, with the line printed) and for exact (fails, naming the cover). Skip the game run; the next check that opens the game shows it for real. Say so in the report. Question: "T-8222 Tooling says no game runs and no game is open, but the decision asks for one typical play.mjs run. Should I skip the game and verify with a focused Node stub, or is one hosted run authorized and available? I recommend the stub if no host."

**Call made mid-build, 12-28 22:21 (orchestrator, to t8222):** One more line for this run, T-8207 (you may add the file): trainworld/board/test_running_now.py line 305 expects 7 agents, six is right: assertIn(f"idle: 1 of {tasks.TARGET_AGENTS} working.", before[3]). Run python -m unittest trainworld.board.test_running_now and say in the report that it closes T-8207 too.

