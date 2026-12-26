# T-7879 plan

**Call made mid-build, 12-25 23:29 (orchestrator, answering t7879's question 1):** Your proposal is right: the history totals stay as they are for the board and the handoff, and only retry_gate counts unlanded runs. No expected result changes. Question: "T-7879: test_run_history.py explicitly expects 2 runs and 2 hours after a --left landing of their tree. The board and handoff use these same totals. I would preserve historical totals for those readers and count only unlanded runs for tasks.py retry_gate, because the goal names the retry limit. Or should history runs and hours also exclude landed trees for everyone?"

