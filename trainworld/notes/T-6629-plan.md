# T-6629 plan

**Call made mid-build, 12-15 14:13 (orchestrator, answering t6629's question 1):** Yes: change case 4 to expect rc 0 and the 'live runner carries on' message, and test that STOP is removed. That is L2's planned behaviour (her 12-15 ask for a stop that works), so the old expectation is the one that's out of date. Question: "L2 says run over a live runner clears STOP and says it carries on. test_rebuildq.py test_run_sends_on_every_return case 4 expects rc 1 and runner not started already running. May I change that expectation to rc 0 and a live runner carries on message, testing STOP removal too? I recommend yes to match L2."

