# T-8477 plan

**Call made mid-build, 12-30 15:25 (orchestrator, answering t8477's question 1):** Agreed: leave that test and the app alone, it fails the same way on master and isn't yours. Name it in one line of your report with master's result and go on. It does not leave part of T-8477 undone: if your own change and test are complete, report the task as done. Question: "T-8477 pipeline suite 674 tests has one unrelated error. test_freeze_app.py reached expects app path literals inside trainworld but vite.config.ts:32 uses ../../.. to detect .tw-trees and raises ValueError. Both files identical to master. Is this being fixed separately? I recommend leaving that test and app untouched and reporting Fate left per launch unless you want a different approach."

