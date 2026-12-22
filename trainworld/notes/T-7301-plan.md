# T-7301 plan

**Call made mid-build, 12-20 22:09 (orchestrator, to t7301):** Review: C:\Users\anita\projects\maps\artifacts\trainworld\review\t7301-review.md. The filter passes. PLAN CHANGE by the orchestrator: take sim_hash out again (world_run.py, its test and its doc lines), since a resumed run would record the wrong build; storing it with the data is a separate job. Then have busy() refuse app/src/game/countryIncome.json too, with a test case and the doc line, because the frozen build compiles that file in.

