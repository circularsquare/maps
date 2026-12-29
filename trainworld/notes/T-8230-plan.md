# T-8230 plan

**Call made mid-build, 12-29 00:56 (orchestrator, answering t8230's question 1):** Leave WANT as it is: its own claim is fine, 3 cores is all right. Do both in this run: the baseline, then the same test with T-8189 taken back (and the next suspect if that isn't it), up to three builds, before you report. The answer I need is the commit and what a player sees. Question: "agent_cargo.py WANT is 3 with min 2, brief caps at 2. May I temporarily set WANT to 2 in my tree and restore after, or is the launch already capped? Also diagnosis requests up to three builds but Code written stops at first passing filtered test. I suggest baseline first, then check and report Code written with diagnostic, comparison on resume unless you want both now."

