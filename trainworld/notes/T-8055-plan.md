# T-8055 plan

**Call made mid-build, 12-28 09:37 (orchestrator, answering t8055n's question 1):** Neither: leave the environment variable. Your tree is a counting tree that never lands, so you may edit the count's own test there: a list of folders in place of T8055_SAVES (the held-saves folder, and a scratch folder with the two player saves you copy with worker_copy.py), and print one line per hit with the save's name, the line's name and id and the lap, instead of folding equal ones together; also totals of loop lines, laps and circles per save. Then run it with agent_cargo.py as allowed. Touch no other code. Report as asked. Question: "Cannot pass T8055_SAVES to agent_cargo.py under the allowed commands: PowerShell 5.1 needs ; to set an env var for one command, chaining with ; is refused, and agent_cargo.py test only sets T6179_SAVE and T6179_SECS (no env flag). Also note t8055_first_copies at c2d918305 aggregates identical lines across saves and prints only count plus first save path (no line ids/names, and lap counts rather than distinct loop line counts). Options: (A) Allow or give the command form to run agent_cargo.py with T8055_SAVES (using --ignored --nocapture without bare --) on held-saves/saves and on a scratch fol"


## The count on real saves (12-28, 10:28)

43 saves (the 41 held ones, the typical and the big one): 2,466 lines, 69 of them loops, 106 laps. No line would change: every circle leaves its first stop from the
side and platform the path already gives, and all four balloon loops match their closing stop. So storing a loop's first stop once changes nothing for a player.
The rows: artifacts/trainworld/scratch (t8055-count.txt); the counting test: artifacts/trainworld/scratch/orchestrator/orch15/t8055n-count.diff.
