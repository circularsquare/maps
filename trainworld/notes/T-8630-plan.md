# T-8630: the board keeps offering work when P1 to P3 run out

**What went wrong (12-31).** Up next was empty from about 20:30 to midnight and two to four of six places stood idle, with about 40 P4 tasks open. `start_candidates` (tools/tasks.py:399) ranks P1, P2 and P3
only, so the watch said "0 startable" and a P4 put in Up next by hand didn't count. The orchestrator answered each line with "the rest waits for 0.6 or for tests", which is no reason.

**Changes** (the smaller version from the plan check; the timer, the reason command and the board banner of the first draft are dropped: they add state and give an excuse a place)
1. `start_candidates`: P4 counts too, ranked after P1 to P3. Blockers, `{after:}` and `{waits:}`, built and taken as today. Done 12-31: the P4s Anita set aside or hasn't asked for carry `{waits:...}`.
2. `after_running` (startlist.py:99-103) has its own P1 to P3: take the one source. It also reads only the task ids inside `{after:}`, so `{after:T-1 and v0.6}` slips through: a wait that isn't a task keeps it out.
3. docs/orchestrator.md, the Up next rule, one sentence, within the file's size limit (take out words elsewhere in the same rule if needed): "A near release, running tests, full cores and 'after the release' are no reasons either: go down to P4 and start planners."

**Tests:** `start_candidates` with only a P4 left gives it; a P4 in Up next counts as startable; `{after:v0.6}` and `{after:T-1 and v0.6}` wait. Expected results that change because P4 counts are approved: list them.
Then run `watch.py`'s two lines and `tasks.py upnext list` on the real TASKS.md and give the output.

## Production files
- `trainworld/tools/tasks.py`
- `trainworld/tools/startlist.py`
- `trainworld/board/test_watch.py`
- `trainworld/docs/orchestrator.md`

## T-8630 is wider (Anita, 12-31)
A priority only orders tasks: a P4 is open, counted and offered like any other, and only a wait mark holds a task back. Every place that parks P4 or the Someday section loses that special case (tasks.py, startlist.py, task_tree.py, build.py, history.py, docs/orchestrator/tasks.md).
