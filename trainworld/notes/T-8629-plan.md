# T-8629: the board keeps offering work when P1 to P3 run out

**What went wrong (12-31).** Up next was empty from about 20:30 to midnight and two to four of six places stood idle, with about 40 P4 tasks open. Two causes:
1. `start_candidates` (tools/tasks.py) ranks P1, P2 and P3 only. With those taken or waiting, the watch says "0 startable" and names tasks that can't start; a P4 added to Up next by hand isn't counted.
2. The orchestrator answered each of those lines with "the rest waits for 0.6 or for tests". Nobody else saw that, so nobody could object.

**Changes, all small**
1. `start_candidates`: P4 counts too, ranked after P1 to P3 as the file order has them. Everything else (blockers, `{after:...}`, waits, built, taken) as today. Someday tasks (the `## Someday` section) count, since many are
   P4 fixes set aside as unreported; her own standing holds keep their waits marks.
2. The watch line for a short queue names the next four that could be planned or started, never one that waits.
3. When Up next has been under `UPNEXT_MIN` for 30 minutes, the board's page shows one line above Up next: "Up next has been short since 22:10", with the orchestrator's reason if one was given
   (`tasks.py upnext why "<reason>"`, cleared when the queue is full again). No reason given: it says so. The watch line asks for it once.
4. docs/orchestrator.md, the Up next rule, gains: "A coming release, tests that are running, full cores and 'after the release' are no reasons: planning needs no cores, and a finished tree that misses the cut lands after it.
   Reasons that count: she asked to go slow, usage is out, or every open task truly waits on her or on a run." The line about tasks waiting on her stays.

**Not doing:** no gate that blocks the orchestrator, no automatic starts, no new pings beyond the watch's present line.

**Tests:** test_watch.py and test for `start_candidates`: only P4 left gives a P4; a P4 in Up next counts; `{after:v0.6}` still waits. Expected results that change because P4 now counts are approved; list them.
Board page: one screenshot with a short queue and a reason.

## Production files
- `trainworld/tools/tasks.py`
- `trainworld/board/watch.py`
- `trainworld/board/build.py`
- `trainworld/board/test_watch.py`
- `trainworld/docs/orchestrator.md`
