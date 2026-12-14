# Why twboard is slow and twfeedback says "rate limited" (diagnosis, 2026-12-14)

Read-only: nothing was changed. [M] = measured today; [C] = read from code; [G] = my inference. Times were taken with the
machine at 100% CPU (14 of 14 cores claimed), which is how it usually runs. Scripts and outputs:
`artifacts/trainworld/scratch/boarddiag/` (`prof.py`, `fast.py`, `prof2.py`, `run1.txt`).

## 1. The board

### What starts a build [C]
- The page: on load, on Refresh, when the orchestrator handles one of her actions, and every 2 minutes while the tab is
  visible and she is not typing (`board.js` `rebuild`, `board-boot.js`). `serve.py` runs one page build at a time.
- `tasks.py` start, close, done, launch, release, add, set, upnext; `reports.py`, `recurring.py`, `board/helpers.py`
  (`tasks.refresh_board`). These run beside the page's build and beside each other, with no lock.

### Where the time goes: 40.0 s, of which 32.5 s is CPU [M]
| Part | Seconds |
|---|---|
| Pairing every launch with every agent run (`run_history._pair`, inside `sources`) | 14.9 |
| Each task's run count and hours (`run_history.history`, 364 calls) | 15.2 |
| PowerShell process list | 2.4 |
| Reading 1,800+ agent `state.json` files, three times over | 2.6 |
| Last commit of each git worktree, one git call per tree | 1.6 |
| Track view (plan checks) | 1.3 |
| Notes index | 0.8 |
| Archive, rebuild queue, cores, git head, task parsing, writing | about 1 |

The first two are 75% of the build. Both are wasteful loops, not necessary work [C]:
- `_pair` compares all 1,096 launches with all 4,532 runs (5 million comparisons) and parses the launch's time text in each.
- `history` walks every landing, run, token record and launch again for each of the 364 tasks, parsing times again.
Both grow with the history files, so the build gets slower every week.

### Why it says "rebuild is taking long, showing the last one"
- The page waits 30 s, then loads whatever is on disk and says so (`board.js` line 172) [C]. A build took 40 s [M], and its CPU
  time alone is over 30 s, so about every page rebuild now ends in that message. Nothing is killed: the build carries on
  and writes its file, but the page doesn't pick it up until its next rebuild, 2 minutes later, which again shows the previous one.
- There is no limit on the server side, and page builds do not pile up [C]. Builds started by `tasks.py` can overlap the page's.

### Why 1:23 PM was on screen at 3:08 PM
- The file on disk was not from 1:23. A session read the board's `requests.json` at 1:43 PM and it was built at 1:42:41 PM [M];
  that file is written right after `data.json` in the same build [C]. At 3:16 PM the last page build had finished with exit code 0 [M].
- So the line was most likely old text on the page [G]. The page stops refreshing while its tab is hidden, and while the cursor is
  in any text box or dropdown on it (`boardBusy`) [C]. The line was painted around 1:25 and stayed until the page next refreshed.
  I can't tell which of the two it was.

### The leftover .tmp files
- All 7 parse as complete JSON [M], so these were not interrupted writes. The final swap (`os.replace`) was refused: Windows refuses to
  replace a file another program has open (reproduced in scratch: PermissionError 5) [M], and `serve.py` has it open while
  sending it to the page, or another build does [G]. That build then dies, leaving the rest of its files un-updated.
- Rare: 5 from `build.py` in 4 days (the 2 `track-layout` ones are from 12-09 and 12-10; `build.py` no longer writes that file).

### `handoff.py status` (164 s) shares the slow part
- Its tree health section calls `history` with no shared `sources`, so it redoes the whole pairing for each of 16 worktrees:
  14.3 and 16.2 s for the two I timed, 1.7 and 1.2 s with the fast pairing [M]. That is nearly all of the 164 s.
- The rest: the worktree list 8.5 s, agent runs 0.9 s [M]. `tasks.py launch` pays the pairing once per launch (about 15 s), and
  `agent_tokens.py` up to twice [C].

### Fix (no server deploy)
I tried the first two in scratch against today's data. Same pairs, and the same result for all 364 tasks [M].
1. `run_history._pair`: parse launch times once, sort them, compare a run only with launches near its time. 13.1 s -> 0.02 s [M].
2. `run_history.history`: `sources()` groups the rows by task once; each task reads only its own. 14.6 s -> 0.6 s [M].
   **Whole build with 1 and 2: 40 s -> 9.9 s, CPU 4.8 s [M].**
3. `build.py`: read the agent state files once instead of three times, and get all worktree dates from one git call. Expected about 7 s.
4. `handoff.py` `section_health`: read `sources` once and pass it in. Expected 164 s -> about 25 s.
5. `board.js`: delete the 30 s cutoff. Keep the old board and its time on screen, and load the new one when it is done.
6. `build.py` `write_json`: retry a refused swap for a second or two, and delete the temp file if it still fails. Delete the 7 leftovers.

**Rebuilding only what changed: not worth adding.** The waste is repeated work inside one build. Once it is gone, what is left is mostly
live state (processes, core claims, worktrees), which has no file to watch. A cache per part would add ways to show old data to
save about 3 s. If it creeps past 15 s again, the agent state files are the first candidate: finished runs never change.

Work: about 30 minutes of one agent for all six. Similar board and inbox jobs (16 in `agent-tokens.jsonl`): median 7.5 minutes,
a quarter over 47 [M].

## 2. The feedback inbox

### Where the message comes from
- Our own server: `shonei-server/ratelimit.go` writes "rate limited, slow down" [C]. Not Cloudflare; the answer comes through Caddy [M].
- The limit (`trainworld_feedback.go` `registerTwFeedbackRoutes`): 120 requests a minute per address, 60 back to back, so after a
  burst it lets 2 a second through. One allowance covers the thread list, threads, pictures, replies, names and boards [C].
  The orchestrator's `feedback.py` and `requests.py fetch` draw on it too when run from her address [C].

### What the page asks for
- The list doesn't say who wrote last, so for the "Not answered" dot the page fetches every open thread it lists, one request each,
  4 at a time, again on every page load (`lastFrom`, `pumpLastFrom` in `tools/feedback-inbox/index.html`) [C].
- There are 696 threads, 440 open [M]; the page lists at most 300, so one page view is about 302 requests against an allowance of 60 [C].
  The list itself took 0.19 s for 190 KB [M].
- Opening a thread is 1 request, plus 1 to mark it read, plus 1 per picture [C]. Clicks during the burst are refused. Changing a
  filter can start another burst [C].
- **It also shows wrong answers**: a refused thread is recorded as answered by Anita (the `.catch` in `pumpLastFrom`), so most
  unanswered threads lose their "Not answered" dot until they change or the page is reloaded [C].

### Does the limit protect anything from her?
No. It runs before the key check, so it slows key guessing and floods from strangers; that is worth keeping. For a signed-in admin it
protects nothing: the list comes from memory and a thread is one small file [C]. It doesn't need raising once the page stops asking 300 times.

### Fix
1. **Proper fix, needs a server deploy.** The server already holds each thread in an in-memory index: add who wrote last to the index
   entry and to the list row (`twThreadEntry`, `entryOf`, `twInboxRow`, `handleInboxList`: about 4 lines, a test and the API doc).
   The page reads it and `lastFrom`, its queue and `pumpLastFrom` are deleted. One page view: about 302 requests -> 2. About 15 minutes plus
   the deploy. Deploy the server first, then change the page.
2. **Until then, no deploy.** A thread with one message can only be the player's, so it needs no request: 370 of the 440 open threads
   [M]. That leaves at most 70 requests, about 50 for the 300 listed [G], just inside the allowance. Also stop recording a refused
   thread as answered. About 5 minutes. Skip it if the deploy is soon.

The server repo has uncommitted changes by others in 19 files (noritetsu, countries, `ratelimit.go`, `trainworld.go`) [M], so that
work has to be settled or kept out before a deploy.
