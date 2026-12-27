# Why agent slots sit empty, and the change that ends it (12-27)

Measured 12-20 00:00 to 12-27 17:05, local time. Nothing is built. Scripts: `artifacts/trainworld/scratch/idle-slots/`
(run `scan.py` first, then `runs.py`, `final.py`, `real.py`).

## Part 1: what happened

**How much.** 185 hours, 5.3 builders really running on average. Under 5 for 66 hours, which is 135 empty slot hours against 5. 60
stretches; the 10 longest hold 92 of them. The target was 5 until 12-27 09:38, 7 since. She was never away-paused: she asked for
overnight work each time. The only outside stop was a monthly spend limit on 12-20 at about 07:13.

**Causes**, by what the orchestrator answered to the last nudge (174 nudges; an answer with two reasons is split between them):

| Cause | Empty slot hours | Share |
|---|---|---|
| No nudge in the last 75 minutes | 43 | 32% |
| "The cores are full" | 26 | 19% |
| Waits for a file another tree holds, or for a landing | 23 | 17% |
| It acted, or gave no reason | 19 | 14% |
| No checked plan ready | 12 | 8% |
| The named task was held or already built | 11 | 8% |
| "Same as before" and nothing else | 2 | 1% |

What is behind them:

1. **The nudge itself supplies the excuse.** Every idle line prints "0 of 14 cores free". 100 of the 174 said 0 to 3 free, and 65 of those got
   "the cores are full" back. orchestrator.md already said "Cores don't [hold a task]: an agent can always start". In 43 of the 75 answers
   that cited cores, the same line named a task to start. The written rule was there and lost to the number in the message.
   agents.md also says the opposite of the rule ("Heavy agents can fill the machine with fewer").
2. **It names the wrong tasks.** Of 109 nudges that named a start, at least 48 named a held task or one already built and waiting to
   land (T-4335 13 times, T-7311 9). Today's T-8011 and T-7916 are not in that 48. The "plan needed" list was worse: of 538 ids, 407 were
   on hold; 50 of the 174 lists had no real one. T-7229 was in 130 nudges, T-7311 in 104. The orchestrator learned to answer "nothing new".
   Two reasons: `{waits:...}` already hides a task but nobody put it on these, only prose in Context; and releasing a finished tree from the
   board makes its task look unstarted.
3. **It names one task when several can start.** `next_launch` returns the first only.
4. **The count includes agents that have stopped.** A board row counts until it lands or is released. The board read 6 to 8 agents
   at 12-21 00:09, 12-26 15:54 to 18:31 and 12-27 01:18 while fewer than 5 ran in the hours around them, so no nudge was due. How much of the
   32% this explains isn't measurable: board-live.json has no history. On 12-20 at 02:12 it read 4 and still no nudge came until 03:15.
5. **Files** are a real limit, and the reason plans have to fill the gap.

**Not a main cause: one landing agent.** From a worker's last run to its landing: median 14 minutes, a quarter over 36, a tenth over 80.

**The 10 longest stretches** (slot hours empty against 5)

| When | Empty | What it said | Real cause |
|---|---|---|---|
| 12-20 00:05-09:30 | 24 | 03:15 "Every core is in use, and the four ready tasks are blocked by T-7213"; 05:51 "Planning waits on the sweep" | Up next full of tasks for the same files; no other plans; spend limit at the end |
| 12-20 11:20-18:55 | 18 | 16:16 "again named tasks that are finished and only held for the cut" | Finished work held for the release; the nudge kept naming T-4335, T-7226, T-7192 |
| 12-21 00:05-02:20 | 4 | 01:04 "already finished and only waits its turn to land. With 13 of 14 cores in use..." | Stopped agents counted; cores |
| 12-21 04:25-08:30 | 4 | 08:08 "only 2 of our 14 processor cores are free" | No nudge for half of it; cores |
| 12-22 02:30-05:50 | 4 | 03:14 "T-6804, the one it suggests, needs a quiet machine"; "No change: all 16 cores are in use" | Cores; T-6804 named 11 times |
| 12-24 06:00-09:30 | 5 | 06:26, 06:55, 07:44 "Nothing to start: no cores are free, and the tasks the watch suggests are on hold" | Cores; the list was all held tasks |
| 12-25 16:05-19:10 | 7 | One nudge, 17:12, answered with two starts | Hardly any nudges |
| 12-25 21:45-00:00 | 2 | 23:04 "I'm not starting anyone new right now. All 14 cores are busy" | No nudge for half of it; cores and locked files |
| 12-26 01:30-03:50 | 4 | 03:06 "13 of the 14 cores are in use... one more would slow those down" | Cores; same files |
| 12-27 01:10-09:45 | 20 | 03:36 "nothing else can start right now"; 07:12 "Same notice as before"; 09:01 "another job would only slow down..." | Cores; T-7311 and T-7229 named all night |

At 05:10 that last night it did check, and found T-7991 "had no reason to wait". It had turned it down at 04:15 for a shared text file and the cores.

**This afternoon, 12:45 to 17:00.** 7.7 slot hours empty against 7. For 6.4 of them Up next already held a build `brief.py` would have started
(readable since T-8012 landed at 10:11). At 13:58, 14:03, 14:55, 14:59 and 15:26 the nudge said 3 could start and the answer was "nothing
new to start". At 16:48 it said "Up next has 4 startable" but named only T-8011, which was already built. The four were T-8006, T-8028,
T-8034 and T-8043. She asked at 17:00; T-8028, T-8006 and T-8034 started by 17:06.

## Part 2: the change

Two parts that need each other: a list that is right, and a turn that can't end while the list has a build on it.

### A. One list of what to start now (`tools/tasks.py`, `board/watch.py`)

- **`tasks.start_now(r)`**, new: `{running, free, builds, plans}`.
  - `running`: board rows still working. Not working: the runner has ended (`run_history.stale_runner_agents`), or the row's newest report since its
    `started` says "Code written" or "Fate: done" and its run log is no newer than the report. `free = TARGET_AGENTS - running`.
  - `builds`: every Up next task `startability` passes, with its `brief.py` command, at most `free`.
  - `plans`: when builds are fewer than `free`, the top ready tasks with no checked plan, to make up the number.
  - A task whose own tree exists and has a closing report is in neither.
- **`tasks.py hold T-x "<what it waits for>"`** and `unhold T-x`, new: writes `{waits:<text>}` on the head line. `blocker` returns that text
  (today it always says "waits for Anita"). It refuses text about cores, a busy or quiet computer, a speed run or a landing, and says why.
  `{waits:Anita}` with its Need field stays as it is.
- **`tasks.py pause "<her words>" --hours N`** (12 at most) and `unpause`: for when she says to stop starting, or usage is paused. Ends by itself.
- **`watch.idle_line`** prints that list and nothing else, and writes it to `notes/start-now.json` at each 5-minute look:
  `idle: 3 of 7 working. Start: brief.py T-8006 | brief.py T-8028 | brief.py T-8034 | brief.py T-8043`, then `Plan: T-8050` if slots are left.
  No cores, no held tasks, no list of what waits for which file (`upnext list` has it). While paused it writes an empty list.
- **Data, once, by the orchestrator**: `hold` on T-7311 and T-7229 (set aside), T-3850 and T-6873 (her earlier holds), T-7640 (a player's answer), T-7946 (the
  release itself). T-4335 is a parent whose stages are other tasks: hold or close it. T-2714 is world data's and its line isn't one of
  `WORLD_LINES`: hold it or move its line. T-8011, T-7998, T-8014, T-7916 and T-8027 need no mark: built or landed. Check that T-8027's leftover is a new task.

### B. The turn doesn't end with a build waiting (`.claude/hooks/orchestrator.py`; through the settings session)

New `start_floor(data)`, called first in `stop`. It prints
`{"decision": "block", "reason": "3 of 7 agents are working and these can start now: <commands>. Start them, or hold one with tasks.py hold T-x \"<what it waits for>\". Cores, a speed run and a landing are not reasons. Write no message unless something is new for Anita."}`
only when all of these are true:

- the session is on the Orchestrator line of `trainworld/notes/handoff.md` (never world data, a subagent or a session that handed over);
- `stop_hook_active` is false, so at most one block per turn;
- `notes/start-now.json` is under 15 minutes old and lists a build that is not on `board-live.json` now, and there is still a free slot after
  counting rows added since the file was written;
- the turn was not opened by her. The last opening user entry in the transcript has `origin.kind == "human"` for hers. For her turns the text goes
  through `hold()`, so her answer stays the last message (the reason Stop notes were moved in T-4563).

Plans never block: they are held as a note, once per changed list. A missing or unreadable file allows. `settings.json` needs no change.

### Would it have worked

- **16:48 today**: an automatic turn. It would have ended with four commands instead of "the next tasks all build on the four pieces".
  The same at 13:58, 14:03, 14:55, 14:59 and 15:26. Up to 6.4 of the afternoon's 7.7 empty hours.
- **The week**: it acts on cores, held or built, "same as before" and the miscount: about 60% of the empty hours at most. That is a ceiling. Before
  12-27 10:11 the log doesn't say whether a queued task's files were free, so I can't say how many of those hours had a build ready.
- **Not fixed**: the 17% on files and the 8% without plans, except that the plan list now names real tasks.

### Cost and what can go wrong

- **Per turn**: two small file reads in a hook that already runs. The list takes 1.7 s, every 5 minutes, as now.
- **At night**: it does act at night, which she wants. It speaks only when a turn ends, so it never wakes a sleeping session; the hourly watch line does, as today.
- **Usage paused**: `pause`. At a hard limit the session has no turns to block.
- **Poor tasks to fill slots**: only planned and checked Up next tasks can block. If Up next has nothing startable, nothing blocks.
- **A list up to 5 minutes old**: a start may be refused for a new overlap. The turn then ends normally, and the next look corrects the list.
- **Holds used as the new excuse**: possible. They stay visible on the task, and the word check stops the common ones.
- **A row wrongly called finished** gives one agent too many; `MAX_AGENTS` (9) still refuses past that.

### Weighed and left out

| Idea | Why not |
|---|---|
| A recorded reason with an expiry | `upnext short` was that, and it became where excuses went. A hold on one task replaces it. |
| Overlap only against running agents | Her 12-27 rule already covers it (orchestrator.md, "Only these hold a task back"). A finished tree still holds the lines it changed, which is right. |
| Plans count as filling slots | Taken as part of the list only. Nothing records running planners reliably: `board-helpers.json` holds two rows from 12-20. |
| A second landing lane | Landings wait 14 minutes at the median, and two lanes would land over each other. |
| A louder or more frequent nudge | It already came 34 times on 12-27. |

### What it removes

- `free_cores` in tasks.py and the cores part of the idle line.
- `watch.next_launch`, and the waits part of `refill_line`. `upnext_line` stays: it keeps plans ahead when all slots are busy.
- `tasks.py upnext short`, `active_upnext_short`, the `upnext_short` field and its tests. The watch no longer reads it.

### Doc rules, old and new

`docs/orchestrator/agents.md` "Starting one":
- Old: "**Below the target**, the board watch's idle line names the top task that can start now, with its command. Heavy agents (Rust builds, big saves) can fill the machine with fewer; start one when its work is ready, not to fill a slot."
- New: "**Below the target**, the board watch's idle line names every task that can start now, with its command. Start them all."

`docs/orchestrator/tasks.md` "Bookkeeping":
- Old: "A task stays held while its tree exists: an idle line naming a task whose run ended long ago points at a leftover tree."
- New: "A task that can't start for a reason the tools don't see (her word, a player's answer, set aside) is held: `tasks.py hold T-x "<what it waits for>"`."

`docs/orchestrator.md` "Up next":
- Old: "Tasks waiting on her or on a running task don't excuse a short queue. If it can't be filled, tell her why (`upnext short "<reason>"`)."
- New: "Tasks waiting on her or on a running task don't excuse a short queue. If it can't be filled, tell her why."

`docs/orchestrator.md` "Choosing what to start", after "Cores and a speed run don't.": no change. The hook now enforces it. These three
wordings are rules, so they go to her first.

### Build

| Part | Who | Minutes |
|---|---|---|
| A: tasks.py, watch.py, tests, the three doc lines | one builder | about 30 (this week's 56 tooling runs: median 11, a quarter over 17; this one is bigger) |
| Holds on the tasks above | orchestrator | 5 |
| B: `start_floor` in the hook, docstring lines 5-11 | "Trainsworld settings changer" session | about 15 |

A lands first; B does nothing until `start-now.json` exists.

**Tests for A** (`board/test_watch.py`, `tools/test_task_waits.py`; drop the `upnext short` cases):
- 4 startable and 2 working gives 4 commands; the line has no "cores".
- A row with "Code written" and a quiet log isn't counted; the same row with a newer log is.
- A task with a tree and a closing report is not offered; a stopped task whose tree has no closing report is.
- `hold` hides a task from builds and plans, shows its text, refuses "cores are full"; `unhold` brings it back.
- `pause` empties the list and ends at its time.

**Tests for B**: feed `orchestrator.py stop` a JSON payload with a temporary handoff, list and transcript: blocks on an automatic turn; doesn't with
`stop_hook_active`, on her turn, for another session, with an old file, or once the listed tasks are on the board. Then watch one real evening: count the
blocks and the starts that followed. If more than about a third of blocks end in neither a start nor a hold, take the hook out again.
