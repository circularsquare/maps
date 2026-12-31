# T-8501 plan: clicks no longer wait while new riders are loaded

**Call made mid-build, 12-30 20:34 (orchestrator, to t8501):** One fix from the review, read in the code by the landing agent too: C:\Users\anita\projects\maps\artifacts\trainworld\review\t8501-T-8501-final-20261230202942337087-neon.md. The waiting train-load steps aren't stopped when another save opens: stepBoardingNow (clockDemand.ts) checks only cs.api, where the other timers of this kind also check cs.midLoad or saves.rebuilding, and restart() (clockMain.ts) clears snapTimer but not boardingTimer. Mend: return early in stepBoardingNow during cs.midLoad or saves.rebuilding; one small helper that clears the timer, boardSince and boardHeldAt, called from loadGame and restart; and schedule the steps again after a panic rebuild, or the loads stay old. Read how the other timers are resumed after a load and do it the same way. The tree is already rebased; don't rebase again. Done: typecheck, gates, and one game run on Macau day 2 that opens another save right as riders arrive (no trips drawn for the old or half-loaded network, loads right after) with the edit wait still short. No screenshot. Report.

From notes/diag-slow-stop-clicks-2026-12-30.md (Opus, by reading and from Anita's log). Section 4 is the fix; build that and nothing more.

# Slow stop clicks on a tiny save (Macau day 2, 2026-12-30)

Evidence: `C:\Users\anita\Downloads\trainsworld-diagnostics (76).json` (8800, c1c85adf6), its report
`artifacts/trainworld/scratch/orchestrator/diag-t8498.txt`, and the code on master. Nothing was run, built or timed.
C = counted in the log, R = read in the code, G = guess. Times are ms from the click.

**In short.** The slow clicks waited in line on the clock worker behind the riders of the trips that had just been worked out. When new
riders arrive, the worker works out train loads for at least three lines before it lets go, once per kind of day and per result, and a
click behind those messages waits for all of them. That is 91% of the slow clicks' wait. Healthy lines have the same wait. The stopped
line's own search is a second, smaller cost: 46 to 147 ms on some clicks.

## 1. Each click, 1009 s to 1130 s (C)

"Queue" is the wait before the worker began the edit, "edit" the edit in the sim, "rest" the rows, the messages and the page. "Answer" is when the page
had the new line. The edit's `ms.queued` and `ms["behind:..."]` name what it waited behind.

| At | Click | Queue | Edit | Rest | Answer | Waited behind |
|---|---|---|---|---|---|---|
| 1015.0 | platform at 111 | 1 | 3 | 26 | 30 | |
| 1016.1 | 111 | **770** | 4 | 46 | **820** | riders 728, platformReach 32, demandFeed 8 |
| 1018.5 | 111 | **431** | 11 | 19 | **461** | riders 392, transfers 26, demandFeed 7 |
| 1020.3 | 16 | **975** | 84 | 22 | **1,081** | riders 928, transfers 30, demandFeed 10 |
| 1026.6 | 46 | 1 | 10 | 11 | 22 | |
| 1027.3 | 46 | 1 | 56 | 9 | 66 | |
| 1027.9 | 46 | 1 | 8 | 16 | 25 | |
| 1028.0 | 46 | 1 | 89 | 8 | 98 | |
| 1030.8 | 111 | 1 | 12 | 16 | 29 | |
| 1031.5 | 111 | 1 | 147 | 15 | 163 | |
| 1099.8 | 16 | 1 | 14 | 21 | 36 | |
| 1100.4 | 16 | 1 | 46 | 38 | 85 | |
| 1107.3 to 1112.8 | six clicks | 1 | 5 to 19 | 20 to 32 | 26 to 44 | |
| 1126.5 | 111 | 1 | 5 | 27 | 33 | |
| 1127.2 | 16 | 68 | 15 | 20 | 103 | riders 65 |
| 1127.5 | 16 | **636** | 6 | 49 | **690** | riders 591, platformReach 12, demandFeed 11, routeFaults 10 |
| 1128.5 | 16 | 130 | 4 | 16 | 149 | riders 84, transfers 25, platformReach 11 |
| 1129.4 | 16 | 1 | 59 | 13 | 73 | |

Four route and station edits (1009 to 1013 s, 8 to 29 ms) and two crossover edits on leaving Edit stops (58 and 35 ms) had no queue.
All 29 edits together: 4,343 ms from click to answer, 3,033 of it queue (70%). The six that queued: 3,304 ms, 3,009 of it queue (91%).

- **Stop list and map buttons:** the log has no time for either. The list's rows come with the answer (R). The buttons need a few reads after it
  (`markerTiers`, `linePlatforms`, `lineTurnSigns`), each at most 11 ms over the whole session (C), so about 20 to 60 ms more (G).
  `docs/ui-building.md` says a click shows at once and the answer replaces it, so what she waits for is the real line and list.
- **Draw:** no part of it. Three frames over 50 ms in the stretch, all at 1022 to 1024 s after a zoom, none at a click (C).
- **Trips:** done 1.2 to 2.1 s after a click that changed the network. About 0.5 s of that is the fixed wait for more edits. They don't
  hold the line's answer, but the riders they bring hold up the next click.

## 2. The cause

**Main one: new riders are worked out inside their own message.**
- `app/src/workers/clock.worker.ts:1097-1105`: the `riders` message stores the riders and calls `stepBoarding()` straight away (R).
- `app/src/workers/clockDemand.ts:58-89`: a step asks for 3 lines at once (`BOARDING_STEP_LINES`, line 42) and only looks at its 8 ms limit
  after them (line 76). So each message works out at least 3 lines, however long they take (R).
- `sim/src/track/boarding.rs:571`: a new set of riders marks every line of that kind of day out of date, changed or not (R).
- `app/src/game/clockFeeds.ts:30-53`: one message per kind of day (weekday, Saturday, Sunday) for each result shown, and a pass shows an early
  one, the local one and the final (R). How many messages is not logged; 6 to 9 a pass (G).
- Messages are taken in order, so a click sent after them waits for them all. The rest of the steps run on a timer, which lets clicks in: riders and
  their steps differ by only 26 ms at 1016 s, so nearly all the work was in the messages (C).
- The worker was busy until about 0.8 s and 1.2 s after two finals (1018.12 and 1020.07 s) (C). One line's loads take roughly 10 to 40 ms here, from
  frequency edits that redo one line (C for the edits' whole time, G for the share); 7 lines by 3 kinds of day, more than once, gives that total (G).

`docs/architecture.md` ("Workers") already says work the worker starts on its own should stay under about 0.2 s or be split so edits can come between. This doesn't.

**Why a tiny save shows it.** Trips here finish 0.5 to 0.8 s after the network is sent, so the riders land just as she clicks again. On a big
save trips take many seconds and fewer clicks land in that second (G). A step is always 3 lines, so a small save has no shorter step.

**What it isn't.**
- **platformReach over all platforms:** no. Each question tries one button (`sim/src/track/wasm/platforms.rs:419`). The 108 to 196 ms ones are
  that single trial click on a stopped line. It cost queued clicks 57 ms in the whole session (C).
- **The 60x clock:** no. The tick, money and next hour's trips are under 10 ms of all queueing in the session (C).
- **Crossover planning:** not in the queue. It may be part of the edit itself, below.

**Second one: the stopped line.** Demand had no Line 2 (id 3) from 1018.5 to 1116 s and from 1126.5 s (C). In those times six edits took 46 to
147 ms in the sim; the same click on the running line at 1015 s took 3 (C). A click whose line finds no route goes on to try other orders and then plan crossovers
(`platforms.rs:1272` `commit_line_in`, `crossovers.rs:933`) (R; that these are the ms is G). 481 ms over the stretch, 11% of its wait.
The breaking matters in one more way: each click that stopped or restarted the line gave demand a new network, so new riders followed.

## 3. A healthy line

Same wait, and more often: on a running line nearly every stop click changes what demand reads. Before 1000 s, 27 of 155 edits queued over 50 ms, up to
1,185 ms, nearly all behind riders (C). 17 of them are frequency changes on the tram lines, the bus line and the cable line. Whole session: 33 of 184 edits, 14.3 s
of queue, 13.6 s of it riders; queue is 74% of all click-to-answer time (C). What a healthy line doesn't have is the 46 to 147 ms search.

## 4. The fix

**Rule: a message that brings figures only stores them. The work made from them runs on the timer, one line at a time, so a click never waits for more than one line.**

1. `riders` and `transfers` (`clock.worker.ts:1104` and `:1115`) set the boarding timer in place of calling `stepBoarding()`. The function is the last two lines of
   `accountStale` (`clockDemand.ts:194-195`), taken out and shared. It must set the timer even with no riders left, so the trips still go out when riders are cleared.
2. `stepBoardingNow` asks for 1 line a time, with the same 8 ms loop: big networks do as many lines a task as now, and slow lines let go after one.
   `editSteps` keeps its 3, since an edit's own loads go with its state.

**Saved (G, from the counts above).** A queued click then waits about 10 to 40 ms (one line; the worst single one in the log was about 250). For the six queued
clicks about 84% of the wait (2.8 of 3.3 s); over all 29 edits in the stretch about 64% (2.8 of 4.3 s); over the session about 67% (13 of 19.5 s).
Results that replace each other before the timer runs are also worked out once in place of two or three times.

**What else it touches.** Loads on trains and platform crowds appear a few tens of ms later. Figures are the same: same accounts, later order. The transfers' trips
sent when nothing is out of date (20 to 30 ms) stay as they are. `docs/architecture.md` ("A service edit's loads can follow") and `docs/track-and-service.md` 6.6
("3 a step") need a word each. No Rust change.
Not worth adding now: redoing only lines whose riders changed. After a new result most lines' riders move a little (G).

**Other tasks.**
- **T-8460** (about to land): no. It changes waypoints on stopped lines (`vias.rs`, `propose.rs`, `cycle.rs`), not platform clicks, and nothing in the worker.
- **T-8479**: no. It is about a station joining another at a track's end.
- **T-7973** (pointing at a platform) is the nearest to the 108 to 196 ms trial clicks, but it aims at 2 s on the big save.
- **T-8333, T-8334, T-8463**: no. T-8334 is the blueprint price; it was behind none of the queued edits here.
- **T-8498** (stops in the wrong place): its goal says a click never breaks a line another place would keep running. If that tries more places, each failed place is
  another search of the 46 to 147 ms kind here. Today `put_stop` tries other places only on a running line (`stop_places.rs:590`). Its plan should cap the tries. It would also
  spare the stop and restart, so fewer new networks. It doesn't touch the riders' wait.

**Where the sources disagree.** The report's STALLS list points at `platformReach` because only questions over 100 ms are logged there; a slow `riders` message isn't.
`tools/diag_report.mjs` doesn't print `queued` and `behind:`, which had the answer. One more line under each edit would show it next time.

## Task proposal

- **Title:** Clicks no longer wait while new riders are loaded
- **Context:** Macau day 2 on 8800: a click in the second after trips finish waits up to 1.2 s, 33 of 184 edits. The clock worker's riders message works out three lines'
  train loads before it lets go, per kind of day and result. Healthy lines too. notes/diag-slow-stop-clicks-2026-12-30.md
- **Goal:** An edit made right after trips finish waits for at most one line's loads, and the loads come out the same

## Production files
- `trainworld/app/src/workers/clockDemand.ts#stepBoardingNow`
- `trainworld/app/src/workers/clockDemand.ts#accountStale`
- `trainworld/app/src/workers/clock.worker.ts#riders`
- `trainworld/app/src/workers/clock.worker.ts#transfers`
- `trainworld/tools/diag_report.mjs`
- `trainworld/docs/architecture.md`
- `trainworld/docs/track-and-service.md`
